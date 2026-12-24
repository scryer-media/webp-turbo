//! Checks that this crate encodes to the bytes libwebp encodes to, and decodes
//! to the pixels libwebp decodes to, on large images and across the settings.
//!
//! ```sh
//! cargo run --release --locked -p webp-bench --bin webp-verify -- \
//!     encode [--scale N] [--part K/N] <files or directories>
//! cargo run --release --locked -p webp-bench --bin webp-verify -- \
//!     decode [--generated] <files or directories>
//! ```
//!
//! `encode` takes the pixels of still WebP files, as libwebp decodes them. A
//! list of cases is made from them, always the same one for the same files,
//! seed and scale. A case is an image, what is cut from it or done to it, and
//! a configuration. The slower a configuration is, the smaller the piece it
//! gets. Both libraries encode it, each on one thread, and the files have to
//! be equal; when both refuse the image, it counts as refused.
//!
//! The families that start with `anim` are animations. Their pictures are made
//! from a piece of an image: it moves, a part of it moves, pixels of it change
//! or nothing does. Both animation encoders get the same pictures, times and
//! settings.
//!
//! `decode` compares every way out of the decoder: `read_image` to RGB and
//! RGBA with both upsampling methods, `Vp8Decoder::decode_frame`, and for an
//! animation `read_image` and `read_frame`. With `--generated` it also decodes
//! what this crate encodes for the cases of `encode`.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::io::{BufReader, Cursor};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;
use std::time::{Duration, Instant};
use std::{env, fs, io};

use libwebp_oracle::{Source, lossy_dec, mux as oracle, sys};
use webp_turbo::mux::{AnimEncoder, AnimEncoderOptions, AnimParams};
use webp_turbo::vp8::Vp8Decoder;
use webp_turbo::{
    AlphaFiltering, ColorType, EncoderConfig, FilterType, ImageHint, Preset, Rgba,
    UpsamplingMethod, WebPDecodeOptions, WebPDecoder, WebPEncoder,
};

const USAGE: &str = "\
webp-verify encode [options] <files or directories>
webp-verify decode [--generated] [options] <files or directories>

  --scale N       make N times the cases (default 1)
  --seed S        make other cases (default 1)
  --budget MS     what a case may cost each library, roughly, which decides how
                  much of an image it gets (default 150)
  --part K/N      run the Kth of N parts of the cases, from 1
  --family NAME   run only the families whose names contain NAME
  --case ID       run only the case with this number
  --list          print the cases and do not run them
  --reduce        look for a smaller image, fewer frames and simpler settings
                  that still differ
  --save DIR      write the pixels and both files of what differs to DIR
  --generated     decode what this crate encodes for the cases, too";

//------------------------------------------------------------------------------
// Images

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// 0 to 1.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len())]
    }

    fn chance(&mut self, one_in: usize) -> bool {
        self.below(one_in) == 0
    }
}

/// Packed pixels: 1 channel for grey, 2 for grey with alpha, 3 for RGB and 4
/// for RGBA.
#[derive(Clone)]
struct Image {
    width: usize,
    height: usize,
    channels: usize,
    data: Vec<u8>,
}

impl Image {
    fn crop(&self, x: usize, y: usize, width: usize, height: usize) -> Image {
        let mut data = Vec::with_capacity(width * height * self.channels);
        for row in y..y + height {
            let start = (row * self.width + x) * self.channels;
            data.extend_from_slice(&self.data[start..start + width * self.channels]);
        }
        Image {
            width,
            height,
            channels: self.channels,
            data,
        }
    }

    /// Repeats the image to this size.
    fn tile(&self, width: usize, height: usize) -> Image {
        let mut data = Vec::with_capacity(width * height * self.channels);
        for y in 0..height {
            let start = y % self.height * self.width * self.channels;
            let row = &self.data[start..start + self.width * self.channels];
            let mut left = width * self.channels;
            while left != 0 {
                let len = left.min(row.len());
                data.extend_from_slice(&row[..len]);
                left -= len;
            }
        }
        Image {
            width,
            height,
            channels: self.channels,
            data,
        }
    }

    /// The pixels as RGB, or as RGBA with alpha.
    fn colors(&self) -> std::borrow::Cow<'_, [u8]> {
        match self.channels {
            1 => self.data.iter().flat_map(|&l| [l; 3]).collect(),
            2 => {
                let pixels = self.data.chunks_exact(2);
                pixels.flat_map(|p| [p[0], p[0], p[0], p[1]]).collect()
            }
            _ => self.data.as_slice().into(),
        }
    }

    fn has_alpha(&self) -> bool {
        self.channels.is_multiple_of(2)
    }

    fn color(&self) -> ColorType {
        match self.channels {
            1 => ColorType::L8,
            2 => ColorType::La8,
            3 => ColorType::Rgb8,
            _ => ColorType::Rgba8,
        }
    }

    /// The pixels as libwebp keeps them.
    fn argb(&self) -> Vec<u32> {
        let pixels = self.colors();
        if self.has_alpha() {
            let pixels = pixels.chunks_exact(4);
            let argb = pixels.map(|p| u32::from_be_bytes([p[3], p[0], p[1], p[2]]));
            argb.collect()
        } else {
            let pixels = pixels.chunks_exact(3);
            let argb = pixels.map(|p| u32::from_be_bytes([255, p[0], p[1], p[2]]));
            argb.collect()
        }
    }

    /// A PAM file with the pixels.
    fn to_pam(&self) -> Vec<u8> {
        let kind = ["GRAYSCALE", "GRAYSCALE_ALPHA", "RGB", "RGB_ALPHA"][self.channels - 1];
        let mut pam = format!(
            "P7\nWIDTH {}\nHEIGHT {}\nDEPTH {}\nMAXVAL 255\nTUPLTYPE {kind}\nENDHDR\n",
            self.width, self.height, self.channels
        )
        .into_bytes();
        pam.extend_from_slice(&self.data);
        pam
    }
}

/// Where the pixels of a case come from.
#[derive(Clone, Copy, Debug)]
enum Region {
    Full,
    /// As many pixels as the budget allows.
    Budget,
    Crop {
        x: usize,
        y: usize,
        width: usize,
        height: usize,
    },
    /// The image, repeated or cut off.
    Tile {
        width: usize,
        height: usize,
    },
}

/// What is done to the colours.
#[derive(Clone, Copy, Debug)]
enum Colors {
    Kept,
    /// Only this many different colours, for palettes.
    Few(usize),
    /// A small piece over and over, for long matches.
    Repeated(usize),
    /// Random values instead, which take the most bits.
    Noise,
    Grey,
}

/// The alpha put on an image. Transparent pixels keep their colours.
#[derive(Clone, Copy, Debug)]
enum Alpha {
    None,
    Opaque,
    /// 255 in the middle and 0 in the corners.
    Vignette,
    /// 0 and 255 with a hard edge.
    Mask,
    Noise,
    /// Blocks that are transparent, opaque, and in between.
    Holes,
    /// The green of the image.
    Photo,
    /// Three values.
    Few,
    Constant(u8),
}

const ALPHAS: [Alpha; 9] = [
    Alpha::Vignette,
    Alpha::Mask,
    Alpha::Noise,
    Alpha::Holes,
    Alpha::Photo,
    Alpha::Few,
    Alpha::Constant(128),
    Alpha::Constant(0),
    Alpha::Opaque,
];

fn with_colors(image: Image, colors: Colors) -> Image {
    let (width, height) = (image.width, image.height);
    let luma = |p: &[u8]| (usize::from(p[0]) + 2 * usize::from(p[1]) + usize::from(p[2])) / 4;
    match colors {
        Colors::Kept => image,
        Colors::Few(count) => {
            let mut rng = Rng(count as u64);
            let palette: Vec<[u8; 3]> = (0..count)
                .map(|_| rng.next().to_le_bytes())
                .map(|b| [b[0], b[1], b[2]])
                .collect();
            let pixels = image.data.chunks_exact(3);
            let data = pixels.flat_map(|p| palette[luma(p) * count / 256]);
            Image {
                data: data.collect(),
                ..image
            }
        }
        Colors::Repeated(size) => image
            .crop(0, 0, size.min(width), size.min(height))
            .tile(width, height),
        Colors::Noise => {
            let mut rng = Rng(3);
            Image {
                data: image.data.iter().map(|_| rng.next() as u8).collect(),
                ..image
            }
        }
        Colors::Grey => Image {
            channels: 1,
            data: image
                .data
                .chunks_exact(3)
                .map(|p| u8::try_from(luma(p)).expect("a mean of bytes"))
                .collect(),
            ..image
        },
    }
}

fn with_alpha(image: Image, alpha: Alpha) -> Image {
    if matches!(alpha, Alpha::None) {
        return image;
    }
    let (width, height, channels) = (image.width, image.height, image.channels);
    let mut rng = Rng(7);
    let mut data = Vec::with_capacity(width * height * (channels + 1));
    for (index, pixel) in image.data.chunks_exact(channels).enumerate() {
        let (x, y) = (index % width, index / width);
        let u = 2.0 * (x as f64 + 0.5) / width as f64 - 1.0;
        let v = 2.0 * (y as f64 + 0.5) / height as f64 - 1.0;
        let radius = u * u + v * v;
        let value = match alpha {
            Alpha::None | Alpha::Opaque => 255,
            Alpha::Vignette => ((1.3 - radius) * 255.0).clamp(0.0, 255.0) as u8,
            Alpha::Mask => {
                let inside = radius < 0.8 && !(x / 37 + y / 53).is_multiple_of(7);
                if inside { 255 } else { 0 }
            }
            Alpha::Noise => rng.next() as u8,
            Alpha::Holes => match (x / 40 + y / 24) % 4 {
                0 => 0,
                1 => (x * 5 + y * 3) as u8,
                2 => 255,
                _ => 128 + (127.0 * (f64::from(y as u32) * PI / 24.0).sin()) as u8,
            },
            Alpha::Photo => pixel[channels / 2],
            Alpha::Few => [0, 90, 255][(x / 19 + y / 31) % 3],
            Alpha::Constant(value) => value,
        };
        data.extend_from_slice(pixel);
        data.push(value);
    }
    Image {
        channels: channels + 1,
        data,
        ..image
    }
}

/// Decodes files, and keeps the last few.
struct Files {
    paths: Vec<PathBuf>,
    sizes: Vec<(usize, usize)>,
    decoded: Vec<(usize, Rc<Image>)>,
}

impl Files {
    fn new(paths: Vec<PathBuf>) -> Result<Files, String> {
        let mut stills = Vec::new();
        let mut sizes = Vec::new();
        for path in paths {
            let error = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
            let file = fs::File::open(&path).map_err(|e| error(&e))?;
            let decoder = WebPDecoder::new(BufReader::new(file)).map_err(|e| error(&e))?;
            if !decoder.is_animated() {
                let (width, height) = decoder.dimensions();
                sizes.push((width as usize, height as usize));
                stills.push(path);
            }
        }
        if stills.is_empty() {
            return Err("no still images".into());
        }
        Ok(Files {
            paths: stills,
            sizes,
            decoded: Vec::new(),
        })
    }

    /// The image as RGB.
    fn get(&mut self, index: usize) -> Result<Rc<Image>, String> {
        if let Some((_, image)) = self.decoded.iter().find(|(i, _)| *i == index) {
            return Ok(image.clone());
        }
        let path = &self.paths[index];
        let file = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (width, height) = self.sizes[index];
        let mut data = vec![0; width * height * 3];
        if !oracle::decode_into(&file, width as u32, false, &mut data) {
            return Err(format!("{}: libwebp cannot decode it", path.display()));
        }
        let image = Rc::new(Image {
            width,
            height,
            channels: 3,
            data,
        });
        if self.decoded.len() == 3 {
            self.decoded.remove(0);
        }
        self.decoded.push((index, image.clone()));
        Ok(image)
    }

    fn image(&mut self, case: &Case) -> Result<Image, String> {
        let whole = self.get(case.file)?;
        let image = match case.region {
            Region::Full | Region::Budget => (*whole).clone(),
            Region::Crop {
                x,
                y,
                width,
                height,
            } => {
                let (right, bottom) = (x + width, y + height);
                if right <= whole.width && bottom <= whole.height {
                    whole.crop(x, y, width, height)
                } else {
                    whole.tile(right, bottom).crop(x, y, width, height)
                }
            }
            Region::Tile { width, height } => whole.tile(width, height),
        };
        Ok(with_alpha(with_colors(image, case.colors), case.alpha))
    }
}

//------------------------------------------------------------------------------
// Settings

macro_rules! settings {
    ($($field:ident),* $(,)?) => {
        /// The settings that are not the default.
        fn describe(config: &EncoderConfig) -> String {
            let default = EncoderConfig::default();
            let mut text = Vec::new();
            $(if config.$field != default.$field {
                text.push(format!("{}={:?}", stringify!($field), config.$field));
            })*
            if text.is_empty() { "defaults".into() } else { text.join(" ") }
        }

        /// Each sets one setting back to its default.
        const RESETS: &[fn(&mut EncoderConfig)] = &[
            $(|config| config.$field = EncoderConfig::default().$field),*
        ];
    };
}

settings!(
    lossless,
    quality,
    method,
    image_hint,
    target_size,
    target_psnr,
    segments,
    sns_strength,
    filter_strength,
    filter_sharpness,
    filter_type,
    autofilter,
    alpha_compression,
    alpha_filtering,
    alpha_quality,
    pass,
    show_compressed,
    preprocessing,
    partitions,
    partition_limit,
    emulate_jpeg_size,
    thread_level,
    low_memory,
    near_lossless,
    exact,
    use_sharp_yuv,
    qmin,
    qmax,
);

/// The same settings as libwebp's own struct.
fn to_libwebp(config: &EncoderConfig) -> sys::WebPConfig {
    let mut c = libwebp_oracle::config();
    c.lossless = config.lossless.into();
    c.quality = config.quality;
    c.method = config.method.into();
    c.image_hint = match config.image_hint {
        ImageHint::Picture => sys::WebPImageHint::WEBP_HINT_PICTURE,
        ImageHint::Photo => sys::WebPImageHint::WEBP_HINT_PHOTO,
        ImageHint::Graph => sys::WebPImageHint::WEBP_HINT_GRAPH,
        _ => sys::WebPImageHint::WEBP_HINT_DEFAULT,
    };
    c.target_size = i32::try_from(config.target_size).expect("a size that fits a C int");
    c.target_PSNR = config.target_psnr;
    c.segments = config.segments.into();
    c.sns_strength = config.sns_strength.into();
    c.filter_strength = config.filter_strength.into();
    c.filter_sharpness = config.filter_sharpness.into();
    c.filter_type = (config.filter_type == FilterType::Strong).into();
    c.autofilter = config.autofilter.into();
    c.alpha_compression = config.alpha_compression.into();
    c.alpha_filtering = match config.alpha_filtering {
        AlphaFiltering::None => 0,
        AlphaFiltering::Best => 2,
        _ => 1,
    };
    c.alpha_quality = config.alpha_quality.into();
    c.pass = config.pass.into();
    c.show_compressed = config.show_compressed.into();
    c.preprocessing = config.preprocessing.into();
    c.partitions = config.partitions.into();
    c.partition_limit = config.partition_limit.into();
    c.emulate_jpeg_size = config.emulate_jpeg_size.into();
    c.thread_level = config.thread_level.into();
    c.low_memory = config.low_memory.into();
    c.near_lossless = config.near_lossless.into();
    c.exact = config.exact.into();
    c.use_sharp_yuv = config.use_sharp_yuv.into();
    c.qmin = config.qmin.into();
    c.qmax = config.qmax.into();
    c
}

/// Roughly how long libwebp takes, in milliseconds per million pixels.
fn cost(config: &EncoderConfig, has_alpha: bool) -> f64 {
    let method = usize::from(config.method);
    if config.lossless {
        let effort = match config.quality {
            100.0.. => 4.0,
            75.0.. => 1.5,
            _ => 0.7,
        };
        return [80.0, 150.0, 200.0, 250.0, 350.0, 800.0, 2500.0][method] * effort;
    }
    let passes = f64::from(config.pass.max(1));
    let mut cost = [15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 250.0][method] * passes;
    if config.use_sharp_yuv || config.preprocessing & 4 != 0 {
        cost += 200.0;
    }
    if config.autofilter {
        cost += 60.0;
    }
    if has_alpha && config.alpha_compression {
        let tries = match config.alpha_filtering {
            AlphaFiltering::Best => 4.0,
            _ => 1.0,
        };
        cost += [50.0, 80.0, 100.0, 150.0, 150.0, 200.0, 300.0][method] * tries;
    }
    cost
}

//------------------------------------------------------------------------------
// The cases

#[derive(Clone)]
struct Case {
    id: usize,
    family: &'static str,
    file: usize,
    region: Region,
    colors: Colors,
    alpha: Alpha,
    /// Hands libwebp RGB to convert as it is read, as `cwebp` does.
    direct: bool,
    /// Bits per pixel to aim for, which makes `target_size`.
    target_bits: f64,
    config: EncoderConfig,
    /// Makes an animation of the image.
    animation: Option<Animation>,
}

/// The smallest piece a slow configuration gets.
const MIN_AREA: f64 = 320.0 * 320.0;

const QUALITIES: [f32; 8] = [0.0, 1.0, 25.0, 50.0, 75.0, 90.0, 99.0, 100.0];
const FILTERINGS: [AlphaFiltering; 3] = [
    AlphaFiltering::None,
    AlphaFiltering::Fast,
    AlphaFiltering::Best,
];

struct Cases<'a> {
    sizes: &'a [(usize, usize)],
    budget: f64,
    scale: usize,
    rng: Rng,
    next_file: usize,
    list: Vec<Case>,
}

impl Cases<'_> {
    /// A case with the next file, a piece as large as its cost allows, and
    /// changes to be made to it.
    fn add(&mut self, family: &'static str, config: EncoderConfig, change: impl FnOnce(&mut Case)) {
        let mut case = Case {
            id: self.list.len(),
            family,
            file: self.next_file,
            region: Region::Budget,
            colors: Colors::Kept,
            alpha: Alpha::None,
            direct: false,
            target_bits: 0.0,
            config,
            animation: None,
        };
        change(&mut case);
        // A step that meets every file, whatever the number of cases that come
        // between two similar ones.
        self.next_file = (self.next_file + 1) % self.sizes.len();

        let (full_width, full_height) = self.sizes[case.file];
        if matches!(case.region, Region::Budget) {
            let cost = cost(&case.config, !matches!(case.alpha, Alpha::None));
            let area = (self.budget / cost * 1e6).max(MIN_AREA);
            case.region = if area >= (full_width * full_height) as f64 {
                Region::Full
            } else {
                let aspect = 0.5 + 1.5 * self.rng.unit();
                let width = ((area * aspect).sqrt() as usize).clamp(1, full_width);
                let height = ((area / width as f64) as usize).clamp(1, full_height);
                Region::Crop {
                    x: self.rng.below(full_width - width + 1),
                    y: self.rng.below(full_height - height + 1),
                    width,
                    height,
                }
            };
        }
        let (width, height) = match case.region {
            Region::Full | Region::Budget => (full_width, full_height),
            Region::Crop { width, height, .. } | Region::Tile { width, height } => (width, height),
        };
        if case.target_bits != 0.0 {
            let size = (width * height) as f64 * case.target_bits / 8.0;
            case.config.target_size = (size as u32).max(1);
        }
        self.list.push(case);
    }

    /// Whole images at common settings.
    fn whole_images(&mut self) {
        for file in 0..self.sizes.len() {
            let whole = |case: &mut Case| (case.file, case.region) = (file, Region::Full);
            self.add("whole-lossy", EncoderConfig::default(), |case| {
                whole(case);
                case.direct = true;
            });
            let config = EncoderConfig {
                method: (file % 3) as u8,
                quality: QUALITIES[file / 3 % QUALITIES.len()],
                ..EncoderConfig::default()
            };
            self.add("whole-lossy-fast", config, whole);
            if file.is_multiple_of(4) {
                let config = EncoderConfig {
                    method: [3, 5, 6][file / 4 % 3],
                    quality: [90.0, 40.0, 75.0, 60.0][file / 4 % 4],
                    ..EncoderConfig::default()
                };
                self.add("whole-lossy-slow", config, whole);
                let config = EncoderConfig {
                    alpha_quality: [100, 50][file / 4 % 2],
                    ..EncoderConfig::default()
                };
                self.add("whole-alpha", config, |case| {
                    whole(case);
                    case.alpha = ALPHAS[file / 4 % ALPHAS.len()];
                });
                let config = EncoderConfig {
                    lossless: true,
                    method: (file / 4 % 5) as u8,
                    quality: [75.0, 25.0, 0.0][file / 4 % 3],
                    ..EncoderConfig::default()
                };
                self.add("whole-lossless", config, whole);
            }
        }
    }

    /// Every method with every quality, and every preset.
    fn lossy_grid(&mut self) {
        for quality in QUALITIES {
            for method in 0..=6 {
                let config = EncoderConfig {
                    quality,
                    method,
                    ..EncoderConfig::default()
                };
                self.add("lossy-grid", config, |_| ());
            }
            for preset in [
                Preset::Picture,
                Preset::Photo,
                Preset::Drawing,
                Preset::Icon,
                Preset::Text,
            ] {
                let config = EncoderConfig::preset(preset, quality).expect("a valid quality");
                self.add("preset", config, |_| ());
            }
        }
    }

    /// One lossy setting at a time, with the loop that has no tokens, the
    /// default method and the slowest one.
    fn lossy_sweeps(&mut self) {
        for method in [1, 4, 6] {
            let base = EncoderConfig {
                method,
                ..EncoderConfig::default()
            };
            let mut configs = Vec::new();
            let mut add = |change: &dyn Fn(&mut EncoderConfig)| {
                let mut config = base.clone();
                change(&mut config);
                configs.push(config);
            };
            for segments in 1..=4 {
                add(&|c| c.segments = segments);
                add(&|c| (c.segments, c.preprocessing) = (segments, 1));
            }
            for strength in [0, 1, 30, 50, 100] {
                add(&|c| c.sns_strength = strength);
                add(&|c| c.filter_strength = strength);
                add(&|c| (c.filter_strength, c.filter_type) = (strength, FilterType::Simple));
            }
            for sharpness in 0..=7 {
                add(&|c| c.filter_sharpness = sharpness);
            }
            for filter_type in [FilterType::Simple, FilterType::Strong] {
                for sharpness in [0, 5] {
                    add(&|c| {
                        (c.autofilter, c.filter_type) = (true, filter_type);
                        c.filter_sharpness = sharpness;
                    });
                }
            }
            for partitions in 0..=3 {
                add(&|c| c.partitions = partitions);
                add(&|c| (c.partitions, c.low_memory) = (partitions, true));
            }
            for limit in [1, 30, 70, 100] {
                add(&|c| c.partition_limit = limit);
            }
            for preprocessing in 0..=7 {
                add(&|c| c.preprocessing = preprocessing);
                add(&|c| (c.preprocessing, c.quality) = (preprocessing, 20.0));
            }
            for pass in [2, 3, 6, 10] {
                add(&|c| c.pass = pass);
            }
            for hint in [ImageHint::Picture, ImageHint::Photo, ImageHint::Graph] {
                add(&|c| c.image_hint = hint);
            }
            add(&|c| c.use_sharp_yuv = true);
            add(&|c| (c.use_sharp_yuv, c.quality) = (true, 95.0));
            add(&|c| c.emulate_jpeg_size = true);
            add(&|c| c.show_compressed = true);
            add(&|c| c.exact = true);
            add(&|c| (c.qmin, c.qmax) = (30, 60));
            for config in configs {
                self.add("lossy-sweep", config, |_| ());
            }
        }
    }

    /// Searches for a size and for a distortion.
    fn targets(&mut self) {
        for method in [0, 2, 3, 4, 6] {
            for (pass, (qmin, qmax)) in
                [(1, (0, 100)), (3, (0, 100)), (6, (0, 100)), (10, (20, 80))]
            {
                let config = EncoderConfig {
                    method,
                    pass,
                    qmin,
                    qmax,
                    ..EncoderConfig::default()
                };
                for bits in [0.1, 0.6, 3.0] {
                    self.add("target-size", config.clone(), |c| c.target_bits = bits);
                }
                for target_psnr in [28.0, 38.5, 47.0] {
                    let config = EncoderConfig {
                        target_psnr,
                        ..config.clone()
                    };
                    self.add("target-psnr", config, |_| ());
                }
            }
        }
    }

    /// Lossy images with every kind of alpha and every setting for it.
    fn alphas(&mut self) {
        for alpha in ALPHAS {
            for exact in [false, true] {
                for alpha_filtering in FILTERINGS {
                    for alpha_quality in [0, 50, 100] {
                        let config = EncoderConfig {
                            exact,
                            alpha_filtering,
                            alpha_quality,
                            ..EncoderConfig::default()
                        };
                        self.add("alpha", config, |case| case.alpha = alpha);
                    }
                }
                for alpha_quality in [30, 100] {
                    let config = EncoderConfig {
                        exact,
                        alpha_quality,
                        alpha_compression: false,
                        ..EncoderConfig::default()
                    };
                    self.add("alpha-raw", config, |case| case.alpha = alpha);
                }
            }
            for method in [0, 1, 2, 3, 5, 6] {
                let config = EncoderConfig {
                    method,
                    quality: [20.0, 90.0][usize::from(method % 2)],
                    ..EncoderConfig::default()
                };
                self.add("alpha-method", config, |case| case.alpha = alpha);
            }
        }
    }

    fn lossless(&mut self) {
        let base = EncoderConfig {
            lossless: true,
            ..EncoderConfig::default()
        };
        for method in 0..=6 {
            for quality in [0.0, 25.0, 75.0, 100.0] {
                let config = EncoderConfig {
                    method,
                    quality,
                    ..base.clone()
                };
                self.add("lossless-grid", config.clone(), |_| ());
                let alpha = self.rng.pick(&ALPHAS);
                self.add("lossless-alpha", config.clone(), |case| case.alpha = alpha);
                let count = self.rng.pick(&[2, 3, 5, 16, 17, 60, 200, 256]);
                self.add("lossless-palette", config.clone(), |case| {
                    case.colors = Colors::Few(count);
                });
                let size = self.rng.pick(&[1, 3, 8, 64, 100, 250]);
                self.add("lossless-repeated", config, |case| {
                    case.colors = Colors::Repeated(size);
                });
            }
        }
        for level in 0..=9 {
            let mut config = EncoderConfig::default();
            config.lossless_preset(level).expect("a valid level");
            self.add("lossless-level", config, |_| ());
        }
        for near_lossless in [0, 20, 40, 60, 80, 99, 100] {
            for (method, quality) in [(0, 75.0), (3, 0.0), (4, 75.0), (5, 90.0), (6, 30.0)] {
                let config = EncoderConfig {
                    near_lossless,
                    method,
                    quality,
                    ..base.clone()
                };
                self.add("near-lossless", config, |_| ());
            }
        }
        for alpha in ALPHAS {
            for (exact, near_lossless) in [(false, 100), (true, 100), (false, 40), (true, 60)] {
                let config = EncoderConfig {
                    exact,
                    near_lossless,
                    ..base.clone()
                };
                self.add("lossless-exact", config, |case| case.alpha = alpha);
            }
        }
        for hint in [ImageHint::Picture, ImageHint::Photo, ImageHint::Graph] {
            for low_memory in [false, true] {
                let config = EncoderConfig {
                    image_hint: hint,
                    low_memory,
                    ..base.clone()
                };
                self.add("lossless-hint", config, |_| ());
            }
        }
    }

    /// Settings of every kind for images of any size.
    fn samples() -> Vec<(EncoderConfig, Alpha)> {
        let default = EncoderConfig::default;
        let mut samples = Vec::new();
        for method in 0..=6 {
            for (quality, alpha) in [(75.0, Alpha::None), (100.0, Alpha::Vignette)] {
                for lossless in [false, true] {
                    let config = EncoderConfig {
                        lossless,
                        method,
                        quality,
                        ..default()
                    };
                    samples.push((config, alpha));
                }
            }
        }
        #[allow(clippy::type_complexity)] // a list of settings, each with its alpha
        let others: [(fn(&mut EncoderConfig), Alpha); 10] = [
            (|c| c.use_sharp_yuv = true, Alpha::None),
            (|c| (c.preprocessing, c.quality) = (2, 10.0), Alpha::None),
            (|c| c.autofilter = true, Alpha::None),
            (|c| (c.target_size, c.pass) = (300, 5), Alpha::None),
            (|c| (c.target_psnr, c.pass) = (40.0, 5), Alpha::None),
            (|c| (c.partitions, c.method) = (3, 1), Alpha::None),
            (|c| c.alpha_filtering = AlphaFiltering::Best, Alpha::Noise),
            (|c| c.alpha_quality = 20, Alpha::Photo),
            (|c| (c.lossless, c.near_lossless) = (true, 30), Alpha::None),
            (|c| c.lossless = true, Alpha::Holes),
        ];
        for (change, alpha) in others {
            let mut config = default();
            change(&mut config);
            samples.push((config, alpha));
        }
        samples
    }

    /// Small and odd sizes, and the largest.
    fn sizes(&mut self) {
        let mut sizes = vec![
            (1, 1),
            (1, 2),
            (2, 1),
            (1, 16),
            (1, 17),
            (1, 100),
            (16, 1),
            (17, 1),
            (100, 1),
            (1, 1000),
            (1000, 1),
            (2, 2),
            (3, 3),
            (7, 5),
            (15, 17),
            (16, 16),
            (17, 33),
            (33, 17),
        ];
        for width in [15, 31, 32, 33, 47, 48, 49, 63, 64, 65, 255, 256, 257] {
            sizes.push((width, 64 + self.rng.below(17)));
            sizes.push((64 + self.rng.below(17), width));
        }
        for (width, height) in sizes {
            for (config, alpha) in Self::samples() {
                let (x, y) = (self.rng.below(100), self.rng.below(100));
                self.add("small", config, |case| {
                    case.alpha = alpha;
                    case.region = Region::Crop {
                        x,
                        y,
                        width,
                        height,
                    };
                });
            }
        }

        let fast = |method, quality, lossless| EncoderConfig {
            method,
            quality,
            lossless,
            ..EncoderConfig::default()
        };
        for (width, height) in [
            (16383, 1),
            (1, 16383),
            (16383, 16),
            (16, 16383),
            (16383, 67),
            (67, 16383),
            (16383, 250),
        ] {
            for (config, alpha) in [
                (fast(0, 75.0, false), Alpha::None),
                (fast(1, 30.0, false), Alpha::Vignette),
                (fast(4, 90.0, false), Alpha::Mask),
                (fast(5, 60.0, false), Alpha::None),
                (fast(0, 50.0, true), Alpha::None),
                (fast(4, 75.0, true), Alpha::Vignette),
                (
                    EncoderConfig {
                        use_sharp_yuv: true,
                        ..EncoderConfig::default()
                    },
                    Alpha::None,
                ),
                (
                    EncoderConfig {
                        near_lossless: 40,
                        ..fast(3, 20.0, true)
                    },
                    Alpha::None,
                ),
            ] {
                self.add("longest", config, |case| {
                    case.alpha = alpha;
                    case.region = Region::Tile { width, height };
                });
            }
        }
        for (config, alpha) in [
            (fast(0, 75.0, false), Alpha::None),
            (fast(4, 75.0, false), Alpha::None),
            // The modes of the blocks can take more than their partition may.
            (fast(2, 100.0, false), Alpha::None),
            (fast(4, 100.0, false), Alpha::None),
            (fast(1, 75.0, false), Alpha::Vignette),
            (fast(0, 0.0, true), Alpha::None),
            (fast(3, 20.0, true), Alpha::None),
        ] {
            self.add("large", config, |case| {
                case.alpha = alpha;
                case.region = Region::Tile {
                    width: 8300,
                    height: 4111,
                };
            });
        }
    }

    /// Grey input, which only this crate takes.
    fn grey(&mut self) {
        for alpha in [Alpha::None, Alpha::Vignette, Alpha::Holes] {
            for lossless in [false, true] {
                for method in [0, 4] {
                    let config = EncoderConfig {
                        lossless,
                        method,
                        ..EncoderConfig::default()
                    };
                    self.add("grey", config, |case| {
                        (case.alpha, case.colors) = (alpha, Colors::Grey);
                    });
                }
            }
        }
    }

    fn noise(&mut self) {
        for method in 0..=6 {
            for (quality, lossless) in [(30.0, false), (100.0, false), (50.0, true)] {
                let config = EncoderConfig {
                    method,
                    quality,
                    lossless,
                    ..EncoderConfig::default()
                };
                self.add("noise", config, |case| case.colors = Colors::Noise);
            }
        }
    }

    /// `thread_level`, against libwebp on two threads.
    fn threads(&mut self) {
        for method in 0..=6 {
            for (quality, alpha, lossless) in [
                (75.0, Alpha::None, false),
                (50.0, Alpha::Vignette, false),
                (75.0, Alpha::None, true),
                (100.0, Alpha::Holes, true),
            ] {
                let config = EncoderConfig {
                    method,
                    quality,
                    lossless,
                    thread_level: true,
                    ..EncoderConfig::default()
                };
                self.add("threads", config, |case| case.alpha = alpha);
            }
        }
    }

    /// Settings drawn at random, each the default half the time.
    fn random(&mut self, lossless: bool, count: usize) {
        let families = ["random-lossy", "random-alpha", "random-lossless"];
        for index in 0..count {
            let rng = &mut self.rng;
            let (config, target_bits) = random_config(rng, lossless);
            let transparent = index.is_multiple_of(3) || (!lossless && index % 3 == 1);
            let alpha = if transparent {
                rng.pick(&ALPHAS)
            } else {
                Alpha::None
            };
            let colors = match rng.below(if lossless { 4 } else { 12 }) {
                0 => Colors::Few(2 + rng.below(300)),
                1 => Colors::Repeated(1 + rng.below(300)),
                _ => Colors::Kept,
            };
            let family = families[if lossless { 2 } else { transparent.into() }];
            self.add(family, config, |case| {
                (case.alpha, case.colors) = (alpha, colors);
                case.target_bits = target_bits;
            });
        }
    }
}

/// Settings drawn at random, each the default half the time, and the bits per
/// pixel to aim for.
fn random_config(rng: &mut Rng, lossless: bool) -> (EncoderConfig, f64) {
    let quality = |rng: &mut Rng| match rng.below(4) {
        0 => rng.pick(&QUALITIES),
        1 => rng.below(101) as f32,
        _ => (rng.unit() * 100.0) as f32,
    };
    let mut config = EncoderConfig {
        lossless,
        quality: quality(rng),
        method: rng.below(7) as u8,
        ..EncoderConfig::default()
    };
    macro_rules! maybe {
        ($($field:ident: $value:expr),* $(,)?) => {
            $(if rng.chance(2) { config.$field = $value; })*
        };
    }
    maybe! {
        image_hint: rng.pick(&[ImageHint::Picture, ImageHint::Photo, ImageHint::Graph]),
        segments: 1 + rng.below(4) as u8,
        sns_strength: rng.below(101) as u8,
        filter_strength: rng.below(101) as u8,
        filter_sharpness: rng.below(8) as u8,
        filter_type: FilterType::Simple,
        autofilter: rng.chance(2),
        alpha_compression: !rng.chance(4),
        alpha_filtering: rng.pick(&FILTERINGS),
        alpha_quality: rng.below(101) as u8,
        preprocessing: rng.below(8) as u8,
        partitions: rng.below(4) as u8,
        partition_limit: rng.below(101) as u8,
        emulate_jpeg_size: true,
        low_memory: true,
        exact: true,
        use_sharp_yuv: rng.chance(3),
        show_compressed: true,
    }
    if rng.chance(3) {
        config.pass = 1 + rng.below(10) as u8;
    }
    if rng.chance(4) {
        let (a, b) = (rng.below(101) as u8, rng.below(101) as u8);
        (config.qmin, config.qmax) = (a.min(b), a.max(b));
    }
    if lossless && rng.chance(3) {
        config.near_lossless = rng.below(101) as u8;
    }
    let mut target_bits = 0.0;
    match rng.below(6) {
        0 => target_bits = 0.05 + 4.0 * rng.unit() * rng.unit(),
        1 => config.target_psnr = (25.0 + 25.0 * rng.unit()) as f32,
        _ => {}
    }
    (config, target_bits)
}

fn all_cases(sizes: &[(usize, usize)], options: &Options) -> Vec<Case> {
    let mut cases = Cases {
        sizes,
        budget: options.budget,
        scale: options.scale,
        rng: Rng(options.seed),
        next_file: 0,
        list: Vec::new(),
    };
    cases.whole_images();
    for _ in 0..cases.scale {
        cases.lossy_grid();
        cases.lossy_sweeps();
        cases.targets();
        cases.alphas();
        cases.lossless();
        cases.sizes();
        cases.grey();
        cases.threads();
        cases.random(false, 300);
        cases.random(true, 150);
        cases.noise();
    }
    // After all others, whose numbers do not depend on these.
    for _ in 0..cases.scale {
        cases.animations();
    }
    let mut list = cases.list;
    if let Some(id) = options.case {
        list.retain(|case| case.id == id);
    }
    if let Some(family) = &options.family {
        list.retain(|case| case.family.contains(family.as_str()));
    }
    // Pieces of one file follow each other, so that it is decoded once.
    list.sort_by_key(|case| (case.file, case.id));
    let (part, parts) = options.part;
    let bound = |part: usize| list.len() * part / parts;
    list[bound(part - 1)..bound(part)].to_vec()
}

fn describe_case(case: &Case, files: &Files) -> String {
    let name = files.paths[case.file].file_name().unwrap_or_default();
    let animation = case.animation.map(|a| format!(" {a:?}"));
    format!(
        "case {} {}: {} {:?} colors {:?} alpha {:?}{}: {}",
        case.id,
        case.family,
        name.to_string_lossy(),
        case.region,
        case.colors,
        case.alpha,
        animation.unwrap_or_default(),
        describe(&case.config)
    )
}

//------------------------------------------------------------------------------
// Animations

/// What changes from one picture of an animation to the next.
#[derive(Clone, Copy, Debug)]
enum Scene {
    /// The whole view moves by a few pixels.
    Pan,
    /// A part of the image moves over it.
    Patch,
    /// The same, and shows it through.
    Overlay,
    /// A part of the image moves over nothing.
    Sprite,
    /// A part moves, but only in every third picture.
    Repeat,
    /// One pixel.
    Pixel,
    /// All pixels, by a little, which lossy coding can take for no change.
    Flicker,
    /// Everything.
    Cut,
    /// Any of the above.
    Any,
}

const SCENES: [(&str, Scene); 9] = [
    ("anim-pan", Scene::Pan),
    ("anim-patch", Scene::Patch),
    ("anim-overlay", Scene::Overlay),
    ("anim-sprite", Scene::Sprite),
    ("anim-repeat", Scene::Repeat),
    ("anim-pixel", Scene::Pixel),
    ("anim-flicker", Scene::Flicker),
    ("anim-cut", Scene::Cut),
    ("anim-any", Scene::Any),
];

/// When the pictures are shown.
#[derive(Clone, Copy, Debug)]
enum Times {
    /// All for this long.
    Steady(u32),
    /// Some for no time, and the first not from 0.
    Uneven,
}

/// The longest that one picture can be shown.
const MAX_DURATION: u32 = (1 << 24) - 1;

/// Which settings the pictures have.
#[derive(Clone, Copy, Debug)]
enum Configs {
    Same,
    /// Those of the case, the same with lossy and lossless exchanged, and none.
    Varied,
}

/// How an animation is made from an image, and encoded.
#[derive(Clone, Copy, Debug)]
struct Animation {
    scene: Scene,
    seed: u64,
    count: usize,
    times: Times,
    /// Whether the end of the last picture is given.
    end: bool,
    configs: Configs,
    options: AnimEncoderOptions,
}

/// How much larger than the canvas the image is on each side, for the view to
/// move in.
const MARGIN: usize = 32;

struct Picture {
    image: Image,
    timestamp: u32,
    config: Option<EncoderConfig>,
}

/// The pictures of an animation. They are shared, to try it without some.
#[derive(Clone)]
struct Movie {
    pictures: Vec<Rc<Picture>>,
    end: Option<u32>,
    options: AnimEncoderOptions,
}

fn render(source: &Image, animation: &Animation, config: &EncoderConfig) -> Movie {
    let source = Image {
        channels: 4,
        data: if source.has_alpha() {
            source.colors().into_owned()
        } else {
            let colors = source.colors();
            let pixels = colors.chunks_exact(3);
            pixels.flat_map(|p| [p[0], p[1], p[2], 255]).collect()
        },
        ..*source
    };
    let (width, height) = (source.width - MARGIN, source.height - MARGIN);
    let mut rng = Rng(animation.seed);
    let step = (1 + rng.below(4), rng.below(4));
    let still = source.crop(0, 0, width, height);

    // Puts a part of the image somewhere else.
    let patch = |rng: &mut Rng, onto: &mut Image, translucent: bool| {
        let patch_width = 1 + rng.below(width.div_ceil(3));
        let patch_height = 1 + rng.below(height.div_ceil(3));
        let (left, top) = (
            rng.below(width - patch_width + 1),
            rng.below(height - patch_height + 1),
        );
        let (from_x, from_y) = (rng.below(source.width), rng.below(source.height));
        let opacity = 1 + rng.below(254);
        for y in 0..patch_height {
            for x in 0..patch_width {
                let from =
                    (from_y + y) % source.height * source.width + (from_x + x) % source.width;
                let mut pixel = [0; 4];
                pixel.copy_from_slice(&source.data[from * 4..][..4]);
                if translucent {
                    // Less opaque to the right, down to nothing.
                    pixel[3] = (opacity * (patch_width - 1 - x) / patch_width) as u8;
                }
                onto.data[((top + y) * width + left + x) * 4..][..4].copy_from_slice(&pixel);
            }
        }
    };

    let mut images: Vec<Image> = Vec::new();
    for index in 0..animation.count {
        let scene = match animation.scene {
            Scene::Any => SCENES[rng.below(8)].1,
            scene => scene,
        };
        let mut image = still.clone();
        match (scene, images.last()) {
            (Scene::Pan, _) => {
                let at = |step: usize| index * step % (MARGIN + 1);
                image = source.crop(at(step.0), at(step.1), width, height);
            }
            (Scene::Patch, _) => patch(&mut rng, &mut image, false),
            (Scene::Overlay, _) => patch(&mut rng, &mut image, true),
            (Scene::Sprite, _) => {
                image.data.fill(0);
                patch(&mut rng, &mut image, index % 4 == 3);
            }
            (Scene::Repeat, Some(last)) if !index.is_multiple_of(3) => image = last.clone(),
            (Scene::Repeat, _) => patch(&mut rng, &mut image, false),
            (Scene::Pixel, Some(last)) => {
                image = last.clone();
                let pixel = rng.below(width * height);
                image.data[pixel * 4 + rng.below(3)] ^= 1 << rng.below(8);
            }
            (Scene::Flicker, Some(_)) => {
                for pixel in image.data.chunks_exact_mut(4) {
                    let noise = rng.next().to_le_bytes();
                    for (value, noise) in pixel.iter_mut().zip(&noise[..3]) {
                        *value = value.saturating_add(noise % 4);
                    }
                }
            }
            (Scene::Pixel | Scene::Flicker, None) => {}
            (Scene::Cut | Scene::Any, _) => {
                // The image from another corner on, and around its edges.
                let (x, y) = (rng.below(width), rng.below(height));
                image = source.tile(source.width + x, source.height + y);
                image = image.crop(x, y, width, height);
            }
        }
        images.push(image);
    }

    // As RGB when there is no alpha.
    let opaque = |image: &Image| image.data.chunks_exact(4).all(|p| p[3] == 255);
    if images.iter().all(opaque) {
        for image in &mut images {
            (image.channels, image.data) = (3, without_alpha(&image.data));
        }
    }

    let mut timestamp = match animation.times {
        Times::Steady(_) => 0,
        Times::Uneven => rng.below(2000) as u32,
    };
    let mut pictures = Vec::new();
    for image in images {
        let mut config = config.clone();
        let config = match animation.configs {
            Configs::Varied if rng.chance(4) => None,
            Configs::Varied => {
                config.lossless ^= rng.chance(2);
                Some(config)
            }
            Configs::Same => Some(config),
        };
        pictures.push(Rc::new(Picture {
            image,
            timestamp,
            config,
        }));
        timestamp += match animation.times {
            Times::Steady(time) => time,
            Times::Uneven if rng.chance(4) => 0,
            Times::Uneven => rng.below(300) as u32,
        };
    }
    Movie {
        pictures,
        end: animation.end.then_some(timestamp),
        options: animation.options,
    }
}

impl Movie {
    /// The width and height of the canvas.
    fn size(&self) -> (usize, usize) {
        let image = &self.pictures[0].image;
        (image.width, image.height)
    }

    /// Changes every picture.
    fn map(&self, change: impl Fn(usize, &Picture) -> Picture) -> Movie {
        let pictures = self.pictures.iter().enumerate();
        Movie {
            pictures: pictures.map(|(i, p)| Rc::new(change(i, p))).collect(),
            ..*self
        }
    }

    fn crop(&self, x: usize, y: usize, width: usize, height: usize) -> Movie {
        self.map(|_, picture| Picture {
            image: picture.image.crop(x, y, width, height),
            timestamp: picture.timestamp,
            config: picture.config.clone(),
        })
    }

    fn encode_ours(&self) -> Result<Vec<u8>, String> {
        let (width, height) = self.size();
        guarded(|| {
            let encoder = AnimEncoder::new(width as u32, height as u32, self.options);
            let mut encoder = encoder.map_err(|e| e.to_string())?;
            for picture in &self.pictures {
                let Picture {
                    image,
                    timestamp,
                    config,
                } = &**picture;
                encoder
                    .add(&image.data, image.color(), *timestamp, config.as_ref())
                    .map_err(|e| e.to_string())?;
            }
            if let Some(end) = self.end {
                encoder.end(end).map_err(|e| e.to_string())?;
            }
            encoder.assemble().map_err(|e| e.to_string())
        })
    }

    fn encode_theirs(&self) -> Result<Vec<u8>, String> {
        let int = |value: u32| i32::try_from(value).expect("a number that fits a C int");
        let mut options = oracle::anim_options();
        options.anim_params.bgcolor = {
            let Rgba { r, g, b, a } = self.options.params.background;
            u32::from_be_bytes([a, r, g, b])
        };
        options.anim_params.loop_count = self.options.params.loop_count.into();
        options.minimize_size = self.options.minimize_size.into();
        options.kmin = int(self.options.kmin);
        options.kmax = int(self.options.kmax);
        options.allow_mixed = self.options.allow_mixed.into();

        let (width, height) = self.size();
        let encoder = oracle::AnimEncoder::new(width as u32, height as u32, &options);
        let mut encoder = encoder.ok_or("no encoder")?;
        for (index, picture) in self.pictures.iter().enumerate() {
            let argb = picture.image.argb();
            let config = picture.config.as_ref().map(to_libwebp);
            encoder
                .add(
                    oracle::AnimPicture::Argb(&argb),
                    picture.timestamp as i32,
                    config.as_ref(),
                )
                .ok_or_else(|| format!("picture {index} refused"))?;
        }
        if let Some(end) = self.end {
            encoder.end(end as i32).ok_or("the end refused")?;
        }
        encoder.assemble().ok_or_else(|| "not assembled".into())
    }

    /// Fewer and smaller pictures and simpler settings that still differ.
    fn reduce(mut self) -> Movie {
        let start = Instant::now();
        let differs = |movie: &Movie| {
            start.elapsed() < Duration::from_secs(300)
                && matches!(movie.compare(), Outcome::Differs(_))
        };
        for _ in 0..2 {
            for index in (0..self.pictures.len()).rev() {
                let mut fewer = self.clone();
                fewer.pictures.remove(index);
                if !fewer.pictures.is_empty() && differs(&fewer) {
                    self = fewer;
                }
            }
            shrink(&mut self, Movie::size, Movie::crop, differs);

            let default = AnimEncoderOptions::default();
            let resets: [fn(&mut Movie, AnimEncoderOptions); 5] = [
                |movie, default| movie.options.params = default.params,
                |movie, default| movie.options.minimize_size = default.minimize_size,
                |movie, default| movie.options.allow_mixed = default.allow_mixed,
                |movie, default| {
                    (movie.options.kmin, movie.options.kmax) = (default.kmin, default.kmax);
                },
                |movie, _| movie.end = None,
            ];
            for reset in resets {
                let mut simpler = self.clone();
                reset(&mut simpler, default);
                if differs(&simpler) {
                    self = simpler;
                }
            }
            let mut steady = self.map(|index, picture| Picture {
                image: picture.image.clone(),
                timestamp: index as u32 * 40,
                config: picture.config.clone(),
            });
            steady.end = None;
            if differs(&steady) {
                self = steady;
            }
            for reset in RESETS {
                let simpler = self.map(|_, picture| {
                    let mut config = picture.config.clone();
                    if let Some(config) = &mut config {
                        reset(config);
                    }
                    Picture {
                        image: picture.image.clone(),
                        timestamp: picture.timestamp,
                        config,
                    }
                });
                let pairs = self.pictures.iter().zip(&simpler.pictures);
                let same = pairs.into_iter().all(|(a, b)| a.config == b.config);
                if !same && differs(&simpler) {
                    self = simpler;
                }
            }
        }
        self
    }

    fn compare(&self) -> Outcome {
        compare_files(self.encode_ours(), self.encode_theirs())
    }

    fn describe(&self) -> String {
        let mut text = format!("{:?} end {:?}", self.options, self.end);
        for (index, picture) in self.pictures.iter().enumerate() {
            let config = picture.config.as_ref().map(describe);
            text += &format!(
                "\n    picture {index} at {} ms: {}",
                picture.timestamp,
                config.as_deref().unwrap_or("no settings")
            );
            if picture.image.data.len() <= 256 {
                text += &format!(" {:02X?}", picture.image.data);
            }
        }
        text
    }

    fn save(&self, directory: &Path, name: &str) -> io::Result<()> {
        fs::write(directory.join(format!("{name}.txt")), self.describe())?;
        for (index, picture) in self.pictures.iter().enumerate() {
            let path = directory.join(format!("{name}-{index}.pam"));
            fs::write(path, picture.image.to_pam())?;
        }
        save_files(directory, name, self.encode_ours(), self.encode_theirs())
    }
}

impl Cases<'_> {
    /// An animation of this many pictures, on a canvas of this size or as large
    /// as the cost allows.
    fn add_animation(
        &mut self,
        family: &'static str,
        config: EncoderConfig,
        animation: Animation,
        size: Option<(usize, usize)>,
        change: impl FnOnce(&mut Case),
    ) {
        let mut both = cost(&config, true);
        if animation.options.allow_mixed || matches!(animation.configs, Configs::Varied) {
            let other = EncoderConfig {
                lossless: !config.lossless,
                ..config.clone()
            };
            both += cost(&other, true);
        }
        let rng = &mut self.rng;
        let (width, height) = size.unwrap_or_else(|| {
            // Each picture is encoded at least twice, and there are many cases
            // with little in each, so that they get more than still images.
            let area = 10.0 * self.budget / (both * 2.0 * animation.count as f64) * 1e6;
            let area = area.clamp(160.0 * 90.0, 640.0 * 360.0);
            let aspect = 0.7 + 1.3 * rng.unit();
            let width = ((area * aspect).sqrt() as usize).clamp(16, 640);
            (width, ((area / width as f64) as usize).clamp(16, 360))
        });
        let (width, height) = (width + MARGIN, height + MARGIN);
        let (full_width, full_height) = self.sizes[self.next_file];
        let region = Region::Crop {
            x: rng.below(full_width.saturating_sub(width) + 1),
            y: rng.below(full_height.saturating_sub(height) + 1),
            width,
            height,
        };
        self.add(family, config, |case| {
            (case.region, case.animation) = (region, Some(animation));
            change(case);
        });
    }

    fn animations(&mut self) {
        let default = AnimEncoderOptions::default();
        let no_limit = (default.kmin, default.kmax);
        // Lossless or not, `allow_mixed`, and settings that vary.
        let modes = [
            (false, false, Configs::Same),
            (true, false, Configs::Same),
            (false, true, Configs::Same),
            (true, true, Configs::Same),
            (false, false, Configs::Varied),
        ];
        // `minimize_size`, `kmin` and `kmax`. Some limits need correcting.
        let ways = [
            (false, no_limit),
            (true, no_limit),
            (false, (0, 0)),
            (false, (0, 1)),
            (false, (1, 2)),
            (false, (3, 5)),
            (false, (9, 4)),
            (false, (2, 9)),
        ];
        let options =
            |rng: &mut Rng, minimize_size, (kmin, kmax), allow_mixed| AnimEncoderOptions {
                params: AnimParams {
                    background: rng.pick(&[
                        default.params.background,
                        Rgba::TRANSPARENT,
                        Rgba::new(0, 0, 0, 0xff),
                        Rgba::new(0x10, 0x20, 0xf0, 0x80),
                    ]),
                    loop_count: rng.pick(&[0, 1, 3, u16::MAX]),
                },
                minimize_size,
                kmin,
                kmax,
                allow_mixed,
            };
        let times = |rng: &mut Rng| match rng.below(8) {
            0 => Times::Steady(MAX_DURATION),
            1..=3 => Times::Uneven,
            _ => Times::Steady(rng.pick(&[1, 33, 40, 100])),
        };
        let quality = |rng: &mut Rng, lossless| EncoderConfig {
            lossless,
            quality: rng.pick(&QUALITIES),
            method: rng.below(7) as u8,
            exact: rng.chance(4),
            ..EncoderConfig::default()
        };
        let looks = |rng: &mut Rng, case: &mut Case| {
            if rng.chance(5) {
                case.alpha = rng.pick(&ALPHAS);
            }
            // Numbers of colours that `allow_mixed` decides by, among others.
            case.colors = match rng.below(8) {
                0 => Colors::Few(rng.pick(&[2, 16, 29, 31, 100, 193, 195, 256])),
                1 => Colors::Repeated(1 + rng.below(100)),
                _ => Colors::Kept,
            };
        };

        for (family, scene) in SCENES {
            for (lossless, allow_mixed, configs) in modes {
                for (minimize_size, limits) in ways {
                    let mut rng = Rng(self.rng.next());
                    let animation = Animation {
                        scene,
                        seed: rng.next(),
                        count: 4 + rng.below(9),
                        times: times(&mut rng),
                        end: rng.chance(2),
                        configs,
                        options: options(&mut rng, minimize_size, limits, allow_mixed),
                    };
                    let config = quality(&mut rng, lossless);
                    self.add_animation(family, config, animation, None, |case| {
                        looks(&mut rng, case);
                    });
                }
            }
        }

        for index in 0..200 {
            let mut rng = Rng(self.rng.next());
            let (config, target_bits) = random_config(&mut rng, index % 2 == 0);
            let limits = match rng.below(3) {
                0 => no_limit,
                _ => (rng.below(9) as u32, rng.below(9) as u32),
            };
            let (minimize_size, allow_mixed) = (rng.chance(4), rng.chance(2));
            let animation = Animation {
                scene: rng.pick(&SCENES).1,
                seed: rng.next(),
                count: 4 + rng.below(9),
                times: times(&mut rng),
                end: rng.chance(2),
                configs: rng.pick(&[Configs::Same, Configs::Same, Configs::Varied]),
                options: options(&mut rng, minimize_size, limits, allow_mixed),
            };
            self.add_animation("anim-random", config, animation, None, |case| {
                looks(&mut rng, case);
                case.target_bits = target_bits;
            });
        }

        for size in [
            (1, 1),
            (1, 2),
            (2, 1),
            (3, 5),
            (1, 90),
            (90, 1),
            (7, 9),
            (15, 17),
            (16, 16),
            (17, 33),
            (47, 31),
            (65, 63),
        ] {
            for (lossless, allow_mixed, configs) in modes {
                for (count, limits) in [(1, no_limit), (2, no_limit), (8, no_limit), (8, (2, 4))] {
                    let mut rng = Rng(self.rng.next());
                    let animation = Animation {
                        scene: rng.pick(&SCENES).1,
                        seed: rng.next(),
                        count,
                        times: times(&mut rng),
                        end: rng.chance(2),
                        configs,
                        options: options(&mut rng, false, limits, allow_mixed),
                    };
                    let config = quality(&mut rng, lossless);
                    self.add_animation("anim-small", config, animation, Some(size), |case| {
                        looks(&mut rng, case);
                    });
                }
            }
        }

        // Enough pictures to fill the cache of undecided frames, which holds 30
        // at the most.
        for (lossless, allow_mixed, configs) in modes {
            for limits in [no_limit, (0, 1), (10, 25), (3, 55), (45, 80), (0, 99)] {
                let mut rng = Rng(self.rng.next());
                let animation = Animation {
                    scene: rng.pick(&[Scene::Any, Scene::Patch, Scene::Repeat]),
                    seed: rng.next(),
                    count: 100,
                    times: times(&mut rng),
                    end: rng.chance(2),
                    configs,
                    options: options(&mut rng, false, limits, allow_mixed),
                };
                let config = quality(&mut rng, lossless);
                let size = (40 + rng.below(20), 40 + rng.below(20));
                self.add_animation("anim-long", config, animation, Some(size), |case| {
                    looks(&mut rng, case);
                });
            }
        }
    }
}

//------------------------------------------------------------------------------
// Encoding

/// Calls this crate, and takes a panic for an error.
fn guarded<T>(call: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(call)).unwrap_or_else(|_| Err("a panic".into()))
}

fn encode_ours(config: &EncoderConfig, image: &Image) -> Result<Vec<u8>, String> {
    guarded(|| {
        let mut file = Vec::new();
        let mut encoder = WebPEncoder::new(&mut file);
        encoder.set_config(config.clone());
        encoder
            .encode(
                &image.data,
                image.width as u32,
                image.height as u32,
                image.color(),
            )
            .map_err(|e| e.to_string())?;
        Ok(file)
    })
}

/// `direct` has libwebp convert the pixels as it reads them, where conversion
/// settings do not apply. Otherwise it gets ARGB and converts that.
fn encode_theirs(config: &EncoderConfig, image: &Image, direct: bool) -> Result<Vec<u8>, String> {
    let (width, height) = (image.width as u32, image.height as u32);
    let config = to_libwebp(config);
    let result = if direct {
        let pixels = image.colors();
        let source = if image.has_alpha() {
            Source::Rgba(&pixels)
        } else {
            Source::Rgb(&pixels)
        };
        libwebp_oracle::encode(&config, width, height, source)
    } else {
        oracle::encode_argb(&config, width, height, &image.argb())
    };
    result.map_err(|e| format!("{e:?}"))
}

enum Outcome {
    Same,
    /// By both, with what each says.
    Refused(String),
    Differs(String),
}

/// The chunks of a file, with where their contents start. Those of a frame
/// follow its header.
fn chunks(file: &[u8]) -> Vec<(String, usize, &[u8])> {
    let mut chunks = Vec::new();
    let (mut start, mut frame, mut frame_end) = (12, 0, 0);
    while let Some(header) = file.get(start..start + 8) {
        let name = String::from_utf8_lossy(&header[..4]).into_owned();
        let size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        start += 8;
        let (name, size) = if name == "ANMF" {
            (frame, frame_end) = (frame + 1, start + size);
            // Only its header.
            (format!("ANMF header of frame {}", frame - 1), 16)
        } else if start < frame_end {
            (format!("{name} of frame {}", frame - 1), size)
        } else {
            (name, size)
        };
        let end = (start + size).min(file.len());
        chunks.push((name, start, &file[start.min(end)..end]));
        start += size + size % 2;
    }
    chunks
}

/// Where two files start to differ, but for the sizes in their headers.
fn first_difference(ours: &[u8], theirs: &[u8]) -> String {
    let (ours, theirs) = (chunks(ours), chunks(theirs));
    for ((name, start, data), (their_name, _, their_data)) in ours.iter().zip(&theirs) {
        if name != their_name {
            return format!("{name}, libwebp {their_name}");
        }
        if data != their_data {
            let common = data.iter().zip(*their_data).position(|(a, b)| a != b);
            let at = common.unwrap_or(data.len().min(their_data.len()));
            return format!(
                "{name} at byte {start}, {} bytes, libwebp {}, from its byte {at} on",
                data.len(),
                their_data.len()
            );
        }
    }
    format!("{} chunks, libwebp {}", ours.len(), theirs.len())
}

fn compare_encoders(config: &EncoderConfig, image: &Image, direct: bool) -> Outcome {
    compare_files(
        encode_ours(config, image),
        encode_theirs(config, image, direct),
    )
}

fn compare_files(ours: Result<Vec<u8>, String>, theirs: Result<Vec<u8>, String>) -> Outcome {
    match (ours, theirs) {
        (Ok(ours), Ok(theirs)) if ours == theirs => Outcome::Same,
        (Ok(ours), Ok(theirs)) => {
            let first = ours.iter().zip(&theirs).position(|(a, b)| a != b);
            let first = first.unwrap_or(ours.len().min(theirs.len()));
            Outcome::Differs(format!(
                "{} bytes, libwebp {}, first difference at byte {first}; {}",
                ours.len(),
                theirs.len(),
                first_difference(&ours, &theirs)
            ))
        }
        (Err(ours), Err(theirs)) if ours != "a panic" => {
            Outcome::Refused(format!("{ours} / {theirs}"))
        }
        (ours, theirs) => {
            let say = |result: Result<Vec<u8>, String>| {
                result.map_or_else(|error| error, |file| format!("{} bytes", file.len()))
            };
            Outcome::Differs(format!("{}, libwebp {}", say(ours), say(theirs)))
        }
    }
}

/// Cuts off what is not needed for a difference.
fn shrink<T>(
    item: &mut T,
    size: impl Fn(&T) -> (usize, usize),
    crop: impl Fn(&T, usize, usize, usize, usize) -> T,
    differs: impl Fn(&T) -> bool,
) {
    for divisor in [2, 4, 8, 16, 0] {
        loop {
            let (w, h) = size(item);
            let step = |side: usize| side.checked_div(divisor).unwrap_or(1).min(side - 1);
            let (dx, dy) = (step(w), step(h));
            let mut pieces = Vec::new();
            if dx != 0 {
                pieces.extend([(0, 0, w - dx, h), (dx, 0, w - dx, h)]);
            }
            if dy != 0 {
                pieces.extend([(0, 0, w, h - dy), (0, dy, w, h - dy)]);
            }
            let smaller = pieces
                .into_iter()
                .map(|(x, y, w, h)| crop(item, x, y, w, h))
                .find(&differs);
            match smaller {
                Some(piece) => *item = piece,
                None => break,
            }
        }
    }
}

/// Simpler settings and a smaller image that still differ.
fn reduce(mut config: EncoderConfig, mut image: Image, direct: bool) -> (EncoderConfig, Image) {
    let start = Instant::now();
    let differs = |config: &EncoderConfig, image: &Image| {
        start.elapsed() < Duration::from_secs(90)
            && matches!(compare_encoders(config, image, direct), Outcome::Differs(_))
    };
    for _ in 0..2 {
        for reset in RESETS {
            let mut simpler = config.clone();
            reset(&mut simpler);
            if simpler != config && differs(&simpler, &image) {
                config = simpler;
            }
        }
        let size = |image: &Image| (image.width, image.height);
        shrink(&mut image, size, Image::crop, |image| {
            differs(&config, image)
        });
    }
    (config, image)
}

/// Writes the pixels as a PAM file, and what both libraries make of them.
fn save(
    directory: &Path,
    name: &str,
    config: &EncoderConfig,
    image: &Image,
    direct: bool,
) -> io::Result<()> {
    fs::write(directory.join(format!("{name}.pam")), image.to_pam())?;
    let theirs = encode_theirs(config, image, direct);
    save_files(directory, name, encode_ours(config, image), theirs)
}

fn save_files(
    directory: &Path,
    name: &str,
    ours: Result<Vec<u8>, String>,
    theirs: Result<Vec<u8>, String>,
) -> io::Result<()> {
    if let Ok(file) = ours {
        fs::write(directory.join(format!("{name}-ours.webp")), file)?;
    }
    if let Ok(file) = theirs {
        fs::write(directory.join(format!("{name}-libwebp.webp")), file)?;
    }
    Ok(())
}

//------------------------------------------------------------------------------
// Decoding

/// The chunk with the image of a simple or extended still file.
fn image_chunk<'a>(file: &'a [u8], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    let mut rest = file.get(12..)?;
    loop {
        let size = u32::from_le_bytes(*rest.get(4..)?.first_chunk()?) as usize;
        let data = rest.get(8..8 + size)?;
        if rest.starts_with(fourcc) {
            return Some(data);
        }
        rest = rest.get(8 + size + size % 2..)?;
    }
}

/// Puts a simple file into the extended format, with the bit set that says it
/// has alpha, so that it is decoded to RGBA. `None` for an extended file.
fn say_it_has_alpha(file: &[u8], width: u32, height: u32) -> Option<Vec<u8>> {
    let chunks = file.get(12..).filter(|c| !c.starts_with(b"VP8X"))?;
    let mut out = b"RIFF".to_vec();
    out.extend((chunks.len() as u32 + 22).to_le_bytes());
    out.extend(b"WEBPVP8X\x0A\0\0\0\x10\0\0\0");
    for side in [width, height] {
        out.extend(&(side - 1).to_le_bytes()[..3]);
    }
    out.extend(chunks);
    Some(out)
}

/// Results by family.
#[derive(Default)]
struct Tally {
    cases: usize,
    refused: usize,
    differ: usize,
    pixels: u64,
    time: Duration,
}

#[derive(Default)]
struct Report {
    families: BTreeMap<&'static str, Tally>,
    refusals: BTreeMap<String, usize>,
}

impl Report {
    fn count(&mut self, family: &'static str, pixels: usize, time: Duration) -> &mut Tally {
        let tally = self.families.entry(family).or_default();
        tally.cases += 1;
        tally.pixels += pixels as u64;
        tally.time += time;
        tally
    }

    /// Counts one way of decoding. An error is what differs.
    fn check(
        &mut self,
        family: &'static str,
        name: &str,
        pixels: usize,
        check: impl FnOnce() -> Result<(), String>,
    ) {
        let start = Instant::now();
        let result = guarded(check);
        let tally = self.count(family, pixels, start.elapsed());
        if let Err(error) = result {
            tally.differ += 1;
            println!("MISMATCH {family}: {name}: {error}");
        }
    }

    fn print(&self, mode: &str) -> bool {
        println!(
            "{:<22} {:>6} {:>8} {:>6} {:>9} {:>8}",
            "family", "cases", "refused", "differ", "MP", "seconds"
        );
        let mut all = Tally::default();
        for (family, tally) in &self.families {
            print_tally(family, tally);
            all.cases += tally.cases;
            all.refused += tally.refused;
            all.differ += tally.differ;
            all.pixels += tally.pixels;
            all.time += tally.time;
        }
        print_tally("all", &all);
        for (refusal, count) in &self.refusals {
            println!("refused by both, {count} times: {refusal}");
        }
        println!("{mode}: {} cases, {} mismatches", all.cases, all.differ);
        all.differ == 0
    }
}

fn print_tally(name: &str, tally: &Tally) {
    println!(
        "{name:<22} {:>6} {:>8} {:>6} {:>9.1} {:>8.1}",
        tally.cases,
        tally.refused,
        tally.differ,
        tally.pixels as f64 / 1e6,
        tally.time.as_secs_f64()
    );
}

fn same_pixels(ours: &[u8], theirs: &[u8], width: u32, channels: usize) -> Result<(), String> {
    if ours == theirs {
        return Ok(());
    }
    if ours.len() != theirs.len() {
        return Err(format!("{} bytes, libwebp {}", ours.len(), theirs.len()));
    }
    let count = ours.iter().zip(theirs).filter(|(a, b)| a != b).count();
    let first = ours.iter().zip(theirs).position(|(a, b)| a != b);
    let pixel = first.unwrap_or(0) / channels;
    let (x, y) = (pixel % width as usize, pixel / width as usize);
    Err(format!("{count} bytes differ, the first at ({x}, {y})"))
}

/// The pixels of a still image or of the first frame, and their channels.
fn read_image(file: &[u8], method: UpsamplingMethod) -> Result<(Vec<u8>, usize), String> {
    let mut options = WebPDecodeOptions::default();
    options.lossy_upsampling = method;
    let decoder = WebPDecoder::new_with_options(Cursor::new(file), options);
    let mut decoder = decoder.map_err(|e| e.to_string())?;
    let mut data = vec![0; decoder.output_buffer_size().ok_or("too large")?];
    decoder.read_image(&mut data).map_err(|e| e.to_string())?;
    Ok((data, if decoder.has_alpha() { 4 } else { 3 }))
}

fn without_alpha(rgba: &[u8]) -> Vec<u8> {
    let pixels = rgba.chunks_exact(4);
    pixels.flat_map(|p| [p[0], p[1], p[2]]).collect()
}

fn check_still(report: &mut Report, name: &str, file: &[u8]) {
    let Some(features) = oracle::features(file) else {
        report.check("features", name, 0, || {
            match WebPDecoder::new(Cursor::new(file)) {
                Ok(_) => Err("read, but libwebp refuses it".into()),
                Err(_) => Ok(()),
            }
        });
        return;
    };
    let (width, height) = (features.width, features.height);
    let pixels = width as usize * height as usize;
    report.check("features", name, 0, || {
        let decoder = WebPDecoder::new(Cursor::new(file)).map_err(|e| e.to_string())?;
        let ours = (decoder.dimensions(), decoder.has_alpha());
        let theirs = ((width, height), features.has_alpha);
        (ours == theirs)
            .then_some(())
            .ok_or_else(|| format!("{ours:?}, libwebp {theirs:?}"))
    });

    let fancy = |file: &[u8]| {
        let (ours, channels) = read_image(file, UpsamplingMethod::Bilinear)?;
        let mut theirs = vec![0; pixels * channels];
        if !oracle::decode_into(file, width, channels == 4, &mut theirs) {
            return Err("decoded, but libwebp refuses it".into());
        }
        same_pixels(&ours, &theirs, width, channels)
    };
    let family = if features.has_alpha {
        "read_image RGBA"
    } else {
        "read_image RGB"
    };
    report.check(family, name, pixels, || fancy(file));
    if let Some(file) = say_it_has_alpha(file, width, height) {
        report.check("read_image as RGBA", name, pixels, || fancy(&file));
    }

    if let Some(frame) = image_chunk(file, b"VP8 ") {
        report.check("read_image simple", name, pixels, || {
            let (ours, channels) = read_image(file, UpsamplingMethod::Simple)?;
            let theirs = lossy_dec::decode_rgba_point_sampled(file);
            let mut theirs = theirs.ok_or("decoded, but libwebp refuses it")?.data;
            if channels == 3 {
                theirs = without_alpha(&theirs);
            }
            same_pixels(&ours, &theirs, width, channels)
        });
        report.check("decode_frame", name, pixels, || {
            let ours = Vp8Decoder::decode_frame(frame).map_err(|e| e.to_string())?;
            let theirs = libwebp_oracle::decode_yuv(file);
            let theirs = theirs.ok_or("decoded, but libwebp refuses it")?;
            let size = (u32::from(ours.width), u32::from(ours.height));
            if size != (theirs.width, theirs.height) {
                return Err(format!("{size:?}"));
            }
            // The planes of a frame hold whole macroblocks, those of libwebp
            // only the pixels of the image.
            let (stride, rows) = (width.next_multiple_of(16), height.next_multiple_of(16));
            let (uv_width, uv_height) = (width.div_ceil(2), height.div_ceil(2));
            for (plane, ours, theirs, (stride, rows), (width, height)) in [
                ("Y", ours.ybuf, &theirs.y, (stride, rows), (width, height)),
                (
                    "U",
                    ours.ubuf,
                    &theirs.u,
                    (stride / 2, rows / 2),
                    (uv_width, uv_height),
                ),
                (
                    "V",
                    ours.vbuf,
                    &theirs.v,
                    (stride / 2, rows / 2),
                    (uv_width, uv_height),
                ),
            ] {
                let (stride, rows) = (stride as usize, rows as usize);
                if ours.len() != stride * rows {
                    return Err(format!("{plane}: {} bytes, not whole blocks", ours.len()));
                }
                let ours = Image {
                    width: stride,
                    height: rows,
                    channels: 1,
                    data: ours,
                }
                .crop(0, 0, width as usize, height as usize);
                same_pixels(&ours.data, theirs, width, 1).map_err(|e| format!("{plane}: {e}"))?;
            }
            Ok(())
        });
    }
}

fn check_animation(report: &mut Report, name: &str, file: &[u8]) {
    let compare = |ours: &[u8], theirs: &[u8], width: u32, has_alpha: bool| {
        if has_alpha {
            same_pixels(ours, theirs, width, 4)
        } else {
            same_pixels(ours, &without_alpha(theirs), width, 3)
        }
    };
    let pixels = |frames: u32| {
        let features = oracle::features(file);
        features.map_or(0, |f| (f.width * f.height * frames) as usize)
    };
    report.check("animation read_image", name, pixels(1), || {
        let mut theirs = oracle::AnimDecoder::new(file).ok_or("libwebp refuses it")?;
        let (width, _) = theirs.dimensions();
        let (ours, channels) = read_image(file, UpsamplingMethod::Bilinear)?;
        let (theirs, _) = theirs.next_frame().ok_or("libwebp has no frame")?;
        compare(&ours, theirs, width, channels == 4)
    });

    let mut decoder = match WebPDecoder::new(Cursor::new(file)) {
        Ok(decoder) => decoder,
        Err(error) => return report.check("read_frame", name, 0, || Err(error.to_string())),
    };
    let has_alpha = decoder.has_alpha();
    let count = decoder.num_frames();
    let mut buffer = vec![0; decoder.output_buffer_size().unwrap_or(0)];
    // The second time over checks that nothing is left of the first.
    for pass in 0..2 {
        let Some(mut theirs) = oracle::AnimDecoder::new(file) else {
            return report.check("read_frame", name, 0, || Err("libwebp refuses it".into()));
        };
        let mut time = 0;
        for frame in 0..count {
            let name = format!("{name} pass {pass} frame {frame}");
            report.check("read_frame", &name, pixels(1), || {
                let duration = decoder.read_frame(&mut buffer).map_err(|e| e.to_string())?;
                time += duration;
                let (width, _) = theirs.dimensions();
                let (canvas, end) = theirs.next_frame().ok_or("libwebp has no more frames")?;
                if end as u32 != time {
                    return Err(format!("ends at {time} ms, libwebp {end} ms"));
                }
                compare(&buffer, canvas, width, has_alpha)
            });
        }
        report.check("read_frame", &format!("{name} end"), 0, || {
            if theirs.next_frame().is_some() || decoder.read_frame(&mut buffer).is_ok() {
                return Err("a frame more than the file says".into());
            }
            Ok(())
        });
        decoder.reset_animation();
    }
}

fn check_file(report: &mut Report, name: &str, file: &[u8]) {
    if oracle::features(file).is_some_and(|f| f.has_animation) {
        check_animation(report, name, file);
    } else {
        check_still(report, name, file);
    }
}

//------------------------------------------------------------------------------
// Commands

struct Options {
    decode: bool,
    generated: bool,
    scale: usize,
    seed: u64,
    budget: f64,
    part: (usize, usize),
    family: Option<String>,
    case: Option<usize>,
    list: bool,
    reduce: bool,
    save: Option<PathBuf>,
    paths: Vec<PathBuf>,
}

fn parse_options(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let decode = match args.next().as_deref() {
        Some("encode") => false,
        Some("decode") => true,
        _ => return Err("the first argument has to be encode or decode".into()),
    };
    let mut options = Options {
        decode,
        generated: false,
        scale: 1,
        seed: 1,
        budget: 150.0,
        part: (1, 1),
        family: None,
        case: None,
        list: false,
        reduce: false,
        save: None,
        paths: Vec::new(),
    };
    fn number<T: std::str::FromStr>(value: Option<String>, name: &str) -> Result<T, String> {
        let value = value.and_then(|value| value.parse().ok());
        value.ok_or(format!("{name} takes a number"))
    }
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--scale" => options.scale = number(args.next(), &arg)?,
            "--seed" => options.seed = number(args.next(), &arg)?,
            "--budget" => {
                options.budget = number(args.next(), &arg)?;
                if options.budget.is_nan() || options.budget <= 0.0 {
                    return Err("--budget takes a time above 0".into());
                }
            }
            "--case" => options.case = Some(number(args.next(), &arg)?),
            "--part" => {
                let part = args.next().and_then(|value| {
                    let (part, parts) = value.split_once('/')?;
                    Some((part.parse().ok()?, parts.parse().ok()?))
                });
                let part = part.filter(|&(part, parts)| part >= 1 && part <= parts);
                options.part = part.ok_or("--part takes K/N")?;
            }
            "--family" => options.family = Some(args.next().ok_or("--family takes a name")?),
            "--save" => options.save = Some(args.next().ok_or("--save takes a directory")?.into()),
            "--list" => options.list = true,
            "--reduce" => options.reduce = true,
            "--generated" if decode => options.generated = true,
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ => options.paths.push(arg.into()),
        }
    }
    if options.paths.is_empty() {
        return Err("no file given".into());
    }
    Ok(options)
}

/// The `.webp` files named, and those in the directories named, sorted.
/// Links are not followed.
fn all_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    for path in paths {
        if !path.is_dir() {
            files.push(path.clone());
            continue;
        }
        let error = |e: io::Error| format!("{}: {e}", path.display());
        let mut found = Vec::new();
        for entry in fs::read_dir(path).map_err(error)? {
            let entry = entry.map_err(error)?;
            let path = entry.path();
            let is_webp = path.extension().is_some_and(|e| e == "webp");
            if is_webp && entry.file_type().map_err(error)?.is_file() {
                found.push(path);
            }
        }
        found.sort();
        files.extend(found);
    }
    if files.is_empty() {
        return Err("no .webp files".into());
    }
    Ok(files)
}

/// Compares what both animation encoders write.
fn check_movie(
    options: &Options,
    report: &mut Report,
    case: &Case,
    name: &str,
    movie: Movie,
) -> Result<(), String> {
    let (width, height) = movie.size();
    let count = movie.pictures.len();
    let start = Instant::now();
    let outcome = movie.compare();
    let tally = report.count(case.family, width * height * count, start.elapsed());
    let difference = match outcome {
        Outcome::Same => return Ok(()),
        Outcome::Refused(refusal) => {
            tally.refused += 1;
            *report.refusals.entry(refusal).or_default() += 1;
            return Ok(());
        }
        Outcome::Differs(difference) => difference,
    };
    tally.differ += 1;
    println!("MISMATCH {name}: {count} pictures of {width}x{height}: {difference}");
    let movie = if options.reduce {
        let movie = movie.reduce();
        let Outcome::Differs(difference) = movie.compare() else {
            return Err("a case that differs only sometimes".into());
        };
        let (width, height) = movie.size();
        println!(
            "  reduced to {} pictures of {width}x{height}, {}\n  {difference}",
            movie.pictures.len(),
            movie.describe()
        );
        movie
    } else {
        movie
    };
    if let Some(directory) = &options.save {
        let name = format!("case-{}", case.id);
        movie.save(directory, &name).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn run_encode(options: &Options, files: &mut Files) -> Result<bool, String> {
    let cases = all_cases(&files.sizes, options);
    let mut report = Report::default();
    for case in &cases {
        let name = describe_case(case, files);
        if options.list {
            println!("{name}");
            continue;
        }
        let image = files.image(case)?;
        if let Some(animation) = &case.animation {
            let movie = render(&image, animation, &case.config);
            check_movie(options, &mut report, case, &name, movie)?;
            continue;
        }
        let start = Instant::now();
        let outcome = compare_encoders(&case.config, &image, case.direct);
        let tally = report.count(case.family, image.width * image.height, start.elapsed());
        let difference = match outcome {
            Outcome::Same => continue,
            Outcome::Refused(refusal) => {
                tally.refused += 1;
                *report.refusals.entry(refusal).or_default() += 1;
                continue;
            }
            Outcome::Differs(difference) => difference,
        };
        tally.differ += 1;
        println!(
            "MISMATCH {name}: {}x{}: {difference}",
            image.width, image.height
        );
        let (config, image) = if options.reduce {
            let (config, image) = reduce(case.config.clone(), image, case.direct);
            let Outcome::Differs(difference) = compare_encoders(&config, &image, case.direct)
            else {
                return Err("a case that differs only sometimes".into());
            };
            println!(
                "  reduced to {}x{} with {} channels, {}: {difference}",
                image.width,
                image.height,
                image.channels,
                describe(&config)
            );
            if image.data.len() <= 256 {
                println!("  {:02X?}", image.data);
            }
            (config, image)
        } else {
            (case.config.clone(), image)
        };
        if let Some(directory) = &options.save {
            let name = format!("case-{}", case.id);
            save(directory, &name, &config, &image, case.direct).map_err(|e| e.to_string())?;
        }
    }
    Ok(options.list || report.print("encode"))
}

fn run_decode(options: &Options, paths: &[PathBuf]) -> Result<bool, String> {
    let mut report = Report::default();
    if options.generated {
        let mut files = Files::new(paths.to_vec())?;
        for case in all_cases(&files.sizes, options) {
            let image = files.image(&case)?;
            // What cannot be encoded is for `encode` to report.
            let file = match &case.animation {
                Some(animation) => render(&image, animation, &case.config).encode_ours(),
                None => encode_ours(&case.config, &image),
            };
            if let Ok(file) = file {
                check_file(&mut report, &describe_case(&case, &files), &file);
            }
        }
    } else {
        for path in paths {
            let file = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            check_file(&mut report, &path.display().to_string(), &file);
        }
    }
    Ok(report.print("decode"))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "-h" || arg == "--help") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let options = match parse_options(args.into_iter()) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("webp-verify: {error}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let start = Instant::now();
    let result = all_files(&options.paths).and_then(|paths| {
        if options.decode {
            run_decode(&options, &paths)
        } else {
            run_encode(&options, &mut Files::new(paths)?)
        }
    });
    println!("{:.0} seconds", start.elapsed().as_secs_f64());
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("webp-verify: {error}");
            ExitCode::FAILURE
        }
    }
}
