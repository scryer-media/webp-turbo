//! Compares whole files with those of libwebp.

use std::borrow::Cow;

use libwebp_oracle::{Source, sys};

use super::{encode, encode_levels};
use crate::enc::{Config, EncodeError, Picture};

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

/// The content of a test image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Content {
    Gradient,
    Noise,
    /// Blocks and stripes of this many colours.
    Palette(u32),
    /// A smooth image with a little noise.
    Photo,
    /// A photo with translucent pixels, and fully transparent areas that hold
    /// colours.
    Translucent,
    /// Two colours, one of them transparent.
    Holes,
}

const CONTENTS: [Content; 9] = [
    Content::Gradient,
    Content::Noise,
    Content::Palette(2),
    Content::Palette(4),
    Content::Palette(16),
    Content::Palette(200),
    Content::Photo,
    Content::Translucent,
    Content::Holes,
];

struct Image {
    content: Content,
    width: usize,
    height: usize,
    argb: Vec<u32>,
}

impl Image {
    fn new(content: Content, width: usize, height: usize) -> Image {
        let mut rng = Rng((width * 1000 + height) as u64);
        let palette: Vec<u32> = (0..256).map(|_| rng.next() | 0xFF00_0000).collect();
        let mut photo = |x: usize, y: usize, noise: u32| {
            let wave = |x: usize, y: usize, period: usize| {
                // A smooth closed curve in integers.
                let phase = (x * 3 + y * 2) % (2 * period);
                let up = phase.min(2 * period - phase);
                (up * up * (3 * period - 2 * up) * 200 / (period * period * period)) as u32
            };
            let mut channel = |period, offset| wave(x, y + offset, period) + 20 + rng.below(noise);
            let (r, g, b) = (channel(97, 0), channel(83, 9), channel(131, 31));
            0xFF00_0000 | (r << 16) | (g << 8) | b
        };
        let mut noise = Rng(7);
        let mut argb = Vec::new();
        for y in 0..height {
            for x in 0..width {
                argb.push(match content {
                    Content::Gradient => {
                        let (r, g, b) = ((x * 2) & 0xFF, (x + y) & 0xFF, (y * 3) & 0xFF);
                        0xFF00_0000 | (r << 16 | g << 8 | b) as u32
                    }
                    Content::Noise => noise.next() | 0xFF00_0000,
                    Content::Palette(n) => {
                        let index = (x / 3 + y / 5 * 7 + x * y / 50) as u32 % n;
                        palette[index as usize]
                    }
                    Content::Photo => photo(x, y, 4),
                    Content::Translucent => {
                        let alpha = match (x / 8 + y / 6) % 4 {
                            0 => 0,
                            1 => (x * 5 + y) as u32 & 0xFF,
                            _ => 0xFF,
                        };
                        photo(x, y, 6) & 0x00FF_FFFF | alpha << 24
                    }
                    Content::Holes => {
                        if (x ^ y) & 4 == 0 {
                            0x0012_3456
                        } else {
                            0xFF65_4321
                        }
                    }
                });
            }
        }
        Image {
            content,
            width,
            height,
            argb,
        }
    }

    /// The picture, with some pixels between the rows.
    fn picture(&self) -> Picture<'static> {
        let argb_stride = self.width + 3;
        let mut argb = Vec::new();
        for row in self.argb.chunks(self.width) {
            argb.extend_from_slice(row);
            argb.extend_from_slice(&[0xDEAD_BEEF; 3]);
        }
        Picture {
            use_argb: true,
            width: self.width,
            height: self.height,
            argb,
            argb_stride,
            ..Picture::default()
        }
    }

    fn rgba(&self) -> Vec<u8> {
        self.argb
            .iter()
            .flat_map(|pixel| pixel.rotate_left(8).to_be_bytes())
            .collect()
    }

    /// Compares the files, on one thread and with threads. Methods below 5
    /// leave nothing to a second thread, so only small images try them.
    fn check(&self, config: &Config) {
        if config.method < 5 && self.argb.len() > 300 {
            self.check_as_is(config);
            return;
        }
        let [single, threaded] = [false, true].map(|thread_level| {
            self.check_as_is(&Config {
                thread_level,
                ..config.clone()
            })
        });
        assert!(single == threaded, "threads change it, with {config:?}");
    }

    /// The file that libwebp writes.
    fn libwebp(&self, config: &Config) -> Vec<u8> {
        let (width, height) = (self.width as u32, self.height as u32);
        let source = self.rgba();
        let config = to_libwebp(config);
        libwebp_oracle::encode(&config, width, height, Source::Rgba(&source)).unwrap()
    }

    fn check_as_is(&self, config: &Config) -> Vec<u8> {
        let ours = encode(config, Cow::Owned(self.picture())).unwrap();
        let reference = self.libwebp(config);
        if ours != reference {
            let at = ours.iter().zip(&reference).position(|(a, b)| a != b);
            panic!(
                "{:?} {}x{}: {} bytes instead of {}, the first difference at {at:?}, with {config:?}",
                self.content,
                self.width,
                self.height,
                ours.len(),
                reference.len(),
            );
        }
        ours
    }
}

pub(super) fn to_libwebp(config: &Config) -> sys::WebPConfig {
    let mut c = libwebp_oracle::config();
    c.lossless = config.lossless.into();
    c.quality = config.quality;
    c.method = config.method.into();
    c.thread_level = config.thread_level.into();
    c.low_memory = config.low_memory.into();
    c.near_lossless = config.near_lossless.into();
    c.exact = config.exact.into();
    c
}

pub(super) fn lossless(method: u8, quality: f32) -> Config {
    Config {
        lossless: true,
        method,
        quality,
        ..Config::default()
    }
}

#[test]
fn every_method_and_quality_matches_libwebp() {
    for content in CONTENTS {
        for (width, height) in [(1, 1), (1, 40), (17, 9), (64, 64)] {
            let image = Image::new(content, width, height);
            for method in 0..=6 {
                for quality in [0.0, 25.0, 50.0, 75.0, 100.0] {
                    image.check(&lossless(method, quality));
                }
            }
        }
    }
}

#[test]
fn every_preset_matches_libwebp_on_a_wide_image() {
    for content in CONTENTS {
        let image = Image::new(content, 300, 70);
        for level in 0..=9 {
            let mut config = Config::default();
            (config.method, config.quality) = Config::lossless_level(level).unwrap();
            config.lossless = true;
            image.check(&config);
        }
    }
}

#[test]
fn near_lossless_and_exact_match_libwebp() {
    for content in [
        Content::Gradient,
        Content::Noise,
        Content::Photo,
        Content::Translucent,
        Content::Palette(200),
        Content::Holes,
    ] {
        for (width, height) in [(17, 9), (66, 40), (1, 70), (70, 2)] {
            let image = Image::new(content, width, height);
            for (method, quality) in [(0, 50.0), (3, 25.0), (4, 75.0), (6, 100.0)] {
                for near_lossless in [0, 40, 60, 80, 100] {
                    for exact in [false, true] {
                        image.check(&Config {
                            near_lossless,
                            exact,
                            ..lossless(method, quality)
                        });
                    }
                }
            }
        }
    }
}

#[test]
fn transparent_colours_match_libwebp_with_a_palette() {
    for colours in [4, 13, 60] {
        let mut image = Image::new(Content::Palette(colours), 66, 40);
        // Several colours that are only told apart if the coding is exact.
        for pixel in &mut image.argb {
            if *pixel & 0x100 != 0 {
                *pixel &= 0x00FF_FFFF;
            }
        }
        for method in 0..=6 {
            for exact in [false, true] {
                image.check(&Config {
                    exact,
                    ..lossless(method, 75.0)
                });
            }
        }
    }
}

/// The pixel after the end of a row is the first of the next one, which a
/// prediction may have changed. This picture of a noise function shows it.
#[test]
fn transparent_rows_of_a_narrow_image_match_libwebp() {
    let argb = vec![
        0x8097_8792,
        0x8096_8E93,
        0x8097_8895,
        0x809C_8B91,
        0x809D_8F93,
        0x8097_9291,
        0x8099_9099,
        0x809B_9299,
        0x80A3_9497,
        0x809F_929A,
        0x80A1_959C,
        0x80A1_979D,
        0x80A1_9BA3,
        0x80A2_999F,
        0x80A6_9AA5,
        0x80A5_9AA5,
        0x80AA_A1A9,
        0x80A7_9DA5,
        0x80A9_A2A8,
        0x80A7_9FA8,
        0x80A9_A0A9,
        0x80A9_A3A8,
        0x80A9_A1A8,
        0x80AA_A2A8,
        0x80A7_9FA9,
        0x80AA_A2A9,
        0x00AE_A0AD,
        0x00AA_A2AE,
        0x00AA_A1AF,
        0x00AB_A3B0,
        0x00AD_A4AC,
        0x00A9_A7AB,
        0x00AA_A6AB,
        0x00AE_A5B0,
        0x00AB_A5B0,
        0x00A7_A7AE,
        0x00AF_A9B2,
        0x00AD_ABB5,
        0x00B0_AEB8,
        0x00AD_B1B5,
        0x00B3_ADB8,
        0x00B2_B1B8,
        0x00B7_B1BB,
        0x00B3_B3BB,
        0x00B4_B3BB,
        0x00B3_B0BB,
        0x00B5_B3BC,
        0x00B3_B4BE,
        0x00B5_B3BD,
        0x00B5_B5BE,
        0x00B6_B5BF,
        0x00B8_B6BD,
        0x00B7_B9C0,
        0x00B6_BABE,
        0x00B5_B8BF,
        0x00B9_B8C0,
        0x00B9_B9C3,
        0x00B7_BABE,
        0x00B8_B7C2,
        0x00B9_B9C3,
        0x00BC_B9C1,
        0x00B3_C0C1,
        0x00B8_BBBF,
        0x00B7_BDC1,
        0x00B7_B9BF,
        0x00B6_B9C2,
        0x00B6_BAC2,
        0x00B2_B9C1,
        0x00B5_B8BC,
        0x00B2_BAC1,
        0x00B0_BAC1,
        0x00B0_B8C2,
        0x00B1_B5BE,
        0x00B3_B8BF,
        0xC8B1_B4BE,
        0xCDAF_B6BD,
    ];
    let image = Image {
        content: Content::Translucent,
        width: 2,
        height: 38,
        argb,
    };
    image.check(&lossless(4, 75.0));
}

#[test]
fn low_memory_does_not_change_the_match() {
    for content in CONTENTS {
        let image = Image::new(content, 45, 33);
        for (method, quality) in [(4, 75.0), (5, 90.0), (6, 100.0)] {
            image.check(&Config {
                low_memory: true,
                ..lossless(method, quality)
            });
        }
    }
}

/// The configurations that two threads share out: every transform, without and
/// with a palette, and the two of method 5.
#[test]
fn thread_halves_match_libwebp() {
    for content in CONTENTS {
        for (width, height) in [(2, 1), (5, 5), (90, 61)] {
            let image = Image::new(content, width, height);
            for method in [5, 6] {
                image.check(&lossless(method, 100.0));
            }
        }
    }
}

#[test]
fn counts_above_the_small_log_range_match_libwebp() {
    // Over 65536 pixels, so that logarithms come from floating point.
    for content in [Content::Photo, Content::Noise, Content::Palette(200)] {
        Image::new(content, 300, 230).check(&lossless(4, 75.0));
    }
}

#[test]
fn large_images_match_libwebp_on_both_sides_of_each_window_size() {
    // Over 65536 pixels, from where on the matches are found in buckets above
    // quality 50.
    for content in [Content::Photo, Content::Palette(2), Content::Translucent] {
        let image = Image::new(content, 40, 1650);
        for quality in [50.0, 51.0, 75.0, 76.0, 100.0] {
            image.check(&lossless(1, quality));
        }
        image.check(&lossless(0, 100.0));
    }
}

#[test]
fn matches_across_segments_of_buckets_match_libwebp() {
    // A segment has at least 1 << 18 pixels.
    for content in [Content::Photo, Content::Palette(16)] {
        Image::new(content, 60, 4500).check(&lossless(1, 60.0));
    }
}

/// Levels of an alpha plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Levels {
    /// A smooth gradient.
    Smooth,
    /// Any level.
    Noise,
    /// This many, in blocks and stripes.
    Few(u32),
    /// Shapes with soft edges on a clear ground, as those of text.
    Shapes,
    /// Flat areas beside noise, where a tile may be predicted from black.
    Mixed,
}

impl Levels {
    fn make(self, width: usize, height: usize) -> Vec<u8> {
        let mut rng = Rng((width * 1000 + height) as u64);
        let mut levels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                levels.push(match self {
                    Levels::Smooth => (x * x / 90 + y * 2 + rng.below(3) as usize) as u8,
                    Levels::Noise => rng.next() as u8,
                    Levels::Few(n) => {
                        let index = (x / 3 + y / 5 * 7 + x * y / 50) as u32 % n;
                        (index * 255 / (n - 1).max(1)) as u8
                    }
                    Levels::Shapes => {
                        let (dx, dy) = ((x % 23) as i32 - 11, (y % 17) as i32 - 8);
                        ((90 - dx * dx - dy * dy) * 9).clamp(0, 255) as u8
                    }
                    Levels::Mixed if (x / 16 + y / 16) % 3 == 0 => {
                        [0, 7, 90, 255][rng.below(4) as usize]
                    }
                    Levels::Mixed => (x / 16 * 20 + y / 40) as u8,
                });
            }
        }
        levels
    }
}

/// The levels are those of a file whose pixels have them in their green, but
/// for the headers.
fn check_levels(levels: &[u8], width: usize, height: usize, config: &Config) {
    let image = Image {
        content: Content::Noise,
        width,
        height,
        argb: levels.iter().map(|&level| u32::from(level) << 8).collect(),
    };
    let file = image.libwebp(config);
    // The RIFF and chunk headers, the signature, and 32 bits of image header.
    let size = u32::from_le_bytes(file[16..20].try_into().unwrap()) as usize;
    for levels in [Cow::Borrowed(levels), Cow::Owned(levels.to_vec())] {
        let mut stream = vec![1, 2, 3];
        encode_levels(config, levels, width, height, &mut stream).unwrap();
        assert_eq!(stream[..3], [1, 2, 3]);
        let equal = stream[3..] == file[25..20 + size];
        assert!(equal, "{width}x{height}, method {}", config.method);
    }
}

const LEVELS: [Levels; 9] = [
    Levels::Smooth,
    Levels::Noise,
    Levels::Few(1),
    Levels::Few(2),
    Levels::Few(4),
    Levels::Few(16),
    Levels::Few(17),
    Levels::Shapes,
    Levels::Mixed,
];

fn levels_config(method: u8, quality: f32) -> Config {
    Config {
        exact: true,
        ..lossless(method, quality)
    }
}

#[test]
fn levels_are_the_green_of_a_picture() {
    for levels in LEVELS {
        for (width, height) in [(1, 1), (1, 40), (57, 1), (33, 21), (130, 75)] {
            let plane = levels.make(width, height);
            for method in 0..=6 {
                let config = levels_config(method, 8.0 * f32::from(method));
                check_levels(&plane, width, height, &config);
            }
        }
    }
}

#[test]
fn levels_with_all_configurations_are_the_green_of_a_picture() {
    for levels in LEVELS {
        let plane = levels.make(70, 45);
        for thread_level in [false, true] {
            let config = Config {
                thread_level,
                ..levels_config(6, 100.0)
            };
            check_levels(&plane, 70, 45, &config);
        }
    }
}

#[test]
fn many_levels_are_the_green_of_a_picture() {
    // Above 65536 pixels, and above 1 << 18 for one.
    for levels in [Levels::Smooth, Levels::Shapes, Levels::Mixed] {
        check_levels(&levels.make(300, 230), 300, 230, &levels_config(4, 32.0));
    }
    let plane = Levels::Smooth.make(600, 450);
    check_levels(&plane, 600, 450, &levels_config(1, 60.0));
}

#[test]
fn levels_that_cannot_be_coded_are_refused() {
    let config = levels_config(4, 32.0);
    let encode = |len, width, height| {
        encode_levels(&config, vec![0; len].into(), width, height, &mut vec![])
    };
    assert!(encode(12, 4, 3).is_ok());
    assert!(matches!(encode(0, 0, 3), Err(EncodeError::BadDimension)));
    assert!(matches!(
        encode(1 << 14, 1 << 14, 1),
        Err(EncodeError::BadDimension)
    ));
    assert!(matches!(
        encode(11, 4, 3),
        Err(EncodeError::InvalidConfiguration)
    ));
}

#[test]
fn a_borrowed_picture_gives_the_file_of_an_owned_one() {
    for content in [Content::Gradient, Content::Translucent] {
        let mut picture = Image::new(content, 33, 21).picture();
        for (i, pixel) in picture.argb.iter_mut().enumerate() {
            if i % 7 < 3 && content == Content::Translucent {
                *pixel &= 0xFF_FFFF;
            }
        }
        for exact in [false, true] {
            let config = Config {
                exact,
                ..lossless(4, 75.0)
            };
            let borrowed = encode(&config, Cow::Borrowed(&picture)).unwrap();
            let owned = encode(&config, Cow::Owned(picture.clone())).unwrap();
            assert!(borrowed == owned, "exact: {exact}");
        }
    }
}

#[test]
fn pictures_that_cannot_be_coded_are_refused() {
    let config = lossless(4, 75.0);
    let picture = Image::new(Content::Gradient, 8, 8).picture();
    let encode = |edit: fn(&mut Picture)| {
        let mut picture = picture.clone();
        edit(&mut picture);
        encode(&config, Cow::Owned(picture))
    };
    assert!(encode(|_| ()).is_ok());
    assert_eq!(encode(|p| p.width = 0), Err(EncodeError::BadDimension));
    assert_eq!(encode(|p| p.height = 0), Err(EncodeError::BadDimension));
    assert_eq!(encode(|p| p.width = 16384), Err(EncodeError::BadDimension));
    for edit in [
        |p: &mut Picture<'_>| p.argb.clear(),
        |p: &mut Picture<'_>| p.argb_stride = 7,
        |p: &mut Picture<'_>| p.argb_stride = usize::MAX,
        |p: &mut Picture<'_>| p.argb.truncate(80),
    ] {
        assert_eq!(encode(edit), Err(EncodeError::InvalidConfiguration));
    }
}

/// The part of an image of a transform that is coded, and its bits.
fn used((mut image, bits): (Vec<u32>, u32), width: usize, height: usize) -> (Vec<u32>, u32) {
    image.truncate(width.div_ceil(1 << bits) * height.div_ceil(1 << bits));
    (image, bits)
}

#[test]
fn transforms_match_libwebp() {
    use super::predictor;
    use crate::dsp::lossless_enc::dsp;
    use libwebp_oracle::lossless_enc as oracle;

    for content in [Content::Photo, Content::Translucent, Content::Gradient] {
        for (width, height) in [(1, 9), (66, 40), (64, 64), (300, 70)] {
            let mut source = Image::new(content, width, height).argb;
            (dsp().subtract_green)(&mut source);
            for (min_bits, max_bits) in [(2, 2), (4, 4), (2, 5), (5, 5), (6, 6)] {
                for (near_lossless, exact) in [(100, false), (100, true), (60, false)] {
                    let case = format!(
                        "{content:?} {width}x{height}, bits {min_bits} to {max_bits}, \
                         near lossless {near_lossless}, exact {exact}"
                    );
                    let mut ours = source.clone();
                    let mut theirs = source.clone();
                    let modes = predictor::residual_image(
                        width,
                        height,
                        min_bits,
                        max_bits,
                        false,
                        &mut ours,
                        near_lossless,
                        exact,
                        true,
                    )
                    .unwrap();
                    let expected = oracle::residual_image(
                        width,
                        height,
                        min_bits,
                        max_bits,
                        false,
                        &mut theirs,
                        near_lossless,
                        exact,
                        true,
                    );
                    assert_eq!(used(modes, width, height), expected, "predictors of {case}");
                    assert_eq!(ours, theirs, "residuals of {case}");
                    for quality in [0, 25, 60, 100] {
                        let mut ours = ours.clone();
                        let mut theirs = theirs.clone();
                        assert_eq!(
                            used(
                                predictor::color_space_transform(
                                    width, height, max_bits, quality, &mut ours
                                )
                                .unwrap(),
                                width,
                                height
                            ),
                            oracle::color_space_transform(
                                width,
                                height,
                                max_bits,
                                quality,
                                &mut theirs
                            ),
                            "multipliers at quality {quality} of {case}"
                        );
                        assert_eq!(ours, theirs, "colours at quality {quality} of {case}");
                    }
                }
            }
        }
    }
}

#[test]
fn predictors_of_constant_channels_match_libwebp() {
    use super::predictor;
    use libwebp_oracle::lossless_enc as oracle;

    for (keep, set) in [
        // An alpha plane, a grey image without its green, and one colour that
        // the first mode does not predict.
        (0x0000_FF00, 0xFF00_0000),
        (0xFF00_FF00, 0),
        (0x0000_00FF, 0x8012_3400),
        (0, 0xFF12_3456),
        (0, 0x0012_3456),
    ] {
        for (width, height) in [(1, 9), (66, 40), (131, 70)] {
            let mut source = Image::new(Content::Translucent, width, height).argb;
            for pixel in &mut source {
                *pixel = *pixel & keep | set;
            }
            // A tile that is not like the others.
            source[width * height / 2] ^= 0x0101_0101;
            for (min_bits, max_bits) in [(2, 2), (2, 5), (4, 5), (5, 5)] {
                for exact in [false, true] {
                    let case = format!(
                        "{keep:x} {set:x} {width}x{height}, bits {min_bits} to {max_bits}, \
                         exact {exact}"
                    );
                    let mut ours = source.clone();
                    let mut theirs = source.clone();
                    let modes = predictor::residual_image(
                        width, height, min_bits, max_bits, false, &mut ours, 100, exact, true,
                    )
                    .unwrap();
                    let expected = oracle::residual_image(
                        width,
                        height,
                        min_bits,
                        max_bits,
                        false,
                        &mut theirs,
                        100,
                        exact,
                        true,
                    );
                    assert_eq!(used(modes, width, height), expected, "predictors of {case}");
                    assert_eq!(ours, theirs, "residuals of {case}");
                }
            }
        }
    }
}
