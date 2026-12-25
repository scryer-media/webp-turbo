//! Still images of every kind, for tests that decode them in several ways.

use std::path::Path;

use libwebp_oracle::decode::Mode;
use webp_turbo::{
    AlphaFilter, AlphaOutput, Coding, DecodeOptions, EncodeOptions, LoopFilter, Lossless, Lossy,
    PixelFormat, encode_rgba8,
};

/// Numbers with a fixed seed.
pub struct Rng(pub u32);

impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

const fn straight(format: PixelFormat) -> DecodeOptions {
    DecodeOptions::new(format)
}

const fn premultiplied(format: PixelFormat) -> DecodeOptions {
    DecodeOptions::new(format).with_alpha(AlphaOutput::Premultiplied)
}

/// The options for every layout, with libwebp's name for it.
pub const FORMATS: [(DecodeOptions, Mode); 8] = [
    (straight(PixelFormat::Rgb8), Mode::Rgb),
    (straight(PixelFormat::Rgba8), Mode::Rgba),
    (straight(PixelFormat::Bgr8), Mode::Bgr),
    (straight(PixelFormat::Bgra8), Mode::Bgra),
    (straight(PixelFormat::Argb8), Mode::Argb),
    (premultiplied(PixelFormat::Rgba8), Mode::RgbaPremultiplied),
    (premultiplied(PixelFormat::Bgra8), Mode::BgraPremultiplied),
    (premultiplied(PixelFormat::Argb8), Mode::ArgbPremultiplied),
];

/// The still images among the test files.
pub fn files() -> Vec<(String, Vec<u8>)> {
    let mut paths = Vec::new();
    for directory in ["gallery1", "gallery2", "regression"] {
        let directory = Path::new("tests/images").join(directory);
        let entries = std::fs::read_dir(directory).unwrap();
        paths.extend(entries.map(|entry| entry.unwrap().path()));
    }
    paths.sort();
    let read = |path: &Path| (path.display().to_string(), std::fs::read(path).unwrap());
    paths.iter().map(|path| read(path)).collect()
}

/// A picture with smooth and noisy parts, as RGBA. With `colors`, only so many
/// different pixels. With `alphas`, so many different values of alpha.
fn picture(width: u32, height: u32, colors: Option<u32>, alphas: u32) -> Vec<u8> {
    let mut rng = Rng(0x9e37_79b9 ^ (width * 77 + height));
    let mut data = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let noise = rng.next() >> 9;
            let alpha = match alphas {
                1 => 255,
                n => (x / 5 + y / 7 + u32::from(noise.is_multiple_of(11))) % n * 255 / (n - 1),
            };
            let pixel = if let Some(colors) = colors {
                let i = (x / 3 + y / 2 + u32::from(noise.is_multiple_of(7))) % colors;
                [i * 40, i * 90 + 3, (i * 17) ^ 255, alpha]
            } else {
                match (x / 24 + y / 20) % 3 {
                    0 => [x * 3 + y, y * 2, !x, alpha],
                    1 => [noise, noise >> 8, noise >> 5, alpha],
                    _ => [128 + (noise & 7), 90 + x, 60, alpha],
                }
            };
            data.extend(pixel.map(|c| c as u8));
        }
    }
    data
}

fn encode(rgba: &[u8], width: u32, height: u32, coding: impl Into<Coding>) -> Vec<u8> {
    encode_rgba8(rgba, width, height, &EncodeOptions::new(coding)).unwrap()
}

/// Small images that use what the format has: filters, partitions, palettes,
/// kinds of alpha.
pub fn encoded() -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    let lossy = Lossy::new(75.0).with_method(3);
    for (width, height) in [(1, 1), (17, 50), (75, 61)] {
        for (name, filter, partitions) in [
            ("no filter", LoopFilter::OFF, 1),
            ("simple filter", LoopFilter::new(60).with_luma_only(true), 2),
            ("strong filter", LoopFilter::new(60), 8),
        ] {
            let config = lossy.with_loop_filter(filter).with_partitions(partitions);
            let rgba = picture(width, height, None, 1);
            let file = encode(&rgba, width, height, config);
            files.push((format!("lossy {width}x{height}, {name}"), file));
        }
        for (alphas, alpha_compression) in [(2, true), (5, true), (200, true), (200, false)] {
            let config = lossy
                .with_raw_alpha(!alpha_compression)
                .with_alpha_filter(AlphaFilter::None);
            let rgba = picture(width, height, None, alphas);
            let file = encode(&rgba, width, height, config);
            // The filter is a number in the first byte of the chunk. Another
            // one gives another image.
            let Some(at) = file.windows(4).position(|name| name == b"ALPH") else {
                files.push((format!("lossy {width}x{height}, no alpha"), file));
                continue;
            };
            for filter in 0..4 {
                let mut file = file.clone();
                file[at + 8] = file[at + 8] & !0b1100 | filter << 2;
                files.push((
                    format!(
                        "lossy {width}x{height}, {alphas} alphas, \
                         compressed: {alpha_compression}, filter {filter}"
                    ),
                    file,
                ));
            }
        }
        for (colors, alphas) in [
            (Some(2), 1),
            (Some(3), 2),
            (Some(13), 1),
            (Some(90), 2),
            (None, 1),
            (None, 256),
        ] {
            for method in [0, 4] {
                let config = Lossless::new().with_method(method).with_exact(true);
                let rgba = picture(width, height, colors, alphas);
                let file = encode(&rgba, width, height, config);
                files.push((
                    format!(
                        "lossless {width}x{height}, colors {colors:?}, {alphas} alphas, \
                         method {method}"
                    ),
                    file,
                ));
            }
        }
    }
    files
}
