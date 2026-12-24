//! Lossless images and lossless alpha through the public decoder, compared
//! with libwebp's output byte for byte.

// libwebp, which these compare with, is not built for WebAssembly.
#![cfg(not(target_family = "wasm"))]

use std::io::Cursor;

use libwebp_oracle::{self as libwebp, Rgba, Source};
use webp_turbo::{DecodingError, WebPDecoder};

struct Decoded {
    width: u32,
    height: u32,
    has_alpha: bool,
    data: Vec<u8>,
}

fn decode(file: &[u8]) -> Result<Decoded, DecodingError> {
    let mut decoder = WebPDecoder::new(Cursor::new(file))?;
    let (width, height) = decoder.dimensions();
    let size = decoder
        .output_buffer_size()
        .ok_or(DecodingError::ImageTooLarge)?;
    let mut data = vec![0; size];
    decoder.read_image(&mut data)?;
    Ok(Decoded {
        width,
        height,
        has_alpha: decoder.has_alpha(),
        data,
    })
}

/// Panics unless the image is what libwebp decoded.
fn assert_same(actual: &Decoded, expected: &Rgba, what: &str) {
    assert_eq!(
        (actual.width, actual.height),
        (expected.width, expected.height),
        "{what}"
    );
    let same = if actual.has_alpha {
        actual.data == expected.data
    } else {
        // Without alpha the output is RGB.
        let rgb = expected.data.chunks(4).map(|p| &p[..3]);
        actual.data.chunks(3).eq(rgb)
    };
    assert!(same, "{what}: pixels differ");
}

fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

/// Kinds of [`image`].
const KINDS: usize = 8;

/// 0: a gradient; 1: noise; 2: a gradient with noise and translucent areas,
/// some of them fully transparent with colour; 3..=6: 2, 4, 16 and 200
/// colours; 7: 16 translucent colours.
fn image(kind: usize, width: u32, height: u32) -> Vec<u8> {
    let mut rng = 0x1b87_3593 + kind as u32;
    let mut out = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let noise = xorshift(&mut rng);
            let palette = |colors: u32| {
                let i = (x / 4 + y / 3 + (noise % 9) / 8) % colors;
                [(i * 37) as u8, (i * 91) as u8, (i * 5) as u8, 255]
            };
            out.extend(match kind {
                0 => [(x * 2) as u8, (y * 3) as u8, (x + y) as u8, 255],
                1 => (noise | 0xff00_0000).to_le_bytes(),
                2 => [
                    (x * 2 + noise % 3) as u8,
                    (y * 4) as u8,
                    (x ^ y) as u8,
                    (x * 8).saturating_sub(y * 5).min(255) as u8,
                ],
                3 => palette(2),
                4 => palette(4),
                5 => palette(16),
                6 => palette(200),
                _ => {
                    let [r, g, b, _] = palette(16);
                    [r, g, b, r.wrapping_mul(3)]
                }
            });
        }
    }
    out
}

const SIZES: [(u32, u32); 5] = [(1, 1), (1, 40), (17, 9), (64, 64), (300, 21)];

#[test]
fn images_in_the_tree_match_libwebp() {
    let mut files = 0;
    for dir in ["gallery2", "regression"] {
        for entry in std::fs::read_dir(format!("tests/images/{dir}")).unwrap() {
            let path = entry.unwrap().path();
            let file = std::fs::read(&path).unwrap();
            if !file.windows(4).any(|w| w == b"VP8L") {
                continue;
            }
            let expected = libwebp::decode_rgba(&file).unwrap();
            let what = path.display().to_string();
            assert_same(&decode(&file).unwrap(), &expected, &what);
            files += 1;
        }
    }
    assert!(files >= 9, "{files} lossless files");
}

#[test]
fn every_method_and_quality_matches_libwebp() {
    let mut n = 0;
    for method in 0..=6 {
        for quality in [0., 50., 100.] {
            for kind in 0..KINDS {
                let mut config = libwebp::config();
                config.lossless = 1;
                config.method = method;
                config.quality = quality;
                config.exact = n % 2;
                config.near_lossless = if n % 3 == 0 { 40 } else { 100 };
                let (width, height) = SIZES[n as usize % SIZES.len()];
                n += 1;
                let pixels = image(kind, width, height);
                let file = libwebp::encode(&config, width, height, Source::Rgba(&pixels)).unwrap();
                let what = format!(
                    "image {kind}, {width}x{height}, method {method}, quality {quality}, \
                     exact {}, near-lossless {}",
                    config.exact, config.near_lossless
                );
                let expected = libwebp::decode_rgba(&file).unwrap();
                let actual = decode(&file).unwrap();
                assert_same(&actual, &expected, &what);
            }
        }
    }
}

fn encode_lossy_with_alpha(kind: usize, width: u32, height: u32, filtering: i32) -> Vec<u8> {
    let mut config = libwebp::config();
    config.quality = 60.;
    config.method = 2;
    config.alpha_compression = 1;
    config.alpha_filtering = filtering;
    config.alpha_quality = if filtering == 1 { 40 } else { 100 };
    let pixels = image(kind, width, height);
    libwebp::encode(&config, width, height, Source::Rgba(&pixels)).unwrap()
}

fn alpha(rgba: &[u8]) -> impl Iterator<Item = u8> + '_ {
    rgba.iter().copied().skip(3).step_by(4)
}

#[test]
fn compressed_alpha_matches_libwebp() {
    for kind in [2, 7] {
        for (width, height) in SIZES {
            for filtering in 0..=2 {
                let file = encode_lossy_with_alpha(kind, width, height, filtering);
                let expected = libwebp::decode_rgba(&file).unwrap();
                let actual = decode(&file).unwrap();
                let what = format!("image {kind}, {width}x{height}, filtering {filtering}");
                if actual.has_alpha {
                    assert!(alpha(&actual.data).eq(alpha(&expected.data)), "{what}");
                } else {
                    assert!(alpha(&expected.data).all(|a| a == 255), "{what}");
                }
            }
        }
    }
}

#[test]
fn damaged_files_give_an_image_or_an_error() {
    let mut rng = 0x643c_9869;
    let mut files = Vec::new();
    for kind in 0..KINDS {
        let mut config = libwebp::config();
        config.lossless = 1;
        let pixels = image(kind, 33, 29);
        files.push(libwebp::encode(&config, 33, 29, Source::Rgba(&pixels)).unwrap());
    }
    files.push(encode_lossy_with_alpha(2, 33, 29, 2));
    files.push(encode_lossy_with_alpha(7, 33, 29, 0));

    let mut errors = 0;
    for file in &files {
        for _ in 0..25 {
            let len = xorshift(&mut rng) as usize % file.len();
            errors += usize::from(decode(&file[..len]).is_err());

            // Past the headers that hold the dimensions, so that no damaged
            // copy asks for a very large image.
            let mut damaged = file.clone();
            let start = 40.min(file.len() - 1);
            let bit = xorshift(&mut rng) as usize % (8 * (file.len() - start));
            damaged[start + bit / 8] ^= 1 << (bit % 8);
            errors += usize::from(decode(&damaged).is_err());
        }
    }
    assert!(errors > 0);
}
