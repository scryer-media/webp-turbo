//! Compares the layouts of pixels, and parts of images, with libwebp's.

// libwebp, which these compare with, is not built for WebAssembly.
#![cfg(not(target_family = "wasm"))]

use std::io::Cursor;

use libwebp_oracle::decode::{self as oracle, Image, Mode, Request};
use libwebp_oracle::mux::AnimDecoder;
use stills::{FORMATS, Rng};
use webp_turbo::{
    CropRect, DecodingError, OutputFormat, UpsamplingMethod, WebPDecodeOptions, WebPDecoder,
};

mod stills;

fn decode(
    file: &[u8],
    format: OutputFormat,
    crop: Option<(u32, u32, u32, u32)>,
    upsampling: UpsamplingMethod,
) -> Result<Image, DecodingError> {
    let mut decoder = WebPDecoder::new(Cursor::new(file))?;
    decoder.set_lossy_upsampling(upsampling);
    decoder.set_output_format(Some(format))?;
    decoder
        .set_crop(crop.map(|(left, top, width, height)| CropRect::new(left, top, width, height)))?;
    let (width, height) = decoder.output_dimensions();
    let mut data = vec![7; decoder.output_buffer_size().unwrap()];
    decoder.read_image(&mut data)?;
    Ok(Image {
        width,
        height,
        data,
    })
}

#[track_caller]
fn assert_same(actual: &Image, expected: &Image, bytes: usize, what: &str) {
    let size = (actual.width, actual.height);
    assert_eq!(size, (expected.width, expected.height), "{what}");
    let pixels = (actual.data.chunks_exact(bytes)).zip(expected.data.chunks_exact(bytes));
    for (i, (a, b)) in (0..).zip(pixels) {
        let at = (i % actual.width, i / actual.width);
        assert_eq!(a, b, "{what}: pixel {at:?} of {size:?}");
    }
    assert_eq!(actual.data.len(), expected.data.len(), "{what}");
}

#[test]
fn every_layout_matches_libwebp() {
    for (name, file) in stills::files().into_iter().chain(stills::encoded()) {
        for (format, mode) in FORMATS {
            for upsampling in [UpsamplingMethod::Bilinear, UpsamplingMethod::Simple] {
                let mut request = Request::new(mode);
                request.no_fancy_upsampling = matches!(upsampling, UpsamplingMethod::Simple);
                let expected = oracle::decode(&file, &request).unwrap();
                let actual = decode(&file, format, None, upsampling).unwrap();
                assert_eq!(format.bytes_per_pixel(), mode.bytes());
                assert_same(
                    &actual,
                    &expected,
                    mode.bytes(),
                    &format!("{name}, {format:?}"),
                );
            }
        }
    }
}

/// Whether alpha is a palette with the horizontal filter and the part begins below
/// the top. libwebp's alpha is wrong then: `ExtractPalettedAlphaRows` skips the rows
/// above, and `HorizontalUnfilter_C` needs the last of them.
fn has_wrong_alpha_in_libwebp(file: &[u8], top: u32) -> bool {
    let alpha = file.windows(4).position(|name| name == b"ALPH");
    top > 0 && alpha.is_some_and(|at| file[at + 8] & 0b1111 == 0b0101)
}

/// Decodes a part in the layouts, and compares it with libwebp's. Where that has
/// wrong alpha, `whole`, its RGBA image, has the right one. Whether libwebp's was
/// wrong is the result.
fn check_crop(
    name: &str,
    file: &[u8],
    whole: &Image,
    crop: (u32, u32, u32, u32),
    layouts: &[(OutputFormat, Mode)],
) -> bool {
    let mut libwebp_differs = false;
    let is_lossy = WebPDecoder::new(Cursor::new(file)).unwrap().is_lossy();
    let mask = if is_lossy { !1 } else { !0 };
    let (left, top) = (crop.0 & mask, crop.1 & mask);
    for &(format, mode) in layouts {
        for upsampling in [UpsamplingMethod::Bilinear, UpsamplingMethod::Simple] {
            let request = Request {
                mode,
                crop: Some(crop),
                no_fancy_upsampling: matches!(upsampling, UpsamplingMethod::Simple),
            };
            let what = format!("{name}, {crop:?}, {format:?}");
            let mut expected = oracle::decode(file, &request).unwrap();
            let actual = decode(file, format, Some(crop), upsampling).unwrap();
            if format.has_alpha() && has_wrong_alpha_in_libwebp(file, top) {
                if format.is_premultiplied() {
                    continue;
                }
                let alpha = if mode == Mode::Argb { 0 } else { 3 };
                for (i, pixel) in (0..).zip(expected.data.chunks_exact_mut(4)) {
                    let (x, y) = (left + i % expected.width, top + i / expected.width);
                    let right = whole.data[4 * (y * whole.width + x) as usize + 3];
                    libwebp_differs |= pixel[alpha] != right;
                    pixel[alpha] = right;
                }
            }
            assert_same(&actual, &expected, mode.bytes(), &what);
        }
    }
    libwebp_differs
}

#[test]
fn every_part_matches_libwebp() {
    let mut rng = Rng(77);
    let mut libwebp_differs = false;
    for (name, file) in stills::files().into_iter().chain(stills::encoded()) {
        let whole = oracle::decode(&file, &Request::new(Mode::Rgba)).unwrap();
        let (width, height) = (whole.width, whole.height);
        let mut crops = vec![
            (0, 0, width, height),
            (width - 1, height - 1, 1, 1),
            (width / 3, height / 3, width / 2 + 1, height / 2 + 1),
            (0, height / 2, width, 1),
        ];
        for _ in 0..4 {
            let (left, top) = (rng.next() % width, rng.next() % height);
            let size = (
                1 + rng.next() % (width - left),
                1 + rng.next() % (height - top),
            );
            crops.push((left, top, size.0, size.1));
        }
        for (n, crop) in crops.into_iter().enumerate() {
            let n = n % 4;
            // Each part of a large image in two of the layouts.
            let layouts = [FORMATS[2 * n], FORMATS[2 * n + 1]];
            let is_small = width * height < 10_000;
            let layouts = if is_small { &FORMATS[..] } else { &layouts };
            libwebp_differs |= check_crop(&name, &file, &whole, crop, layouts);
        }
    }
    assert!(libwebp_differs, "the exception is not needed");
}

/// Every row that a part of a small image can start with.
#[test]
fn every_offset_matches_libwebp() {
    let files = stills::encoded();
    for (name, file) in files.iter().filter(|(name, _)| name.contains("17x50")) {
        let whole = oracle::decode(file, &Request::new(Mode::Rgba)).unwrap();
        for top in 0..50 {
            let left = top % 17;
            let width = 1 + top * 7 % (17 - left);
            let height = 1 + top * 11 % (50 - top);
            let layouts = &FORMATS[2 * (top as usize % 4)..][..2];
            check_crop(name, file, &whole, (left, top, width, height), layouts);
        }
    }
}

#[test]
fn a_part_has_to_be_in_the_image() {
    for name in ["gallery1/1", "gallery2/1_webp_ll", "regression/color_index"] {
        let file = std::fs::read(format!("tests/images/{name}.webp")).unwrap();
        let mut decoder = WebPDecoder::new(Cursor::new(&file)).unwrap();
        let (width, height) = decoder.dimensions();
        let request = |crop| Request {
            crop: Some(crop),
            ..Request::new(Mode::Rgba)
        };
        for crop in [
            (0, 0, 0, 1),
            (0, 0, 1, 0),
            (0, 0, width + 1, 1),
            (0, 0, 1, height + 1),
            (width, 0, 1, 1),
            (0, height, 1, 1),
            (width - 1, 0, 2, 1),
            (width - 1, 0, 3, 1),
            (0, height - 1, 1, 2),
            (0, height - 1, 1, 3),
            (u32::MAX, 0, 1, 1),
            (1, 1, u32::MAX, u32::MAX),
        ] {
            let accepted = oracle::decode(&file, &request(crop)).is_ok();
            let (left, top, crop_width, crop_height) = crop;
            let rect = CropRect::new(left, top, crop_width, crop_height);
            let result = decoder.set_crop(Some(rect));
            assert_eq!(result.is_ok(), accepted, "{name}, {crop:?}");
            let mut options = WebPDecodeOptions::default();
            options.crop = Some(rect);
            let made = WebPDecoder::new_with_options(Cursor::new(&file), options);
            assert_eq!(made.is_ok(), accepted, "{name}, {crop:?}");
            if accepted {
                assert_eq!(decoder.output_dimensions(), (crop_width, crop_height));
                decoder.set_crop(None).unwrap();
            } else {
                assert!(matches!(result, Err(DecodingError::InvalidParameter(_))));
            }
            // What was set before stays.
            assert_eq!(decoder.output_dimensions(), (width, height));
        }
        assert_eq!(decoder.dimensions(), (width, height));
    }
}

const ANIMATIONS: [&str; 4] = [
    "dispose_background",
    "random_lossless",
    "random_lossy",
    "reset_animation",
];

fn animation(name: &str) -> Vec<u8> {
    std::fs::read(format!("tests/images/animated/{name}.webp")).unwrap()
}

#[test]
fn animations_match_libwebp_in_every_layout() {
    for name in ANIMATIONS {
        let file = animation(name);
        for (format, mode) in FORMATS {
            let mut decoder = WebPDecoder::new(Cursor::new(&file)).unwrap();
            let result = decoder.set_output_format(Some(format));
            // Without alpha, the colors are those of the canvas that has it.
            let canvas_mode = match mode {
                Mode::Rgb => Mode::Rgba,
                Mode::Bgr => Mode::Bgra,
                mode => mode,
            };
            let Some(mut expected) = AnimDecoder::with_mode(&file, canvas_mode) else {
                assert!(matches!(result, Err(DecodingError::UnsupportedFeature(_))));
                continue;
            };
            result.unwrap();
            let mut canvas = vec![0; decoder.output_buffer_size().unwrap()];
            let bytes = format.bytes_per_pixel();
            for n in 0..decoder.num_frames() {
                decoder.read_frame(&mut canvas).unwrap();
                let (pixels, _) = expected.next_frame().unwrap();
                assert!(
                    canvas
                        .chunks_exact(bytes)
                        .eq(pixels.chunks_exact(4).map(|pixel| &pixel[..bytes])),
                    "{name}, {format:?}, frame {n}"
                );
            }
        }
    }
}

/// The layout can change between two frames, which are those of an animation
/// that was in that layout from the start.
#[test]
fn the_layout_of_an_animation_can_change() {
    let layouts = [
        None,
        Some(OutputFormat::BgraPremultiplied),
        Some(OutputFormat::Rgb),
        Some(OutputFormat::Bgra),
    ];
    for name in ANIMATIONS {
        let file = animation(name);
        let new = || WebPDecoder::new(Cursor::new(&file)).unwrap();
        let mut decoder = new();
        for background in [[0; 4], [200, 100, 50, 128]] {
            decoder.reset_animation();
            decoder.set_background_color(background).unwrap();
            for n in 0..decoder.num_frames() {
                let format = layouts[n as usize % layouts.len()];
                decoder.set_output_format(format).unwrap();
                let mut canvas = vec![0; decoder.output_buffer_size().unwrap()];
                decoder.read_frame(&mut canvas).unwrap();

                let mut fresh = new();
                fresh.set_background_color(background).unwrap();
                fresh.set_output_format(format).unwrap();
                let mut expected = vec![0; canvas.len()];
                for _ in 0..=n {
                    fresh.read_frame(&mut expected).unwrap();
                }
                assert!(canvas == expected, "{name}, frame {n}, {format:?}");
                // An image between two frames changes nothing.
                decoder.read_image(&mut canvas).unwrap();
            }
        }
    }
}

#[test]
fn an_animation_has_no_part_to_decode() {
    let file = animation("random_lossy");
    let crop = CropRect::new(0, 0, 1, 1);
    let mut decoder = WebPDecoder::new(Cursor::new(&file)).unwrap();
    assert!(matches!(
        decoder.set_crop(Some(crop)),
        Err(DecodingError::UnsupportedFeature(_))
    ));
    decoder.set_crop(None).unwrap();
    let mut options = WebPDecodeOptions::default();
    options.crop = Some(crop);
    assert!(WebPDecoder::new_with_options(Cursor::new(&file), options).is_err());
    let mut options = WebPDecodeOptions::default();
    options.output_format = Some(OutputFormat::Argb);
    assert!(WebPDecoder::new_with_options(Cursor::new(&file), options).is_err());
}
