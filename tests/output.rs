//! Compares the layouts of pixels, and parts of images, with libwebp's.

// libwebp, which these compare with, is not built for WebAssembly.
#![cfg(not(target_family = "wasm"))]

use libwebp_oracle::decode::{self as oracle, Image, Mode, Request};
use libwebp_oracle::mux::AnimDecoder;
use stills::{FORMATS, Rng};
use webp_turbo::{
    Compression, Crop, DecodeError, DecodeLimits, DecodeOptions, PixelFormat, Rgba, Unsupported,
    Upsampling, read,
};

mod stills;

fn open(file: &[u8]) -> webp_turbo::Image<'_> {
    read(file, DecodeLimits::default()).unwrap()
}

fn decode(file: &[u8], options: &DecodeOptions) -> Image {
    let image = open(file);
    let size = image.output_size(options).unwrap();
    let mut data = vec![7; size.len];
    image.write_pixels(&mut data, options).unwrap();
    Image {
        width: size.width,
        height: size.height,
        data,
    }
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
        for (options, mode) in FORMATS {
            for upsampling in [Upsampling::Fancy, Upsampling::Nearest] {
                let mut request = Request::new(mode);
                request.no_fancy_upsampling = upsampling == Upsampling::Nearest;
                let expected = oracle::decode(&file, &request).unwrap();
                let actual = decode(&file, &options.with_upsampling(upsampling));
                assert_same(
                    &actual,
                    &expected,
                    mode.bytes(),
                    &format!("{name}, {mode:?}"),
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
    layouts: &[(DecodeOptions, Mode)],
) -> bool {
    let mut libwebp_differs = false;
    let is_lossy = open(file).compression() == Compression::Lossy;
    let mask = if is_lossy { !1 } else { !0 };
    let (left, top) = (crop.0 & mask, crop.1 & mask);
    let part = Crop::new(crop.0, crop.1, crop.2, crop.3);
    for &(options, mode) in layouts {
        let options = options.with_crop(part);
        for upsampling in [Upsampling::Fancy, Upsampling::Nearest] {
            let request = Request {
                mode,
                crop: Some(crop),
                no_fancy_upsampling: upsampling == Upsampling::Nearest,
            };
            let what = format!("{name}, {crop:?}, {mode:?}");
            let mut expected = oracle::decode(file, &request).unwrap();
            let actual = decode(file, &options.with_upsampling(upsampling));
            if mode.bytes() == 4 && has_wrong_alpha_in_libwebp(file, top) {
                if matches!(
                    mode,
                    Mode::RgbaPremultiplied | Mode::BgraPremultiplied | Mode::ArgbPremultiplied
                ) {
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
        let image = open(&file);
        let (width, height) = (image.width(), image.height());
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
            let crop = Crop::new(left, top, crop_width, crop_height);
            let options = DecodeOptions::new(PixelFormat::Rgba8).with_crop(crop);
            let result = image.output_size(&options);
            assert_eq!(result.is_ok(), accepted, "{name}, {crop:?}");
            assert_eq!(image.to_pixels(&options).is_ok(), accepted);
            match result {
                Ok(size) => assert_eq!((size.width, size.height), (crop_width, crop_height)),
                Err(error) => {
                    let outside = DecodeError::Crop {
                        crop,
                        width,
                        height,
                    };
                    assert_eq!(error, outside);
                }
            }
        }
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
        for (options, mode) in FORMATS {
            let result = open(&file).animation(&options);
            // Without alpha, the colors are those of the canvas that has it.
            let canvas_mode = match mode {
                Mode::Rgb => Mode::Rgba,
                Mode::Bgr => Mode::Bgra,
                mode => mode,
            };
            let Some(mut expected) = AnimDecoder::with_mode(&file, canvas_mode) else {
                let refused = Unsupported::AlphaFirstAnimation.into();
                assert_eq!(result.err(), Some(refused));
                continue;
            };
            let mut animation = result.unwrap();
            let mut canvas = vec![0; animation.output_size().len];
            let bytes = mode.bytes();
            while let Some(frame) = animation.next_frame(&mut canvas).unwrap() {
                let (pixels, _) = expected.next_frame().unwrap();
                assert!(
                    canvas
                        .chunks_exact(bytes)
                        .eq(pixels.chunks_exact(4).map(|pixel| &pixel[..bytes])),
                    "{name}, {mode:?}, frame {}",
                    frame.index
                );
            }
            assert!(expected.next_frame().is_none());
        }
    }
}

/// Every layout has the same colors, on a background too, for which libwebp has no
/// setting.
#[test]
fn the_layouts_of_an_animation_agree() {
    for name in ANIMATIONS {
        let file = animation(name);
        let image = open(&file);
        for background in [Rgba::TRANSPARENT, Rgba::new(200, 100, 50, 255)] {
            let new = |format| {
                let animation = image.animation(&DecodeOptions::new(format)).unwrap();
                animation.with_background(background)
            };
            let mut rgba = new(PixelFormat::Rgba8);
            let mut others = [
                (new(PixelFormat::Rgb8), &[0, 1, 2][..]),
                (new(PixelFormat::Bgr8), &[2, 1, 0]),
                (new(PixelFormat::Bgra8), &[2, 1, 0, 3]),
            ];
            let mut expected = vec![0; rgba.output_size().len];
            while let Some(frame) = rgba.next_frame(&mut expected).unwrap() {
                for (animation, order) in &mut others {
                    let mut canvas = vec![0; animation.output_size().len];
                    let there = animation.next_frame(&mut canvas).unwrap();
                    assert_eq!(there, Some(frame));
                    let pixels = expected.chunks_exact(4);
                    let pixels = pixels.flat_map(|pixel| order.iter().map(|&at| pixel[at]));
                    assert!(
                        canvas.into_iter().eq(pixels),
                        "{name}, {frame:?}, {order:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn an_animation_has_no_part_to_decode() {
    let file = animation("random_lossy");
    let image = open(&file);
    let options = DecodeOptions::new(PixelFormat::Rgba8).with_crop(Crop::new(0, 0, 1, 1));
    let refused = DecodeError::from(Unsupported::CropOfAnimation);
    assert_eq!(image.output_size(&options), Err(refused));
    assert_eq!(image.to_pixels(&options), Err(refused));
    assert_eq!(image.animation(&options).err(), Some(refused));
}
