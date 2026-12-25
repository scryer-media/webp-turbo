//! Files that are read as a whole: the ways out of one agree, and what is wrong is
//! said.

// libwebp, which these compare with, is not built for WebAssembly.
#![cfg(not(target_family = "wasm"))]

mod stills;

use std::panic::{RefUnwindSafe, UnwindSafe};

use libwebp_oracle::decode::Mode;
use stills::{FORMATS, Rng, encoded, files};
use webp_turbo::{
    AlphaOutput, Animation, AnimationEncoder, Coding, Crop, DecodeError, DecodeLimits,
    DecodeOptions, DecodeOutput, EncodeError, EncodeOptions, FourCc, Image, IncrementalDecoder,
    LosslessError, Malformed, PixelFormat, Pixels, Rgba, Unsupported, Vp8Error, decode, mux, read,
};

const LIMITS: DecodeLimits = DecodeLimits::new(1 << 22);

const _: () = {
    const fn check<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}
    check::<Image<'_>>();
    check::<Animation<'_>>();
    check::<IncrementalDecoder>();
    check::<DecodeOptions>();
    check::<DecodeError>();
    check::<Pixels<'_>>();
    check::<Coding>();
    check::<EncodeOptions<'_>>();
    check::<AnimationEncoder>();
    check::<EncodeError>();
    check::<mux::Mux<'_>>();
    check::<mux::MuxFrame<'_>>();
    check::<mux::MuxError>();
    const fn check_error<T: std::error::Error + 'static>() {}
    check_error::<DecodeError>();
    check_error::<EncodeError>();
    check_error::<mux::MuxError>();
};

fn animations() -> Vec<(String, Vec<u8>)> {
    let names = [
        "dispose_background",
        "random_lossless",
        "random_lossy",
        "reset_animation",
    ];
    let read = |name: &str| std::fs::read(format!("tests/images/animated/{name}.webp")).unwrap();
    names.map(|name| (name.to_owned(), read(name))).into()
}

/// The decoded image, written and returned.
#[test]
fn stills_can_be_written_or_returned() {
    for (name, file) in files().into_iter().chain(encoded()).chain(animations()) {
        let image = read(&file, LIMITS).unwrap();
        for (options, mode) in FORMATS {
            if image.is_animated() && [Mode::Argb, Mode::ArgbPremultiplied].contains(&mode) {
                continue;
            }
            let pixels = image.to_pixels(&options).unwrap();
            let len = image.output_size(&options).unwrap().len;
            assert_eq!(pixels.len(), len);
            // The rest of the buffer is left alone.
            let mut longer = vec![3; len + 5];
            image.write_pixels(&mut longer, &options).unwrap();
            assert!(longer[..len] == pixels, "{name}, {mode:?}: written");
            assert_eq!(longer[len..], [3; 5], "{name}, {mode:?}");
            if image.is_animated() {
                let mut canvas = vec![0; len];
                let mut animation = image.animation(&options).unwrap();
                animation.next_frame(&mut canvas).unwrap().unwrap();
                assert!(canvas == pixels, "{name}, {mode:?}: the first frame");
            }
        }

        let decoded = decode(&file, LIMITS).unwrap();
        assert_eq!(
            (decoded.width, decoded.height),
            (image.width(), image.height())
        );
        assert_eq!(decoded.format, PixelFormat::Rgba8);
        let straight = DecodeOptions::new(PixelFormat::Rgba8);
        assert!(decoded.pixels == image.to_pixels(&straight).unwrap());
        for alpha in [AlphaOutput::Straight, AlphaOutput::Premultiplied] {
            let expected = image.to_pixels(&straight.with_alpha(alpha)).unwrap();
            assert!(image.to_rgba8(alpha).unwrap() == expected, "{name}");
            let mut pixels = vec![0; expected.len()];
            assert_eq!(image.rgba_len(), expected.len(), "{name}");
            image.write_rgba8(&mut pixels, alpha).unwrap();
            assert!(pixels == expected, "{name}");

            let expected = pixels.len();
            for actual in [0, expected - 1, expected + 1] {
                let mut other = vec![5; actual];
                let result = image.write_rgba8(&mut other, alpha);
                let error = DecodeError::BufferLength { expected, actual };
                assert_eq!(result, Err(error), "{name}");
                assert!(other.iter().all(|&b| b == 5), "{name}");
            }
        }
    }
}

/// What a damaged file gives does not depend on what is asked of it, and never
/// goes past the buffer.
#[test]
fn damaged_files_fail_the_same_every_time() {
    let mut rng = Rng(0x0bad_f00d);
    for (name, file) in encoded().into_iter().chain(animations()) {
        for i in 0..30 {
            let mut file = file.clone();
            // Most of them in the headers.
            for _ in 0..=i % 3 {
                let len = if i % 2 == 0 { file.len() } else { 200 };
                let at = rng.next() as usize % len.min(file.len());
                file[at] ^= 1 << (rng.next() % 8);
            }
            if i % 5 == 0 {
                file.truncate(rng.next() as usize % file.len());
            }
            let name = format!("{name}, damaged {i}");
            let Ok(image) = read(&file, LIMITS) else {
                continue;
            };
            let format = if i % 4 < 2 {
                PixelFormat::Rgba8
            } else {
                PixelFormat::Rgb8
            };
            let options = DecodeOptions::new(format);
            let result = image.to_pixels(&options);
            let len = image.output_size(&options).unwrap().len;
            let mut written = vec![3; len + 5];
            let again = image.write_pixels(&mut written, &options);
            assert_eq!(again, result.as_ref().map(|_| ()).map_err(|&e| e), "{name}");
            assert_eq!(written[len..], [3; 5], "{name}");
            if let Ok(pixels) = &result {
                assert!(written[..len] == *pixels, "{name}");
            }
            if !image.is_animated() {
                continue;
            }

            for background in [Rgba::TRANSPARENT, COLOR] {
                check_animation(&name, &image, &options, background, &result);
            }
        }
    }
}

/// Every frame twice over, and the canvas after one that fails.
fn check_animation(
    name: &str,
    image: &Image<'_>,
    options: &DecodeOptions,
    background: Rgba,
    first: &Result<Vec<u8>, DecodeError>,
) {
    let animation = image.animation(options).unwrap();
    let mut animation = animation.with_background(background);
    let len = animation.output_size().len;
    let mut passes = [Vec::new(), Vec::new()];
    for pass in &mut passes {
        let mut canvas = vec![9; len + 3];
        let mut time = 0;
        let mut last = None;
        for index in 0..animation.num_frames() {
            let name = format!("{name}, frame {index}");
            let frame = match animation.next_frame(&mut canvas) {
                Ok(frame) => frame.unwrap(),
                Err(error) => {
                    // As it was before the frame, or blank.
                    let blank = last.is_none() && canvas[..len].iter().all(|&b| b == 0);
                    assert!(blank || last.as_deref() == Some(&canvas[..len]), "{name}");
                    assert_eq!(animation.next_frame(&mut canvas), Err(error), "{name}");
                    if index == 0 {
                        assert_eq!(first.as_ref().err(), Some(&error), "{name}");
                    }
                    break;
                }
            };
            assert_eq!((frame.index, frame.timestamp_ms), (index, time), "{name}");
            time += frame.duration_ms;
            if index == 0 && background == Rgba::TRANSPARENT {
                assert!(first.as_deref() == Ok(&canvas[..len]), "{name}");
            }
            last = Some(canvas[..len].to_vec());
            pass.push((frame, canvas[..len].to_vec()));
        }
        assert_eq!(canvas[len..], [9; 3], "{name}");
        if pass.len() == animation.num_frames() as usize {
            assert_eq!(time, animation.duration_ms(), "{name}");
            assert_eq!(animation.next_frame(&mut canvas), Ok(None), "{name}");
        }
        animation.rewind();
    }
    assert!(passes[0] == passes[1], "{name}: the second time");
}

const COLOR: Rgba = Rgba {
    r: 200,
    g: 3,
    b: 77,
    a: 130,
};

#[test]
fn files_that_end_early_say_so() {
    for (name, file) in encoded().into_iter().take(12) {
        for len in 0..file.len() {
            if len > 100 && len % 7 != 0 {
                continue;
            }
            let options = DecodeOptions::new(PixelFormat::Rgba8);
            let file = &file[..len];
            let result = read(file, LIMITS).and_then(|image| image.to_pixels(&options));
            assert!(
                matches!(result, Ok(_) | Err(DecodeError::Truncated { .. })),
                "{name}, {len} bytes: {:?}",
                result.map(|_| ())
            );
        }
    }
}

fn riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut file = b"RIFF\0\0\0\0WEBP".to_vec();
    for (name, data) in chunks {
        file.extend_from_slice(*name);
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(data);
        file.resize(file.len().next_multiple_of(2), 0);
    }
    let size = file.len() as u32 - 8;
    file[4..8].copy_from_slice(&size.to_le_bytes());
    file
}

#[test]
fn errors_name_what_is_wrong() {
    let error = |file: &[u8]| {
        let options = DecodeOptions::new(PixelFormat::Rgba8);
        read(file, LIMITS)
            .and_then(|image| image.to_pixels(&options))
            .unwrap_err()
    };
    let cut = |within: Option<&[u8; 4]>| DecodeError::Truncated {
        within: within.map(|&kind| FourCc(kind)),
    };
    assert_eq!(error(b""), cut(None));
    assert_eq!(error(b"RIFF"), cut(None));
    assert_eq!(error(b"GIF89a"), DecodeError::NotWebP);
    assert_eq!(error(b"RIFF\x20\0\0\0WAVEfmt "), DecodeError::NotWebP);
    assert_eq!(error(b"RIFF\x02\0\0\0WEBPVP8 "), Malformed::FileSize.into());
    assert_eq!(
        error(&riff(&[(b"JUNK", &[0; 10])])),
        Malformed::MisplacedChunk(FourCc(*b"JUNK")).into()
    );
    assert_eq!(
        error(&riff(&[(b"VP8L", &[0; 10])])),
        LosslessError::Signature.into()
    );
    assert_eq!(
        error(&riff(&[(b"VP8 ", &[16, 0, 0, 0, 0, 0, 0, 0, 0, 0])])),
        Vp8Error::Signature.into()
    );
    assert_eq!(
        error(&riff(&[(b"VP8X", &[0; 9])])),
        Malformed::ChunkSize(FourCc(*b"VP8X")).into()
    );
    assert_eq!(
        error(&riff(&[(b"VP8X", &[0; 10])])),
        Malformed::MissingImage.into()
    );
    let canvas = [0, 0, 0, 0, 255, 255, 255, 255, 255, 255];
    assert_eq!(
        error(&riff(&[(b"VP8X", &canvas)])),
        Malformed::CanvasSize.into()
    );
    let animated = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(
        error(&riff(&[(b"VP8X", &animated), (b"ANMF", &[0; 16])])),
        Malformed::MissingChunk(FourCc(*b"ANIM")).into()
    );
    assert_eq!(
        error(&riff(&[(b"VP8X", &animated), (b"ANIM", &[0; 6])])),
        Malformed::MissingChunk(FourCc(*b"ANMF")).into()
    );
}

#[test]
fn what_does_not_go_with_a_picture_is_refused() {
    let mut files = encoded();
    let is_larger = |(name, _): &(String, _)| name.contains("17x50");
    let (_, file) = files.remove(files.iter().position(is_larger).unwrap());
    let image = read(&file, LIMITS).unwrap();
    let (width, height) = (image.width(), image.height());
    let options = DecodeOptions::new(PixelFormat::Rgb8);

    let limits = DecodeLimits::new(u64::from(width * height) - 1);
    let too_large = DecodeError::TooLarge {
        width,
        height,
        limits,
    };
    assert_eq!(read(&file, limits).err(), Some(too_large));
    for limits in [
        LIMITS.with_max_width(width - 1),
        LIMITS.with_max_height(height - 1),
    ] {
        let error = read(&file, limits).err();
        assert!(matches!(error, Some(DecodeError::TooLarge { .. })));
    }
    read(&file, u64::from(width * height)).unwrap();

    let row = width as usize * 3;
    let expected = row * height as usize;
    let mut short = vec![5; expected - 1];
    assert_eq!(
        image.write_pixels(&mut short, &options),
        Err(DecodeError::BufferLength {
            expected,
            actual: expected - 1
        })
    );
    assert!(short.iter().all(|&b| b == 5));
    let stride = DecodeError::Stride {
        expected: row,
        actual: row - 1,
    };
    let result = image.to_pixels(&options.with_stride(row - 1));
    assert_eq!(result, Err(stride));
    // There is no such buffer.
    let result = image.to_pixels(&options.with_stride(usize::MAX));
    assert_eq!(result, Err(DecodeError::OutOfMemory));
    let limits = LIMITS.with_max_memory(expected as u64 - 1);
    let result = read(&file, limits).unwrap().to_pixels(&options);
    assert!(matches!(result, Err(DecodeError::TooMuchMemory { .. })));
    for crop in [
        Crop::new(0, 0, width + 1, 1),
        Crop::new(u32::MAX, 0, 2, 1),
        Crop::new(0, 0, 0, 1),
    ] {
        let options = options.with_crop(crop);
        let error = DecodeError::Crop {
            crop,
            width,
            height,
        };
        assert_eq!(image.output_size(&options), Err(error));
        for output in [
            DecodeOutput::WritePixels(options),
            DecodeOutput::ToPixels(options),
            DecodeOutput::PixelRows(options),
        ] {
            assert_eq!(image.memory_estimate(output), Err(error));
        }
        assert_eq!(image.to_pixels(&options), Err(error));
    }
    assert_eq!(
        image.animation(&options).err(),
        Some(Unsupported::NotAnimated.into())
    );

    let (_, file) = animations().remove(0);
    let image = read(&file, LIMITS).unwrap();
    for (options, what) in [
        (
            options.with_crop(Crop::new(0, 0, 1, 1)),
            Unsupported::CropOfAnimation,
        ),
        (options.with_stride(1 << 20), Unsupported::StrideOfAnimation),
        (
            DecodeOptions::new(PixelFormat::Argb8),
            Unsupported::AlphaFirstAnimation,
        ),
    ] {
        assert_eq!(image.to_pixels(&options), Err(what.into()));
        assert_eq!(image.animation(&options).err(), Some(what.into()));
    }
}

/// A red image of 2x2 pixels: the data of its VP8 chunk.
const RED: [u8; 48] = [
    0xd0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x02, 0x00, 0x02, 0x00, 0x02, 0x00, 0x34, 0x25, 0xa0, 0x02,
    0x74, 0xba, 0x01, 0xf8, 0x00, 0x03, 0xb0, 0x00, 0xfe, 0xf0, 0xc4, 0x0b, 0xff, 0x20, 0xb9, 0x61,
    0x75, 0xc8, 0xd7, 0xff, 0x20, 0x3f, 0xe4, 0x07, 0xfc, 0x80, 0xff, 0xf8, 0xf2, 0x00, 0x00, 0x00,
];

/// A chunk that says it has `size` bytes.
fn chunk(name: &[u8; 4], size: u32, data: &[u8]) -> Vec<u8> {
    [&name[..], &size.to_le_bytes(), data].concat()
}

/// The frame of an animation with [`RED`] in it. `x` is in units of two pixels.
fn red_frame(x: u8, size: u8) -> Vec<u8> {
    let fields = [x, 0, 0, 0, 0, 0, size - 1, 0, 0, size - 1, 0, 0, 7, 0, 0, 0];
    [&fields[..], &chunk(b"VP8 ", 48, &RED)].concat()
}

/// An animation on a canvas of `size` by `size` pixels.
fn red_animation(size: u8, frames: &[&[u8]]) -> Vec<u8> {
    let canvas = [2, 0, 0, 0, size - 1, 0, 0, size - 1, 0, 0];
    let mut chunks: Vec<(&[u8; 4], &[u8])> = vec![(b"VP8X", &canvas), (b"ANIM", &[0; 6])];
    chunks.extend(frames.iter().map(|&frame| (b"ANMF", frame)));
    riff(&chunks)
}

#[test]
fn a_frame_has_to_be_inside_the_canvas() {
    let options = DecodeOptions::new(PixelFormat::Rgb8);
    let file = red_animation(4, &[&red_frame(1, 2)]);
    let image = read(&file, LIMITS).unwrap();
    let mut animation = image.animation(&options).unwrap();
    let frame = animation.next_frame(&mut [0; 48]).unwrap().unwrap();
    assert_eq!(frame.duration_ms, 7);
    for (canvas, x) in [(4, 2), (4, 0xff), (2, 1)] {
        let file = red_animation(canvas, &[&red_frame(x, 2)]);
        let image = read(&file, LIMITS).unwrap();
        let mut animation = image.animation(&options).unwrap();
        let mut out = vec![9; animation.output_size().len];
        let outside = Malformed::FrameOutsideCanvas.into();
        assert_eq!(animation.next_frame(&mut out), Err(outside));
        // There is no canvas from before.
        assert!(out.iter().all(|&b| b == 0));
    }
    // Nor may it be of another size than its image.
    let file = red_animation(4, &[&red_frame(0, 4)]);
    let result = read(&file, LIMITS).unwrap().to_pixels(&options);
    assert_eq!(result, Err(Malformed::ImageSize.into()));
}

#[test]
fn a_buffer_that_is_too_short_is_an_error() {
    let options = DecodeOptions::new(PixelFormat::Rgb8);
    let file = red_animation(2, &[&red_frame(0, 2)]);
    let image = read(&file, LIMITS).unwrap();
    for actual in [0, 11] {
        let too_short = DecodeError::BufferLength {
            expected: 12,
            actual,
        };
        let mut out = vec![0; actual];
        assert_eq!(image.write_pixels(&mut out, &options), Err(too_short));
        let mut animation = image.animation(&options).unwrap();
        assert_eq!(animation.next_frame(&mut out), Err(too_short));
        // It can still be read.
        animation.next_frame(&mut [0; 12]).unwrap().unwrap();
    }
}

#[test]
fn a_frame_without_an_image_is_not_counted() {
    let file = red_animation(2, &[&[0; 16], &[0; 16], &red_frame(0, 2)]);
    let image = read(&file, LIMITS).unwrap();
    let options = DecodeOptions::new(PixelFormat::Rgb8);
    let mut animation = image.animation(&options).unwrap();
    assert_eq!(animation.num_frames(), 1);
    animation.next_frame(&mut [0; 12]).unwrap().unwrap();
    assert_eq!(animation.next_frame(&mut [0; 12]), Ok(None));
}

/// Metadata that is said to go on after the end of the data.
#[test]
fn metadata_that_is_cut_off_is_left_out() {
    const SIZE: u32 = 0x7fff_0000;
    let canvas = [0, 0, 0, 0, 1, 0, 0, 1, 0, 0];
    let mut file = riff(&[(b"VP8X", &canvas), (b"VP8 ", &RED), (b"EXIF", b"Exif")]);
    let len = file.len();
    file[len - 8..len - 4].copy_from_slice(&SIZE.to_le_bytes());
    file[4..8].copy_from_slice(&(SIZE + 0x100).to_le_bytes());
    let image = read(&file, LIMITS).unwrap();
    assert_eq!(image.exif(), None);
    image.to_rgba8(AlphaOutput::Straight).unwrap();
}

#[test]
fn a_chunk_that_overflows_the_size_is_an_error() {
    let bytes = [
        0x52, 0x49, 0x46, 0x46, 0xaf, 0x37, 0x80, 0x47, 0x57, 0x45, 0x42, 0x50, 0x6c, 0x64, 0x00,
        0x00, 0xff, 0xff, 0xff, 0xff, 0xfb, 0x7e, 0x73, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x40, 0xfb, 0xff,
        0xff, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x00, 0x00, 0x00, 0x00,
        0x62, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x49, 0x49, 0x54, 0x55, 0x50, 0x4c,
        0x54, 0x59, 0x50, 0x45, 0x33, 0x37, 0x44, 0x4d, 0x46,
    ];
    let kind = FourCc(*b"ld\0\0");
    assert_eq!(
        read(&bytes, LIMITS).err(),
        Some(Malformed::ChunkSize(kind).into())
    );
}

/// Made with ImageMagick: `convert -size 2x2 xc:#f00 red.webp`. As 3 by 3 pixels, the
/// last row and column are odd.
#[test]
fn an_image_of_one_color_has_one() {
    for size in [2, 3] {
        let mut data = RED;
        (data[6], data[8]) = (size, size);
        let file = riff(&[(b"VP8 ", &data)]);
        let image = decode(&file, LIMITS).unwrap();
        assert_eq!((image.width, image.height), (size.into(), size.into()));
        let (pixels, _) = image.pixels.as_chunks::<4>();
        assert!(pixels.iter().all(|pixel| *pixel == pixels[0]));
    }
}

/// The byte after an image of an odd size can be missing at the end of a file, as
/// libwebp has it, but not before other chunks or in an extended file.
#[test]
fn a_file_can_end_without_its_padding() {
    let odd = |file: &[u8]| file[16] % 2 == 1 && file.starts_with(b"RIFF");
    let mut tried = 0;
    for (name, mut file) in files().into_iter().chain(encoded()) {
        if !odd(&file) || &file[12..15] != b"VP8" || file[15] == b'X' {
            continue;
        }
        let expected = decode(&file, LIMITS).unwrap();
        file.pop();
        let size = file.len() as u32 - 8;
        file[4..8].copy_from_slice(&size.to_le_bytes());
        assert!(decode(&file, LIMITS).as_ref() == Ok(&expected), "{name}");

        let options = DecodeOptions::new(PixelFormat::Rgba8);
        let mut decoder = IncrementalDecoder::new(LIMITS, &options);
        for piece in file.chunks(1000) {
            decoder.push(piece).unwrap();
        }
        decoder.finish().unwrap();
        assert!(decoder.into_pixels() == expected.pixels, "{name}");
        tried += 1;
    }
    assert!(tried > 0);
}
