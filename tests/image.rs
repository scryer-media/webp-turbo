//! Files that are read as a whole, against the decoder that takes a reader.

mod stills;

use std::io::Cursor;
use std::panic::{RefUnwindSafe, UnwindSafe};

use stills::{FORMATS, Rng, encoded, files};
use webp_turbo::{
    AlphaOutput, Animation, Compression, Crop, DecodeError, DecodeLimits, DecodeOptions, FourCc,
    Image, IncrementalDecoder, LosslessError, Malformed, OutputFormat, PixelFormat, Rgba,
    Unsupported, Vp8Error, WebPDecodeOptions, WebPDecoder, decode, read,
};

const LIMITS: DecodeLimits = DecodeLimits::new(1 << 22);

const _: () = {
    const fn check<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}
    check::<Image<'_>>();
    check::<Animation<'_>>();
    check::<IncrementalDecoder>();
    check::<DecodeError>();
    const fn check_error<T: std::error::Error + 'static>() {}
    check_error::<DecodeError>();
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

fn old(file: &[u8], format: OutputFormat) -> Option<WebPDecoder<Cursor<&[u8]>>> {
    let mut options = WebPDecodeOptions::default();
    options.output_format = Some(format);
    WebPDecoder::new_with_options(Cursor::new(file), options).ok()
}

/// Compares what there is to know and the pixels, if there are any.
fn check_still(name: &str, file: &[u8], format: OutputFormat) {
    let image = read(file, LIMITS);
    if matches!(image, Err(DecodeError::TooLarge { .. })) {
        return;
    }
    let mut decoder = old(file, format);
    let Ok(image) = image else {
        // The old decoder looks at a part of the header only later.
        let mut pixels = vec![0; 4 << 22];
        let is_refused = decoder.is_none_or(|mut decoder| {
            let len = decoder.output_buffer_size().unwrap();
            decoder.read_image(&mut pixels[..len]).is_err()
        });
        assert!(is_refused, "{name}: {image:?}");
        return;
    };
    let decoder = decoder.as_mut();
    let decoder = decoder.unwrap_or_else(|| panic!("{name}: should be refused"));
    assert_eq!((image.width(), image.height()), decoder.dimensions());
    assert_eq!(image.has_alpha(), decoder.has_alpha(), "{name}");
    assert_eq!(image.is_animated(), decoder.is_animated(), "{name}");
    // The old decoder has no word for a file with both.
    assert_eq!(
        image.compression() != Compression::Lossless,
        decoder.is_lossy(),
        "{name}"
    );
    if !image.is_animated() {
        let metadata = |chunk: Option<Vec<u8>>| chunk.filter(|chunk| !chunk.is_empty());
        let icc = metadata(decoder.icc_profile().ok().flatten());
        assert_eq!(image.icc_profile(), icc.as_deref(), "{name}");
        let exif = metadata(decoder.exif_metadata().ok().flatten());
        assert_eq!(image.exif(), exif.as_deref(), "{name}");
        let xmp = metadata(decoder.xmp_metadata().ok().flatten());
        assert_eq!(image.xmp(), xmp.as_deref(), "{name}");
    }

    let options = stills::options(format);
    let mut expected = vec![0; decoder.output_buffer_size().unwrap()];
    let is_ok = if image.is_animated() {
        decoder.read_frame(&mut expected).is_ok()
    } else {
        decoder.read_image(&mut expected).is_ok()
    };
    match image.to_pixels(&options) {
        Ok(pixels) => {
            assert!(is_ok, "{name}: should fail");
            assert!(pixels == expected, "{name}: other pixels");
            // The rest of the buffer is left alone.
            let len = image.output_size(&options).unwrap().len;
            let mut longer = vec![3; len + 5];
            image.write_pixels(&mut longer, &options).unwrap();
            assert!(longer[..len] == expected, "{name}: written");
            assert_eq!(longer[len..], [3; 5], "{name}");
        }
        Err(e) => assert!(!is_ok, "{name}: {e}"),
    }
}

/// Compares every frame, and the canvas after one that fails.
fn check_animation(name: &str, file: &[u8], format: OutputFormat, background: Option<Rgba>) {
    let Ok(image) = read(file, LIMITS) else {
        return;
    };
    let Ok(mut animation) = image.animation(&stills::options(format)) else {
        assert!(!image.is_animated(), "{name}");
        return;
    };
    let mut decoder = old(file, format).unwrap();
    assert_eq!(animation.num_frames(), decoder.num_frames(), "{name}");
    assert_eq!(animation.loop_count(), decoder.loop_count(), "{name}");
    assert_eq!(animation.duration_ms(), decoder.loop_duration(), "{name}");
    let hint = decoder.background_color_hint();
    assert_eq!(Some(animation.background()), hint, "{name}");
    let len = animation.output_size().len;
    assert_eq!(Some(len), decoder.output_buffer_size());
    if let Some(color) = background {
        animation = animation.with_background(color);
        decoder.set_background_color(color).unwrap();
    }

    let (mut ours, mut theirs) = (vec![9; len + 3], vec![9; len]);
    for pass in 0..2 {
        let mut time = 0;
        for index in 0..animation.num_frames() {
            let name = format!("{name}, {format:?}, pass {pass}, frame {index}");
            let duration = decoder.read_frame(&mut theirs);
            let frame = animation.next_frame(&mut ours);
            assert!(ours[..len] == theirs, "{name}: other pixels");
            assert_eq!(ours[len..], [9; 3], "{name}");
            let Ok(frame) = frame else {
                assert!(duration.is_err(), "{name}: {frame:?}");
                let again = animation.next_frame(&mut ours);
                assert_eq!(again, frame, "{name}: again");
                return;
            };
            let frame = frame.unwrap();
            assert_eq!(frame.index, index, "{name}");
            assert_eq!(frame.timestamp_ms, time, "{name}");
            assert_eq!(frame.duration_ms, duration.unwrap(), "{name}");
            time += u64::from(frame.duration_ms);
        }
        assert_eq!(time, animation.duration_ms(), "{name}");
        assert_eq!(animation.next_frame(&mut ours), Ok(None), "{name}");
        animation.rewind();
        decoder.reset_animation();
    }
}

const COLOR: Rgba = Rgba {
    r: 200,
    g: 3,
    b: 77,
    a: 130,
};

#[test]
fn stills_are_the_same() {
    for (i, (name, file)) in files().into_iter().chain(encoded()).enumerate() {
        for (n, (format, _)) in FORMATS.into_iter().enumerate() {
            if n % 2 == i % 2 {
                check_still(&name, &file, format);
            }
        }
        let image = decode(&file, LIMITS).unwrap();
        let read = read(&file, LIMITS).unwrap();
        assert_eq!((image.width, image.height), (read.width(), read.height()));
        assert!(image.pixels == read.to_rgba8(AlphaOutput::Straight).unwrap());
        let mut pixels = vec![0; image.pixels.len()];
        read.write_rgba8(&mut pixels, AlphaOutput::Straight)
            .unwrap();
        assert!(image.pixels == pixels, "{name}");
    }
}

#[test]
fn animations_are_the_same() {
    for (name, file) in animations() {
        for (format, _) in FORMATS {
            if matches!(format, OutputFormat::Argb | OutputFormat::ArgbPremultiplied) {
                continue;
            }
            check_still(&name, &file, format);
            check_animation(&name, &file, format, None);
            check_animation(&name, &file, format, Some(COLOR));
        }
    }
}

#[test]
fn damaged_files_are_the_same() {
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
            let format = if i % 4 < 2 {
                OutputFormat::Rgba
            } else {
                OutputFormat::Rgb
            };
            check_still(&name, &file, format);
            check_animation(&name, &file, format, None);
            check_animation(&name, &file, format, Some(COLOR));
        }
    }
}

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
        assert_eq!(image.memory_estimate(&options), Err(error));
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
