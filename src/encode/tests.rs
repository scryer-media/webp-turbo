//! The files of the public functions against those of libwebp.

use std::borrow::Cow;
use std::num::{NonZeroU16, NonZeroU32};

use libwebp_oracle::mux::{self as oracle, AnimPicture, Parts};
use libwebp_oracle::sys::{WebPConfig, WebPPreset};
use libwebp_oracle::{Source, Yuva};
use rand::RngCore;

use super::*;
use crate::decode::{DecodeLimits, LoopCount, decode, read};
use crate::enc::test_util::{Alpha, rgb, rgba};
use crate::enc::{AlphaFilter, Preset};
use crate::pixel::{Channel, Rgba};

const SIZE: (u32, u32) = (64, 48);

fn pixels(data: &[u8], format: PixelFormat) -> Pixels<'_> {
    Pixels::new(data, SIZE.0, SIZE.1, format)
}

fn ours(pixels: Pixels<'_>, coding: impl Into<Coding>) -> Vec<u8> {
    encode(pixels, &EncodeOptions::new(coding)).unwrap()
}

fn libwebp(config: &WebPConfig, source: Source<'_>) -> Vec<u8> {
    libwebp_oracle::encode(config, SIZE.0, SIZE.1, source).unwrap()
}

fn theirs(edit: impl FnOnce(&mut WebPConfig)) -> WebPConfig {
    let mut config = libwebp_oracle::config();
    edit(&mut config);
    config
}

/// Lossy, with alpha that needs no lossless encoder.
fn lossy(quality: f32) -> (Lossy, WebPConfig) {
    let config = theirs(|c| (c.quality, c.alpha_compression) = (quality, 0));
    (Lossy::new(quality).with_raw_alpha(true), config)
}

#[test]
fn every_layout_gives_the_file_of_libwebp() {
    let (coding, config) = lossy(60.0);
    let rgb = rgb(SIZE);
    let expected = libwebp(&config, Source::Rgb(&rgb));
    assert!(ours(pixels(&rgb, PixelFormat::Rgb8), coding) == expected);

    let rgba = rgba(SIZE, Alpha::Holes);
    let expected = libwebp(&config, Source::Rgba(&rgba));
    assert!(ours(pixels(&rgba, PixelFormat::Rgba8), coding) == expected);

    let grey: Vec<u8> = rgb.chunks_exact(3).map(|p| p[1]).collect();
    let expanded: Vec<u8> = grey.iter().flat_map(|&p| [p; 3]).collect();
    let expected = libwebp(&config, Source::Rgb(&expanded));
    assert!(ours(Pixels::luma8(&grey, SIZE.0, SIZE.1), coding) == expected);

    let grey: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[1], p[3]]).collect();
    let expanded = grey.chunks_exact(2).flat_map(|p| [p[0], p[0], p[0], p[1]]);
    let expanded: Vec<u8> = expanded.collect();
    let expected = libwebp(&config, Source::Rgba(&expanded));
    assert!(ours(Pixels::luma_alpha8(&grey, SIZE.0, SIZE.1), coding) == expected);
}

/// The same picture in every format, with and without a stride, and with alpha
/// that counts or not.
#[test]
fn the_layout_does_not_change_the_file() {
    let rgba = rgba(SIZE, Alpha::Holes);
    let codings = [
        Coding::from(Lossy::new(75.0)),
        Lossy::new(75.0).with_sharp_yuv(true).into(),
        Lossy::new(30.0).with_dithering(true).into(),
        Lossless::new().into(),
    ];
    let formats = [
        (PixelFormat::Rgba8, [0, 1, 2, 3]),
        (PixelFormat::Bgra8, [2, 1, 0, 3]),
        (PixelFormat::Argb8, [3, 0, 1, 2]),
        (PixelFormat::Rgb8, [0, 1, 2, 3]),
        (PixelFormat::Bgr8, [2, 1, 0, 3]),
    ];
    // Rows with something else between them, and the last one without.
    let spread = |data: &[u8], row: usize| {
        let mut spread = Vec::new();
        for row in data.chunks_exact(row) {
            spread.extend_from_slice(row);
            spread.extend_from_slice(&[0xA5; 7]);
        }
        spread.truncate(spread.len() - 7);
        spread
    };
    for coding in codings {
        for opaque in [false, true] {
            let mut same = rgba.clone();
            if opaque {
                same.iter_mut().skip(3).step_by(4).for_each(|a| *a = 255);
            }
            let expected = ours(pixels(&same, PixelFormat::Rgba8), coding);
            for (format, order) in formats {
                let bytes = format.bytes_per_pixel();
                if bytes == 3 && !opaque {
                    continue;
                }
                let data: Vec<u8> = rgba
                    .chunks_exact(4)
                    .flat_map(|p| order.map(|i| p[i]).into_iter().take(bytes))
                    .collect();
                let what = format!("{coding:?}, {format:?}, opaque: {opaque}");
                let packed = pixels(&data, format).with_opaque(opaque);
                assert!(ours(packed, coding) == expected, "{what}");
                let row = SIZE.0 as usize * bytes;
                let spread = Pixels::new(spread(&data, row), SIZE.0, SIZE.1, format);
                let spread = spread.with_opaque(opaque).with_stride(row + 7);
                assert!(ours(spread, coding) == expected, "{what}, with a stride");
            }

            let mut grey = same;
            for p in grey.chunks_exact_mut(4) {
                (p[0], p[2]) = (p[1], p[1]);
            }
            let expected = ours(pixels(&grey, PixelFormat::Rgba8), coding);
            let row = SIZE.0 as usize;
            let what = format!("{coding:?}, grey, opaque: {opaque}");
            let data: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[1], p[3]]).collect();
            let packed = Pixels::luma_alpha8(&data, SIZE.0, SIZE.1).with_opaque(opaque);
            assert!(ours(packed, coding) == expected, "{what}");
            let apart = Pixels::luma_alpha8(spread(&data, 2 * row), SIZE.0, SIZE.1);
            let apart = apart.with_opaque(opaque).with_stride(2 * row + 7);
            assert!(ours(apart, coding) == expected, "{what}, with a stride");
            if opaque {
                let data: Vec<u8> = rgba.chunks_exact(4).map(|p| p[1]).collect();
                let apart = Pixels::luma8(spread(&data, row), SIZE.0, SIZE.1).with_stride(row + 7);
                assert!(ours(apart, coding) == expected, "{what}, without alpha");
                assert!(ours(Pixels::luma8(data, SIZE.0, SIZE.1), coding) == expected);
            }
        }
    }
}

#[test]
fn default_settings_give_the_file_of_libwebp() {
    let rgba = rgba(SIZE, Alpha::Holes);
    let lossless = theirs(|c| c.lossless = 1);
    let default = libwebp_oracle::config();
    for (options, config) in [
        (EncodeOptions::lossy(75.0), default),
        (EncodeOptions::new(Lossy::new(75.0)), default),
        (EncodeOptions::lossless(), lossless),
        (EncodeOptions::new(Lossless::default()), lossless),
    ] {
        let expected = libwebp(&config, Source::Rgba(&rgba));
        for threads in [0, 1, 2, 9] {
            let options = options.with_threads(threads);
            assert!(encode_rgba8(&rgba, SIZE.0, SIZE.1, &options).unwrap() == expected);
            let given = encode_rgba8(rgba.clone(), SIZE.0, SIZE.1, &options);
            assert!(given.unwrap() == expected);
        }
    }
}

/// Every setting has the effect of libwebp's by another name.
#[test]
fn settings_give_the_file_of_libwebp() {
    type Edit = fn(&mut WebPConfig);
    let size = NonZeroU32::new(900).unwrap();
    let new = || Lossy::new(75.0);
    let filter = |filter| new().with_loop_filter(filter);
    let cases: [(Lossy, Edit); 28] = [
        (new().with_method(0), |c| c.method = 0),
        (new().with_method(6), |c| c.method = 6),
        (new().with_target(Target::Size(size)).with_passes(6), |c| {
            (c.target_size, c.pass) = (900, 6);
        }),
        (new().with_target(Target::Psnr(38.0)).with_passes(6), |c| {
            (c.target_PSNR, c.pass) = (38.0, 6)
        }),
        (
            new()
                .with_target(Target::Size(size))
                .with_passes(6)
                .with_quality_range(40, 60),
            |c| (c.target_size, c.pass, c.qmin, c.qmax) = (900, 6, 40, 60),
        ),
        (new().with_segments(1), |c| c.segments = 1),
        (new().with_segments(3), |c| c.segments = 3),
        (new().with_noise_shaping(0), |c| c.sns_strength = 0),
        (new().with_noise_shaping(90), |c| c.sns_strength = 90),
        (filter(LoopFilter::OFF), |c| c.filter_strength = 0),
        (filter(LoopFilter::new(25)), |c| c.filter_strength = 25),
        (filter(LoopFilter::default().with_sharpness(5)), |c| {
            c.filter_sharpness = 5;
        }),
        (filter(LoopFilter::default().with_luma_only(true)), |c| {
            c.filter_type = 0;
        }),
        (filter(LoopFilter::default().with_search(true)), |c| {
            c.autofilter = 1;
        }),
        (filter(LoopFilter::OFF.with_search(true)), |c| {
            (c.autofilter, c.filter_strength) = (1, 0);
        }),
        (new().with_alpha_quality(30), |c| c.alpha_quality = 30),
        (new().with_alpha_filter(AlphaFilter::None), |c| {
            c.alpha_filtering = 0;
        }),
        (new().with_alpha_filter(AlphaFilter::Best), |c| {
            c.alpha_filtering = 2;
        }),
        (new().with_raw_alpha(true), |c| c.alpha_compression = 0),
        (new().with_smooth_segments(true), |c| c.preprocessing = 1),
        (new().with_sharp_yuv(true), |c| c.use_sharp_yuv = 1),
        (new().with_partitions(2).with_low_memory(true), |c| {
            (c.partitions, c.low_memory) = (1, 1);
        }),
        (new().with_partitions(8).with_method(2), |c| {
            (c.partitions, c.method) = (3, 2);
        }),
        (new().with_partition_limit(80), |c| c.partition_limit = 80),
        (new().with_jpeg_like_size(true), |c| c.emulate_jpeg_size = 1),
        (new().with_exact(true), |c| c.exact = 1),
        (new().with_dithering(true), |c| c.preprocessing = 2),
        (new().with_dithering(true).with_smooth_segments(true), |c| {
            c.preprocessing = 3
        }),
    ];
    let rgba = rgba(SIZE, Alpha::Holes);
    let argb = argb(&rgba);
    for (index, (coding, edit)) in cases.into_iter().enumerate() {
        // Only an ARGB picture has the conversion settings applied by libwebp.
        let expected = oracle::encode_argb(&theirs(edit), SIZE.0, SIZE.1, &argb).unwrap();
        let ours = ours(pixels(&rgba, PixelFormat::Rgba8), coding);
        assert!(ours == expected, "lossy case {index}: {coding:?}");
    }

    let new = Lossless::new;
    let cases: [(Lossless, Edit); 6] = [
        (new().with_method(1), |c| c.method = 1),
        (new().with_effort(20.0), |c| c.quality = 20.0),
        (new().with_near_lossless(40), |c| c.near_lossless = 40),
        (new().with_exact(true), |c| c.exact = 1),
        (new().with_level(2), |c| {
            assert!(libwebp_oracle::lossless_preset(c, 2));
        }),
        (new().with_level(11).with_level(9), |c| {
            assert!(libwebp_oracle::lossless_preset(c, 9));
        }),
    ];
    for (index, (coding, edit)) in cases.into_iter().enumerate() {
        let mut config = theirs(|c| c.lossless = 1);
        edit(&mut config);
        let expected = libwebp(&config, Source::Rgba(&rgba));
        let ours = ours(pixels(&rgba, PixelFormat::Rgba8), coding);
        assert!(ours == expected, "lossless case {index}: {coding:?}");
    }
}

fn argb(rgba: &[u8]) -> Vec<u32> {
    let pixels = rgba.chunks_exact(4);
    pixels
        .map(|p| u32::from_be_bytes([p[3], p[0], p[1], p[2]]))
        .collect()
}

const PRESETS: [(Preset, WebPPreset); 5] = [
    (Preset::Picture, WebPPreset::WEBP_PRESET_PICTURE),
    (Preset::Photo, WebPPreset::WEBP_PRESET_PHOTO),
    (Preset::Drawing, WebPPreset::WEBP_PRESET_DRAWING),
    (Preset::Icon, WebPPreset::WEBP_PRESET_ICON),
    (Preset::Text, WebPPreset::WEBP_PRESET_TEXT),
];

#[test]
fn presets_give_the_file_of_libwebp() {
    let rgba = rgba(SIZE, Alpha::Opaque);
    for (preset, theirs) in PRESETS {
        let config = libwebp_oracle::config_preset(theirs, 40.0);
        let expected = oracle::encode_argb(&config, SIZE.0, SIZE.1, &argb(&rgba)).unwrap();
        let coding = Lossy::with_preset(40.0, preset);
        assert!(ours(pixels(&rgba, PixelFormat::Rgba8), coding) == expected);
    }
}

#[test]
fn metadata_is_laid_out_as_libwebp_does() {
    let (icc, exif, xmp) = (&b"profile"[..], &b"exif"[..], &b"xmp data!"[..]);
    let (coding, config) = lossy(75.0);
    let lossless = theirs(|c| c.lossless = 1);
    for alpha in [Alpha::Opaque, Alpha::Holes] {
        let data = rgba(SIZE, alpha);
        for (coding, config) in [
            (Coding::from(coding), config),
            (Lossless::new().into(), lossless),
        ] {
            // Each of the three alone, and all of them.
            for present in [1, 2, 4, 7] {
                let part = |bit: u8, data| if present & bit != 0 { data } else { &[][..] };
                let (icc, exif, xmp) = (part(1, icc), part(2, exif), part(4, xmp));
                let options = EncodeOptions::new(coding)
                    .with_xmp(xmp)
                    .with_exif(exif)
                    .with_icc_profile(icc);
                let ours = encode_rgba8(&data, SIZE.0, SIZE.1, &options).unwrap();
                let mut chunks = vec![(*b"ICCP", icc), (*b"EXIF", exif), (*b"XMP ", xmp)];
                chunks.retain(|(_, data)| !data.is_empty());
                let chunks = chunks.into_iter().map(|(name, data)| (name, data.to_vec()));
                let theirs = oracle::assemble(&Parts {
                    image: Some(libwebp(&config, Source::Rgba(&data))),
                    chunks: chunks.collect(),
                    ..Parts::default()
                });
                assert!(ours == theirs.unwrap(), "{alpha:?}, {coding:?}, {present}");
            }
        }
    }
}

/// Alpha of a lossy file with the default settings.
#[test]
fn transparency_survives() {
    let data = rgba(SIZE, Alpha::Holes);
    let file = ours(pixels(&data, PixelFormat::Rgba8), Lossy::new(80.0));
    let decoded = libwebp_oracle::decode_rgba(&file).unwrap().data;
    let alpha = |data: &[u8]| data.iter().skip(3).step_by(4).copied().collect::<Vec<_>>();
    assert_eq!(alpha(&decoded), alpha(&data));
}

/// Planes that libwebp decoded give the file it makes from them.
#[test]
fn planes_give_the_file_of_libwebp() {
    for (size, alpha) in [
        ((64, 48), Alpha::Holes),
        ((33, 17), Alpha::Opaque),
        ((1, 1), Alpha::Translucent),
    ] {
        let config = libwebp_oracle::config();
        let data = rgba(size, alpha);
        let first = libwebp_oracle::encode(&config, size.0, size.1, Source::Rgba(&data)).unwrap();
        let yuva = libwebp_oracle::decode_yuv(&first).unwrap();
        let expected = libwebp_oracle::encode(&config, size.0, size.1, Source::Yuva(&yuva));

        let Yuva { y, u, v, a, .. } = &yuva;
        let (width, half) = (size.0 as usize, size.0.div_ceil(2) as usize);
        let planes = [(y, width), (u, half), (v, half)];
        let mut image = PlanarImage::new(
            size.0,
            size.1,
            planes.map(|(samples, stride)| InputPlane::new(samples, stride)),
        );
        if let Some(a) = a {
            image = image.with_alpha(InputPlane::new(a, width));
        }
        let options = EncodeOptions::lossy(75.0);
        assert!(encode_planes(&image, &options).unwrap() == expected.unwrap());

        // They are not copied first, whatever the encoder does with them.
        for method in 0..=6 {
            let mut config = libwebp_oracle::config();
            config.method = method.into();
            for exact in [false, true] {
                config.exact = exact.into();
                let expected =
                    libwebp_oracle::encode(&config, size.0, size.1, Source::Yuva(&yuva)).unwrap();
                let coding = Lossy::new(75.0).with_method(method).with_exact(exact);
                for threads in [1, 2] {
                    let options = EncodeOptions::new(coding).with_threads(threads);
                    assert!(encode_planes(&image, &options).unwrap() == expected);
                }
            }
        }

        // The same with something between the rows, as much for both chroma planes or
        // not.
        let spread = |samples: &[u8], width: usize, gap: usize| {
            let rows = samples.chunks_exact(width);
            let mut spread: Vec<u8> = rows.flat_map(|row| [row, &vec![9; gap]].concat()).collect();
            spread.truncate(spread.len() - gap);
            spread
        };
        let encoded = encode_planes(&image, &options.with_exif(b"exif")).unwrap();
        for gaps in [[5, 5, 5], [1, 0, 7]] {
            let samples = [0, 1, 2].map(|i| spread(planes[i].0, planes[i].1, gaps[i]));
            let mut apart = PlanarImage::new(
                size.0,
                size.1,
                [0, 1, 2].map(|i| InputPlane::new(&samples[i], planes[i].1 + gaps[i])),
            );
            let alpha = a.as_ref().map(|a| spread(a, width, 5));
            if let Some(alpha) = &alpha {
                apart = apart.with_alpha(InputPlane::new(alpha, width + 5));
            }
            assert!(encode_planes(&apart, &options.with_exif(b"exif")).unwrap() == encoded);
        }
    }
}

#[test]
fn planes_are_checked() {
    let samples = [128; 100];
    let plane = |len, stride| InputPlane::new(&samples[..len], stride);
    let options = EncodeOptions::lossy(75.0);
    let good = [plane(35, 7), plane(12, 4), plane(12, 4)];
    encode_planes(&PlanarImage::new(7, 5, good), &options).unwrap();
    let with = |index: usize, plane| {
        let mut planes = good;
        planes[index] = plane;
        encode_planes(&PlanarImage::new(7, 5, planes), &options)
    };
    let stride = |plane, width, stride| {
        Err(EncodeError::PlaneStride {
            plane,
            width,
            stride,
        })
    };
    let length = |plane, expected, actual| {
        Err(EncodeError::PlaneLength {
            plane,
            expected,
            actual,
        })
    };
    assert_eq!(with(0, plane(35, 6)), stride(Channel::Luma, 7, 6));
    assert_eq!(with(0, plane(34, 7)), length(Channel::Luma, 35, 34));
    assert_eq!(with(1, plane(12, 0)), stride(Channel::Cb, 4, 0));
    assert_eq!(with(1, plane(13, 5)), length(Channel::Cb, 14, 13));
    assert_eq!(with(2, plane(0, 4)), length(Channel::Cr, 12, 0));
    assert_eq!(
        with(2, plane(12, usize::MAX)),
        length(Channel::Cr, usize::MAX, 12)
    );
    let image = PlanarImage::new(7, 5, good);
    let bad = image.with_alpha(plane(34, 7));
    let error = encode_planes(&bad, &options);
    assert_eq!(error, length(Channel::Alpha, 35, 34));
    let error = encode_planes(&image, &EncodeOptions::lossless());
    assert_eq!(error, Err(EncodeError::PlanesNeedLossy));
    for (width, height) in [(0, 5), (7, 0), (MAX_DIMENSION + 1, 1)] {
        let image = PlanarImage::new(width, height, good);
        let error = encode_planes(&image, &options);
        assert_eq!(error, Err(EncodeError::Dimensions { width, height }));
    }
}

#[test]
fn settings_out_of_range_are_named() {
    let data = rgb(SIZE);
    let error = |coding: Coding| {
        let result = encode(
            pixels(&data, PixelFormat::Rgb8),
            &EncodeOptions::new(coding),
        );
        let Err(EncodeError::Setting(setting)) = result else {
            panic!("{coding:?} gives {result:?}");
        };
        let mut encoder = AnimationEncoder::new(SIZE.0, SIZE.1, &AnimationOptions::new()).unwrap();
        let result = encoder.add_frame(pixels(&data, PixelFormat::Rgb8), 0, coding);
        assert_eq!(result, Err(EncodeError::Setting(setting)));
        setting
    };
    let new = || Lossy::new(75.0);
    let filter = |filter| new().with_loop_filter(filter);
    for (coding, setting) in [
        (Lossy::new(100.5), Setting::Quality),
        (Lossy::new(-0.5), Setting::Quality),
        (Lossy::new(f32::NAN), Setting::Quality),
        (Lossy::with_preset(101.0, Preset::Photo), Setting::Quality),
        (new().with_method(7), Setting::Method),
        (new().with_target(Target::Psnr(0.0)), Setting::TargetPsnr),
        (new().with_target(Target::Psnr(-1.0)), Setting::TargetPsnr),
        (
            new().with_target(Target::Psnr(f32::NAN)),
            Setting::TargetPsnr,
        ),
        (
            new().with_target(Target::Psnr(f32::INFINITY)),
            Setting::TargetPsnr,
        ),
        (new().with_passes(0), Setting::Passes),
        (new().with_passes(11), Setting::Passes),
        (new().with_quality_range(60, 50), Setting::QualityRange),
        (new().with_quality_range(0, 101), Setting::QualityRange),
        (new().with_segments(0), Setting::Segments),
        (new().with_segments(5), Setting::Segments),
        (new().with_noise_shaping(101), Setting::NoiseShaping),
        (filter(LoopFilter::new(101)), Setting::FilterStrength),
        (
            filter(LoopFilter::new(9).with_sharpness(8)),
            Setting::FilterSharpness,
        ),
        (new().with_alpha_quality(101), Setting::AlphaQuality),
        (new().with_partitions(0), Setting::Partitions),
        (new().with_partitions(3), Setting::Partitions),
        (new().with_partitions(16), Setting::Partitions),
        (new().with_partition_limit(101), Setting::PartitionLimit),
    ] {
        assert_eq!(error(coding.into()), setting, "{coding:?}");
    }
    let new = Lossless::new;
    for (coding, setting) in [
        (new().with_effort(100.5), Setting::Effort),
        (new().with_effort(f32::NAN), Setting::Effort),
        (new().with_method(7), Setting::Method),
        (new().with_level(10), Setting::Level),
        (new().with_near_lossless(101), Setting::NearLossless),
    ] {
        assert_eq!(error(coding.into()), setting, "{coding:?}");
    }
}

#[test]
fn buffers_and_dimensions_are_checked() {
    let options = EncodeOptions::lossless();
    let encode_empty = |width, height| encode_rgba8(&[], width, height, &options);
    for (width, height) in [
        (0, 0),
        (0, 1),
        (1, 0),
        (MAX_DIMENSION + 1, 1),
        (1, MAX_DIMENSION + 1),
        (u32::MAX, u32::MAX),
    ] {
        let expected = Err(EncodeError::Dimensions { width, height });
        assert_eq!(encode_empty(width, height), expected);
    }
    let length = |expected, actual| Err(EncodeError::BufferLength { expected, actual });
    assert_eq!(encode_empty(3, 2), length(24, 0));
    let data = [0; 100];
    for len in [23, 25] {
        let result = encode_rgba8(&data[..len], 3, 2, &options);
        assert_eq!(result, length(24, len));
    }
    let strided = |len: usize, stride| {
        let pixels = Pixels::new(&data[..len], 3, 2, PixelFormat::Rgb8);
        encode(pixels.with_stride(stride), &options)
    };
    strided(19, 10).unwrap();
    strided(100, 10).unwrap();
    assert_eq!(strided(18, 10), length(19, 18));
    assert_eq!(strided(100, usize::MAX), length(usize::MAX, 100));
    let expected = Err(EncodeError::Stride {
        expected: 9,
        actual: 8,
    });
    assert_eq!(strided(100, 8), expected);
    let widest = Pixels::luma8(vec![7; MAX_DIMENSION as usize], MAX_DIMENSION, 1);
    encode(widest, &options).unwrap();
}

/// The file of small grey pictures, of `bytes` a pixel and taken to be opaque, whose
/// rows are apart in a buffer that ends `tail` after the last pixel, against that of
/// the same pixels without anything between them. `tail` gets the length of a row and
/// the stride.
fn grey_with_a_tail(
    bytes: usize,
    tail: impl Fn(usize, usize) -> usize,
    encode: impl Fn(Pixels<'_>) -> Vec<u8>,
) {
    for (width, height, gap) in [(1, 1, 0), (2, 1, 4), (3, 1, 1), (5, 3, 3), (16, 9, 40)] {
        let row = width as usize * bytes;
        let stride = row + gap;
        let data: Vec<u8> = (0..row * height as usize).map(|i| (i * 37) as u8).collect();
        let len = data.len() + (height as usize - 1) * gap + tail(row, stride);
        let mut apart = vec![0xA5; len];
        for (y, row_data) in data.chunks_exact(row).enumerate() {
            apart[y * stride..][..row].copy_from_slice(row_data);
        }
        let pixels = |data| match bytes {
            1 => Pixels::luma8(data, width, height),
            _ => Pixels::luma_alpha8(data, width, height).with_opaque(true),
        };
        let expected = encode(pixels(data));
        let actual = encode(pixels(apart).with_stride(stride));
        assert!(actual == expected, "{width}x{height}, {len} bytes");
    }
}

/// The buffer ends with the last pixel.
fn no_tail(_: usize, _: usize) -> usize {
    0
}

/// The gap after the last row, and a byte.
fn short_tail(row: usize, stride: usize) -> usize {
    stride - row + 1
}

/// The gap after the last row, and two more rows with theirs.
fn tail_of_rows(row: usize, stride: usize) -> usize {
    stride - row + 2 * stride
}

fn animated(pixels: Pixels<'_>) -> Vec<u8> {
    let (width, height) = pixels.size();
    let mut encoder = AnimationEncoder::new(width, height, &AnimationOptions::new()).unwrap();
    encoder.add_frame(pixels, 0, Lossless::new()).unwrap();
    encoder.finish(Some(100)).unwrap()
}

#[test]
fn the_last_grey_row_may_end_with_its_last_pixel() {
    grey_with_a_tail(2, no_tail, |p| ours(p, Lossless::new()));
    grey_with_a_tail(1, no_tail, |p| {
        ours(p, Lossy::new(80.0).with_sharp_yuv(true))
    });
    grey_with_a_tail(1, no_tail, |p| {
        ours(p, Lossy::new(30.0).with_dithering(true))
    });
    grey_with_a_tail(2, no_tail, animated);
}

#[test]
fn a_short_tail_after_opaque_grey_is_not_read() {
    grey_with_a_tail(2, short_tail, |p| ours(p, Lossless::new()));
}

#[test]
fn rows_after_opaque_grey_are_not_read() {
    grey_with_a_tail(2, tail_of_rows, |p| ours(p, Lossless::new()));
}

#[test]
fn a_short_tail_after_grey_for_sharp_yuv_is_not_read() {
    grey_with_a_tail(1, short_tail, |p| {
        ours(p, Lossy::new(80.0).with_sharp_yuv(true))
    });
}

#[test]
fn rows_after_grey_for_sharp_yuv_are_not_read() {
    grey_with_a_tail(1, tail_of_rows, |p| {
        ours(p, Lossy::new(80.0).with_sharp_yuv(true))
    });
}

#[test]
fn a_short_tail_after_grey_for_dithering_is_not_read() {
    grey_with_a_tail(1, short_tail, |p| {
        ours(p, Lossy::new(30.0).with_dithering(true))
    });
}

#[test]
fn rows_after_grey_for_dithering_are_not_read() {
    grey_with_a_tail(1, tail_of_rows, |p| {
        ours(p, Lossy::new(30.0).with_dithering(true))
    });
}

#[test]
fn a_short_tail_after_a_grey_frame_is_not_read() {
    grey_with_a_tail(2, short_tail, animated);
}

#[test]
fn rows_after_a_grey_frame_are_not_read() {
    grey_with_a_tail(2, tail_of_rows, animated);
}

/// Noise comes back from this crate's own decoder, with its metadata.
#[test]
fn noise_makes_a_round_trip() {
    let mut data = vec![0; 256 * 256 * 4];
    rand::thread_rng().fill_bytes(&mut data);
    let options = EncodeOptions::new(Lossless::new().with_exact(true));
    let file = encode_rgba8(&data, 256, 256, &options).unwrap();
    let image = decode(&file, DecodeLimits::default()).unwrap();
    assert_eq!((image.width, image.height), (256, 256));
    assert!(image.pixels == data);

    let mut exif = vec![0; 10];
    rand::thread_rng().fill_bytes(&mut exif);
    let rgb = &data[..256 * 256 * 3];
    let rgb = Pixels::new(rgb, 256, 256, PixelFormat::Rgb8);
    let file = encode(rgb, &options.with_exif(&exif)).unwrap();
    let image = read(&file, DecodeLimits::default()).unwrap();
    assert_eq!(image.exif(), Some(&exif[..]));
    let options = crate::DecodeOptions::new(PixelFormat::Rgb8);
    assert!(image.to_pixels(&options).unwrap() == data[..256 * 256 * 3]);
}

/// Noise comes back from libwebp's decoder, with and without metadata.
#[test]
fn libwebp_reads_noise_back() {
    let mut data = vec![0; 256 * 256 * 4];
    rand::thread_rng().fill_bytes(&mut data);
    for method in [0, 4] {
        let coding = Lossless::new().with_exact(true).with_method(method);
        let options = EncodeOptions::new(coding);

        let rgb = &data[..256 * 256 * 3];
        let file = encode(Pixels::new(rgb, 256, 256, PixelFormat::Rgb8), &options).unwrap();
        let decoded = libwebp_oracle::decode_rgba(&file).unwrap().data;
        let decoded = decoded.chunks_exact(4).flat_map(|px| &px[..3]);
        assert!(decoded.eq(rgb));

        for options in [
            options,
            options.with_icc_profile(&[0; 10]),
            options.with_exif(&[0; 10]),
            options.with_xmp(&[0; 7]).with_icc_profile(&[0; 9]),
        ] {
            let file = encode_rgba8(&data, 256, 256, &options).unwrap();
            assert!(libwebp_oracle::decode_rgba(&file).unwrap().data == data);
        }
    }
}

/// The options of an animation, and frames in another format each.
#[test]
fn animations_give_the_file_of_libwebp() {
    let (width, height) = SIZE;
    let background = Rgba::new(1, 2, 3, 4);
    let frames = [Alpha::Holes, Alpha::Opaque, Alpha::Holes].map(|alpha| rgba(SIZE, alpha));
    let mut frames: [Cow<'_, [u8]>; 3] = frames.map(Cow::Owned);
    frames[0].to_mut()[..4].copy_from_slice(&[255, 0, 0, 255]);
    let configs = [
        theirs(|c| c.quality = 50.0),
        theirs(|c| (c.lossless, c.quality) = (1, 30.0)),
        theirs(|c| c.method = 1),
    ];
    let codings = [
        Coding::from(Lossy::new(50.0)),
        Lossless::new().with_effort(30.0).into(),
        Lossy::new(75.0).with_method(1).into(),
    ];
    for minimize in [false, true] {
        for mixed in [false, true] {
            let mut theirs = oracle::anim_options();
            theirs.anim_params.bgcolor = u32::from_le_bytes(background.to_file());
            theirs.anim_params.loop_count = 7;
            (theirs.kmin, theirs.kmax) = (1, 2);
            theirs.minimize_size = minimize.into();
            theirs.allow_mixed = mixed.into();
            let argb = [0, 1, 2].map(|i| argb(&frames[i]));
            let pictures = [0, 1, 2].map(|i| {
                (
                    AnimPicture::Argb(&argb[i]),
                    100 + 40 * i as i32,
                    Some(configs[i]),
                )
            });
            let chunks = [(*b"ICCP", &b"icc"[..]), (*b"XMP ", b"xmp")];
            let expected =
                oracle::anim_encode(width, height, &theirs, &pictures, Some(230), &chunks);

            let options = AnimationOptions::default()
                .with_background(background)
                .with_loop_count(LoopCount::Times(NonZeroU16::new(7).unwrap()))
                .with_key_frame_interval(1, 2)
                .with_minimized_size(minimize)
                .with_mixed_coding(mixed)
                .with_threads(2)
                .with_icc_profile(b"icc")
                .with_exif(b"")
                .with_xmp(b"xmp");
            let mut encoder = AnimationEncoder::new(width, height, &options).unwrap();
            for (index, frame) in frames.iter().enumerate() {
                let bgra = frame.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0], p[3]]);
                let bgra: Vec<u8> = bgra.collect();
                let pixels = pixels(&bgra, PixelFormat::Bgra8);
                let time = 100 + 40 * index as u64;
                encoder.add_frame(pixels, time, codings[index]).unwrap();
            }
            let file = encoder.finish(Some(230)).unwrap();
            assert!(file == expected.unwrap(), "{minimize}, {mixed}");
        }
    }
}

#[test]
fn an_animation_goes_on_after_an_error() {
    let options = AnimationOptions::new();
    for (width, height) in [
        (0, 5),
        (5, 0),
        (1 << 16, 1 << 16),
        ((1 << 24) + 1, 1),
        (u32::MAX, u32::MAX),
    ] {
        let error = AnimationEncoder::new(width, height, &options).unwrap_err();
        assert_eq!(error, EncodeError::Dimensions { width, height });
    }
    let new = || AnimationEncoder::new(SIZE.0, SIZE.1, &options).unwrap();
    assert_eq!(new().finish(None), Err(EncodeError::NoFrames));
    assert_eq!(new().finish(Some(10)), Err(EncodeError::NoFrames));

    let data = rgba(SIZE, Alpha::Opaque);
    let frame = |shade: u8| Pixels::luma8(vec![shade; data.len() / 4], SIZE.0, SIZE.1);
    let run = |errors: bool| {
        let mut encoder = new();
        encoder
            .add_frame(pixels(&data, PixelFormat::Rgba8), 100, Lossless::new())
            .unwrap();
        if errors {
            let small = Pixels::luma8(&data[..12], 4, 3);
            let error = encoder.add_frame(small, 120, Lossless::new());
            let expected = EncodeError::FrameSize {
                expected: SIZE,
                actual: (4, 3),
            };
            assert_eq!(error, Err(expected));
            for timestamp_ms in [99, 100 + (1 << 24), 120 + (1 << 32)] {
                let error = encoder.add_frame(frame(1), timestamp_ms, Lossless::new());
                let expected = EncodeError::Timestamp {
                    previous_ms: 100,
                    timestamp_ms,
                };
                assert_eq!(error, Err(expected));
            }
            let short = Pixels::luma8(&data[..12], SIZE.0, SIZE.1);
            let error = encoder.add_frame(short, 120, Lossless::new());
            assert!(matches!(error, Err(EncodeError::BufferLength { .. })));
        }
        encoder.add_frame(frame(9), 140, Lossless::new()).unwrap();
        encoder.finish(Some(200)).unwrap()
    };
    assert!(run(true) == run(false));

    let mut encoder = new();
    encoder.add_frame(frame(9), 50, Lossless::new()).unwrap();
    let (previous_ms, timestamp_ms) = (50, 49);
    let error = EncodeError::Timestamp {
        previous_ms,
        timestamp_ms,
    };
    assert_eq!(encoder.finish(Some(timestamp_ms)), Err(error));

    // What changes on a large canvas has to fit a frame.
    let mut wide = AnimationEncoder::new(20_000, 1, &options).unwrap();
    let pixels = Pixels::luma8(vec![9; 20_000], 20_000, 1);
    let error = wide.add_frame(pixels, 0, Lossless::new());
    let (width, height) = (20_000, 1);
    assert_eq!(error, Err(EncodeError::Dimensions { width, height }));
}

/// Only the time between two pictures is in the file, so that times past 2^32 give the same
/// one. The sum of them can be over it, too.
#[test]
fn an_animation_can_start_late_and_last_long() {
    const STEP: u64 = (1 << 24) - 1;
    let encode = |start: u64, count: u64, step: u64, end: Option<u64>| {
        let options = AnimationOptions::new();
        let mut encoder = AnimationEncoder::new(2, 2, &options).unwrap();
        for n in 0..count {
            let pixels = Pixels::luma8(vec![n as u8; 4], 2, 2);
            encoder
                .add_frame(pixels, start + n * step, Lossless::new())
                .unwrap();
        }
        encoder.finish(end.map(|end| start + end)).unwrap()
    };
    for end in [None, Some(130)] {
        let file = encode(0, 3, 40, end);
        for start in [1, u64::from(u32::MAX) - 60, 1 << 40, u64::MAX - 130] {
            assert!(encode(start, 3, 40, end) == file, "{start}");
        }
    }
    // The last picture lasts as long as the others.
    let file = encode(7, 300, STEP, None);
    let image = crate::read(&file, 4).unwrap();
    let options = crate::DecodeOptions::new(PixelFormat::Rgba8);
    let animation = image.animation(&options).unwrap();
    assert_eq!(animation.duration_ms(), 300 * STEP);
}

/// Encodes rows that are pushed `chunk` at a time.
fn encode_pushed(
    mut encoder: RowEncoder<'_>,
    data: &[u8],
    row: usize,
    chunk: usize,
) -> Result<Vec<u8>, EncodeError> {
    for rows in data.chunks(chunk * row) {
        encoder.push_rows(rows)?;
    }
    encoder.finish()
}

/// Rows give the file of the whole picture, however many come at a time, whichever way
/// their colours are converted and wherever transparency starts.
#[test]
fn rows_give_the_file_of_the_picture() {
    let raw = |lossy: Lossy| lossy.with_raw_alpha(true).with_method(2);
    let codings = [
        raw(Lossy::new(70.0)).into(),
        raw(Lossy::new(40.0)).with_dithering(true).into(),
        raw(Lossy::new(70.0)).with_sharp_yuv(true).into(),
        Coding::from(Lossless::new().with_level(1)),
        Coding::from(Lossless::new().with_level(1).with_exact(true)),
    ];
    for size in [
        (1, 1),
        (1, 9),
        (3, 2),
        (40, 16),
        (23, 17),
        (64, 48),
        (31, 67),
    ] {
        let (width, height) = size;
        let row = width as usize * 4;
        // From this row on there are pixels that are not opaque.
        for start in [0, 1, 18, 33, height] {
            let mut data = rgba(size, Alpha::Opaque);
            let holes = rgba(size, Alpha::Holes);
            let from = (start.min(height) as usize * row).min(data.len());
            data[from..].copy_from_slice(&holes[from..]);
            for coding in codings {
                let options = EncodeOptions::new(coding).with_exif(b"exif");
                let expected = encode_rgba8(&data, width, height, &options).unwrap();
                for chunk in [1, 2, 7, height as usize] {
                    let encoder = RowEncoder::rgba8(width, height, &options).unwrap();
                    let file = encode_pushed(encoder, &data, row, chunk);
                    assert!(
                        file.as_ref() == Ok(&expected),
                        "{size:?} {start} {chunk} {coding:?}"
                    );
                }
            }
        }
    }
}

/// The same for the settings of the encoder, and against libwebp. Three bytes a pixel
/// give the file of four with an alpha of 255.
#[test]
fn rows_match_libwebp_with_every_setting() {
    let quality = |quality| (Lossy::new(quality), theirs(|c| c.quality = quality));
    let mut codings = vec![
        quality(0.0),
        quality(75.0),
        quality(100.0),
        (
            Lossy::new(80.0).with_sharp_yuv(true),
            theirs(|c| (c.quality, c.use_sharp_yuv) = (80.0, 1)),
        ),
    ];
    codings.extend((0..=6).map(|method| {
        let config = theirs(|c| (c.quality, c.method) = (50.0, method));
        (Lossy::new(50.0).with_method(method as u8), config)
    }));
    codings.extend(PRESETS.map(|(preset, theirs)| {
        let config = libwebp_oracle::config_preset(theirs, 60.0);
        (Lossy::with_preset(60.0, preset), config)
    }));
    for size in [(1, 1), (5, 3), (37, 51), (64, 32)] {
        let (width, height) = size;
        for alpha in [Alpha::Opaque, Alpha::Holes] {
            let data = rgba(size, alpha);
            let rgb: Vec<u8> = data
                .chunks_exact(4)
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            for (lossy, config) in &codings {
                let options = EncodeOptions::new(*lossy);
                let expected = oracle::encode_argb(config, width, height, &argb(&data)).unwrap();
                for chunk in [1, 5, height as usize] {
                    let encoder = RowEncoder::rgba8(width, height, &options).unwrap();
                    let file = encode_pushed(encoder, &data, width as usize * 4, chunk);
                    assert!(file.as_ref() == Ok(&expected), "{size:?} {chunk} {lossy:?}");
                    if alpha == Alpha::Opaque {
                        let encoder = RowEncoder::rgb8(width, height, &options).unwrap();
                        let file = encode_pushed(encoder, &rgb, width as usize * 3, chunk);
                        assert!(file.as_ref() == Ok(&expected), "{size:?} {chunk} {lossy:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn rows_that_do_not_fit_are_refused() {
    for (width, height) in [(0, 1), (1, 0), (MAX_DIMENSION + 1, 1), (1, u32::MAX)] {
        let refused = RowEncoder::rgba8(width, height, &EncodeOptions::lossless());
        assert_eq!(
            refused.err(),
            Some(EncodeError::Dimensions { width, height })
        );
    }
    let refused = RowEncoder::rgb8(4, 4, &EncodeOptions::lossy(101.0));
    assert_eq!(refused.err(), Some(EncodeError::Setting(Setting::Quality)));

    let sharp = EncodeOptions::new(Lossy::new(75.0).with_sharp_yuv(true));
    for options in [EncodeOptions::lossy(75.0), sharp, EncodeOptions::lossless()] {
        let data = rgba((9, 5), Alpha::Holes);
        let mut encoder = RowEncoder::rgba8(9, 5, &options).unwrap();
        let (expected, actual) = (36, 35);
        let refused = encoder.push_rows(&data[..35]);
        assert_eq!(refused, Err(EncodeError::RowLength { expected, actual }));
        assert_eq!(encoder.push_rows(&[]), Ok(()));
        assert_eq!(encoder.push_rows(&data[..3 * 36]), Ok(()));
        let (expected, actual) = (5, 6);
        let refused = encoder.push_rows(&data[..3 * 36]);
        assert_eq!(refused, Err(EncodeError::RowCount { expected, actual }));
        // What was refused has changed nothing.
        assert_eq!(encoder.push_rows(&data[3 * 36..]), Ok(()));
        let refused = encoder.push_rows(&data[..36]);
        assert_eq!(refused, Err(EncodeError::RowCount { expected, actual }));
        let shown = format!("{encoder:?}");
        assert!(shown.contains("rows_taken: 5"), "{shown}");
        assert_eq!(encoder.finish(), encode_rgba8(&data, 9, 5, &options));

        for rows in 0..5 {
            let mut encoder = RowEncoder::rgba8(9, 5, &options).unwrap();
            encoder.push_rows(&data[..rows * 36]).unwrap();
            let actual = rows as u64;
            let refused = Err(EncodeError::RowCount { expected, actual });
            assert_eq!(encoder.finish(), refused);
        }
    }
}
