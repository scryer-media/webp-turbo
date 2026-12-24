//! Compares whole files with libwebp's.

use std::thread;

use libwebp_oracle::{Source, ToYuv, Yuva, to_yuva};

use super::{encode, encode_with};
use crate::dsp::enc::tests::Rng;
use crate::enc::test_util::to_libwebp;
use crate::enc::{AlphaFiltering, Config, EncodeError, FilterType, Picture, Preset};

/// Hard edges, a gradient, flat areas and noise next to each other.
const MIXED: u32 = 4;

/// Packed RGB. `kind`: 0 gradient, 1 noise, 2 edges, 3 flat, 4 all of them.
fn rgb(kind: u32, width: u32, height: u32) -> Vec<u8> {
    let mut rng = Rng::new(kind + 1);
    let mut out = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let kind = if kind == MIXED {
                (x / 24 + y / 40) % 4
            } else {
                kind
            };
            let pixel = match kind {
                0 => [x * 3 + y, y * 2 + 40, 255 - (x + y) / 2],
                1 => [0; 3].map(|_| rng.below(256)),
                2 if (x / 5 + y / 7) % 2 == 0 => [230, 20 + x % 16, 60],
                2 => [16, 200, 180 + y % 32],
                _ => [90, 140, 200],
            };
            // a little grain, so that the encoder has something to decide on
            let grain = if kind == 0 { rng.below(6) } else { 0 };
            out.extend(pixel.map(|v| (v + grain).min(255) as u8));
        }
    }
    out
}

fn yuv(kind: u32, width: u32, height: u32) -> Yuva {
    let rgb = rgb(kind, width, height);
    to_yuva(width, height, Source::Rgb(&rgb), ToYuv::Plain).unwrap()
}

pub(super) fn picture(yuva: &Yuva) -> Picture {
    let width = yuva.width as usize;
    Picture {
        use_argb: false,
        width,
        height: yuva.height as usize,
        y: yuva.y.clone(),
        u: yuva.u.clone(),
        v: yuva.v.clone(),
        y_stride: width,
        uv_stride: width.div_ceil(2),
        a: yuva.a.clone().unwrap_or_default(),
        a_stride: if yuva.a.is_some() { width } else { 0 },
        ..Picture::default()
    }
}

/// Encodes with both, on one thread and with threads, and compares the files.
#[track_caller]
fn check(config: &Config, yuva: &Yuva) {
    let [single, threaded] = [false, true].map(|thread_level| Config {
        thread_level,
        ..config.clone()
    });
    let single = check_as_is(&single, yuva);
    let threaded = check_as_is(&threaded, yuva);
    assert!(single == threaded, "threads change it, with {config:?}");
}

#[track_caller]
fn check_as_is(config: &Config, yuva: &Yuva) -> Vec<u8> {
    let expected = libwebp_oracle::encode(
        &to_libwebp(config),
        yuva.width,
        yuva.height,
        Source::Yuva(yuva),
    )
    .unwrap();
    let actual = encode(config, &picture(yuva)).unwrap();
    if actual != expected {
        let at = actual.iter().zip(&expected).position(|(a, b)| a != b);
        panic!(
            "{}x{}: {} bytes instead of {}, first difference at {at:?}, with {config:?}",
            yuva.width,
            yuva.height,
            actual.len(),
            expected.len(),
        );
    }
    actual
}

fn config(quality: f32, method: u8) -> Config {
    Config {
        quality,
        method,
        ..Config::default()
    }
}

#[test]
fn sizes_and_contents() {
    for (width, height) in [(1, 1), (15, 17), (16, 16), (33, 65), (70, 50)] {
        for kind in 0..=MIXED {
            let yuva = yuv(kind, width, height);
            for method in 0..=6 {
                check(&config(75., method), &yuva);
            }
        }
    }
}

#[test]
fn methods_and_qualities() {
    let yuva = yuv(MIXED, 130, 90);
    for method in 0..=6 {
        for quality in [0., 20., 50., 75., 90., 100.] {
            check(&config(quality, method), &yuva);
        }
    }
}

#[test]
fn larger_picture() {
    // Over 200 macroblocks, for the short probe of methods 0 and 3, and enough
    // of them for the token loop to refresh its probabilities.
    let yuva = yuv(MIXED, 340, 180);
    for method in 0..=6 {
        check(&config(60., method), &yuva);
    }
}

#[test]
fn presets() {
    let yuva = yuv(MIXED, 100, 70);
    for preset in [
        Preset::Default,
        Preset::Picture,
        Preset::Photo,
        Preset::Drawing,
        Preset::Icon,
        Preset::Text,
    ] {
        for quality in [30., 85.] {
            check(&Config::preset(preset, quality).unwrap(), &yuva);
        }
    }
}

#[test]
fn segments_and_sns() {
    let yuva = yuv(MIXED, 100, 60);
    for method in [0, 2, 4] {
        for segments in 1..=4 {
            for sns_strength in [0, 50, 100] {
                for preprocessing in [0, 1] {
                    let config = Config {
                        segments,
                        sns_strength,
                        preprocessing,
                        ..config(50., method)
                    };
                    check(&config, &yuva);
                }
            }
        }
    }
}

#[test]
fn filters() {
    let yuva = yuv(MIXED, 60, 45);
    for method in [1, 4] {
        for filter_type in [FilterType::Simple, FilterType::Strong] {
            for autofilter in [false, true] {
                for filter_strength in [0, 20, 100] {
                    for filter_sharpness in [0, 3, 7] {
                        let config = Config {
                            filter_strength,
                            filter_sharpness,
                            filter_type,
                            autofilter,
                            ..config(40., method)
                        };
                        check(&config, &yuva);
                    }
                }
            }
        }
    }
}

#[test]
fn partitions() {
    let yuva = yuv(MIXED, 60, 180);
    for partitions in 0..=3 {
        for method in [1, 4, 6] {
            for low_memory in [false, true] {
                let config = Config {
                    partitions,
                    low_memory,
                    ..config(70., method)
                };
                check(&config, &yuva);
            }
        }
    }
}

#[test]
fn partition_limits() {
    let yuva = yuv(MIXED, 130, 90);
    for partition_limit in [30, 95, 100] {
        for method in [2, 4, 6] {
            let config = Config {
                partition_limit,
                ..config(80., method)
            };
            check(&config, &yuva);
        }
    }
}

#[test]
fn passes_and_targets() {
    let yuva = yuv(MIXED, 80, 60);
    for method in [0, 2, 3, 4, 6] {
        for low_memory in [false, true] {
            for pass in [1, 3, 6] {
                for (target_size, target_psnr) in [(0, 0.), (1500, 0.), (0, 36.)] {
                    let config = Config {
                        pass,
                        target_size,
                        target_psnr,
                        low_memory,
                        ..config(75., method)
                    };
                    check(&config, &yuva);
                }
            }
        }
    }
}

#[test]
fn quality_bounds_and_jpeg_size() {
    let yuva = yuv(MIXED, 100, 70);
    for method in [2, 4] {
        let limits = Config {
            pass: 4,
            target_size: 1000,
            qmin: 30,
            qmax: 60,
            ..config(90., method)
        };
        check(&limits, &yuva);
        for quality in [20., 75., 95.] {
            let config = Config {
                emulate_jpeg_size: true,
                ..config(quality, method)
            };
            check(&config, &yuva);
        }
    }
}

/// The noise has enough events for their counts to be halved.
#[test]
fn passes_over_a_larger_picture() {
    for (kind, quality) in [(MIXED, 30.), (MIXED, 95.), (1, 95.)] {
        let yuva = yuv(kind, 300, 200);
        for method in [0, 1, 2, 3, 5] {
            let config = Config {
                pass: 4,
                ..config(quality, method)
            };
            check(&config, &yuva);
        }
    }
}

/// Each pass sets the strengths of the filter again, and with a sharpness the first one
/// has other ones than the rest.
#[test]
fn passes_and_filters() {
    for (kind, width, height) in [(MIXED, 130, 90), (0, 90, 60), (3, 40, 40)] {
        let yuva = yuv(kind, width, height);
        for method in [0, 1, 2, 4] {
            for (filter_sharpness, autofilter) in [(0, true), (3, false), (7, false), (5, true)] {
                for (segments, quality) in [(4, 75.), (4, 97.), (1, 40.)] {
                    let config = Config {
                        pass: 3,
                        segments,
                        filter_sharpness,
                        autofilter,
                        ..config(quality, method)
                    };
                    check(&config, &yuva);
                }
            }
        }
    }
}

/// The payload of the first chunk with this tag.
fn chunk<'a>(file: &'a [u8], tag: &[u8; 4]) -> &'a [u8] {
    let mut rest = &file[12..];
    loop {
        let size = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
        if &rest[..4] == tag {
            return &rest[8..][..size];
        }
        rest = &rest[8 + size + (size & 1)..];
    }
}

/// Everything around the `ALPH` payload, which is taken from libwebp's file.
#[test]
fn transparent_pictures() {
    for (width, height) in [(1, 1), (37, 29), (64, 48)] {
        let mut yuva = yuv(MIXED, width, height);
        let mut rng = Rng::new(9);
        let alpha = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
        let alpha = alpha.map(|(x, y)| match (x / 12 + y / 10) % 3 {
            0 => 0,
            1 if rng.below(3) == 0 => 0,
            _ => 200,
        });
        yuva.a = Some(alpha.collect());
        for exact in [false, true] {
            let config = Config {
                exact,
                ..config(60., 4)
            };
            let expected =
                libwebp_oracle::encode(&to_libwebp(&config), width, height, Source::Yuva(&yuva))
                    .unwrap();
            let payload = chunk(&expected, b"ALPH").to_vec();
            let actual = encode_with(&config, &picture(&yuva), |_, _| Ok(payload)).unwrap();
            assert!(actual == expected, "{width}x{height}, exact: {exact}");
        }
    }
}

/// The whole file, with this crate's own `ALPH` payload.
#[test]
fn transparent_pictures_with_own_alpha() {
    for (width, height) in [(1, 1), (37, 29), (64, 48)] {
        let mut yuva = yuv(MIXED, width, height);
        let alpha = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
        yuva.a = Some(
            alpha
                .map(|(x, y)| {
                    if (x / 9 + y / 7) % 3 == 0 {
                        0
                    } else {
                        (x * 5 + y * 3) as u8
                    }
                })
                .collect(),
        );
        for alpha_filtering in [
            AlphaFiltering::None,
            AlphaFiltering::Fast,
            AlphaFiltering::Best,
        ] {
            for (alpha_quality, alpha_compression) in
                [(100, false), (60, false), (100, true), (60, true)]
            {
                let config = Config {
                    alpha_compression,
                    alpha_filtering,
                    alpha_quality,
                    ..config(60., 4)
                };
                check(&config, &yuva);
            }
        }
    }
}

/// Around the number of rows from which two threads analyse them.
#[test]
fn thread_split_of_few_rows() {
    for rows in 1..=7 {
        for method in [1, 4] {
            for height in [16 * rows - 15, 16 * rows] {
                check(&config(75., method), &yuv(MIXED, 90, height));
            }
        }
    }
}

#[test]
fn alpha_has_a_thread_only_when_asked() {
    let mut yuva = yuv(MIXED, 40, 40);
    yuva.a = Some(vec![9; 1600]);
    for thread_level in [false, true] {
        let config = Config {
            thread_level,
            ..config(75., 4)
        };
        let here = thread::current().id();
        let encode = |error| {
            encode_with(&config, &picture(&yuva), move |_, _| {
                assert_eq!(thread::current().id() != here, thread_level);
                error
            })
        };
        assert!(encode(Ok(vec![0; 1601])).is_ok());
        let error = Err(EncodeError::OutOfMemory);
        assert_eq!(encode(error.clone()), error);
    }
}

#[test]
fn opaque_alpha_is_dropped() {
    let mut yuva = yuv(0, 20, 20);
    yuva.a = Some(vec![255; 400]);
    check(&config(75., 4), &yuva);
}

#[test]
fn padded_rows_do_not_matter() {
    let yuva = yuv(MIXED, 35, 21);
    let packed = picture(&yuva);
    let widen = |plane: &[u8], stride: usize| {
        let rows = plane.chunks(stride);
        rows.flat_map(|row| row.iter().copied().chain([0xaa; 5]))
            .collect::<Vec<_>>()
    };
    let padded = Picture {
        y: widen(&packed.y, packed.y_stride),
        u: widen(&packed.u, packed.uv_stride),
        v: widen(&packed.v, packed.uv_stride),
        y_stride: packed.y_stride + 5,
        uv_stride: packed.uv_stride + 5,
        ..packed.clone()
    };
    let config = config(75., 4);
    assert_eq!(encode(&config, &padded), encode(&config, &packed));
}

#[test]
fn bad_input_is_refused() {
    let config = Config::default();
    let good = picture(&yuv(0, 20, 20));
    let bad = |change: fn(&mut Picture)| {
        let mut picture = good.clone();
        change(&mut picture);
        encode(&config, &picture)
    };
    assert_eq!(bad(|p| p.width = 0), Err(EncodeError::BadDimension));
    assert_eq!(bad(|p| p.height = 0), Err(EncodeError::BadDimension));
    assert_eq!(bad(|p| p.width = 16384), Err(EncodeError::BadDimension));
    assert_eq!(bad(|p| p.y_stride = 19), Err(EncodeError::BadDimension));
    assert_eq!(bad(|p| p.u.truncate(99)), Err(EncodeError::BadDimension));
    assert_eq!(
        bad(|p| p.use_argb = true),
        Err(EncodeError::InvalidConfiguration)
    );
    let config = Config {
        quality: 101.,
        ..config
    };
    assert_eq!(
        encode(&config, &good),
        Err(EncodeError::InvalidConfiguration)
    );
}
