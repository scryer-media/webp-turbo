// Ported from libwebp 1.6.0 (4fa2191): src/enc/webp_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the file is returned instead
// of written through a callback; the caller's picture is never changed; a
// picture whose buffers are too short for its size is refused.

//! Encoding a picture in either form with any configuration.

use std::{borrow::Cow, thread};

use super::picture::YuvConversion;
use super::{Config, EncodeError, Picture, vp8, vp8l};
use crate::contraction::mul_add_f32;

/// The largest width and height: `WEBP_MAX_DIMENSION`.
const MAX_DIMENSION: usize = 16383;

/// `WebPEncode`: the complete WebP file of a picture. It is converted first
/// when it is not in the form the configuration needs.
pub(crate) fn encode(config: &Config, picture: &Picture) -> Result<Vec<u8>, EncodeError> {
    encode_cow(config, Cow::Borrowed(picture))
}

/// [`encode`] for a picture that is not needed afterwards, which spares a
/// copy when it has to change first.
pub(crate) fn encode_owned(config: &Config, picture: Picture) -> Result<Vec<u8>, EncodeError> {
    encode_cow(config, Cow::Owned(picture))
}

fn encode_cow(config: &Config, mut picture: Cow<'_, Picture>) -> Result<Vec<u8>, EncodeError> {
    config.validate()?;
    if !(1..=MAX_DIMENSION).contains(&picture.width)
        || !(1..=MAX_DIMENSION).contains(&picture.height)
    {
        return Err(EncodeError::BadDimension);
    }
    picture.validate()?;

    if config.lossless {
        if !picture.use_argb {
            picture = Cow::Owned(picture.yuva_as_argb()?);
        }
        // This takes transparent pixels to be zero unless `exact` is set.
        vp8l::encode(config, picture)
    } else {
        if picture.use_argb {
            picture.to_mut().argb_to_yuva(config.yuv_conversion())?;
        }
        // This cleans up transparent areas unless `exact` is set.
        vp8::encode_cow(config, picture)
    }
}

/// Whether an encode may use a second thread. WebAssembly has none to give.
pub(super) fn uses_threads(config: &Config) -> bool {
    config.thread_level && !cfg!(target_family = "wasm")
}

/// Runs `side` on a second thread and `main` on this one, and returns when
/// both have ended: libwebp's `Launch`, `Execute` and `Sync` of its workers.
///
/// An error of `main` comes before one of `side`. A thread that cannot be
/// started is out of memory, as in libwebp, and so is one that panicked.
pub(super) fn in_parallel<S: Send, M>(
    side: impl FnOnce() -> Result<S, EncodeError> + Send,
    main: impl FnOnce() -> Result<M, EncodeError>,
) -> Result<(S, M), EncodeError> {
    thread::scope(|scope| {
        let side = thread::Builder::new()
            .spawn_scoped(scope, side)
            .map_err(|_| EncodeError::OutOfMemory)?;
        let main = main();
        let side = side.join().unwrap_or(Err(EncodeError::OutOfMemory));
        let main = main?;
        Ok((side?, main))
    })
}

impl Config {
    /// How a lossy encode with this configuration converts RGB to YUV.
    pub(crate) fn yuv_conversion(&self) -> YuvConversion {
        if self.use_sharp_yuv || self.preprocessing & 4 != 0 {
            YuvConversion::Sharp
        } else if self.preprocessing & 2 != 0 {
            let x = self.quality / 100.0;
            let x2 = x * x;
            // Slowly decreasing from max dithering at low quality (q->0)
            // to 0.5 dithering amplitude at high quality (q->100)
            YuvConversion::Dithered(mul_add_f32((0.5 - 1.0) * x2, x2, 1.0))
        } else {
            YuvConversion::Plain
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use std::ops::RangeInclusive;

    use libwebp_oracle::{Source, Yuva, mux::encode_argb, sys};

    use super::*;
    use crate::enc::picture::PixelLayout;
    use crate::enc::test_util::{Alpha, SIZES, rgb, rgba, to_libwebp};
    use crate::enc::{AlphaFiltering, FilterType, Preset};

    fn assert_same(ours: &[u8], theirs: &[u8], name: &str) {
        let first = ours.iter().zip(theirs).position(|(a, b)| a != b);
        assert!(
            ours == theirs,
            "{name}: {} bytes, not {}, differing first at {first:?}",
            ours.len(),
            theirs.len()
        );
    }

    /// Encodes the pixels with a second thread allowed and without, in this
    /// crate and in libwebp. All four files must be the same.
    fn check_threads(
        config: &Config,
        size: (u32, u32),
        pixels: &[u8],
        layout: PixelLayout,
        name: &str,
    ) {
        let [single, threaded] = [false, true].map(|thread_level| {
            let config = Config {
                thread_level,
                ..config.clone()
            };
            let name = format!("{name}, threads {thread_level}");
            check(&config, size, pixels, layout, &name)
        });
        assert!(single == threaded, "{name} {size:?}: threads change it");
    }

    /// Encodes the pixels as `cwebp` would without conversion settings, and
    /// again from ARGB, where those settings apply.
    fn check(
        config: &Config,
        size: (u32, u32),
        pixels: &[u8],
        layout: PixelLayout,
        name: &str,
    ) -> [Vec<u8>; 2] {
        let (width, height) = size;
        let (w, h) = (width as usize, height as usize);
        let name = format!("{name} {width}x{height} {layout:?}");
        let theirs = to_libwebp(config);
        let import = |use_argb| {
            let stride = w * layout.step();
            Picture::import(w, h, pixels, stride, layout, use_argb).unwrap()
        };

        let source = match layout {
            PixelLayout::Rgb => Source::Rgb(pixels),
            _ => Source::Rgba(pixels),
        };
        let expected = libwebp_oracle::encode(&theirs, width, height, source).unwrap();
        let picture = import(config.lossless);
        let from_import = encode(config, &picture).unwrap();
        assert_same(&from_import, &expected, &name);

        let picture = import(true);
        let expected = encode_argb(&theirs, width, height, &picture.argb).unwrap();
        let before = picture.clone();
        let ours = encode(config, &picture).unwrap();
        assert_same(&ours, &expected, &format!("{name} from ARGB"));
        assert_eq!(picture, before, "{name}: the picture changed");
        let owned = encode_owned(config, picture).unwrap();
        assert_same(&owned, &expected, &format!("{name} from owned ARGB"));
        [from_import, owned]
    }

    /// Every size, opaque, as RGB and as RGBA.
    fn check_opaque(config: &Config, name: &str) {
        for size in SIZES {
            check(config, size, &rgb(size), PixelLayout::Rgb, name);
            let pixels = rgba(size, Alpha::Opaque);
            check(config, size, &pixels, PixelLayout::Rgba, name);
        }
    }

    /// Every size, with every kind of transparency.
    fn check_transparent(config: &Config, name: &str) {
        for size in SIZES {
            for alpha in [Alpha::Translucent, Alpha::Holes] {
                let name = format!("{name} {alpha:?}");
                check(config, size, &rgba(size, alpha), PixelLayout::Rgba, &name);
            }
        }
    }

    /// Lossy, with alpha stored as it is.
    fn raw_alpha() -> Config {
        Config {
            alpha_compression: false,
            ..Config::default()
        }
    }

    const PRESETS: [Preset; 6] = [
        Preset::Default,
        Preset::Picture,
        Preset::Photo,
        Preset::Drawing,
        Preset::Icon,
        Preset::Text,
    ];

    #[test]
    fn lossy_presets_match_libwebp() {
        for preset in PRESETS {
            for quality in [10.0, 75.0, 100.0] {
                let config = Config::preset(preset, quality).unwrap();
                check_opaque(&config, &format!("{preset:?} at {quality}"));
            }
            let config = Config {
                alpha_compression: false,
                ..Config::preset(preset, 75.0).unwrap()
            };
            check_transparent(&config, &format!("{preset:?}"));
        }
    }

    #[test]
    fn conversion_settings_match_libwebp() {
        for quality in [20.0, 90.0] {
            for preprocessing in 0..=7 {
                let config = Config {
                    quality,
                    preprocessing,
                    ..raw_alpha()
                };
                let name = format!("preprocessing {preprocessing} at {quality}");
                check_opaque(&config, &name);
                check_transparent(&config, &name);
            }
            let config = Config {
                quality,
                use_sharp_yuv: true,
                ..raw_alpha()
            };
            check_opaque(&config, "sharp");
            check_transparent(&config, "sharp");
        }
    }

    /// Qualities at which the dithering strength depends on how often
    /// `1 + (0.5 - 1) * x2 * x2` is rounded. The picture is large enough for
    /// one step of the strength to change the file.
    #[test]
    fn dithering_strength_is_rounded_as_in_libwebp() {
        const SIDE: usize = 256;
        let argb: Vec<u32> = (0..SIDE * SIDE)
            .map(|i| {
                let (x, y) = ((i % SIDE) as u32, (i / SIDE) as u32);
                0xff00_0000 | x << 16 | y << 8 | ((x + y) % 256)
            })
            .collect();
        let picture = Picture {
            use_argb: true,
            width: SIDE,
            height: SIDE,
            argb,
            argb_stride: SIDE,
            ..Picture::default()
        };
        for quality in [
            50.00001, 62.070602, 63.643253, 70.710686, 82.045456, 84.089645, 84.73904, 86.30026,
            86.901695, 90.00515, 90.27183, 90.53617, 91.57104, 93.060486, 99.804115,
        ] {
            let config = Config {
                quality,
                method: 0,
                preprocessing: 2,
                ..Config::default()
            };
            let side = SIDE as u32;
            let expected = encode_argb(&to_libwebp(&config), side, side, &picture.argb).unwrap();
            let ours = encode(&config, &picture).unwrap();
            assert_same(&ours, &expected, &format!("quality {quality}"));
        }
    }

    #[test]
    fn raw_alpha_matches_libwebp() {
        for exact in [false, true] {
            for alpha_filtering in [
                AlphaFiltering::None,
                AlphaFiltering::Fast,
                AlphaFiltering::Best,
            ] {
                for alpha_quality in [30, 100] {
                    let config = Config {
                        exact,
                        alpha_filtering,
                        alpha_quality,
                        ..raw_alpha()
                    };
                    let name = format!("exact {exact} {alpha_filtering:?} {alpha_quality}");
                    check_transparent(&config, &name);
                }
            }
        }
    }

    #[test]
    fn other_lossy_settings_match_libwebp() {
        let edits: [fn(&mut Config); 8] = [
            |c| c.method = 0,
            |c| c.method = 6,
            |c| (c.target_size, c.pass) = (900, 6),
            |c| (c.target_psnr, c.pass) = (38.0, 6),
            |c| (c.filter_type, c.autofilter) = (FilterType::Simple, true),
            |c| (c.partitions, c.low_memory) = (3, true),
            |c| c.emulate_jpeg_size = true,
            // Accepted, and without effect on the file.
            |c| c.show_compressed = true,
        ];
        for (index, edit) in edits.iter().enumerate() {
            let mut config = Config::default();
            edit(&mut config);
            check_opaque(&config, &format!("edit {index}"));
        }
    }

    #[test]
    fn compressed_alpha_matches_libwebp() {
        for exact in [false, true] {
            for alpha_filtering in [
                AlphaFiltering::None,
                AlphaFiltering::Fast,
                AlphaFiltering::Best,
            ] {
                for (method, alpha_quality) in [(0, 100), (4, 100), (4, 30), (6, 100)] {
                    let config = Config {
                        exact,
                        alpha_filtering,
                        method,
                        alpha_quality,
                        ..Config::default()
                    };
                    let name = format!(
                        "exact {exact} {alpha_filtering:?} {alpha_quality} method {method}"
                    );
                    check_transparent(&config, &name);
                }
            }
        }
    }

    /// The levels with one setting of `exact` and `near_lossless`.
    fn check_lossless(levels: RangeInclusive<u8>, exact: bool, near_lossless: u8) {
        for level in levels {
            let mut config = Config {
                exact,
                near_lossless,
                ..Config::default()
            };
            config.lossless_preset(level).unwrap();
            let name = format!("level {level} exact {exact} near {near_lossless}");
            check_opaque(&config, &name);
            check_transparent(&config, &name);
        }
    }

    // Level 9 takes the longest by far, so it has tests of its own that can
    // run at the same time.

    #[test]
    fn lossless_matches_libwebp() {
        check_lossless(0..=8, false, 100);
    }

    #[test]
    fn lossless_exact_matches_libwebp() {
        check_lossless(0..=8, true, 100);
    }

    #[test]
    fn near_lossless_matches_libwebp() {
        check_lossless(0..=8, false, 60);
    }

    #[test]
    fn lossless_level_9_matches_libwebp() {
        check_lossless(9..=9, false, 100);
    }

    #[test]
    fn lossless_level_9_exact_matches_libwebp() {
        check_lossless(9..=9, true, 100);
    }

    #[test]
    fn near_lossless_level_9_matches_libwebp() {
        check_lossless(9..=9, false, 60);
    }

    #[test]
    fn lossless_from_planes_matches_libwebp() {
        let config = Config {
            lossless: true,
            ..Config::default()
        };
        for size in SIZES {
            for alpha in [Alpha::Opaque, Alpha::Holes] {
                let (width, height) = size;
                let (w, h) = (width as usize, height as usize);
                let pixels = rgba(size, alpha);
                let layout = PixelLayout::Rgba;
                let picture = Picture::import(w, h, &pixels, 4 * w, layout, false).unwrap();
                let planes = Yuva {
                    width,
                    height,
                    y: picture.y.clone(),
                    u: picture.u.clone(),
                    v: picture.v.clone(),
                    a: picture.has_alpha_plane().then(|| picture.a.clone()),
                };
                let source = Source::Yuva(&planes);
                let theirs = to_libwebp(&config);
                let expected = libwebp_oracle::encode(&theirs, width, height, source).unwrap();
                let name = format!("{width}x{height} {alpha:?}");
                assert_same(&encode(&config, &picture).unwrap(), &expected, &name);
            }
        }
    }

    #[test]
    fn refusals_match_libwebp() {
        type Code = sys::WebPEncodingError;
        let bad_quality = Config {
            quality: 101.0,
            ..Config::default()
        };
        let lossy = Config::default();
        let lossless = Config {
            lossless: true,
            ..Config::default()
        };
        for (config, width, height, error, code) in [
            (
                &bad_quality,
                1,
                16384,
                EncodeError::InvalidConfiguration,
                Code::VP8_ENC_ERROR_INVALID_CONFIGURATION,
            ),
            (
                &lossy,
                16384,
                1,
                EncodeError::BadDimension,
                Code::VP8_ENC_ERROR_BAD_DIMENSION,
            ),
            (
                &lossy,
                1,
                16384,
                EncodeError::BadDimension,
                Code::VP8_ENC_ERROR_BAD_DIMENSION,
            ),
            (
                &lossless,
                16384,
                1,
                EncodeError::BadDimension,
                Code::VP8_ENC_ERROR_BAD_DIMENSION,
            ),
        ] {
            let picture = Picture::alloc_argb(width, height).unwrap();
            assert_eq!(encode(config, &picture), Err(error));
            let theirs = to_libwebp(config);
            let theirs = encode_argb(&theirs, width as u32, height as u32, &picture.argb);
            assert_eq!(theirs, Err(code));
        }
        // libwebp cannot be asked for these.
        let empty = Picture::default();
        assert_eq!(encode(&lossy, &empty), Err(EncodeError::BadDimension));
        let mut short = Picture::alloc_argb(4, 4).unwrap();
        short.argb.pop();
        let error = Err(EncodeError::InvalidConfiguration);
        assert_eq!(encode(&lossy, &short), error);
    }

    #[test]
    fn parallel_work_runs_on_two_threads_and_keeps_errors() {
        let here = thread::current().id();
        let id = || Ok(thread::current().id());
        let (side, main) = in_parallel(id, id).unwrap();
        assert_eq!(main, here);
        assert_ne!(side, here);

        let ok = || Ok(());
        let too_big = || Err::<(), _>(EncodeError::FileTooBig);
        let overflow = || Err::<(), _>(EncodeError::PartitionOverflow);
        assert_eq!(in_parallel(too_big, ok), Err(EncodeError::FileTooBig));
        assert_eq!(in_parallel(ok, too_big), Err(EncodeError::FileTooBig));
        let error = Err(EncodeError::PartitionOverflow);
        assert_eq!(in_parallel(too_big, overflow), error);
        let panicking = || -> Result<(), EncodeError> { panic!("on purpose") };
        assert_eq!(in_parallel(panicking, ok), Err(EncodeError::OutOfMemory));
    }

    #[test]
    fn the_longest_sides_match_libwebp() {
        for size in [(16383, 1), (1, 16383)] {
            let config = Config::default();
            check_threads(&config, size, &rgb(size), PixelLayout::Rgb, "longest");
        }
    }

    /// The work a second thread takes: half of the lossy analysis, the alpha
    /// plane, and half of the lossless configurations, which are several with
    /// method 6 at quality 100 and with method 5 for few colours.
    #[test]
    fn threads_do_not_change_the_file() {
        let lossy = [0, 4].map(|method| Config {
            method,
            ..Config::default()
        });
        for config in &lossy {
            for size in SIZES {
                let name = format!("lossy method {}", config.method);
                check_threads(config, size, &rgb(size), PixelLayout::Rgb, &name);
            }
        }
        let lossless = [8, 9].map(|level| {
            let mut config = Config::default();
            config.lossless_preset(level).unwrap();
            config
        });
        for config in lossy.iter().chain(&lossless) {
            for size in [(1, 1), (15, 17), (25, 49)] {
                let name = format!("lossless {} method {}", config.lossless, config.method);
                let pixels = rgba(size, Alpha::Holes);
                check_threads(config, size, &pixels, PixelLayout::Rgba, &name);
            }
        }
    }
}
