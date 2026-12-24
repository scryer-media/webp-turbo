// Ported from libwebp 1.6.0 (4fa2191): src/enc/alpha_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the
// result is a buffer rather than part of the encoder, the caller chooses the
// thread, and the statistics are not collected; uncompressed values are only
// copied once; copies are not held while the last image is encoded.

//! Encoding the alpha plane of a lossy image, ported from libwebp's
//! `src/enc/alpha_enc.c` and the level quantisation in `src/utils/`.

mod filter;
mod quant_levels;

use std::borrow::Cow;

use self::{
    filter::estimate_best_filter,
    quant_levels::{histogram, quantize_levels},
};
use super::{AlphaFiltering, Config, EncodeError, Picture, picture::zeroed, vp8l};
use crate::dsp::picture::{
    alpha,
    filters::{self, FilterType},
};

/// `ALPHA_LOSSLESS_COMPRESSION`, in the lowest two bits of the header. Zero
/// is `ALPHA_NO_COMPRESSION`.
const LOSSLESS_COMPRESSION: u8 = 1;
/// `ALPHA_PREPROCESSED_LEVELS` in its place in the header.
const PREPROCESSED_LEVELS: u8 = 1 << 4;

/// Compresses the alpha values as a lossless image and appends it to `out`. The
/// values are gone, if they are owned, as soon as they are pixels.
fn encode_lossless(
    data: Cow<'_, [u8]>,
    width: usize,
    height: usize,
    effort_level: u8,
    use_quality_100: bool,
    out: &mut Vec<u8>,
) -> Result<(), EncodeError> {
    let mut picture = Picture::alloc_argb(width, height)?;
    let argb = &mut picture.argb;
    (alpha::kernels().dispatch_alpha_to_green)(&data, width, width, height, argb, width);
    drop(data);
    let config = Config {
        lossless: true,
        // The colours of transparent pixels must be kept: they are what is
        // being encoded.
        exact: true,
        method: effort_level,
        // A low quality by default, so that at the lower methods it stays
        // under the threshold of the costly backward references. Alpha of
        // quality 100 with the slowest method turns the cruncher on.
        quality: if use_quality_100 && effort_level == 6 {
            100.
        } else {
            8. * f32::from(effort_level)
        },
        ..Config::default()
    };
    vp8l::encode_stream(&config, Cow::Owned(picture), out)
}

/// The first byte of the payload, for uncompressed values.
fn header(filter: FilterType, reduce_levels: bool) -> u8 {
    let levels = if reduce_levels {
        PREPROCESSED_LEVELS
    } else {
        0
    };
    (filter as u8) << 2 | levels
}

/// The values with a filter applied.
fn apply_filter(
    filter: FilterType,
    data: Cow<'_, [u8]>,
    width: usize,
    height: usize,
) -> Result<Cow<'_, [u8]>, EncodeError> {
    if filter == FilterType::None {
        return Ok(data);
    }
    let mut filtered = zeroed(Some(data.len()))?;
    filters::kernels().filter(filter, &data, width, height, width, &mut filtered);
    Ok(Cow::Owned(filtered))
}

fn num_colors(data: &[u8]) -> usize {
    histogram(data).iter().filter(|&&count| count > 0).count()
}

/// `GetFilterMap`: whether to try each filter, by its stored number.
fn filter_map(
    alpha: &[u8],
    width: usize,
    height: usize,
    filtering: AlphaFiltering,
    effort_level: u8,
) -> [bool; 4] {
    const MIN_COLORS_FOR_FILTER_NONE: usize = 16;
    const MAX_COLORS_FOR_FILTER_NONE: usize = 192;
    match filtering {
        AlphaFiltering::None => [true, false, false, false],
        AlphaFiltering::Best => [true; 4],
        AlphaFiltering::Fast => {
            let num_colors = num_colors(alpha);
            // With few colours, no filter compresses better.
            let filter = if num_colors <= MIN_COLORS_FOR_FILTER_NONE {
                FilterType::None
            } else {
                estimate_best_filter(alpha, width, height)
            };
            // With many, it is worth trying as well.
            let mut map = [false; 4];
            map[0] = effort_level > 3 || num_colors > MAX_COLORS_FOR_FILTER_NONE;
            map[filter as usize] = true;
            map
        }
    }
}

/// `ApplyFiltersAndEncode`: the smallest payload of the filters to try, and
/// the first one of those of the same size.
///
/// The values are those that `alpha` returns. If they are a copy, it is not held
/// while the last of the images is encoded, and made again if need be.
fn apply_filters_and_encode<'a>(
    config: &Config,
    alpha: impl Fn() -> Result<Cow<'a, [u8]>, EncodeError>,
    width: usize,
    height: usize,
    reduce_levels: bool,
) -> Result<Vec<u8>, EncodeError> {
    let mut data = alpha()?;
    let map = filter_map(&data, width, height, config.alpha_filtering, config.method);
    // Values that compression makes larger are stored as they are.
    let raw_size = 1 + data.len();
    let mut best_size = usize::MAX;
    let mut best = Err(FilterType::None);
    let filters = FilterType::ALL.into_iter().zip(map);
    let mut filters = filters.filter(|&(_, tried)| tried).peekable();
    while let Some((filter, _)) = filters.next() {
        let source = if filters.peek().is_some() {
            Cow::Borrowed(&*data)
        } else {
            std::mem::take(&mut data)
        };
        let source = apply_filter(filter, source, width, height)?;
        let mut trial = vec![header(filter, reduce_levels) | LOSSLESS_COMPRESSION];
        let method = config.method;
        encode_lossless(source, width, height, method, !reduce_levels, &mut trial)?;
        let size = trial.len().min(raw_size);
        if size < best_size {
            best_size = size;
            best = if trial.len() <= raw_size {
                Ok(trial)
            } else {
                Err(filter)
            };
        }
    }
    let filter = match best {
        Ok(best) => return Ok(best),
        Err(filter) => filter,
    };
    let source = apply_filter(filter, alpha()?, width, height)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(raw_size)
        .map_err(|_| EncodeError::OutOfMemory)?;
    output.push(header(filter, reduce_levels));
    output.extend_from_slice(&source);
    Ok(output)
}

/// The equivalent of libwebp's `VP8EncStartAlpha` to `VP8EncFinishAlpha`:
/// returns the payload of the `ALPH` chunk for the picture's alpha plane,
/// honouring `alpha_compression`, `alpha_filtering` and `alpha_quality`.
/// The picture must have an alpha plane.
///
/// libwebp leaves the chunk out when no pixel is transparent, which is for the
/// caller to check with [`Picture::has_transparency`].
pub(crate) fn encode_alpha(config: &Config, picture: &Picture) -> Result<Vec<u8>, EncodeError> {
    picture.validate()?;
    let quality = usize::from(config.alpha_quality);
    if picture.use_argb || !picture.has_alpha_plane() || quality > 100 || config.method > 6 {
        return Err(EncodeError::InvalidConfiguration);
    }
    let (width, height) = (picture.width, picture.height);
    let reduce_levels = quality < 100;
    if !config.alpha_compression {
        // What follows the header has no filter: that makes no difference to
        // the size.
        return copy_alpha(
            picture,
            quality,
            Some(header(FilterType::None, reduce_levels)),
        );
    }
    let alpha = || {
        if !reduce_levels && picture.a_stride == width {
            return Ok(Cow::Borrowed(&picture.a[..width * height]));
        }
        copy_alpha(picture, quality, None).map(Cow::Owned)
    };
    apply_filters_and_encode(config, alpha, width, height, reduce_levels)
}

/// The alpha values, with as many levels as `quality` asks for, after the header
/// if there is one.
fn copy_alpha(
    picture: &Picture,
    quality: usize,
    header: Option<u8>,
) -> Result<Vec<u8>, EncodeError> {
    let (width, height) = (picture.width, picture.height);
    let header_size = usize::from(header.is_some());
    let size = width.checked_mul(height);
    let mut data = Vec::new();
    data.try_reserve_exact(size.map_or(usize::MAX, |size| size + header_size))
        .map_err(|_| EncodeError::OutOfMemory)?;
    data.extend(header);
    for row in picture.a.chunks(picture.a_stride).take(height) {
        data.extend_from_slice(&row[..width]);
    }
    if quality < 100 {
        // 16 levels are close to the original, so they are given to the
        // moderate quality of 70: 0..=70 is 2 to 16 levels, and 71..=99 the
        // rest up to 256.
        let levels = if quality <= 70 {
            2 + quality / 5
        } else {
            16 + (quality - 70) * 8
        };
        quantize_levels(&mut data[header_size..], levels);
    }
    Ok(data)
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::{Source, Yuva, encode};

    use super::*;
    use crate::dsp::picture::test_util::Random;

    /// Alpha planes of several kinds: noise, a slope, few levels, and shapes.
    fn planes(width: usize, height: usize) -> Vec<Vec<u8>> {
        let mut random = Random::new(13);
        let plane = |f: &mut dyn FnMut(usize, usize) -> u8| {
            (0..width * height)
                .map(|i| f(i % width, i / width))
                .collect::<Vec<u8>>()
        };
        let mut planes = vec![
            random.bytes(width * height),
            plane(&mut |x, y| (x * 5 + y * 3) as u8),
            plane(&mut |x, _| (x * 9) as u8),
            plane(&mut |x, y| ((x / 4 + y / 3) % 7 * 40) as u8),
            plane(&mut |x, y| if (x + y) % 11 < 5 { 255 } else { 0 }),
        ];
        // libwebp writes no chunk for an opaque plane.
        planes.iter_mut().for_each(|plane| plane[0] = 1);
        planes
    }

    /// The payload of the `ALPH` chunk of a file.
    fn alph_chunk(file: &[u8]) -> Option<&[u8]> {
        let mut rest = file.get(12..)?;
        while rest.len() >= 8 {
            let size = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
            if &rest[..4] == b"ALPH" {
                return rest.get(8..8 + size);
            }
            rest = rest.get(8 + size.next_multiple_of(2)..)?;
        }
        None
    }

    fn libwebp_alpha(config: &Config, width: usize, height: usize, alpha: &[u8]) -> Vec<u8> {
        let mut c = libwebp_oracle::config();
        c.method = config.method.into();
        c.alpha_compression = config.alpha_compression.into();
        c.alpha_filtering = config.alpha_filtering as i32;
        c.alpha_quality = config.alpha_quality.into();
        // Keep the colours, and with them the planes given here.
        c.exact = 1;
        let uv_len = width.div_ceil(2) * height.div_ceil(2);
        let yuva = Yuva {
            width: width as u32,
            height: height as u32,
            y: vec![128; width * height],
            u: vec![128; uv_len],
            v: vec![128; uv_len],
            a: Some(alpha.to_vec()),
        };
        let file = encode(&c, width as u32, height as u32, Source::Yuva(&yuva)).unwrap();
        alph_chunk(&file).unwrap().to_vec()
    }

    fn picture(width: usize, height: usize, alpha: &[u8]) -> Picture {
        let mut picture = Picture::alloc_yuva(width, height, true).unwrap();
        // Rows wider than the picture.
        picture.a_stride = width + 3;
        picture.a = alpha
            .chunks(width)
            .flat_map(|row| row.iter().copied().chain([7; 3]))
            .collect();
        picture
    }

    const SIZES: [(usize, usize); 5] = [(1, 1), (5, 3), (16, 16), (33, 20), (64, 47)];

    #[test]
    fn uncompressed_alpha_matches_libwebp() {
        for (width, height) in SIZES {
            for alpha in planes(width, height) {
                for alpha_quality in [0, 4, 35, 70, 71, 85, 99, 100] {
                    let config = Config {
                        alpha_compression: false,
                        alpha_quality,
                        ..Config::default()
                    };
                    let expected = libwebp_alpha(&config, width, height, &alpha);
                    let ours = encode_alpha(&config, &picture(width, height, &alpha)).unwrap();
                    assert!(
                        ours == expected,
                        "{width}x{height}, quality {alpha_quality}"
                    );
                }
            }
        }
    }

    /// At a low method and with few enough levels libwebp tries one filter,
    /// and says in the header which.
    #[test]
    fn the_filter_choice_matches_libwebp() {
        let mut checked = 0;
        for (width, height) in SIZES {
            for alpha in planes(width, height) {
                for filtering in [AlphaFiltering::None, AlphaFiltering::Fast] {
                    let config = Config {
                        method: 2,
                        alpha_filtering: filtering,
                        ..Config::default()
                    };
                    let map = filter_map(&alpha, width, height, filtering, config.method);
                    if map.iter().filter(|&&tried| tried).count() == 1 {
                        let header = libwebp_alpha(&config, width, height, &alpha)[0];
                        assert!(map[usize::from(header >> 2 & 3)], "{width}x{height}");
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 30);
    }

    #[test]
    fn compressed_alpha_matches_libwebp() {
        for (width, height) in SIZES {
            for alpha in planes(width, height) {
                for alpha_filtering in [
                    AlphaFiltering::None,
                    AlphaFiltering::Fast,
                    AlphaFiltering::Best,
                ] {
                    for (method, alpha_quality) in [(0, 100), (3, 60), (4, 100), (6, 100)] {
                        let config = Config {
                            method,
                            alpha_filtering,
                            alpha_quality,
                            ..Config::default()
                        };
                        let expected = libwebp_alpha(&config, width, height, &alpha);
                        let ours = encode_alpha(&config, &picture(width, height, &alpha)).unwrap();
                        assert!(
                            ours == expected,
                            "{width}x{height}, {alpha_filtering:?}, method {method}, \
                             quality {alpha_quality}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_picture_without_alpha_is_refused() {
        for picture in [
            Picture::alloc_yuva(4, 4, false).unwrap(),
            Picture::alloc_argb(4, 4).unwrap(),
        ] {
            assert_eq!(
                encode_alpha(&Config::default(), &picture),
                Err(EncodeError::InvalidConfiguration)
            );
        }
    }
}
