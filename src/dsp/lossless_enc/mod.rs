// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_enc.c,
// src/dsp/lossless.h, src/dsp/lossless_common.h
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the global function pointers
// are one table chosen on first use; the kernels take slices; the combined
// entropy is in parts, which leaves the caller to keep what is the same for
// several histograms.

//! Encoder kernels for lossless images: the forward transforms, entropy and
//! histogram cost estimation. Ported from libwebp's `src/dsp/lossless_enc*.c`.

use std::sync::OnceLock;

use super::cpu::{self, CpuFeatures};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2_more;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon_more;
mod portable;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod run_counter;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse2;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse2_more;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse41;
mod tables;
#[cfg(test)]
#[cfg_attr(target_family = "wasm", allow(dead_code, unused_imports))]
mod tests;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

pub(crate) use portable::{bits_entropy_unrefined, predict};

/// An opaque black pixel.
pub(crate) const ARGB_BLACK: u32 = 0xFF00_0000;

/// The number of fractional bits of logarithms and entropies.
pub(crate) const LOG_2_PRECISION_BITS: u32 = 23;

/// A `nonzero_code` that says a histogram has no or several symbols.
pub(crate) const NON_TRIVIAL_SYM: u32 = 0xFFFF;

const LOG_LOOKUP_IDX_MAX: u32 = 256;
const PREFIX_LOOKUP_IDX_MAX: u32 = 512;

/// The multipliers of the cross-colour transform for one tile, each a signed
/// 3.5-bit fixed-point number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Multipliers {
    pub(crate) green_to_red: u8,
    pub(crate) green_to_blue: u8,
    pub(crate) red_to_blue: u8,
}

/// Counts of runs of equal values in a histogram.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Streaks {
    /// Runs longer than three, of zeros and of other values.
    pub(crate) counts: [i32; 2],
    /// Values in runs of up to three and in longer ones, for zeros and for
    /// other values.
    pub(crate) streaks: [[i32; 2]; 2],
}

/// The entropy of a histogram and what is needed to refine it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BitEntropy {
    pub(crate) entropy: u64,
    /// The sum of the population.
    pub(crate) sum: u32,
    /// The number of values that are not zero.
    pub(crate) nonzeros: i32,
    pub(crate) max_val: u32,
    /// The index of the last value that is not zero.
    pub(crate) nonzero_code: u32,
}

impl Default for BitEntropy {
    fn default() -> BitEntropy {
        BitEntropy {
            entropy: 0,
            sum: 0,
            nonzeros: 0,
            max_val: 0,
            nonzero_code: NON_TRIVIAL_SYM,
        }
    }
}

/// Subtracts one of the 14 predictions from a run of pixels.
///
/// The first slice is the current row from one pixel before the run to its
/// end; the second is the row above from one pixel before the run to one pixel
/// past it. The predictors 0 and 1 do not read the row above, which may then
/// be empty. The run is as long as the output.
pub(crate) type PredictorSub = fn(&[u32], &[u32], &mut [u32]);

/// Adds to a histogram the blue values that a pair of multipliers would give
/// a tile. The arguments are the pixels, their stride, the tile's width and
/// height, green to blue, red to blue, and the histogram.
pub(crate) type CollectColorBlue = fn(&[u32], usize, usize, usize, i32, i32, &mut [u32; 256]);

/// Adds to a histogram the red values that a multiplier would give a tile.
pub(crate) type CollectColorRed = fn(&[u32], usize, usize, usize, i32, &mut [u32; 256]);

/// The kernels, one implementation of each.
#[derive(Clone, Copy)]
pub(crate) struct LosslessEncDsp {
    /// Subtracts green from red and blue in every pixel.
    pub(crate) subtract_green: fn(&mut [u32]),
    /// Applies the cross-colour transform.
    pub(crate) transform_color: fn(&Multipliers, &mut [u32]),
    pub(crate) collect_color_blue: CollectColorBlue,
    pub(crate) collect_color_red: CollectColorRed,
    /// The number of extra bits the prefix codes of a length or distance
    /// histogram need. The histogram has a multiple of eight entries.
    pub(crate) extra_cost: fn(&[u32]) -> u32,
    /// What a histogram X adds to the sums of `v * log2(v)` that make up the
    /// entropy of X and of X + Y: the sum over X of its own terms and of the
    /// change of those of Y. The arguments are X, Y and the terms of Y.
    pub(crate) added_slog2: fn(&[u32; 256], &[u32; 256], &[u64; 256]) -> u64,
    pub(crate) shannon_entropy: fn(&[u32]) -> u64,
    pub(crate) get_entropy_unrefined: fn(&[u32], &mut BitEntropy, &mut Streaks),
    pub(crate) get_combined_entropy_unrefined: fn(&[u32], &[u32], &mut BitEntropy, &mut Streaks),
    /// The runs alone that the one above counts.
    #[allow(dead_code, reason = "called directly where all CPUs have a good one")]
    pub(crate) combined_streaks: fn(&[u32], &[u32]) -> Streaks,
    /// The sum of two histograms.
    pub(crate) add_vector: fn(&[u32], &[u32], &mut [u32]),
    /// Adds a histogram to another.
    pub(crate) add_vector_eq: fn(&[u32], &mut [u32]),
    /// The length of the common prefix of two slices of the same length.
    pub(crate) vector_mismatch: fn(&[u32], &[u32]) -> usize,
    /// The candidate for a match whose tag is the most like a tag, as
    /// [`portable::closest_tag`] tells. The arguments are the tags of the
    /// candidates, their positions, the tag, and the lowest position to accept.
    #[allow(dead_code, reason = "called directly where all CPUs have a good one")]
    pub(crate) closest_tag: fn(&[u32], &[u32], u32, u32) -> u32,
    /// The index of the last of some tags that differs from a tag by no more
    /// than a limit, as [`portable::find_last_tag`] tells.
    #[allow(dead_code, reason = "called directly where all CPUs have a good one")]
    pub(crate) find_last_tag: fn(&[u32], u32, u32) -> Option<usize>,
    /// Packs `1 << xbits` palette indices into each output pixel.
    pub(crate) bundle_color_map: fn(&[u8], u32, &mut [u32]),
    /// The predictors 0 to 13, and two sentinels.
    pub(crate) predictors_sub: [PredictorSub; 16],
}

impl LosslessEncDsp {
    /// The fastest kernels for these features, which the running CPU has.
    fn select(features: CpuFeatures) -> LosslessEncDsp {
        #[allow(unused_mut)]
        let mut dsp = portable::DSP;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if features.sse2 {
                // SAFETY: the CPU has SSE2.
                unsafe {
                    sse2::init(&mut dsp);
                    sse2_more::init(&mut dsp);
                }
            }
            if features.sse41 {
                // SAFETY: the CPU has SSE4.1.
                unsafe { sse41::init(&mut dsp) }
            }
            if features.popcnt {
                // SAFETY: the CPU has SSE2 and POPCNT.
                unsafe { sse2_more::init_popcnt(&mut dsp) }
            }
            if features.avx2 {
                // SAFETY: the CPU has AVX2 and POPCNT.
                unsafe {
                    avx2::init(&mut dsp);
                    avx2_more::init(&mut dsp);
                }
            }
            if features.avx512 {
                // SAFETY: the CPU has AVX-512 F, BW, DQ and VL.
                unsafe { avx512::init(&mut dsp) }
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if features.neon {
            // SAFETY: the CPU has NEON.
            unsafe {
                neon::init(&mut dsp);
                neon_more::init(&mut dsp);
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if features.simd128 {
            // SAFETY: the kernels are compiled for `simd128` here, which the
            // engine had to have to accept the module.
            unsafe {
                sse2::init(&mut dsp);
                sse2_more::init(&mut dsp);
                sse41::init(&mut dsp);
            }
            wasm::init(&mut dsp);
        }
        let _ = features;
        dsp
    }
}

/// The kernels for the running CPU.
pub(crate) fn dsp() -> &'static LosslessEncDsp {
    static DSP: OnceLock<LosslessEncDsp> = OnceLock::new();
    DSP.get_or_init(|| LosslessEncDsp::select(cpu::features()))
}

/// The length of the common prefix of two slices, which have the same length.
///
/// Most are short, so the first pixels are compared here and only what is
/// left goes to the kernel.
#[inline]
pub(crate) fn vector_mismatch(array1: &[u32], array2: &[u32]) -> usize {
    let (Some((first1, rest1)), Some((first2, rest2))) = (
        array1.split_first_chunk::<4>(),
        array2.split_first_chunk::<4>(),
    ) else {
        let pairs = array1.iter().zip(array2);
        return pairs.take_while(|(a, b)| a == b).count();
    };
    // The bits in which two pixels differ from two others.
    let different = |i: usize| {
        let pair = |pixels: &[u32; 4]| u64::from(pixels[i]) | u64::from(pixels[i + 1]) << 32;
        pair(first1) ^ pair(first2)
    };
    if different(0) != 0 {
        return (different(0).trailing_zeros() / 32) as usize;
    }
    if different(2) != 0 {
        return 2 + (different(2).trailing_zeros() / 32) as usize;
    }
    4 + rest_mismatch(rest1, rest2)
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
pub(crate) use neon_more::{closest_tag, combined_streaks, find_last_tag, prefetch, same_tags};

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "avx2"
))]
pub(crate) use avx2_more::{closest_tag, combined_streaks, find_last_tag};

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
))]
pub(crate) use sse2_more::{prefetch, same_tags};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use {
    portable::prefetch,
    sse2_more::{combined_streaks, find_last_tag, same_tags},
    wasm::closest_tag,
};

/// The compiler makes good vector code of the portable kernels for the others.
#[cfg(not(any(
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
    ),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub(crate) use portable::{closest_tag, combined_streaks, find_last_tag, prefetch, same_tags};

/// The number of tags that are searched with SSE2 before a kernel is looked up:
/// wider vectors have little to gain on so few.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2",
    not(target_feature = "avx2")
))]
const FEW_TAGS: usize = 16;

/// As [`portable::closest_tag`].
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2",
    not(target_feature = "avx2")
))]
#[inline]
pub(crate) fn closest_tag(tags: &[u32], positions: &[u32], tag: u32, min_position: u32) -> u32 {
    if tags.len() <= FEW_TAGS {
        sse2_more::closest_tag(tags, positions, tag, min_position)
    } else {
        (dsp().closest_tag)(tags, positions, tag, min_position)
    }
}

/// As [`portable::find_last_tag`].
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2",
    not(target_feature = "avx2")
))]
#[inline]
pub(crate) fn find_last_tag(tags: &[u32], tag: u32, limit: u32) -> Option<usize> {
    let (rest, last) = tags.split_at(tags.len().saturating_sub(FEW_TAGS));
    if let Some(index) = sse2_more::find_last_tag(last, tag, limit) {
        Some(rest.len() + index)
    } else if rest.is_empty() {
        None
    } else {
        (dsp().find_last_tag)(rest, tag, limit)
    }
}

/// As [`portable::combined_streaks`].
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2",
    not(target_feature = "avx2")
))]
#[inline]
pub(crate) fn combined_streaks(x: &[u32], y: &[u32]) -> Streaks {
    (dsp().combined_streaks)(x, y)
}

/// Where every CPU has a good kernel, there is nothing to look up.
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
use neon_more::vector_mismatch as rest_mismatch;

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "avx2"
))]
use avx2::vector_mismatch as rest_mismatch;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use wasm::vector_mismatch as rest_mismatch;

/// The same with some more pixels compared before the kernel is looked up.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2",
    not(target_feature = "avx2")
))]
#[inline]
fn rest_mismatch(array1: &[u32], array2: &[u32]) -> usize {
    const START: usize = sse2_more::SHORT;
    sse2_more::short_mismatch(array1, array2)
        .unwrap_or_else(|| START + (dsp().vector_mismatch)(&array1[START..], &array2[START..]))
}

#[cfg(not(any(
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
    ),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
fn rest_mismatch(array1: &[u32], array2: &[u32]) -> usize {
    (dsp().vector_mismatch)(array1, array2)
}

/// The number of tiles of `1 << sampling_bits` that cover `size`.
#[inline]
pub(crate) fn sub_sample_size(size: usize, sampling_bits: u32) -> usize {
    (size + (1 << sampling_bits) - 1) >> sampling_bits
}

/// The number of bits a near-lossless quality may shave off, 0 to 5.
#[inline]
pub(crate) fn near_lossless_bits(near_lossless_quality: u8) -> u32 {
    5 - u32::from(near_lossless_quality.min(100)) / 20
}

/// The position of the highest bit set. `n` is not zero.
#[inline]
pub(crate) fn bits_log2_floor(n: u32) -> u32 {
    31 ^ n.leading_zeros()
}

/// `log2(v)` in fixed point.
#[inline]
pub(crate) fn fast_log2(v: u32) -> u32 {
    if v < LOG_LOOKUP_IDX_MAX {
        tables::LOG2_TABLE[v as usize]
    } else {
        portable::fast_log2_slow(v)
    }
}

/// `v * log2(v)` in fixed point.
#[inline]
pub(crate) fn fast_slog2(v: u32) -> u64 {
    if v < LOG_LOOKUP_IDX_MAX {
        tables::SLOG2_TABLE[v as usize]
    } else {
        portable::fast_slog2_slow(v)
    }
}

/// Whether [`combined_streaks`] takes much less time than the kernel that finds
/// the entropy as well.
pub(crate) const HAS_FAST_STREAKS: bool = cfg!(any(
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
    ),
    all(target_arch = "wasm32", target_feature = "simd128")
));

/// `v * log2(v)` in fixed point, less up to `v / 2^14`.
#[inline]
pub(crate) fn approximate_slog2(v: u32) -> u64 {
    // As in `fast_slog2_slow`, whatever the size.
    let shift = 24u32.saturating_sub(v.leading_zeros());
    let log2 = tables::LOG2_TABLE[(v >> shift) as usize % 256] + (shift << LOG_2_PRECISION_BITS);
    let rest = v & ((1 << shift) - 1);
    u64::from(v) * u64::from(log2) + portable::LOG_2_RECIPROCAL_FIXED * u64::from(rest)
}

/// `v / (1 << shift)`, rounded.
#[inline]
pub(crate) fn right_shift_round(v: u64, shift: u32) -> u64 {
    v.wrapping_add((1 << shift) >> 1) >> shift
}

/// `a / b`, rounded.
#[inline]
pub(crate) fn div_round(a: i64, b: i64) -> i64 {
    if (a < 0) == (b < 0) {
        a.wrapping_add(b / 2) / b
    } else {
        a.wrapping_sub(b / 2) / b
    }
}

/// The prefix code of a length or distance and its number of extra bits.
#[inline]
pub(crate) fn prefix_encode_bits(distance: u32) -> (u32, u32) {
    if distance < PREFIX_LOOKUP_IDX_MAX {
        let (code, extra_bits) = tables::PREFIX_ENCODE_CODE[distance as usize];
        (u32::from(code), u32::from(extra_bits))
    } else {
        let distance = distance - 1;
        let highest_bit = bits_log2_floor(distance);
        let second_highest_bit = (distance >> (highest_bit - 1)) & 1;
        (2 * highest_bit + second_highest_bit, highest_bit - 1)
    }
}

/// The prefix code of a length or distance, its number of extra bits, and
/// their value.
#[inline]
pub(crate) fn prefix_encode(distance: u32) -> (u32, u32, u32) {
    let (code, extra_bits) = prefix_encode_bits(distance);
    let value = if distance < PREFIX_LOOKUP_IDX_MAX {
        u32::from(tables::PREFIX_ENCODE_EXTRA_BITS_VALUE[distance as usize])
    } else {
        (distance - 1) & ((1 << extra_bits) - 1)
    };
    (code, extra_bits, value)
}

/// The sum of two pixels, each component modulo 256.
#[inline]
pub(crate) fn add_pixels(a: u32, b: u32) -> u32 {
    let alpha_and_green = (a & 0xFF00_FF00).wrapping_add(b & 0xFF00_FF00);
    let red_and_blue = (a & 0x00FF_00FF).wrapping_add(b & 0x00FF_00FF);
    (alpha_and_green & 0xFF00_FF00) | (red_and_blue & 0x00FF_00FF)
}

/// The difference of two pixels, each component modulo 256.
#[inline]
pub(crate) fn sub_pixels(a: u32, b: u32) -> u32 {
    let alpha_and_green = 0x00FF_00FFu32
        .wrapping_add(a & 0xFF00_FF00)
        .wrapping_sub(b & 0xFF00_FF00);
    let red_and_blue = 0xFF00_FF00u32
        .wrapping_add(a & 0x00FF_00FF)
        .wrapping_sub(b & 0x00FF_00FF);
    (alpha_and_green & 0xFF00_FF00) | (red_and_blue & 0x00FF_00FF)
}
