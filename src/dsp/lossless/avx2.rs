// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_avx2.c.
//
// Copyright 2025 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust.

//! The kernels AVX2 improves on. Each does blocks of eight pixels and leaves
//! the rest of the row to the SSE version. Predictors 5 to 7 and 13 have no
//! wider form: averages round, so they cannot be accumulated in parallel.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::portable::ARGB_BLACK;
use super::sse2::cst;
use super::{Multipliers, sse2, sse41};

/// Eight pixels.
///
/// # Safety
///
/// `p[..8]` is readable.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load(p: *const u32) -> __m256i {
    // SAFETY: the caller vouches for the 32 bytes; the load takes any
    // alignment.
    unsafe { _mm256_loadu_si256(p.cast()) }
}

/// # Safety
///
/// `p[..8]` is writable.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store(p: *mut u32, v: __m256i) {
    // SAFETY: the caller vouches for the 32 bytes; the store takes any
    // alignment.
    unsafe { _mm256_storeu_si256(p.cast(), v) }
}

/// One pixel in the lowest lane, the others zero.
///
/// # Safety
///
/// `p` is readable.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load1(p: *const u32) -> __m256i {
    // SAFETY: the caller vouches for the pixel.
    _mm256_setr_epi32(unsafe { *p } as i32, 0, 0, 0, 0, 0, 0, 0)
}

/// The pixel in the lowest lane.
#[inline]
#[target_feature(enable = "avx2")]
fn low_pixel(v: __m256i) -> u32 {
    _mm256_cvtsi256_si32(v) as u32
}

/// Exchanges the two halves.
#[inline]
#[target_feature(enable = "avx2")]
fn swap_halves(v: __m256i) -> __m256i {
    _mm256_permute2x128_si256::<1>(v, v)
}

/// The average of each byte, rounded down.
#[inline]
#[target_feature(enable = "avx2")]
fn average2(a0: __m256i, a1: __m256i) -> __m256i {
    // (a + b) >> 1 = ((a + b + 1) >> 1) - ((a ^ b) & 1)
    let ones = _mm256_set1_epi8(1);
    let avg1 = _mm256_avg_epu8(a0, a1);
    let one = _mm256_and_si256(_mm256_xor_si256(a0, a1), ones);
    _mm256_sub_epi8(avg1, one)
}

/// Defines a `PredictorAdd` whose prediction does not depend on the pixels it
/// writes, from the eight predictions for the pixels at `$top`.
macro_rules! predictor_from_top {
    ($($(#[$doc:meta])* $name:ident: |$top:ident| $prediction:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// As for [`super::PredictorAdd`].
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn $name(
            input: *const u32,
            upper: *const u32,
            num_pixels: usize,
            out: *mut u32,
        ) {
            let mut i = 0;
            // SAFETY: a block is pixels `i..i + 8` with `i + 8 <= num_pixels`,
            // so it reads no further than `upper[-1..=num_pixels]` and
            // `input[..num_pixels]`, and writes inside `out[..num_pixels]`.
            // The SSE2 version, whose instructions AVX2 implies, gets the
            // ranges that are left.
            unsafe {
                while i + 8 <= num_pixels {
                    let src = load(input.add(i));
                    let $top = upper.add(i);
                    store(out.add(i), _mm256_add_epi8(src, $prediction));
                    i += 8;
                }
                sse2::$name(input.add(i), upper.add(i), num_pixels - i, out.add(i));
            }
        }
    )*};
}

predictor_from_top! {
    /// Predictor2: top.
    predictor_add2: |top| load(top);
    /// Predictor3: top-right.
    predictor_add3: |top| load(top.add(1));
    /// Predictor4: top-left.
    predictor_add4: |top| load(top.sub(1));
    /// Predictor8: average TL T.
    predictor_add8: |top| average2(load(top), load(top.sub(1)));
    /// Predictor9: average T TR.
    predictor_add9: |top| average2(load(top), load(top.add(1)));
}

/// Predictor0: opaque black.
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[target_feature(enable = "avx2")]
pub(super) unsafe fn predictor_add0(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    let black = _mm256_set1_epi32(ARGB_BLACK as i32);
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 8` with `i + 8 <= num_pixels`, inside
    // `input[..num_pixels]` and `out[..num_pixels]`. The SSE2 version, whose
    // instructions AVX2 implies, gets the ranges that are left.
    unsafe {
        while i + 8 <= num_pixels {
            store(out.add(i), _mm256_add_epi8(load(input.add(i)), black));
            i += 8;
        }
        sse2::predictor_add0(input.add(i), upper.add(i), num_pixels - i, out.add(i));
    }
}

/// Predictor1: left.
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[target_feature(enable = "avx2")]
pub(super) unsafe fn predictor_add1(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    let mut i = 0;
    // SAFETY: `out[-1]` is readable. A block is pixels `i..i + 8` with
    // `i + 8 <= num_pixels`, inside `input[..num_pixels]` and
    // `out[..num_pixels]`. The SSE2 version, whose instructions AVX2 implies,
    // gets the ranges that are left.
    unsafe {
        let mut prev = _mm256_set1_epi32(*out.sub(1) as i32);
        while i + 8 <= num_pixels {
            // h | g | f | e | d | c | b | a
            let src = load(input.add(i));
            // g | f | e | 0 | c | b | a | 0
            let shift0 = _mm256_slli_si256::<4>(src);
            // g + h | f + g | e + f | e | c + d | b + c | a + b | a
            let sum0 = _mm256_add_epi8(src, shift0);
            // e + f | e | 0 | 0 | a + b | a | 0 | 0
            let shift1 = _mm256_slli_si256::<8>(sum0);
            // e + f + g + h | e + f + g | e + f | e
            // | a + b + c + d | a + b + c | a + b | a
            let sum1 = _mm256_add_epi8(sum0, shift1);
            // Add a + b + c + d to the upper lane.
            let abcd = _mm256_extract_epi32::<3>(sum1);
            let sum2 = _mm256_add_epi8(sum1, _mm256_set_epi32(abcd, abcd, abcd, abcd, 0, 0, 0, 0));
            let res = _mm256_add_epi8(sum2, prev);
            store(out.add(i), res);
            // Replicate the last output on the eight lanes.
            prev = _mm256_permutevar8x32_epi32(res, _mm256_set1_epi32(7));
            i += 8;
        }
        sse2::predictor_add1(input.add(i), upper.add(i), num_pixels - i, out.add(i));
    }
}

/// Predictor10: average of (average of (L,TL), average of (T, TR)).
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[target_feature(enable = "avx2")]
pub(super) unsafe fn predictor_add10(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    let mut i = 0;
    // SAFETY: `out[-1]` is readable. A block is pixels `i..i + 8` with
    // `i + 8 <= num_pixels`, so it reads no further than
    // `upper[-1..=num_pixels]` and `input[..num_pixels]`, and writes inside
    // `out[..num_pixels]`. The SSE2 version, whose instructions AVX2 implies,
    // gets the ranges that are left.
    unsafe {
        let mut l = load1(out.sub(1));
        while i + 8 <= num_pixels {
            let src = load(input.add(i));
            let tl = load(upper.add(i).sub(1));
            let avg_ttr = average2(load(upper.add(i)), load(upper.add(i + 1)));
            let halves = [
                (src, tl, avg_ttr),
                (swap_halves(src), swap_halves(tl), swap_halves(avg_ttr)),
            ];
            for (half, (mut src, mut tl, mut avg_ttr)) in halves.into_iter().enumerate() {
                for j in 0..4 {
                    let avg = average2(avg_ttr, average2(l, tl));
                    l = _mm256_add_epi8(avg, src);
                    *out.add(i + 4 * half + j) = low_pixel(l);
                    // Shift the precomputed values for the next pixel.
                    avg_ttr = _mm256_srli_si256::<4>(avg_ttr);
                    tl = _mm256_srli_si256::<4>(tl);
                    src = _mm256_srli_si256::<4>(src);
                }
            }
            i += 8;
        }
        sse2::predictor_add10(input.add(i), upper.add(i), num_pixels - i, out.add(i));
    }
}

/// Predictor11: select.
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[target_feature(enable = "avx2")]
pub(super) unsafe fn predictor_add11(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    let mut i = 0;
    // SAFETY: as for `predictor_add10`.
    unsafe {
        let mut l = load1(out.sub(1));
        while i + 8 <= num_pixels {
            let t = load(upper.add(i));
            let tl = load(upper.add(i).sub(1));
            let src = load(input.add(i));
            // Any value will do in the upper 32 bits provided it is the same
            // on both sides, so that their sum of absolute differences is
            // zero. Here it is T.
            let s_lo = _mm256_sad_epu8(_mm256_unpacklo_epi32(t, t), _mm256_unpacklo_epi32(tl, t));
            let s_hi = _mm256_sad_epu8(_mm256_unpackhi_epi32(t, t), _mm256_unpackhi_epi32(tl, t));
            // pa = sum |T-TL|
            let pa = _mm256_packs_epi32(s_lo, s_hi);
            let halves = [
                (t, tl, src, pa),
                (
                    swap_halves(t),
                    swap_halves(tl),
                    swap_halves(src),
                    swap_halves(pa),
                ),
            ];
            for (half, (mut t, mut tl, mut src, mut pa)) in halves.into_iter().enumerate() {
                for j in 0..4 {
                    // pb = sum |L-TL|
                    let pb =
                        _mm256_sad_epu8(_mm256_unpacklo_epi32(l, t), _mm256_unpacklo_epi32(tl, t));
                    let mask = _mm256_cmpgt_epi32(pb, pa);
                    let pred =
                        _mm256_or_si256(_mm256_and_si256(mask, l), _mm256_andnot_si256(mask, t));
                    l = _mm256_add_epi8(src, pred);
                    *out.add(i + 4 * half + j) = low_pixel(l);
                    // Shift the precomputed values for the next pixel.
                    t = _mm256_srli_si256::<4>(t);
                    tl = _mm256_srli_si256::<4>(tl);
                    src = _mm256_srli_si256::<4>(src);
                    pa = _mm256_srli_si256::<4>(pa);
                }
            }
            i += 8;
        }
        sse2::predictor_add11(input.add(i), upper.add(i), num_pixels - i, out.add(i));
    }
}

/// Predictor12: ClampedAddSubtractFull.
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[target_feature(enable = "avx2")]
pub(super) unsafe fn predictor_add12(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    let zero = _mm256_setzero_si256();
    let mut i = 0;
    // SAFETY: as for `predictor_add10`.
    unsafe {
        let mut l = _mm256_unpacklo_epi8(load1(out.sub(1)), zero);
        while i + 8 <= num_pixels {
            let src = load(input.add(i));
            let t = load(upper.add(i));
            let tl = load(upper.add(i).sub(1));
            let diff_lo = _mm256_sub_epi16(
                _mm256_unpacklo_epi8(t, zero),
                _mm256_unpacklo_epi8(tl, zero),
            );
            let diff_hi = _mm256_sub_epi16(
                _mm256_unpackhi_epi8(t, zero),
                _mm256_unpackhi_epi8(tl, zero),
            );
            let halves = [
                (src, diff_lo, diff_hi),
                (swap_halves(src), swap_halves(diff_lo), swap_halves(diff_hi)),
            ];
            for (half, (mut src, diff_lo, diff_hi)) in halves.into_iter().enumerate() {
                let diffs = [
                    diff_lo,
                    _mm256_srli_si256::<8>(diff_lo),
                    diff_hi,
                    _mm256_srli_si256::<8>(diff_hi),
                ];
                for (j, diff) in diffs.into_iter().enumerate() {
                    let all = _mm256_add_epi16(l, diff);
                    let res = _mm256_add_epi8(src, _mm256_packus_epi16(all, all));
                    *out.add(i + 4 * half + j) = low_pixel(res);
                    l = _mm256_unpacklo_epi8(res, zero);
                    src = _mm256_srli_si256::<4>(src);
                }
            }
            i += 8;
        }
        sse2::predictor_add12(input.add(i), upper.add(i), num_pixels - i, out.add(i));
    }
}

/// # Safety
///
/// As for [`super::AddGreen`].
#[target_feature(enable = "avx2")]
pub(super) unsafe fn add_green_to_blue_and_red(src: *const u32, num_pixels: usize, dst: *mut u32) {
    let shuffle = _mm256_setr_epi8(
        1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1, //
        17, -1, 17, -1, 21, -1, 21, -1, 25, -1, 25, -1, 29, -1, 29, -1,
    );
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 8` with `i + 8 <= num_pixels`, inside
    // both ranges. The SSE2 version, whose instructions AVX2 implies, gets
    // what is left.
    unsafe {
        while i + 8 <= num_pixels {
            let input = load(src.add(i)); // argb
            let in_0g0g = _mm256_shuffle_epi8(input, shuffle);
            store(dst.add(i), _mm256_add_epi8(input, in_0g0g));
            i += 8;
        }
        sse2::add_green_to_blue_and_red(src.add(i), num_pixels - i, dst.add(i));
    }
}

/// # Safety
///
/// As for [`super::TransformColorInverse`].
#[target_feature(enable = "avx2")]
pub(super) unsafe fn transform_color_inverse(
    m: Multipliers,
    src: *const u32,
    num_pixels: usize,
    dst: *mut u32,
) {
    let mults_rb = _mm256_set1_epi32((cst(m.green_to_red) << 16) | (cst(m.green_to_blue) & 0xffff));
    let mults_b2 = _mm256_set1_epi32(cst(m.red_to_blue));
    let mask_ag = _mm256_set1_epi32(0xff00_ff00_u32 as i32);
    let perm1 = _mm256_setr_epi8(
        -1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, //
        -1, 17, -1, 17, -1, 21, -1, 21, -1, 25, -1, 25, -1, 29, -1, 29,
    );
    let perm2 = _mm256_setr_epi8(
        -1, 2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1, //
        -1, 18, -1, -1, -1, 22, -1, -1, -1, 26, -1, -1, -1, 30, -1, -1,
    );
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 8` with `i + 8 <= num_pixels`, inside
    // both ranges. The SSE4.1 version, whose instructions AVX2 implies, gets
    // what is left.
    unsafe {
        while i + 8 <= num_pixels {
            let a = load(src.add(i));
            let b = _mm256_shuffle_epi8(a, perm1); // argb -> g0g0
            let c = _mm256_mulhi_epi16(b, mults_rb);
            let d = _mm256_add_epi8(a, c);
            let e = _mm256_shuffle_epi8(d, perm2);
            let f = _mm256_mulhi_epi16(e, mults_b2);
            let g = _mm256_add_epi8(d, f);
            store(dst.add(i), _mm256_blendv_epi8(g, a, mask_ag));
            i += 8;
        }
        sse41::transform_color_inverse(m, src.add(i), num_pixels - i, dst.add(i));
    }
}

/// # Safety
///
/// As for [`super::Convert`], with four bytes per pixel.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn convert_bgra_to_rgba(src: *const u32, num_pixels: usize, dst: *mut u8) {
    let shuffle = _mm256_setr_epi8(
        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15, //
        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
    );
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 8` with `i + 8 <= num_pixels`: 32
    // bytes of both ranges. The SSE2 version, whose instructions AVX2 implies,
    // gets what is left.
    unsafe {
        while i + 8 <= num_pixels {
            let b = _mm256_shuffle_epi8(load(src.add(i)), shuffle);
            _mm256_storeu_si256(dst.add(4 * i).cast(), b);
            i += 8;
        }
        sse2::convert_bgra_to_rgba(src.add(i), num_pixels - i, dst.add(4 * i));
    }
}
