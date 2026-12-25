// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_avx2.c.
//
// Copyright 2025 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; predictors 10 and 11 are the
// SSE2 ones; predictors 6, 7 and 11 to 13 for several rows, `look_up_rgb` and
// `look_up_rgba` are new.

//! The kernels AVX2 improves on. Each does blocks of eight pixels and leaves
//! the rest of the row to the SSE version. Predictors 5 to 7 and 10 to 13
//! have no wider form for one row: they round, choose or saturate, so they
//! cannot be accumulated in parallel.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::portable::ARGB_BLACK;
use super::sse2::cst;
use super::{
    Colors, MAX_COLORS_X86, Multipliers, PredictorAdd, PredictorBlock, portable, sse2, sse41,
};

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

/// Rows and columns of four by four pixels swapped, in each half.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose([a, b, c, d]: [__m256i; 4]) -> [__m256i; 4] {
    let (ab0, ab1) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    let (cd0, cd1) = (_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
    [
        _mm256_unpacklo_epi64(ab0, cd0),
        _mm256_unpackhi_epi64(ab0, cd0),
        _mm256_unpacklo_epi64(ab1, cd1),
        _mm256_unpackhi_epi64(ab1, cd1),
    ]
}

/// The body of a [`super::PredictorAddRows`] for `8 * GROUPS` rows.
///
/// `predict` gives the predictions for eight pixels from those to their left,
/// above them, and above and to the left. `add` is the same predictor for one
/// row; it does the triangles at the ends.
///
/// # Safety
///
/// As for [`super::PredictorAddRows`].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn predictor_add_rows<const GROUPS: usize>(
    input: *const u32,
    out: *mut u32,
    stride: usize,
    num_pixels: usize,
    add: PredictorAdd,
    predict: impl Fn(__m256i, __m256i, __m256i) -> __m256i,
) {
    let rows = 8 * GROUPS;
    // Where row `r` is once the first row is at `x`: at `x - r`.
    let at = |r: usize, x: usize| r * stride + x - r;
    // Each lane to the one after it, and the last to the first.
    let down = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    // SAFETY: with the first row at `x`, the others are at `x - r`, which goes
    // from `rows - 1 - r` to `num_pixels - r`: the first call for each row does
    // the pixels before, and the last those after. So all pixels are those of
    // the block, `num_pixels` being more than `rows`, and the ones above it. The
    // rows are done from the first to the last, so that `add` finds the pixels
    // above. A residual is read before its pixel, and those after it in its row,
    // are written.
    unsafe {
        for r in 0..rows {
            let out = out.add(r * stride);
            add(input.add(r * stride), out.sub(stride), rows - 1 - r, out);
        }

        let mut left = [_mm256_setzero_si256(); GROUPS];
        let mut top_left = [_mm256_setzero_si256(); GROUPS];
        for g in 0..GROUPS {
            let lefts: [u32; 8] = std::array::from_fn(|i| *out.add(at(8 * g + i, rows - 1)).sub(1));
            let top_lefts: [u32; 8] =
                std::array::from_fn(|i| *out.add(at(8 * g + i, rows - 1)).sub(stride + 1));
            left[g] = load(lefts.as_ptr());
            top_left[g] = load(top_lefts.as_ptr());
        }

        let mut x = rows - 1;
        while x + 4 <= num_pixels {
            let mut pixels = [[_mm256_setzero_si256(); 4]; GROUPS];
            for (g, pixels) in pixels.iter_mut().enumerate() {
                // Row `i` of the group is in the lower half, `i + 4` in the upper.
                let pair = |i: usize| {
                    _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(sse2::load(input.add(at(8 * g + i, x)))),
                        sse2::load(input.add(at(8 * g + i + 4, x))),
                    )
                };
                *pixels = transpose([pair(0), pair(1), pair(2), pair(3)]);
            }
            #[allow(
                clippy::needless_range_loop,
                reason = "the index is a position in every group"
            )]
            for step in 0..4 {
                let above = sse2::load1(out.add(x + step).sub(stride));
                // From the last group, for the previous pixels of the one
                // before it.
                for g in (0..GROUPS).rev() {
                    // What was to the left of a row is above the next one.
                    let first = match g {
                        0 => _mm256_castsi128_si256(above),
                        _ => _mm256_permutevar8x32_epi32(left[g - 1], down),
                    };
                    let top = _mm256_permutevar8x32_epi32(left[g], down);
                    let top = _mm256_blend_epi32::<1>(top, first);
                    let prediction = predict(left[g], top, top_left[g]);
                    left[g] = _mm256_add_epi8(prediction, pixels[g][step]);
                    top_left[g] = top;
                    pixels[g][step] = left[g];
                }
            }
            for (g, pixels) in pixels.into_iter().enumerate() {
                for (i, row) in transpose(pixels).into_iter().enumerate() {
                    let out = out.add(at(8 * g + i, x));
                    sse2::store(out, _mm256_castsi256_si128(row));
                    let out = out.add(4 * stride - 4);
                    sse2::store(out, _mm256_extracti128_si256::<1>(row));
                }
            }
            x += 4;
        }

        for r in 0..rows {
            let out = out.add(at(r, x));
            add(
                input.add(at(r, x)),
                out.sub(stride),
                num_pixels + r - x,
                out,
            );
        }
    }
}

/// Defines a [`super::PredictorAddRows`] from the same prediction for eight
/// pixels.
macro_rules! predictor_rows {
    ($($(#[$doc:meta])* $name:ident, $add:path:
        |$left:ident, $top:ident, $top_left:ident| $prediction:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// As for [`super::PredictorAddRows`], with `8 * GROUPS` rows.
        #[target_feature(enable = "avx2")]
        unsafe fn $name<const GROUPS: usize>(
            input: *const u32,
            out: *mut u32,
            stride: usize,
            num_pixels: usize,
        ) {
            let predict = |$left, $top, $top_left| $prediction;
            // SAFETY: as the caller vouches for. AVX2 implies
            // the instructions of the SSE2 version.
            unsafe {
                predictor_add_rows::<GROUPS>(input, out, stride, num_pixels, $add, predict);
            }
        }
    )*};
}

/// Whether each pixel of `a` is farther from that of `c` than the one of `b` is,
/// by the sum of the absolute differences of the bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn is_farther(a: __m256i, b: __m256i, c: __m256i) -> __m256i {
    // The sums of the two pairs of bytes of a pixel, at most 510 each.
    let distances = |v| {
        let difference = _mm256_or_si256(_mm256_subs_epu8(v, c), _mm256_subs_epu8(c, v));
        let even = _mm256_and_si256(difference, _mm256_set1_epi16(0xff));
        _mm256_add_epi16(even, _mm256_srli_epi16::<8>(difference))
    };
    let more = _mm256_sub_epi16(distances(a), distances(b));
    let more = _mm256_madd_epi16(more, _mm256_set1_epi16(1));
    _mm256_cmpgt_epi32(more, _mm256_setzero_si256())
}

/// Half of each byte, rounded down.
#[inline]
#[target_feature(enable = "avx2")]
fn half(v: __m256i) -> __m256i {
    _mm256_and_si256(_mm256_srli_epi16::<1>(v), _mm256_set1_epi8(0x7f))
}

predictor_rows! {
    /// Predictor6.
    predictor_rows6, sse2::predictor_add6: |left, _top, top_left| average2(left, top_left);
    /// Predictor7.
    predictor_rows7, sse2::predictor_add7: |left, top, _top_left| average2(left, top);
    /// Predictor11.
    predictor_rows11, sse2::predictor_add11: |left, top, top_left| {
        _mm256_blendv_epi8(top, left, is_farther(left, top, top_left))
    };
    /// Predictor12.
    predictor_rows12, sse2::predictor_add12: |left, top, top_left| {
        let more = _mm256_subs_epu8(top, top_left);
        let less = _mm256_subs_epu8(top_left, top);
        _mm256_subs_epu8(_mm256_adds_epu8(left, more), less)
    };
    /// Predictor13. Only one of the two halves is not zero.
    predictor_rows13, sse2::predictor_add13: |left, top, top_left| {
        let average = average2(left, top);
        let more = half(_mm256_subs_epu8(average, top_left));
        let less = half(_mm256_subs_epu8(top_left, average));
        _mm256_subs_epu8(_mm256_adds_epu8(average, more), less)
    };
}

const fn predictor_block<const GROUPS: usize>() -> PredictorBlock {
    let mut add = [None; 16];
    add[6] = Some(predictor_rows6::<GROUPS> as super::PredictorAddRows);
    add[7] = Some(predictor_rows7::<GROUPS> as super::PredictorAddRows);
    add[11] = Some(predictor_rows11::<GROUPS> as super::PredictorAddRows);
    add[12] = Some(predictor_rows12::<GROUPS> as super::PredictorAddRows);
    add[13] = Some(predictor_rows13::<GROUPS> as super::PredictorAddRows);
    PredictorBlock {
        rows: 8 * GROUPS,
        add,
    }
}

pub(super) const PREDICTOR_BLOCKS: &[PredictorBlock] = &[
    predictor_block::<2>(),
    predictor_block::<1>(),
    sse2::predictor_block::<1>(),
];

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

/// # Safety
///
/// As for [`super::LookUp`], with three bytes per pixel.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn look_up_rgb(colors: &Colors, src: *const u8, num_pixels: usize, dst: *mut u8) {
    // SAFETY: what the caller vouches for is the same, and the number of tables
    // is right for the number of colours.
    unsafe {
        match colors.len {
            0..=32 => look_up::<2, 3>(colors, src, num_pixels, dst),
            33..=MAX_COLORS_X86 => look_up::<4, 3>(colors, src, num_pixels, dst),
            // More tables take longer than one colour at a time.
            _ => portable::look_up_rgb(colors, src, num_pixels, dst),
        }
    }
}

/// # Safety
///
/// As for [`super::LookUp`], with four bytes per pixel.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn look_up_rgba(
    colors: &Colors,
    src: *const u8,
    num_pixels: usize,
    dst: *mut u8,
) {
    // SAFETY: what the caller vouches for is the same, and the number of tables
    // is right for the number of colours.
    unsafe {
        match colors.len {
            0..=32 => look_up::<2, 4>(colors, src, num_pixels, dst),
            33..=MAX_COLORS_X86 => look_up::<4, 4>(colors, src, num_pixels, dst),
            // More tables take longer than one colour at a time.
            _ => portable::look_up_rgba(colors, src, num_pixels, dst),
        }
    }
}

/// Pixels of `BYTES` bytes, 3 or 4, from `N` tables of 16 colours, at most 4,
/// that hold all that are not 0.
///
/// # Safety
///
/// As for [`super::LookUp`].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn look_up<const N: usize, const BYTES: usize>(
    colors: &Colors,
    src: *const u8,
    num_pixels: usize,
    dst: *mut u8,
) {
    const { assert!(N <= 4 && (BYTES == 3 || BYTES == 4)) }
    // The last register of a block of three bytes per pixel has 8 more, which
    // the next pixels are written over.
    let past_end = if BYTES == 3 { 3 } else { 0 };
    let mut i = 0;
    // SAFETY: a table is 16 of a channel's 256 bytes, from `16 * k` on with
    // `k < N <= 4`. A block is pixels `i..i + 32` with `i + 32 + past_end <=
    // num_pixels`: 32 bytes of `src` and `128` of `dst`, or with three bytes per
    // pixel `3 * 32 + 8`, inside both ranges. The SSE4.1 version, whose
    // instructions AVX2 implies, gets what is left.
    unsafe {
        let tables: [[__m256i; N]; BYTES] = std::array::from_fn(|channel| {
            std::array::from_fn(|k| {
                let table = colors.channels[channel].as_ptr().add(16 * k);
                _mm256_broadcastsi128_si256(_mm_loadu_si128(table.cast()))
            })
        });
        while i + 32 + past_end <= num_pixels {
            // Unpacking works in each half. This order of the groups of four
            // makes up for that.
            let order = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
            let index = _mm256_loadu_si256(src.add(i).cast());
            let index = _mm256_permutevar8x32_epi32(index, order);
            let mut v = [_mm256_setzero_si256(); 4];
            for k in 0..N {
                // Below 128 only for the indices of this table, which keep their
                // low four bits. The others give 0.
                let index = _mm256_sub_epi8(index, _mm256_set1_epi8(16 * k as i8));
                let index = _mm256_adds_epu8(index, _mm256_set1_epi8(0x70));
                for (value, tables) in v.iter_mut().zip(&tables) {
                    *value = _mm256_or_si256(*value, _mm256_shuffle_epi8(tables[k], index));
                }
            }
            let [r, g, b, a] = v;
            let (rg0, rg1) = (_mm256_unpacklo_epi8(r, g), _mm256_unpackhi_epi8(r, g));
            let (ba0, ba1) = (_mm256_unpacklo_epi8(b, a), _mm256_unpackhi_epi8(b, a));
            let pixels = [
                _mm256_unpacklo_epi16(rg0, ba0),
                _mm256_unpackhi_epi16(rg0, ba0),
                _mm256_unpacklo_epi16(rg1, ba1),
                _mm256_unpackhi_epi16(rg1, ba1),
            ];
            for (j, mut pixels) in pixels.into_iter().enumerate() {
                if BYTES == 3 {
                    // 12 bytes of each half, then the halves together.
                    let pack = _mm256_setr_epi8(
                        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, //
                        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
                    );
                    let halves = _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 3, 7);
                    pixels = _mm256_shuffle_epi8(pixels, pack);
                    pixels = _mm256_permutevar8x32_epi32(pixels, halves);
                }
                _mm256_storeu_si256(dst.add(BYTES * (i + 8 * j)).cast(), pixels);
            }
            i += 32;
        }
        let (src, dst) = (src.add(i), dst.add(BYTES * i));
        if BYTES == 3 {
            sse41::look_up_rgb(colors, src, num_pixels - i, dst);
        } else {
            sse41::look_up_rgba(colors, src, num_pixels - i, dst);
        }
    }
}
