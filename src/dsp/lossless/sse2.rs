// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_sse2.c, with
// VP8PlanarTo24b_SSE2 and VP8L32bToPlanar_SSE2 from src/dsp/common_sse2.h and
// ExtractGreen_SSE2 from src/dsp/alpha_processing_sse2.c.
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; only the kernels the decoder
// calls are here; predictors 5 to 7, 10 and 13 keep the left pixel in a
// register, inverted; predictor 11 looks ahead; predictors 12 and 13 work on
// bytes; the conversion to RGBA does four pixels at a time, not eight;
// predictors 6, 7 and 11 to 13 for several rows are new; predictor 11 measures
// distances in a way of its own on WebAssembly.

//! SSE2 kernels. Each does blocks of pixels and leaves the rest of the row to
//! the portable version.

use crate::dsp::sse::*;

use super::portable::{self, ARGB_BLACK};
use super::{Multipliers, PredictorAdd, PredictorBlock};

/// Four pixels.
///
/// # Safety
///
/// `p[..4]` is readable.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn load(p: *const u32) -> __m128i {
    // SAFETY: the caller vouches for the 16 bytes; the load takes any
    // alignment.
    unsafe { _mm_loadu_si128(p.cast()) }
}

/// # Safety
///
/// `p[..4]` is writable.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn store(p: *mut u32, v: __m128i) {
    // SAFETY: the caller vouches for the 16 bytes; the store takes any
    // alignment.
    unsafe { _mm_storeu_si128(p.cast(), v) }
}

/// One pixel in the low lane, the others zero.
///
/// # Safety
///
/// `p` is readable.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn load1(p: *const u32) -> __m128i {
    // SAFETY: the caller vouches for the pixel.
    _mm_cvtsi32_si128(unsafe { *p } as i32)
}

/// The pixel in the low lane.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn low_pixel(v: __m128i) -> u32 {
    _mm_cvtsi128_si32(v) as u32
}

/// The average of each byte, rounded down.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn average2(a0: __m128i, a1: __m128i) -> __m128i {
    // (a + b) >> 1 = ((a + b + 1) >> 1) - ((a ^ b) & 1)
    let ones = _mm_set1_epi8(1);
    let avg1 = _mm_avg_epu8(a0, a1);
    let one = _mm_and_si128(_mm_xor_si128(a0, a1), ones);
    _mm_sub_epi8(avg1, one)
}

/// A pixel with every bit inverted in the low lane.
///
/// `_mm_avg_epu8` rounds up, but between inverted values that is the inverted
/// average rounded down, which takes three instructions more to work out from
/// the values themselves. The predictors that need the pixel just written wait
/// for these instructions, so they keep that pixel inverted.
///
/// # Safety
///
/// `p` is readable.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn load1_inverted(p: *const u32) -> __m128i {
    // SAFETY: the caller vouches for the pixel.
    _mm_cvtsi32_si128(!unsafe { *p } as i32)
}

/// ClampedAddSubtractHalf, from the average of the left and the top to the
/// result, all of them inverted.
///
/// With `avg` the average and `tl` the top-left, the result is
/// `avg + (avg - tl) / 2`, held to `0..=255`. The division rounds towards zero,
/// so the half is that of the distance, and only one of the two below is not
/// zero. `_mm_avg_epu8` with zero is a half rounded up, and the half rounded
/// down is that of one less.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn add_subtract_half_inverted(avg: __m128i, tl: __m128i) -> __m128i {
    let (zero, one) = (_mm_setzero_si128(), _mm_set1_epi8(1));
    let less = _mm_subs_epu8(_mm_subs_epu8(tl, one), avg);
    let more = _mm_subs_epu8(avg, _mm_adds_epu8(tl, one));
    let sum = _mm_adds_epu8(avg, _mm_avg_epu8(more, zero));
    _mm_subs_epu8(sum, _mm_avg_epu8(less, zero))
}

/// Defines a `PredictorAdd` whose prediction does not depend on the pixels it
/// writes, from the four predictions for the pixels at `$top`.
macro_rules! predictor_from_top {
    ($($(#[$doc:meta])* $name:ident: |$top:ident| $prediction:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// As for [`super::PredictorAdd`].
        #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
        pub(super) unsafe fn $name(
            input: *const u32,
            upper: *const u32,
            num_pixels: usize,
            out: *mut u32,
        ) {
            let mut i = 0;
            // SAFETY: a block is pixels `i..i + 4` with `i + 4 <= num_pixels`,
            // so it reads no further than `upper[-1..=num_pixels]` and
            // `input[..num_pixels]`, and writes inside `out[..num_pixels]`.
            // The portable version gets the ranges that are left.
            unsafe {
                while i + 4 <= num_pixels {
                    let src = load(input.add(i));
                    let $top = upper.add(i);
                    store(out.add(i), _mm_add_epi8(src, $prediction));
                    i += 4;
                }
                portable::$name(input.add(i), upper.add(i), num_pixels - i, out.add(i));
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
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn predictor_add0(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    let black = _mm_set1_epi32(ARGB_BLACK as i32);
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 4` with `i + 4 <= num_pixels`, inside
    // `input[..num_pixels]` and `out[..num_pixels]`. The portable version gets
    // the ranges that are left.
    unsafe {
        while i + 4 <= num_pixels {
            store(out.add(i), _mm_add_epi8(load(input.add(i)), black));
            i += 4;
        }
        portable::predictor_add0(input.add(i), upper.add(i), num_pixels - i, out.add(i));
    }
}

/// Predictor1: left.
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn predictor_add1(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    let mut i = 0;
    // SAFETY: `out[-1]` is readable. A block is pixels `i..i + 4` with
    // `i + 4 <= num_pixels`, inside `input[..num_pixels]` and
    // `out[..num_pixels]`. The portable version gets the ranges that are left.
    unsafe {
        let mut prev = _mm_set1_epi32(*out.sub(1) as i32);
        while i + 4 <= num_pixels {
            // a | b | c | d
            let src = load(input.add(i));
            // 0 | a | b | c
            let shift0 = _mm_slli_si128::<4>(src);
            // a | a + b | b + c | c + d
            let sum0 = _mm_add_epi8(src, shift0);
            // 0 | 0 | a | a + b
            let shift1 = _mm_slli_si128::<8>(sum0);
            // a | a + b | a + b + c | a + b + c + d
            let sum1 = _mm_add_epi8(sum0, shift1);
            let res = _mm_add_epi8(sum1, prev);
            store(out.add(i), res);
            // Replicate the last output on the four lanes.
            prev = _mm_shuffle_epi32::<0xff>(res);
            i += 4;
        }
        portable::predictor_add1(input.add(i), upper.add(i), num_pixels - i, out.add(i));
    }
}

/// Defines a `PredictorAdd` that takes one pixel at a time: averages round, so
/// they cannot be accumulated in parallel. The left pixel and the prediction
/// are inverted.
macro_rules! generate_predictor_add {
    ($($(#[$doc:meta])* $name:ident: |$left:ident, $top:ident| $prediction:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// As for [`super::PredictorAdd`].
        #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
        pub(super) unsafe fn $name(
            input: *const u32,
            upper: *const u32,
            num_pixels: usize,
            out: *mut u32,
        ) {
            // SAFETY: the caller makes `out[-1]`, `upper[-1..=num_pixels]` and
            // `input[..num_pixels]` readable and `out[..num_pixels]` writable;
            // `x < num_pixels`. A residual is read before its pixel is written.
            unsafe {
                let mut $left = load1_inverted(out.sub(1));
                for x in 0..num_pixels {
                    let $top = upper.add(x);
                    // The inverse of a sum is the inverse of one part less the
                    // other.
                    $left = _mm_sub_epi8($prediction, load1(input.add(x)));
                    *out.add(x) = !low_pixel($left);
                }
            }
        }
    )*};
}

generate_predictor_add! {
    /// Predictor5: average(average(left, TR), T).
    predictor_add5: |left, top| {
        _mm_avg_epu8(_mm_avg_epu8(left, load1_inverted(top.add(1))), load1_inverted(top))
    };
    /// Predictor6: average(left, TL).
    predictor_add6: |left, top| _mm_avg_epu8(left, load1_inverted(top.sub(1)));
    /// Predictor7: average(left, T).
    predictor_add7: |left, top| _mm_avg_epu8(left, load1_inverted(top));
    /// Predictor13: ClampedAddSubtractHalf.
    predictor_add13: |left, top| add_subtract_half_inverted(
        _mm_avg_epu8(left, load1_inverted(top)),
        load1_inverted(top.sub(1)),
    );
}

/// Predictor10: average of (average of (L,TL), average of (T, TR)).
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn predictor_add10(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    let mut i = 0;
    // SAFETY: `out[-1]` is readable. A block is pixels `i..i + 4` with
    // `i + 4 <= num_pixels`, so it reads no further than
    // `upper[-1..=num_pixels]` and `input[..num_pixels]`, and writes inside
    // `out[..num_pixels]`. The portable version gets the ranges that are left.
    unsafe {
        // All but the residuals is inverted, as in the predictors above.
        let ones = _mm_set1_epi8(-1);
        let mut l = load1_inverted(out.sub(1));
        while i + 4 <= num_pixels {
            let mut src = load(input.add(i));
            let mut tl = _mm_xor_si128(load(upper.add(i).sub(1)), ones);
            let t = _mm_xor_si128(load(upper.add(i)), ones);
            let tr = _mm_xor_si128(load(upper.add(i + 1)), ones);
            let mut avg_ttr = _mm_avg_epu8(t, tr);
            for j in 0..4 {
                let avg = _mm_avg_epu8(avg_ttr, _mm_avg_epu8(l, tl));
                l = _mm_sub_epi8(avg, src);
                *out.add(i + j) = !low_pixel(l);
                // Shift the precomputed values for the next pixel.
                avg_ttr = _mm_srli_si128::<4>(avg_ttr);
                tl = _mm_srli_si128::<4>(tl);
                src = _mm_srli_si128::<4>(src);
            }
            i += 4;
        }
        portable::predictor_add10(input.add(i), upper.add(i), num_pixels - i, out.add(i));
    }
}

/// The sum of the absolute differences of two pixels in the low lanes, whose
/// other lanes are zero.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn distance(a: __m128i, b: __m128i) -> __m128i {
    #[cfg(target_arch = "wasm32")]
    {
        pixel_distances(a, b)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        _mm_sad_epu8(a, b)
    }
}

/// Lanes of `a` where the mask is set, and of `b` elsewhere.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn select(mask: __m128i, a: __m128i, b: __m128i) -> __m128i {
    _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b))
}

/// Predictor11: select.
///
/// Whether a pixel is predicted from its left or its top depends on the pixel
/// before it, and that on how the one before it was predicted. Here a pixel's
/// choice is worked out for both choices of the pixel before it, while that is
/// not known yet, so that it takes the time of one selection once it is.
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn predictor_add11(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    // SAFETY: `i < num_pixels`, so that this reads `upper[-1..=num_pixels]`,
    // `out[-1]` and `input[..num_pixels]` and writes `out[..num_pixels]`. A
    // residual is read before its pixel is written.
    unsafe {
        let mut left = load1(out.sub(1));
        let top_left = load1(upper.sub(1));
        let mut top = load1(upper);
        // Whether this pixel is predicted from the left: |L - TL| > |T - TL|.
        let mut from_left = _mm_cmpgt_epi32(distance(left, top_left), distance(top, top_left));
        for i in 0..num_pixels {
            let src = load1(input.add(i));
            let if_top = _mm_add_epi8(top, src);
            let if_left = _mm_add_epi8(left, src);
            left = select(from_left, if_left, if_top);
            *out.add(i) = low_pixel(left);

            let top_left = top;
            top = load1(upper.add(i + 1));
            let top_distance = distance(top, top_left);
            let next_if_top = _mm_cmpgt_epi32(distance(if_top, top_left), top_distance);
            let next_if_left = _mm_cmpgt_epi32(distance(if_left, top_left), top_distance);
            from_left = select(from_left, next_if_left, next_if_top);
        }
    }
}

/// Predictor12: ClampedAddSubtractFull.
///
/// With `d = T - TL`, `L + d` is held to `0..=255` by holding `L` to
/// `-d..=255 - d` first. Everything but `L` is ready early, and nothing is
/// widened.
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn predictor_add12(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    let ones = _mm_set1_epi8(-1);
    // SAFETY: `x < num_pixels`, so that this reads `upper[-1..num_pixels]`,
    // `out[-1]` and `input[..num_pixels]` and writes `out[..num_pixels]`. A
    // residual is read before its pixel is written.
    unsafe {
        let mut left = load1(out.sub(1));
        let mut top_left = load1(upper.sub(1));
        for x in 0..num_pixels {
            let top = load1(upper.add(x));
            let lowest = _mm_subs_epu8(top_left, top);
            let highest = _mm_xor_si128(_mm_subs_epu8(top, top_left), ones);
            let change = _mm_add_epi8(_mm_sub_epi8(top, top_left), load1(input.add(x)));
            left = _mm_max_epu8(_mm_min_epu8(left, highest), lowest);
            left = _mm_add_epi8(left, change);
            *out.add(x) = low_pixel(left);
            top_left = top;
        }
    }
}

/// Rows and columns of four by four pixels swapped.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn transpose([a, b, c, d]: [__m128i; 4]) -> [__m128i; 4] {
    let (ab0, ab1) = (_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
    let (cd0, cd1) = (_mm_unpacklo_epi32(c, d), _mm_unpackhi_epi32(c, d));
    [
        _mm_unpacklo_epi64(ab0, cd0),
        _mm_unpackhi_epi64(ab0, cd0),
        _mm_unpacklo_epi64(ab1, cd1),
        _mm_unpackhi_epi64(ab1, cd1),
    ]
}

/// The body of a [`super::PredictorAddRows`] for `4 * GROUPS` rows.
///
/// `predict` gives the predictions for four pixels from those to their left,
/// above them, and above and to the left. `add` is the same predictor for one
/// row; it does the triangles at the ends.
///
/// # Safety
///
/// As for [`super::PredictorAddRows`].
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn predictor_add_rows<const GROUPS: usize>(
    input: *const u32,
    out: *mut u32,
    stride: usize,
    num_pixels: usize,
    add: PredictorAdd,
    predict: impl Fn(__m128i, __m128i, __m128i) -> __m128i,
) {
    let rows = 4 * GROUPS;
    // Where row `r` is once the first row is at `x`: at `x - r`.
    let at = |r: usize, x: usize| r * stride + x - r;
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

        let mut left = [_mm_setzero_si128(); GROUPS];
        let mut top_left = [_mm_setzero_si128(); GROUPS];
        for g in 0..GROUPS {
            let lefts: [u32; 4] = std::array::from_fn(|i| *out.add(at(4 * g + i, rows - 1)).sub(1));
            let top_lefts: [u32; 4] =
                std::array::from_fn(|i| *out.add(at(4 * g + i, rows - 1)).sub(stride + 1));
            left[g] = load(lefts.as_ptr());
            top_left[g] = load(top_lefts.as_ptr());
        }

        let mut x = rows - 1;
        while x + 4 <= num_pixels {
            let mut pixels = [[_mm_setzero_si128(); 4]; GROUPS];
            for (g, pixels) in pixels.iter_mut().enumerate() {
                *pixels = transpose([
                    load(input.add(at(4 * g, x))),
                    load(input.add(at(4 * g + 1, x))),
                    load(input.add(at(4 * g + 2, x))),
                    load(input.add(at(4 * g + 3, x))),
                ]);
            }
            #[allow(
                clippy::needless_range_loop,
                reason = "the index is a position in every group"
            )]
            for step in 0..4 {
                let above = load1(out.add(x + step).sub(stride));
                // From the last group, for the previous pixels of the one
                // before it.
                for g in (0..GROUPS).rev() {
                    // What was to the left of a row is above the next one.
                    let first = match g {
                        0 => above,
                        _ => _mm_srli_si128::<12>(left[g - 1]),
                    };
                    let top = _mm_or_si128(_mm_slli_si128::<4>(left[g]), first);
                    let prediction = predict(left[g], top, top_left[g]);
                    left[g] = _mm_add_epi8(prediction, pixels[g][step]);
                    top_left[g] = top;
                    pixels[g][step] = left[g];
                }
            }
            for (g, pixels) in pixels.into_iter().enumerate() {
                for (i, row) in transpose(pixels).into_iter().enumerate() {
                    store(out.add(at(4 * g + i, x)), row);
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

/// Defines a [`super::PredictorAddRows`] from the same prediction for four
/// pixels.
macro_rules! predictor_rows {
    ($($(#[$doc:meta])* $name:ident, $add:path:
        |$left:ident, $top:ident, $top_left:ident| $prediction:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// As for [`super::PredictorAddRows`], with `4 * GROUPS` rows.
        #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
        unsafe fn $name<const GROUPS: usize>(
            input: *const u32,
            out: *mut u32,
            stride: usize,
            num_pixels: usize,
        ) {
            let predict = |$left, $top, $top_left| $prediction;
            // SAFETY: as the caller vouches for.
            unsafe {
                predictor_add_rows::<GROUPS>(input, out, stride, num_pixels, $add, predict);
            }
        }
    )*};
}

/// Whether each pixel of `a` is farther from that of `c` than the one of `b` is,
/// by the sum of the absolute differences of the bytes.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn is_farther(a: __m128i, b: __m128i, c: __m128i) -> __m128i {
    // The sums of the two pairs of bytes of a pixel, at most 510 each.
    let distances = |v| {
        let difference = _mm_or_si128(_mm_subs_epu8(v, c), _mm_subs_epu8(c, v));
        let even = _mm_and_si128(difference, _mm_set1_epi16(0xff));
        _mm_add_epi16(even, _mm_srli_epi16::<8>(difference))
    };
    let more = _mm_sub_epi16(distances(a), distances(b));
    let more = _mm_madd_epi16(more, _mm_set1_epi16(1));
    _mm_cmpgt_epi32(more, _mm_setzero_si128())
}

/// The same with sums of neighbours, which WebAssembly has an instruction for.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn is_farther(a: __m128i, b: __m128i, c: __m128i) -> __m128i {
    _mm_cmpgt_epi32(pixel_distances(a, c), pixel_distances(b, c))
}

/// Half of each byte, rounded down.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn half(v: __m128i) -> __m128i {
    _mm_and_si128(_mm_srli_epi16::<1>(v), _mm_set1_epi8(0x7f))
}

predictor_rows! {
    /// Predictor6.
    predictor_rows6, predictor_add6: |left, _top, top_left| average2(left, top_left);
    /// Predictor7.
    predictor_rows7, predictor_add7: |left, top, _top_left| average2(left, top);
    /// Predictor11.
    predictor_rows11, predictor_add11: |left, top, top_left| {
        select(is_farther(left, top, top_left), left, top)
    };
    /// Predictor12.
    predictor_rows12, predictor_add12: |left, top, top_left| {
        let more = _mm_subs_epu8(top, top_left);
        let less = _mm_subs_epu8(top_left, top);
        _mm_subs_epu8(_mm_adds_epu8(left, more), less)
    };
    /// Predictor13. Only one of the two halves is not zero.
    predictor_rows13, predictor_add13: |left, top, top_left| {
        let average = average2(left, top);
        let more = half(_mm_subs_epu8(average, top_left));
        let less = half(_mm_subs_epu8(top_left, average));
        _mm_subs_epu8(_mm_adds_epu8(average, more), less)
    };
}

pub(super) const fn predictor_block<const GROUPS: usize>() -> PredictorBlock {
    let mut add = [None; 16];
    add[6] = Some(predictor_rows6::<GROUPS> as super::PredictorAddRows);
    add[7] = Some(predictor_rows7::<GROUPS> as super::PredictorAddRows);
    add[11] = Some(predictor_rows11::<GROUPS> as super::PredictorAddRows);
    add[12] = Some(predictor_rows12::<GROUPS> as super::PredictorAddRows);
    add[13] = Some(predictor_rows13::<GROUPS> as super::PredictorAddRows);
    PredictorBlock {
        rows: 4 * GROUPS,
        add,
    }
}

pub(super) const PREDICTOR_BLOCKS: &[PredictorBlock] =
    &[predictor_block::<2>(), predictor_block::<1>()];

/// # Safety
///
/// As for [`super::AddGreen`].
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn add_green_to_blue_and_red(src: *const u32, num_pixels: usize, dst: *mut u32) {
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 4` with `i + 4 <= num_pixels`, inside
    // both ranges, and the portable version gets what is left.
    unsafe {
        while i + 4 <= num_pixels {
            let input = load(src.add(i)); // argb
            let a = _mm_srli_epi16::<8>(input); // 0 a 0 g
            let b = _mm_shufflelo_epi16::<0xa0>(a);
            let c = _mm_shufflehi_epi16::<0xa0>(b); // 0g0g
            store(dst.add(i), _mm_add_epi8(input, c));
            i += 4;
        }
        portable::add_green_to_blue_and_red(src.add(i), num_pixels - i, dst.add(i));
    }
}

/// A multiplier sign-extended and shifted left by 8 - 5, so that the high half
/// of its product with a component in the high byte is the colour delta.
#[inline(always)]
pub(super) fn cst(x: i8) -> i32 {
    i32::from(x) << 3
}

/// # Safety
///
/// As for [`super::TransformColorInverse`].
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn transform_color_inverse(
    m: Multipliers,
    src: *const u32,
    num_pixels: usize,
    dst: *mut u32,
) {
    let mults_rb = _mm_set1_epi32((cst(m.green_to_red) << 16) | (cst(m.green_to_blue) & 0xffff));
    let mults_b2 = _mm_set1_epi32(cst(m.red_to_blue) << 16);
    let mask_ag = _mm_set1_epi32(0xff00_ff00_u32 as i32); // alpha-green masks
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 4` with `i + 4 <= num_pixels`, inside
    // both ranges, and the portable version gets what is left.
    unsafe {
        while i + 4 <= num_pixels {
            let input = load(src.add(i)); // argb
            let a = _mm_and_si128(input, mask_ag); // a   0   g   0
            let b = _mm_shufflelo_epi16::<0xa0>(a);
            let c = _mm_shufflehi_epi16::<0xa0>(b); // g0g0
            let d = _mm_mulhi_epi16(c, mults_rb); // x dr  x db1
            let e = _mm_add_epi8(input, d); // x r'  x   b'
            let f = _mm_slli_epi16::<8>(e); // r' 0   b' 0
            let g = _mm_mulhi_epi16(f, mults_b2); // x db2  0  0
            let h = _mm_srli_epi32::<8>(g); // 0  x db2  0
            let i_ = _mm_add_epi8(h, f); // r' x  b'' 0
            let j = _mm_srli_epi16::<8>(i_); // 0  r'  0  b''
            store(dst.add(i), _mm_or_si128(j, a));
            i += 4;
        }
        portable::transform_color_inverse(m, src.add(i), num_pixels - i, dst.add(i));
    }
}

/// Splits four registers of BGRA pixels into red, green and blue.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn split_32b_to_planar(v: [__m128i; 4]) -> [__m128i; 3] {
    // Column-wise transpose.
    let a0 = _mm_unpacklo_epi8(v[0], v[1]);
    let a1 = _mm_unpackhi_epi8(v[0], v[1]);
    let a2 = _mm_unpacklo_epi8(v[2], v[3]);
    let a3 = _mm_unpackhi_epi8(v[2], v[3]);
    let b0 = _mm_unpacklo_epi8(a0, a1);
    let b1 = _mm_unpackhi_epi8(a0, a1);
    let b2 = _mm_unpacklo_epi8(a2, a3);
    let b3 = _mm_unpackhi_epi8(a2, a3);
    // c0 = g7 g6 ... g1 g0 | b7 b6 ... b1 b0
    // c1 = a7 a6 ... a1 a0 | r7 r6 ... r1 r0
    let c0 = _mm_unpacklo_epi8(b0, b1);
    let c1 = _mm_unpackhi_epi8(b0, b1);
    let c2 = _mm_unpacklo_epi8(b2, b3);
    let c3 = _mm_unpackhi_epi8(b2, b3);
    // Gather the channels.
    [
        _mm_unpacklo_epi64(c1, c3),
        _mm_unpackhi_epi64(c0, c2),
        _mm_unpacklo_epi64(c0, c2),
    ]
}

/// Moves the even bytes to the first half and the odd ones to the second.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn planar_to_24b_helper(v: [__m128i; 6]) -> [__m128i; 6] {
    let mask = _mm_set1_epi16(0x00ff);
    [
        _mm_packus_epi16(_mm_and_si128(v[0], mask), _mm_and_si128(v[1], mask)),
        _mm_packus_epi16(_mm_and_si128(v[2], mask), _mm_and_si128(v[3], mask)),
        _mm_packus_epi16(_mm_and_si128(v[4], mask), _mm_and_si128(v[5], mask)),
        _mm_packus_epi16(_mm_srli_epi16::<8>(v[0]), _mm_srli_epi16::<8>(v[1])),
        _mm_packus_epi16(_mm_srli_epi16::<8>(v[2]), _mm_srli_epi16::<8>(v[3])),
        _mm_packus_epi16(_mm_srli_epi16::<8>(v[4]), _mm_srli_epi16::<8>(v[5])),
    ]
}

/// Packs `rrrr... rrrr... gggg... gggg... bbbb... bbbb...` as `rgbrgb...`.
///
/// Five rounds of taking every other byte put each one 32 places apart next to
/// each other.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn planar_to_24b(v: [__m128i; 6]) -> [__m128i; 6] {
    let v = planar_to_24b_helper(v);
    let v = planar_to_24b_helper(v);
    let v = planar_to_24b_helper(v);
    let v = planar_to_24b_helper(v);
    planar_to_24b_helper(v)
}

/// # Safety
///
/// As for [`super::Convert`], with three bytes per pixel: red first, or else
/// blue.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn convert_bgra_to_24b<const RGB: bool>(src: *const u32, num_pixels: usize, dst: *mut u8) {
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 32` with `i + 32 <= num_pixels`: eight
    // registers of `src` and six of `dst`, inside both ranges. The portable
    // version gets what is left.
    unsafe {
        while i + 32 <= num_pixels {
            let four = |at: usize| {
                [
                    _mm_loadu_si128(src.add(at).cast()),
                    _mm_loadu_si128(src.add(at + 4).cast()),
                    _mm_loadu_si128(src.add(at + 8).cast()),
                    _mm_loadu_si128(src.add(at + 12).cast()),
                ]
            };
            let [r0, g0, b0] = split_32b_to_planar(four(i));
            let [r1, g1, b1] = split_32b_to_planar(four(i + 16));
            let packed = planar_to_24b(if RGB {
                [r0, r1, g0, g1, b0, b1]
            } else {
                [b0, b1, g0, g1, r0, r1]
            });
            for (j, v) in packed.into_iter().enumerate() {
                _mm_storeu_si128(dst.add(3 * i + 16 * j).cast(), v);
            }
            i += 32;
        }
        if RGB {
            portable::convert_bgra_to_rgb(src.add(i), num_pixels - i, dst.add(3 * i));
        } else {
            portable::convert_bgra_to_bgr(src.add(i), num_pixels - i, dst.add(3 * i));
        }
    }
}

/// # Safety
///
/// As for [`super::Convert`], with three bytes per pixel.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn convert_bgra_to_rgb(src: *const u32, num_pixels: usize, dst: *mut u8) {
    // SAFETY: the caller's promise is the same.
    unsafe { convert_bgra_to_24b::<true>(src, num_pixels, dst) }
}

/// # Safety
///
/// As for [`super::Convert`], with three bytes per pixel.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn convert_bgra_to_bgr(src: *const u32, num_pixels: usize, dst: *mut u8) {
    // SAFETY: the caller's promise is the same.
    unsafe { convert_bgra_to_24b::<false>(src, num_pixels, dst) }
}

/// # Safety
///
/// As for [`super::Convert`], with four bytes per pixel.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn convert_bgra_to_rgba(src: *const u32, num_pixels: usize, dst: *mut u8) {
    let red_blue_mask = _mm_set1_epi32(0x00ff_00ff);
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 4` with `i + 4 <= num_pixels`: 16
    // bytes of both ranges. The portable version gets what is left.
    unsafe {
        while i + 4 <= num_pixels {
            let a = load(src.add(i));
            let b = _mm_and_si128(a, red_blue_mask); // R 0 B 0
            let c = _mm_andnot_si128(red_blue_mask, a); // 0 G 0 A
            let d = _mm_shufflelo_epi16::<0xb1>(b);
            let e = _mm_shufflehi_epi16::<0xb1>(d);
            _mm_storeu_si128(dst.add(4 * i).cast(), _mm_or_si128(e, c));
            i += 4;
        }
        portable::convert_bgra_to_rgba(src.add(i), num_pixels - i, dst.add(4 * i));
    }
}
