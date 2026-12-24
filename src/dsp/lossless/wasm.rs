// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_sse2.c.
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust and to WebAssembly's
// instructions; predictors 6, 7 and 11 to 13 for several rows are new; the
// colour transform multiplies in 16 bits and keeps the upper byte; the
// conversions gather bytes of two registers at once.

//! Kernels for WebAssembly's `simd128`: the predictors for blocks of rows, the
//! transforms and the conversions. The predictors for one row are those of
//! `sse2.rs`, and the palettes those of `sse41.rs`.

use std::arch::wasm32::*;

use super::portable;
use super::sse2::{predictor_add6, predictor_add7, predictor_add11};
use super::sse2::{predictor_add12, predictor_add13};
use super::{Multipliers, PredictorAdd, PredictorBlock};

/// Four pixels.
///
/// # Safety
///
/// `p[..4]` is readable.
#[inline(always)]
unsafe fn load(p: *const u32) -> v128 {
    // SAFETY: the caller vouches for the 16 bytes; the load takes any alignment.
    unsafe { v128_load(p.cast()) }
}

/// # Safety
///
/// `p[..4]` is writable.
#[inline(always)]
unsafe fn store(p: *mut u32, v: v128) {
    // SAFETY: the caller vouches for the 16 bytes; the store takes any alignment.
    unsafe { v128_store(p.cast(), v) }
}

//------------------------------------------------------------------------------
// Predictors

/// Rows and columns of four by four pixels swapped.
#[inline(always)]
fn transpose([a, b, c, d]: [v128; 4]) -> [v128; 4] {
    let ab0 = i32x4_shuffle::<0, 4, 1, 5>(a, b);
    let ab1 = i32x4_shuffle::<2, 6, 3, 7>(a, b);
    let cd0 = i32x4_shuffle::<0, 4, 1, 5>(c, d);
    let cd1 = i32x4_shuffle::<2, 6, 3, 7>(c, d);
    [
        i64x2_shuffle::<0, 2>(ab0, cd0),
        i64x2_shuffle::<1, 3>(ab0, cd0),
        i64x2_shuffle::<0, 2>(ab1, cd1),
        i64x2_shuffle::<1, 3>(ab1, cd1),
    ]
}

/// The body of a [`super::PredictorAddRows`] for `4 * GROUPS` rows.
///
/// `predict` gives the predictions for four pixels from those to their left,
/// above them, and above and to the left. With `INVERTED`, all of these have
/// every bit inverted. `add` is the same predictor for one row; it does the
/// triangles at the ends.
///
/// # Safety
///
/// As for [`super::PredictorAddRows`].
#[inline(always)]
unsafe fn predictor_add_rows<const GROUPS: usize, const INVERTED: bool>(
    input: *const u32,
    out: *mut u32,
    stride: usize,
    num_pixels: usize,
    add: PredictorAdd,
    predict: impl Fn(v128, v128, v128) -> v128,
) {
    let rows = 4 * GROUPS;
    // Where row `r` is once the first row is at `x`: at `x - r`.
    let at = |r: usize, x: usize| r * stride + x - r;
    let invert = |v| if INVERTED { v128_not(v) } else { v };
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

        let mut left = [i32x4_splat(0); GROUPS];
        let mut top_left = [i32x4_splat(0); GROUPS];
        for g in 0..GROUPS {
            // The pixels before the first ones of the four rows, and those above.
            let column = |up: usize| {
                let pixel = |i: usize| *out.add(at(4 * g + i, rows - 1)).sub(1 + up);
                invert(u32x4(pixel(0), pixel(1), pixel(2), pixel(3)))
            };
            left[g] = column(0);
            top_left[g] = column(stride);
        }

        let mut x = rows - 1;
        while x + 4 <= num_pixels {
            let mut pixels = [[i32x4_splat(0); 4]; GROUPS];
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
                let above = invert(v128_load32_splat(out.add(x + step).sub(stride)));
                // From the last group, for the previous pixels of the one
                // before it.
                for g in (0..GROUPS).rev() {
                    // What was to the left of a row is above the next one.
                    let first = if g == 0 { above } else { left[g - 1] };
                    let top = i32x4_shuffle::<3, 4, 5, 6>(first, left[g]);
                    let prediction = predict(left[g], top, top_left[g]);
                    // The inverse of a sum is the inverse of one part less the
                    // other.
                    left[g] = if INVERTED {
                        i8x16_sub(prediction, pixels[g][step])
                    } else {
                        i8x16_add(prediction, pixels[g][step])
                    };
                    top_left[g] = top;
                    pixels[g][step] = invert(left[g]);
                }
            }
            for (g, &pixels) in pixels.iter().enumerate() {
                let [a, b, c, d] = transpose(pixels);
                store(out.add(at(4 * g, x)), a);
                store(out.add(at(4 * g + 1, x)), b);
                store(out.add(at(4 * g + 2, x)), c);
                store(out.add(at(4 * g + 3, x)), d);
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
    ($($(#[$doc:meta])* $name:ident, $add:path, $inverted:literal:
        |$left:ident, $top:ident, $top_left:ident| $prediction:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// As for [`super::PredictorAddRows`], with `4 * GROUPS` rows.
        unsafe fn $name<const GROUPS: usize>(
            input: *const u32,
            out: *mut u32,
            stride: usize,
            num_pixels: usize,
        ) {
            let predict = |$left, $top, $top_left| $prediction;
            // SAFETY: as the caller vouches for.
            unsafe {
                predictor_add_rows::<GROUPS, $inverted>(
                    input, out, stride, num_pixels, $add, predict,
                );
            }
        }
    )*};
}

/// Whether each pixel of `a` is farther from that of `c` than the one of `b` is,
/// by the sum of the absolute differences of the bytes.
#[inline(always)]
fn is_farther(a: v128, b: v128, c: v128) -> v128 {
    // The sums of the two pairs of bytes of a pixel, at most 510 each.
    let distances =
        |v| u16x8_extadd_pairwise_u8x16(v128_or(u8x16_sub_sat(v, c), u8x16_sub_sat(c, v)));
    let more = i32x4_extadd_pairwise_i16x8(i16x8_sub(distances(a), distances(b)));
    i32x4_gt(more, i32x4_splat(0))
}

// `u8x16_avgr` rounds up, but between inverted values that is the inverted
// average rounded down.
predictor_rows! {
    /// Predictor6.
    predictor_rows6, predictor_add6, true: |left, _top, top_left| u8x16_avgr(left, top_left);
    /// Predictor7.
    predictor_rows7, predictor_add7, true: |left, top, _top_left| u8x16_avgr(left, top);
    /// Predictor11.
    predictor_rows11, predictor_add11, false: |left, top, top_left| {
        v128_bitselect(left, top, is_farther(left, top, top_left))
    };
    /// Predictor12.
    predictor_rows12, predictor_add12, false: |left, top, top_left| {
        let more = u8x16_sub_sat(top, top_left);
        let less = u8x16_sub_sat(top_left, top);
        u8x16_sub_sat(u8x16_add_sat(left, more), less)
    };
    /// Predictor13. Only one of the two halves is not zero, and both are
    /// distances, which are the same between inverted values.
    predictor_rows13, predictor_add13, true: |left, top, top_left| {
        let average = u8x16_avgr(left, top);
        let more = u8x16_shr(u8x16_sub_sat(average, top_left), 1);
        let less = u8x16_shr(u8x16_sub_sat(top_left, average), 1);
        u8x16_sub_sat(u8x16_add_sat(average, more), less)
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
        rows: 4 * GROUPS,
        add,
    }
}

pub(super) const PREDICTOR_BLOCKS: &[PredictorBlock] = &[
    predictor_block::<4>(),
    predictor_block::<2>(),
    predictor_block::<1>(),
];

//------------------------------------------------------------------------------
// Transforms

/// # Safety
///
/// As for [`super::TransformColorInverse`].
pub(super) unsafe fn transform_color_inverse(
    m: Multipliers,
    src: *const u32,
    num_pixels: usize,
    dst: *mut u32,
) {
    // A change is bits 5 to 12 of the product of a multiplier and a component,
    // both with a sign. With the multiplier shifted left by 3 they are the upper
    // byte of the lower 16 bits.
    let factor = |x: i8| i16::from(x) << 3;
    let (to_blue, to_red) = (factor(m.green_to_blue), factor(m.green_to_red));
    let from_green = i16x8(
        to_blue, to_red, to_blue, to_red, to_blue, to_red, to_blue, to_red,
    );
    let from_red = i32x4_splat(i32::from(factor(m.red_to_blue)) & 0xffff);
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 4` with `i + 4 <= num_pixels`, inside
    // both ranges, and the portable version gets what is left.
    unsafe {
        while i + 4 <= num_pixels {
            let argb = load(src.add(i));
            let ag = i16x8_shr(argb, 8);
            let green = i16x8_shuffle::<0, 8, 2, 10, 4, 12, 6, 14>(ag, ag);
            let change = u16x8_shr(i16x8_mul(green, from_green), 8); // 0 r 0 b
            let argb = i8x16_add(argb, change);
            let red = i32x4_shr(i32x4_shl(argb, 8), 24);
            let change = u16x8_shr(i16x8_mul(red, from_red), 8); // 0 0 0 b
            store(dst.add(i), i8x16_add(argb, change));
            i += 4;
        }
        portable::transform_color_inverse(m, src.add(i), num_pixels - i, dst.add(i));
    }
}

//------------------------------------------------------------------------------
// Conversions

/// Defines a [`super::Convert`] to three bytes per pixel, from the places of the
/// first, the second and the third in a pixel.
macro_rules! convert_to_24b {
    ($($name:ident: $a:literal, $b:literal, $c:literal;)*) => {$(
        /// # Safety
        ///
        /// As for [`super::Convert`], with three bytes per pixel.
        pub(super) unsafe fn $name(src: *const u32, num_pixels: usize, dst: *mut u8) {
            const A: usize = $a;
            const B: usize = $b;
            const C: usize = $c;
            let mut i = 0;
            // SAFETY: a block is pixels `i..i + 16` with `i + 16 <= num_pixels`:
            // four registers of `src` and three of `dst`, inside both ranges. The
            // portable version gets what is left.
            unsafe {
                while i + 16 <= num_pixels {
                    let v0 = load(src.add(i));
                    let v1 = load(src.add(i + 4));
                    let v2 = load(src.add(i + 8));
                    let v3 = load(src.add(i + 12));
                    let out0 = i8x16_shuffle::<
                        A, B, C, { A + 4 }, { B + 4 }, { C + 4 },
                        { A + 8 }, { B + 8 }, { C + 8 }, { A + 12 }, { B + 12 }, { C + 12 },
                        { A + 16 }, { B + 16 }, { C + 16 }, { A + 20 },
                    >(v0, v1);
                    let out1 = i8x16_shuffle::<
                        { B + 4 }, { C + 4 }, { A + 8 }, { B + 8 }, { C + 8 },
                        { A + 12 }, { B + 12 }, { C + 12 }, { A + 16 }, { B + 16 }, { C + 16 },
                        { A + 20 }, { B + 20 }, { C + 20 }, { A + 24 }, { B + 24 },
                    >(v1, v2);
                    let out2 = i8x16_shuffle::<
                        { C + 8 }, { A + 12 }, { B + 12 }, { C + 12 },
                        { A + 16 }, { B + 16 }, { C + 16 }, { A + 20 }, { B + 20 }, { C + 20 },
                        { A + 24 }, { B + 24 }, { C + 24 }, { A + 28 }, { B + 28 }, { C + 28 },
                    >(v2, v3);
                    let dst = dst.add(3 * i);
                    v128_store(dst.cast(), out0);
                    v128_store(dst.add(16).cast(), out1);
                    v128_store(dst.add(32).cast(), out2);
                    i += 16;
                }
                portable::$name(src.add(i), num_pixels - i, dst.add(3 * i));
            }
        }
    )*};
}

convert_to_24b! {
    convert_bgra_to_rgb: 2, 1, 0;
    convert_bgra_to_bgr: 0, 1, 2;
}

/// # Safety
///
/// As for [`super::Convert`], with four bytes per pixel.
pub(super) unsafe fn convert_bgra_to_rgba(src: *const u32, num_pixels: usize, dst: *mut u8) {
    let red_and_blue = i32x4_splat(0x00ff_00ff);
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 4` with `i + 4 <= num_pixels`: 16
    // bytes of both ranges. The portable version gets what is left.
    unsafe {
        while i + 4 <= num_pixels {
            let v = load(src.add(i));
            let swapped = i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(v, v);
            let v = v128_bitselect(swapped, v, red_and_blue);
            v128_store(dst.add(4 * i).cast(), v);
            i += 4;
        }
        portable::convert_bgra_to_rgba(src.add(i), num_pixels - i, dst.add(4 * i));
    }
}
