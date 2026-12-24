// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_neon.c and
// ExtractGreen_NEON from src/dsp/alpha_processing_neon.c.
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; AArch64 only, so the green
// shuffles are always one table lookup; only the kernels the decoder calls are
// here; Predictor11 works on two possible pixels at a time; Predictors 12 and
// 13 work on bytes; `look_up_rgb` and `look_up_rgba` are new.

//! NEON kernels. Each does blocks of 4 or 16 pixels and leaves the rest of the
//! row to the portable version.

use std::arch::aarch64::*;
use std::arch::asm;

use super::portable::{self, ARGB_BLACK};
use super::{Colors, Multipliers, PredictorAdd, PredictorBlock};

/// Four pixels as bytes.
///
/// # Safety
///
/// `p[..4]` is readable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load(p: *const u32) -> uint8x16_t {
    // SAFETY: the caller vouches for the 16 bytes, and no alignment beyond
    // that of `u32` is needed.
    vreinterpretq_u8_u32(unsafe { vld1q_u32(p) })
}

/// # Safety
///
/// `p[..4]` is writable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store(p: *mut u32, v: uint8x16_t) {
    // SAFETY: the caller vouches for the 16 bytes.
    unsafe { vst1q_u32(p, vreinterpretq_u32_u8(v)) }
}

/// One pixel in all four lanes.
#[inline]
#[target_feature(enable = "neon")]
fn splat(pixel: u32) -> uint8x16_t {
    vreinterpretq_u8_u32(vdupq_n_u32(pixel))
}

/// D|C|B|A -> C|B|A|D
#[inline]
#[target_feature(enable = "neon")]
fn rotate32_left(l: uint8x16_t) -> uint8x16_t {
    vextq_u8::<12>(l, l)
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
        #[target_feature(enable = "neon")]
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
                    store(out.add(i), vaddq_u8(src, $prediction));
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
    predictor_add8: |top| vhaddq_u8(load(top), load(top.sub(1)));
    /// Predictor9: average T TR.
    predictor_add9: |top| vhaddq_u8(load(top), load(top.add(1)));
}

/// Predictor0: opaque black.
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[target_feature(enable = "neon")]
pub(super) unsafe fn predictor_add0(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    let black = splat(ARGB_BLACK);
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 4` with `i + 4 <= num_pixels`, inside
    // `input[..num_pixels]` and `out[..num_pixels]`. The portable version gets
    // the ranges that are left.
    unsafe {
        while i + 4 <= num_pixels {
            store(out.add(i), vaddq_u8(load(input.add(i)), black));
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
#[target_feature(enable = "neon")]
pub(super) unsafe fn predictor_add1(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    let zero = splat(0);
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 4` with `i + 4 <= num_pixels`, inside
    // `input[..num_pixels]` and `out[..num_pixels]`; `out[i - 1]` is `out[-1]`
    // or a pixel already written. The portable version gets the ranges that
    // are left.
    unsafe {
        while i + 4 <= num_pixels {
            // a | b | c | d
            let src = load(input.add(i));
            // 0 | a | b | c
            let shift0 = vextq_u8::<12>(zero, src);
            // a | a + b | b + c | c + d
            let sum0 = vaddq_u8(src, shift0);
            // 0 | 0 | a | a + b
            let shift1 = vextq_u8::<8>(zero, sum0);
            // a | a + b | a + b + c | a + b + c + d
            let sum1 = vaddq_u8(sum0, shift1);
            let prev = splat(*out.add(i).sub(1));
            store(out.add(i), vaddq_u8(sum1, prev));
            i += 4;
        }
        portable::predictor_add1(input.add(i), upper.add(i), num_pixels - i, out.add(i));
    }
}

/// Defines a `PredictorAdd` that needs the pixel to the left, so goes one
/// pixel at a time. `$setup` runs once per block and declares what `$res`
/// uses. `$res` gives the output for all four lanes, of which one is kept.
macro_rules! predictor_from_left {
    ($($(#[$doc:meta])* $name:ident:
        |$left:ident, $top:ident, $src:ident| { $($setup:stmt;)* } $res:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// As for [`super::PredictorAdd`].
        #[target_feature(enable = "neon")]
        pub(super) unsafe fn $name(
            input: *const u32,
            upper: *const u32,
            num_pixels: usize,
            out: *mut u32,
        ) {
            let mut i = 0;
            // SAFETY: `out[-1]` is readable. A block is pixels `i..i + 4` with
            // `i + 4 <= num_pixels`, so it reads no further than
            // `upper[-1..=num_pixels]` and `input[..num_pixels]`, and writes
            // inside `out[..num_pixels]`. The portable version gets the ranges
            // that are left.
            unsafe {
                let mut $left = splat(*out.sub(1));
                while i + 4 <= num_pixels {
                    let $src = load(input.add(i));
                    let $top = upper.add(i);
                    $($setup)*
                    predictor_from_left!(@lanes $left, out.add(i), $res, 0 1 2 3);
                    i += 4;
                }
                portable::$name(input.add(i), upper.add(i), num_pixels - i, out.add(i));
            }
        }
    )*};
    (@lanes $left:ident, $out:expr, $res:expr, $($lane:literal)*) => {$(
        let res: uint8x16_t = $res;
        vst1q_lane_u32::<$lane>($out.add($lane), vreinterpretq_u32_u8(res));
        $left = rotate32_left(res);
    )*};
}

predictor_from_left! {
    /// Predictor5: average(average(left, TR), T).
    predictor_add5: |l, top, src| {
        let t = load(top);
        let tr = load(top.add(1));
    } vaddq_u8(vhaddq_u8(vhaddq_u8(l, tr), t), src);
    /// Predictor6: average(left, TL).
    predictor_add6: |l, top, src| {
        let tl = load(top.sub(1));
    } vaddq_u8(vhaddq_u8(l, tl), src);
    /// Predictor7: average(left, T).
    predictor_add7: |l, top, src| {
        let t = load(top);
    } vaddq_u8(vhaddq_u8(l, t), src);
    /// Predictor10: average of (average of (L,TL), average of (T, TR)).
    predictor_add10: |l, top, src| {
        let tl = load(top.sub(1));
        let avg_ttr = vhaddq_u8(load(top), load(top.add(1)));
    } vaddq_u8(vhaddq_u8(avg_ttr, vhaddq_u8(l, tl)), src);
}

/// The pixel at `p` in the low lane, and zeros.
///
/// # Safety
///
/// `p` is readable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load1(p: *const u32) -> uint8x8_t {
    // SAFETY: the caller vouches for the pixel.
    vcreate_u8(u64::from(unsafe { *p }))
}

/// The sum of the absolute differences of two pixels in the low lanes, whose
/// other lanes are zero.
#[inline]
#[target_feature(enable = "neon")]
fn distance(a: uint8x8_t, b: uint8x8_t) -> uint64x1_t {
    let sum: uint64x1_t;
    // SAFETY: the instruction is in NEON and changes only its output register.
    // The intrinsic for it moves the sum to a general register.
    unsafe {
        asm!(
            "uaddlv {sum:h}, {diff:v}.8b",
            sum = lateout(vreg) sum,
            diff = in(vreg) vabd_u8(a, b),
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    sum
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
#[target_feature(enable = "neon")]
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
        // Whether this pixel is predicted from the top: |L - TL| <= |T - TL|.
        let mut from_top = vcle_u64(distance(left, top_left), distance(top, top_left));
        for i in 0..num_pixels {
            let src = load1(input.add(i));
            let if_top = vadd_u8(top, src);
            let if_left = vadd_u8(left, src);
            left = vbsl_u8(vreinterpret_u8_u64(from_top), if_top, if_left);
            vst1_lane_u32::<0>(out.add(i), vreinterpret_u32_u8(left));

            let top_left = top;
            top = load1(upper.add(i + 1));
            let top_distance = distance(top, top_left);
            let next_if_top = vcle_u64(distance(if_top, top_left), top_distance);
            let next_if_left = vcle_u64(distance(if_left, top_left), top_distance);
            from_top = vbsl_u64(from_top, next_if_top, next_if_left);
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
#[target_feature(enable = "neon")]
pub(super) unsafe fn predictor_add12(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    // SAFETY: `i < num_pixels`, so that this reads `upper[-1..num_pixels]`,
    // `out[-1]` and `input[..num_pixels]` and writes `out[..num_pixels]`. A
    // residual is read before its pixel is written.
    unsafe {
        let mut left = load1(out.sub(1));
        let mut top_left = load1(upper.sub(1));
        for i in 0..num_pixels {
            let top = load1(upper.add(i));
            let lowest = vqsub_u8(top_left, top);
            let highest = vmvn_u8(vqsub_u8(top, top_left));
            let change = vadd_u8(vsub_u8(top, top_left), load1(input.add(i)));
            left = vadd_u8(vmax_u8(vmin_u8(left, highest), lowest), change);
            vst1_lane_u32::<0>(out.add(i), vreinterpret_u32_u8(left));
            top_left = top;
        }
    }
}

/// Predictor13: ClampedAddSubtractHalf.
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[target_feature(enable = "neon")]
pub(super) unsafe fn predictor_add13(
    input: *const u32,
    upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    // SAFETY: as for `predictor_add12`.
    unsafe {
        let mut left = load1(out.sub(1));
        let mut top_left = load1(upper.sub(1));
        for i in 0..num_pixels {
            let top = load1(upper.add(i));
            let average = vhadd_u8(left, top);
            // Half the difference, rounded down, and rounded up for where it
            // is below zero, and TL is not zero.
            let down = vhsub_u8(average, top_left);
            let up = vhsub_u8(average, vsub_u8(top_left, vdup_n_u8(1)));
            let half = vbsl_u8(vcgt_u8(top_left, average), up, down);
            let prediction = vsqadd_u8(average, vreinterpret_s8_u8(half));
            left = vadd_u8(prediction, load1(input.add(i)));
            vst1_lane_u32::<0>(out.add(i), vreinterpret_u32_u8(left));
            top_left = top;
        }
    }
}

/// Rows and columns of four by four pixels swapped.
#[inline]
#[target_feature(enable = "neon")]
fn transpose(v: [uint8x16_t; 4]) -> [uint8x16_t; 4] {
    let [a, b, c, d] = v.map(|v| vreinterpretq_u32_u8(v));
    let (ab0, ab1) = (vtrn1q_u32(a, b), vtrn2q_u32(a, b));
    let (cd0, cd1) = (vtrn1q_u32(c, d), vtrn2q_u32(c, d));
    let pair = |v| vreinterpretq_u64_u32(v);
    [
        vreinterpretq_u8_u64(vtrn1q_u64(pair(ab0), pair(cd0))),
        vreinterpretq_u8_u64(vtrn1q_u64(pair(ab1), pair(cd1))),
        vreinterpretq_u8_u64(vtrn2q_u64(pair(ab0), pair(cd0))),
        vreinterpretq_u8_u64(vtrn2q_u64(pair(ab1), pair(cd1))),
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
#[target_feature(enable = "neon")]
unsafe fn predictor_add_rows<const GROUPS: usize>(
    input: *const u32,
    out: *mut u32,
    stride: usize,
    num_pixels: usize,
    add: PredictorAdd,
    predict: impl Fn(uint8x16_t, uint8x16_t, uint8x16_t) -> uint8x16_t,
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

        let mut left = [splat(0); GROUPS];
        let mut top_left = [splat(0); GROUPS];
        for g in 0..GROUPS {
            let lefts: [u32; 4] = std::array::from_fn(|i| *out.add(at(4 * g + i, rows - 1)).sub(1));
            let top_lefts: [u32; 4] =
                std::array::from_fn(|i| *out.add(at(4 * g + i, rows - 1)).sub(stride + 1));
            left[g] = load(lefts.as_ptr());
            top_left[g] = load(top_lefts.as_ptr());
        }

        let mut x = rows - 1;
        while x + 4 <= num_pixels {
            let mut pixels = [[splat(0); 4]; GROUPS];
            for (g, pixels) in pixels.iter_mut().enumerate() {
                *pixels = transpose([
                    load(input.add(at(4 * g, x))),
                    load(input.add(at(4 * g + 1, x))),
                    load(input.add(at(4 * g + 2, x))),
                    load(input.add(at(4 * g + 3, x))),
                ]);
            }
            let mut above = load(out.add(x).sub(stride));
            #[allow(
                clippy::needless_range_loop,
                reason = "the index is a position in every group"
            )]
            for step in 0..4 {
                // The next pixel above the first row, in the last lane.
                above = vextq_u8::<4>(above, above);
                // From the last group, for the previous pixels of the one
                // before it.
                for g in (0..GROUPS).rev() {
                    let before = if g == 0 { above } else { left[g - 1] };
                    // What was to the left of a row is above the next one.
                    let top = vextq_u8::<12>(before, left[g]);
                    let prediction = predict(left[g], top, top_left[g]);
                    left[g] = vaddq_u8(prediction, pixels[g][step]);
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
    ($($(#[$doc:meta])* $name:ident, $add:ident:
        |$left:ident, $top:ident, $top_left:ident| $prediction:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// As for [`super::PredictorAddRows`], with `4 * GROUPS` rows.
        #[target_feature(enable = "neon")]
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

/// The sum of the absolute differences of the bytes in each pixel.
#[inline]
#[target_feature(enable = "neon")]
fn distances(a: uint8x16_t, b: uint8x16_t) -> uint32x4_t {
    vpaddlq_u16(vpaddlq_u8(vabdq_u8(a, b)))
}

predictor_rows! {
    /// Predictor6.
    predictor_rows6, predictor_add6: |left, _top, top_left| vhaddq_u8(left, top_left);
    /// Predictor7.
    predictor_rows7, predictor_add7: |left, top, _top_left| vhaddq_u8(left, top);
    /// Predictor11.
    predictor_rows11, predictor_add11: |left, top, top_left| {
        let from_top = vcleq_u32(distances(left, top_left), distances(top, top_left));
        vbslq_u8(vreinterpretq_u8_u32(from_top), top, left)
    };
    /// Predictor12.
    predictor_rows12, predictor_add12: |left, top, top_left| {
        let more = vqsubq_u8(top, top_left);
        let less = vqsubq_u8(top_left, top);
        vqsubq_u8(vqaddq_u8(left, more), less)
    };
    /// Predictor13.
    predictor_rows13, predictor_add13: |left, top, top_left| {
        let average = vhaddq_u8(left, top);
        let down = vhsubq_u8(average, top_left);
        let up = vhsubq_u8(average, vsubq_u8(top_left, vdupq_n_u8(1)));
        let half = vbslq_u8(vcgtq_u8(top_left, average), up, down);
        vsqaddq_u8(average, vreinterpretq_s8_u8(half))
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

/// # Safety
///
/// As for [`super::AddGreen`].
#[target_feature(enable = "neon")]
pub(super) unsafe fn add_green_to_blue_and_red(src: *const u32, num_pixels: usize, dst: *mut u32) {
    // 255 = the byte is zeroed.
    const GREEN_SHUFFLE: [u8; 16] = [
        1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
    ];
    let mut i = 0;
    // SAFETY: the table is 16 bytes. A block is pixels `i..i + 4` with
    // `i + 4 <= num_pixels`, inside both ranges, and the portable version gets
    // what is left.
    unsafe {
        let shuffle = vld1q_u8(GREEN_SHUFFLE.as_ptr());
        while i + 4 <= num_pixels {
            let argb = load(src.add(i));
            let greens = vqtbl1q_u8(argb, shuffle);
            store(dst.add(i), vaddq_u8(argb, greens));
            i += 4;
        }
        portable::add_green_to_blue_and_red(src.add(i), num_pixels - i, dst.add(i));
    }
}

/// # Safety
///
/// As for [`super::TransformColorInverse`].
#[target_feature(enable = "neon")]
pub(super) unsafe fn transform_color_inverse(
    m: Multipliers,
    src: *const u32,
    num_pixels: usize,
    dst: *mut u32,
) {
    // 255 = the byte is zeroed.
    const G0G0_SHUFFLE: [u8; 16] = [
        255, 1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13,
    ];
    // Sign-extended multiplying constants, pre-shifted by 6.
    let cst = |x: i8| (i16::from(x) << 8) >> 6;
    let (gb, gr, rb) = (
        cst(m.green_to_blue),
        cst(m.green_to_red),
        cst(m.red_to_blue),
    );
    let rb_lanes = [gb, gr, gb, gr, gb, gr, gb, gr];
    let b2_lanes = [0, rb, 0, rb, 0, rb, 0, rb];
    let mask_ag = vdupq_n_u32(0xff00_ff00);
    let mut i = 0;
    // SAFETY: the tables are 16 bytes each. A block is pixels `i..i + 4` with
    // `i + 4 <= num_pixels`, inside both ranges, and the portable version gets
    // what is left.
    unsafe {
        let mults_rb = vld1q_s16(rb_lanes.as_ptr());
        let mults_b2 = vld1q_s16(b2_lanes.as_ptr());
        let shuffle = vld1q_u8(G0G0_SHUFFLE.as_ptr());
        while i + 4 <= num_pixels {
            let input = load(src.add(i));
            let a0g0 = vandq_u32(vreinterpretq_u32_u8(input), mask_ag);
            // 0 g 0 g
            let greens = vqtbl1q_u8(input, shuffle);
            // x dr  x db1
            let a = vqdmulhq_s16(vreinterpretq_s16_u8(greens), mults_rb);
            // x r'  x   b'
            let b = vaddq_s8(vreinterpretq_s8_u8(input), vreinterpretq_s8_s16(a));
            // r' 0   b' 0
            let c = vshlq_n_s16::<8>(vreinterpretq_s16_s8(b));
            // x db2  0  0
            let d = vqdmulhq_s16(c, mults_b2);
            // 0  x db2  0
            let e = vshrq_n_u32::<8>(vreinterpretq_u32_s16(d));
            // r' x  b'' 0
            let f = vaddq_s8(vreinterpretq_s8_u32(e), vreinterpretq_s8_s16(c));
            // 0  r'  0  b''
            let g = vshrq_n_u16::<8>(vreinterpretq_u16_s8(f));
            vst1q_u32(dst.add(i), vorrq_u32(vreinterpretq_u32_u16(g), a0g0));
            i += 4;
        }
        portable::transform_color_inverse(m, src.add(i), num_pixels - i, dst.add(i));
    }
}

/// # Safety
///
/// As for [`super::Convert`], with three bytes per pixel.
#[target_feature(enable = "neon")]
pub(super) unsafe fn convert_bgra_to_rgb(src: *const u32, num_pixels: usize, dst: *mut u8) {
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 16` with `i + 16 <= num_pixels`: 64
    // bytes of `src` and 48 of `dst`, inside both ranges. The portable version
    // gets what is left.
    unsafe {
        while i + 16 <= num_pixels {
            let uint8x16x4_t(b, g, r, _) = vld4q_u8(src.add(i).cast());
            vst3q_u8(dst.add(3 * i), uint8x16x3_t(r, g, b));
            i += 16;
        }
        portable::convert_bgra_to_rgb(src.add(i), num_pixels - i, dst.add(3 * i));
    }
}

/// # Safety
///
/// As for [`super::Convert`], with three bytes per pixel.
#[target_feature(enable = "neon")]
pub(super) unsafe fn convert_bgra_to_bgr(src: *const u32, num_pixels: usize, dst: *mut u8) {
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 16` with `i + 16 <= num_pixels`: 64
    // bytes of `src` and 48 of `dst`, inside both ranges. The portable version
    // gets what is left.
    unsafe {
        while i + 16 <= num_pixels {
            let uint8x16x4_t(b, g, r, _) = vld4q_u8(src.add(i).cast());
            vst3q_u8(dst.add(3 * i), uint8x16x3_t(b, g, r));
            i += 16;
        }
        portable::convert_bgra_to_bgr(src.add(i), num_pixels - i, dst.add(3 * i));
    }
}

/// # Safety
///
/// As for [`super::Convert`], with four bytes per pixel.
#[target_feature(enable = "neon")]
pub(super) unsafe fn convert_bgra_to_rgba(src: *const u32, num_pixels: usize, dst: *mut u8) {
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 16` with `i + 16 <= num_pixels`: 64
    // bytes of both ranges. The portable version gets what is left.
    unsafe {
        while i + 16 <= num_pixels {
            let uint8x16x4_t(b, g, r, a) = vld4q_u8(src.add(i).cast());
            vst4q_u8(dst.add(4 * i), uint8x16x4_t(r, g, b, a));
            i += 16;
        }
        portable::convert_bgra_to_rgba(src.add(i), num_pixels - i, dst.add(4 * i));
    }
}

/// # Safety
///
/// As for [`super::LookUp`], with three bytes per pixel.
#[target_feature(enable = "neon")]
pub(super) unsafe fn look_up_rgb(colors: &Colors, src: *const u8, num_pixels: usize, dst: *mut u8) {
    // SAFETY: what the caller vouches for is the same.
    unsafe {
        match colors.len {
            0..=64 => look_up::<1, 3>(colors, src, num_pixels, dst),
            65..=128 => look_up::<2, 3>(colors, src, num_pixels, dst),
            // More tables take longer than one colour at a time.
            _ => portable::look_up_rgb(colors, src, num_pixels, dst),
        }
    }
}

/// # Safety
///
/// As for [`super::LookUp`], with four bytes per pixel.
#[target_feature(enable = "neon")]
pub(super) unsafe fn look_up_rgba(
    colors: &Colors,
    src: *const u8,
    num_pixels: usize,
    dst: *mut u8,
) {
    // SAFETY: what the caller vouches for is the same.
    unsafe {
        match colors.len {
            0..=64 => look_up::<1, 4>(colors, src, num_pixels, dst),
            65..=128 => look_up::<2, 4>(colors, src, num_pixels, dst),
            _ => portable::look_up_rgba(colors, src, num_pixels, dst),
        }
    }
}

/// Pixels of `BYTES` bytes, 3 or 4, from `N` tables of 64 colours, 1 or 2, that
/// hold all that are not 0.
///
/// # Safety
///
/// As for [`super::LookUp`].
#[inline]
#[target_feature(enable = "neon")]
unsafe fn look_up<const N: usize, const BYTES: usize>(
    colors: &Colors,
    src: *const u8,
    num_pixels: usize,
    dst: *mut u8,
) {
    const { assert!(N <= 2 && (BYTES == 3 || BYTES == 4)) }
    let mut i = 0;
    // SAFETY: a table is 64 of a channel's 256 bytes, from `64 * k` on with
    // `k < N <= 2`. A block is pixels `i..i + 16` with `i + 16 <= num_pixels`: 16
    // bytes of `src` and `16 * BYTES` of `dst`, inside both ranges. The portable
    // version gets what is left.
    unsafe {
        let tables: [[uint8x16x4_t; N]; BYTES] = std::array::from_fn(|channel| {
            std::array::from_fn(|k| vld1q_u8_x4(colors.channels[channel].as_ptr().add(64 * k)))
        });
        while i + 16 <= num_pixels {
            let index = vld1q_u8(src.add(i));
            let mut v = [vdupq_n_u8(0); 4];
            for (value, tables) in v.iter_mut().zip(&tables) {
                *value = vqtbl4q_u8(tables[0], index);
                for (k, &table) in tables.iter().enumerate().skip(1) {
                    // An index that is below the table's wraps to one past it,
                    // and leaves the value as it is.
                    let index = vsubq_u8(index, vdupq_n_u8(64 * k as u8));
                    *value = vqtbx4q_u8(*value, table, index);
                }
            }
            if BYTES == 3 {
                vst3q_u8(dst.add(3 * i), uint8x16x3_t(v[0], v[1], v[2]));
            } else {
                vst4q_u8(dst.add(4 * i), uint8x16x4_t(v[0], v[1], v[2], v[3]));
            }
            i += 16;
        }
        let (src, dst) = (src.add(i), dst.add(BYTES * i));
        if BYTES == 3 {
            portable::look_up_rgb(colors, src, num_pixels - i, dst);
        } else {
            portable::look_up_rgba(colors, src, num_pixels - i, dst);
        }
    }
}
