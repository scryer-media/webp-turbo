// Ported from libwebp 1.6.0 (4fa2191): src/dsp/enc_neon.c, src/dsp/cost_neon.c, src/dsp/neon.h
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; only the AArch64
// variants; pointers became slices; the zigzag reordering looks up 16 bytes at
// a time; the transforms of two blocks, the texture distortion of a macroblock
// and the indices of the level costs are computed 8 values at a time; the
// predictions of a 4x4 block are tried two at a time, and the source is
// transformed once for all of them; the fixed
// costs of levels are part of the others; only the bins of a histogram that matter are
// counted; the chroma predictions are new; what is around the trellis search is new; bounds are checked once for a block;
// the quantisation of two blocks counts their levels.

//! The lossy encoder's kernels for AArch64 NEON.

use std::arch::aarch64::*;
use std::arch::asm;

use super::cost::{BAND_START, CTX_STRIDE, residual_cost_at};
use super::trellis::{MAX_TWICE_LEVEL, TrellisCoeffs, positions, search};
use super::*;

/// Returns `v`, and the compiler does not know that it does.
///
/// It rewrites intrinsics it can see through, at the cost of instructions in a
/// loop: factors that do not change are widened ahead of the products, constants
/// with equal halves become one, and pairwise additions are taken apart. A value
/// that comes from here is one it knows nothing about. Only the speed depends on
/// that, never the result, so nothing is wrong if a compiler sees through this
/// too.
///
/// `std::hint::black_box` is no substitute: it takes a vector through memory.
#[inline]
#[target_feature(enable = "neon")]
fn opaque(mut v: int16x8_t) -> int16x8_t {
    // SAFETY: the template is a comment, so nothing is executed. The one operand is
    // a vector register that holds an initialised `v` and is given back unchanged,
    // and every bit pattern is a valid `int16x8_t`. With no instruction there is no
    // access to memory, no use of the stack, no change of the flags and no effect
    // beside the output, which is what the options state. NEON, which the register
    // class needs, is enabled for this function.
    unsafe { asm!("/* {0:v} */", inout(vreg) v, options(pure, nomem, nostack, preserves_flags)) };
    v
}

#[inline]
#[target_feature(enable = "neon")]
fn opaque_u8(v: uint8x16_t) -> uint8x16_t {
    vreinterpretq_u8_s16(opaque(vreinterpretq_s16_u8(v)))
}

//------------------------------------------------------------------------------
// Loads and stores

#[inline]
#[target_feature(enable = "neon")]
fn load16(src: &[u8]) -> uint8x16_t {
    let src = &src[..16];
    // SAFETY: `src` is 16 bytes.
    unsafe { vld1q_u8(src.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load8(src: &[u8]) -> uint8x8_t {
    let src = &src[..8];
    // SAFETY: `src` is 8 bytes.
    unsafe { vld1_u8(src.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store16(dst: &mut [u8], v: uint8x16_t) {
    let dst = &mut dst[..16];
    // SAFETY: `dst` is 16 writable bytes.
    unsafe { vst1q_u8(dst.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store8(dst: &mut [u8], v: uint8x8_t) {
    let dst = &mut dst[..8];
    // SAFETY: `dst` is 8 writable bytes.
    unsafe { vst1_u8(dst.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_s16(src: &[i16]) -> int16x8_t {
    let src = &src[..8];
    // SAFETY: `src` is 8 values.
    unsafe { vld1q_s16(src.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store_s16(dst: &mut [i16], v: int16x8_t) {
    let dst = &mut dst[..8];
    // SAFETY: `dst` is 8 writable values.
    unsafe { vst1q_s16(dst.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_u16(src: &[u16]) -> uint16x8_t {
    let src = &src[..8];
    // SAFETY: `src` is 8 values.
    unsafe { vld1q_u16(src.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store_u16(dst: &mut [u16], v: uint16x8_t) {
    let dst = &mut dst[..8];
    // SAFETY: `dst` is 8 writable values.
    unsafe { vst1q_u16(dst.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_u32(src: &[u32]) -> uint32x4_t {
    let src = &src[..4];
    // SAFETY: `src` is 4 values.
    unsafe { vld1q_u32(src.as_ptr()) }
}

#[inline]
fn row4(src: &[u8], y: usize) -> u32 {
    let src = &src[y * BPS..][..4];
    u32::from_ne_bytes([src[0], src[1], src[2], src[3]])
}

// Load all 4x4 pixels into a single variable.
#[inline]
#[target_feature(enable = "neon")]
fn load4x4(src: &[u8]) -> uint8x16_t {
    let src = &src[..3 * BPS + 4];
    let out = vdupq_n_u32(row4(src, 0));
    let out = vsetq_lane_u32::<1>(row4(src, 1), out);
    let out = vsetq_lane_u32::<2>(row4(src, 2), out);
    let out = vsetq_lane_u32::<3>(row4(src, 3), out);
    vreinterpretq_u8_u32(out)
}

//------------------------------------------------------------------------------
// Transforms (Paragraph 14.4)

const C1: i16 = 20091;
const C2: i16 = (35468 / 2) as i16; // half of the constant

// Performs unsigned 8b saturation on 'dst01' and 'dst23' storing the result
// to the corresponding rows of 'dst'.
#[inline]
#[target_feature(enable = "neon")]
fn saturate_and_store4x4(dst: &mut [u8], dst01: int16x8_t, dst23: int16x8_t) {
    // Unsigned saturate to 8b.
    let dst01 = vreinterpret_u32_u8(vqmovun_s16(dst01));
    let dst23 = vreinterpret_u32_u8(vqmovun_s16(dst23));

    // Store the results.
    let dst = &mut dst[..3 * BPS + 4];
    let mut store = |y: usize, v: u32| dst[y * BPS..][..4].copy_from_slice(&v.to_ne_bytes());
    store(0, vget_lane_u32::<0>(dst01));
    store(1, vget_lane_u32::<1>(dst01));
    store(2, vget_lane_u32::<0>(dst23));
    store(3, vget_lane_u32::<1>(dst23));
}

#[inline]
#[target_feature(enable = "neon")]
fn add4x4(row01: int16x8_t, row23: int16x8_t, reference: &[u8], dst: &mut [u8]) {
    let samples = load4x4(reference);
    // Convert to 16b.
    let dst01 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(samples)));
    let dst23 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(samples)));

    // Descale with rounding.
    let out01 = vrsraq_n_s16::<3>(dst01, row01);
    let out23 = vrsraq_n_s16::<3>(dst23, row23);
    // Add the inverse transform.
    saturate_and_store4x4(dst, out01, out23);
}

/// The low halves of both.
#[inline]
#[target_feature(enable = "neon")]
fn zip_low(a: int16x8_t, b: int16x8_t) -> int16x8_t {
    vcombine_s16(vget_low_s16(a), vget_low_s16(b))
}

/// The high halves of both.
#[inline]
#[target_feature(enable = "neon")]
fn zip_high(a: int16x8_t, b: int16x8_t) -> int16x8_t {
    vcombine_s16(vget_high_s16(a), vget_high_s16(b))
}

#[inline]
#[target_feature(enable = "neon")]
fn transpose8x2(in0: int16x8_t, in1: int16x8_t) -> int16x8x2_t {
    // a0 a1 a2 a3 | b0 b1 b2 b3   => a0 b0 c0 d0 | a1 b1 c1 d1
    // c0 c1 c2 c3 | d0 d1 d2 d3      a2 b2 c2 d2 | a3 b3 c3 d3
    let tmp0 = vzipq_s16(in0, in1); // a0 c0 a1 c1 a2 c2 ...
    // b0 d0 b1 d1 b2 d2 ...
    vzipq_s16(tmp0.0, tmp0.1)
}

#[inline]
#[target_feature(enable = "neon")]
fn transform_pass(rows: int16x8x2_t) -> int16x8x2_t {
    // {rows} = in0 | in4
    //          in8 | in12
    // b1 = in4 | in12
    let b1 = vcombine_s16(vget_high_s16(rows.0), vget_high_s16(rows.1));
    // c0 = C1 * in4 | C1 * in12
    // c1 = C2 * in4 | C2 * in12
    let c0 = vsraq_n_s16::<1>(b1, vqdmulhq_n_s16(b1, C1));
    let c1 = vqdmulhq_n_s16(b1, C2);
    let a = vqadd_s16(vget_low_s16(rows.0), vget_low_s16(rows.1)); // in0 + in8
    let b = vqsub_s16(vget_low_s16(rows.0), vget_low_s16(rows.1)); // in0 - in8
    // c = C2 * in4 - C1 * in12
    // d = C1 * in4 + C2 * in12
    let c = vqsub_s16(vget_low_s16(c1), vget_high_s16(c0));
    let d = vqadd_s16(vget_low_s16(c0), vget_high_s16(c1));
    let d0 = vcombine_s16(a, b); // d0 = a | b
    let d1 = vcombine_s16(d, c); // d1 = d | c
    let e0 = vqaddq_s16(d0, d1); // a+d | b+c
    let e_tmp = vqsubq_s16(d0, d1); // a-d | b-c
    let e1 = vcombine_s16(vget_high_s16(e_tmp), vget_low_s16(e_tmp));
    transpose8x2(e0, e1)
}

#[inline]
#[target_feature(enable = "neon")]
fn itransform_one(reference: &[u8], input: &[i16], dst: &mut [u8]) {
    let rows = int16x8x2_t(load_s16(input), load_s16(&input[8..]));
    let rows = transform_pass(transform_pass(rows));
    add4x4(rows.0, rows.1, reference, dst);
}

// Two 4x4 matrices side by side.
#[inline]
#[target_feature(enable = "neon")]
fn transform_pass_two(rows: [int16x8_t; 4], k: int16x8_t) -> [int16x8_t; 4] {
    let mul1 = |v: int16x8_t| vsraq_n_s16::<1>(v, vqdmulhq_laneq_s16::<2>(v, k));
    let mul2 = |v: int16x8_t| vqdmulhq_laneq_s16::<3>(v, k);
    let a = vqaddq_s16(rows[0], rows[2]);
    let b = vqsubq_s16(rows[0], rows[2]);
    let c = vqsubq_s16(mul2(rows[1]), mul1(rows[3]));
    let d = vqaddq_s16(mul1(rows[1]), mul2(rows[3]));
    disto_transpose4x4([
        vqaddq_s16(a, d),
        vqaddq_s16(b, c),
        vqsubq_s16(b, c),
        vqsubq_s16(a, d),
    ])
}

/// The factors of the transforms.
#[inline]
#[target_feature(enable = "neon")]
fn multipliers() -> int16x8_t {
    opaque(load_s16(&[2217, 5352, C1, C2, 0, 0, 0, 0]))
}

/// The rows of the coefficients of two blocks, side by side.
#[inline]
#[target_feature(enable = "neon")]
fn load_two_blocks(input: &[i16]) -> [int16x8_t; 4] {
    let input = &input[..32];
    let (a01, a23) = (load_s16(input), load_s16(&input[8..]));
    let (b01, b23) = (load_s16(&input[16..]), load_s16(&input[24..]));
    [
        zip_low(a01, b01),
        zip_high(a01, b01),
        zip_low(a23, b23),
        zip_high(a23, b23),
    ]
}

/// The inverse transform of two blocks side by side added to their predictions, all
/// in rows.
#[inline]
#[target_feature(enable = "neon")]
fn itransform_rows(
    reference: [uint8x8_t; 4],
    input: [int16x8_t; 4],
    k: int16x8_t,
) -> [uint8x8_t; 4] {
    let rows = transform_pass_two(transform_pass_two(input, k), k);
    let add = |y: usize| {
        // Convert to 16b, descale with rounding and add.
        let samples = vreinterpretq_s16_u16(vmovl_u8(reference[y]));
        vqmovun_s16(vrsraq_n_s16::<3>(samples, rows[y]))
    };
    [add(0), add(1), add(2), add(3)]
}

#[inline]
#[target_feature(enable = "neon")]
fn itransform_two(reference: &[u8], input: &[i16], dst: &mut [u8]) {
    let rows = itransform_rows(load4x8(reference), load_two_blocks(input), multipliers());
    let dst = &mut dst[..3 * BPS + 8];
    for (y, row) in rows.into_iter().enumerate() {
        store8(&mut dst[y * BPS..], row);
    }
}

#[target_feature(enable = "neon")]
fn itransform(reference: &[u8], input: &[i16], dst: &mut [u8], do_two: bool) {
    if do_two {
        itransform_two(reference, input, dst);
    } else {
        itransform_one(reference, input, dst);
    }
}

// Forward transform.

#[inline]
#[target_feature(enable = "neon")]
fn transpose4x4_s16(
    a: int16x4_t,
    b: int16x4_t,
    c: int16x4_t,
    d: int16x4_t,
) -> (int16x8_t, int16x8_t) {
    let ab = vtrn_s16(a, b);
    let cd = vtrn_s16(c, d);
    let tmp02 = vtrn_s32(vreinterpret_s32_s16(ab.0), vreinterpret_s32_s16(cd.0));
    let tmp13 = vtrn_s32(vreinterpret_s32_s16(ab.1), vreinterpret_s32_s16(cd.1));
    let out01 = vcombine_s32(tmp02.0, tmp13.0);
    let out32 = vcombine_s32(tmp13.1, tmp02.1);
    (vreinterpretq_s16_s32(out01), vreinterpretq_s16_s32(out32))
}

#[inline]
#[target_feature(enable = "neon")]
fn ftransform(src: &[u8], reference: &[u8], out: &mut [i16]) {
    // working 4x4 int16 variables
    let s0 = load4x4(src);
    let r0 = load4x4(reference);
    let d0d1 = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(s0), vget_low_u8(r0)));
    let d2d3 = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(s0), vget_high_u8(r0)));
    let (d0d1, d3d2) = transpose4x4_s16(
        vget_low_s16(d0d1),
        vget_high_s16(d0d1),
        vget_low_s16(d2d3),
        vget_high_s16(d2d3),
    );

    // 1rst pass
    let a0a1 = vaddq_s16(d0d1, d3d2); // d0+d3 | d1+d2   (=a0|a1)
    let a3a2 = vsubq_s16(d0d1, d3d2); // d0-d3 | d1-d2   (=a3|a2)
    let a0a1_2 = vshlq_n_s16::<3>(a0a1);
    let tmp0 = vadd_s16(vget_low_s16(a0a1_2), vget_high_s16(a0a1_2));
    let tmp2 = vsub_s16(vget_low_s16(a0a1_2), vget_high_s16(a0a1_2));
    let a3_2217 = vmull_n_s16(vget_low_s16(a3a2), 2217);
    let a2_2217 = vmull_n_s16(vget_high_s16(a3a2), 2217);
    let a2_p_a3 = vmlal_n_s16(a2_2217, vget_low_s16(a3a2), 5352);
    let a3_m_a2 = vmlsl_n_s16(a3_2217, vget_high_s16(a3a2), 5352);
    let tmp1 = vshrn_n_s32::<9>(vaddq_s32(a2_p_a3, vdupq_n_s32(1812)));
    let tmp3 = vshrn_n_s32::<9>(vaddq_s32(a3_m_a2, vdupq_n_s32(937)));
    let (d0d1, d3d2) = transpose4x4_s16(tmp0, tmp1, tmp2, tmp3);

    // 2nd pass
    // the (1<<16) addition is for the replacement: a3!=0  <-> 1-(a3==0)
    let cst12000 = vdupq_n_s32(12000 + (1 << 16));
    let cst51000 = vdupq_n_s32(51000);
    let a0a1 = vaddq_s16(d0d1, d3d2); // d0+d3 | d1+d2   (=a0|a1)
    let a3a2 = vsubq_s16(d0d1, d3d2); // d0-d3 | d1-d2   (=a3|a2)
    let a0_k7 = vadd_s16(vget_low_s16(a0a1), vdup_n_s16(7));
    let out0 = vshr_n_s16::<4>(vadd_s16(a0_k7, vget_high_s16(a0a1)));
    let out2 = vshr_n_s16::<4>(vsub_s16(a0_k7, vget_high_s16(a0a1)));
    let a3_2217 = vmull_n_s16(vget_low_s16(a3a2), 2217);
    let a2_2217 = vmull_n_s16(vget_high_s16(a3a2), 2217);
    let a2_p_a3 = vmlal_n_s16(a2_2217, vget_low_s16(a3a2), 5352);
    let a3_m_a2 = vmlsl_n_s16(a3_2217, vget_high_s16(a3a2), 5352);
    let tmp1 = vaddhn_s32(a2_p_a3, cst12000);
    let out3 = vaddhn_s32(a3_m_a2, cst51000);
    let a3_eq_0 = vreinterpret_s16_u16(vceq_s16(vget_low_s16(a3a2), vdup_n_s16(0)));
    let out1 = vadd_s16(tmp1, a3_eq_0);
    store_s16(out, vcombine_s16(out0, out1));
    store_s16(&mut out[8..], vcombine_s16(out2, out3));
}

#[inline]
#[target_feature(enable = "neon")]
fn ftransform2(src: &[u8], reference: &[u8], out: &mut [i16]) {
    let src = &src[..3 * BPS + 8];
    let row = |y: usize| load8(&src[y * BPS..]);
    let rows = ftransform_rows(
        [row(0), row(1), row(2), row(3)],
        load4x8(reference),
        multipliers(),
    );
    store_two_blocks(rows, out);
}

/// Four rows of eight samples, with the stride `BPS`.
#[inline]
#[target_feature(enable = "neon")]
fn load4x8(src: &[u8]) -> [uint8x8_t; 4] {
    let src = &src[..3 * BPS + 8];
    let row = |y: usize| load8(&src[y * BPS..]);
    [row(0), row(1), row(2), row(3)]
}

/// Stores the rows of two blocks side by side as one block after the other.
#[inline]
#[target_feature(enable = "neon")]
fn store_two_blocks(rows: [int16x8_t; 4], out: &mut [i16]) {
    let out = &mut out[..32];
    store_s16(out, zip_low(rows[0], rows[1]));
    store_s16(&mut out[8..], zip_low(rows[2], rows[3]));
    store_s16(&mut out[16..], zip_high(rows[0], rows[1]));
    store_s16(&mut out[24..], zip_high(rows[2], rows[3]));
}

/// Transforms the difference of two blocks side by side and their predictions, all
/// given as rows. The result is in rows too.
#[inline]
#[target_feature(enable = "neon")]
fn ftransform_rows(src: [uint8x8_t; 4], reference: [uint8x8_t; 4], k: int16x8_t) -> [int16x8_t; 4] {
    let row = |y: usize| vreinterpretq_s16_u16(vsubl_u8(src[y], reference[y]));
    // a * 2217 + b * 5352 and a * 2217 - b * 5352, as low and high halves
    let mul_add = |a: int16x8_t, b: int16x8_t| {
        (
            vmlal_laneq_s16::<1>(vmull_laneq_s16::<0>(vget_low_s16(a), k), vget_low_s16(b), k),
            vmlal_high_laneq_s16::<1>(vmull_high_laneq_s16::<0>(a, k), b, k),
        )
    };
    let mul_sub = |a: int16x8_t, b: int16x8_t| {
        (
            vmlsl_laneq_s16::<1>(vmull_laneq_s16::<0>(vget_low_s16(a), k), vget_low_s16(b), k),
            vmlsl_high_laneq_s16::<1>(vmull_high_laneq_s16::<0>(a, k), b, k),
        )
    };
    let butterfly = |d: [int16x8_t; 4]| {
        [
            vaddq_s16(d[0], d[3]),
            vaddq_s16(d[1], d[2]),
            vsubq_s16(d[1], d[2]),
            vsubq_s16(d[0], d[3]),
        ]
    };

    // 1rst pass
    let d = disto_transpose4x4([row(0), row(1), row(2), row(3)]);
    let [a0, a1, a2, a3] = butterfly(d);
    let descale = |v: (int32x4_t, int32x4_t), rounding: i32| {
        let rounding = vdupq_n_s32(rounding);
        let low = vshrn_n_s32::<9>(vaddq_s32(v.0, rounding));
        vshrn_high_n_s32::<9>(low, vaddq_s32(v.1, rounding))
    };
    let d = disto_transpose4x4([
        vshlq_n_s16::<3>(vaddq_s16(a0, a1)),
        descale(mul_add(a2, a3), 1812),
        vshlq_n_s16::<3>(vsubq_s16(a0, a1)),
        descale(mul_sub(a3, a2), 937),
    ]);

    // 2nd pass
    let [a0, a1, a2, a3] = butterfly(d);
    let descale = |v: (int32x4_t, int32x4_t), rounding: i32| {
        let rounding = vdupq_n_s32(rounding);
        vaddhn_high_s32(vaddhn_s32(v.0, rounding), v.1, rounding)
    };
    let a0_k7 = vaddq_s16(a0, vdupq_n_s16(7));
    let out0 = vshrq_n_s16::<4>(vaddq_s16(a0_k7, a1));
    let out2 = vshrq_n_s16::<4>(vsubq_s16(a0_k7, a1));
    // the (1<<16) addition is for the replacement: a3!=0  <-> 1-(a3==0)
    let a3_eq_0 = vreinterpretq_s16_u16(vceqzq_s16(a3));
    let out1 = vaddq_s16(descale(mul_add(a2, a3), 12000 + (1 << 16)), a3_eq_0);
    let out3 = descale(mul_sub(a3, a2), 51000);
    [out0, out1, out2, out3]
}

#[inline]
#[target_feature(enable = "neon")]
fn transpose4x4_s32(rows: [int32x4_t; 4]) -> [int32x4_t; 4] {
    let row01 = vtrnq_s32(rows[0], rows[1]);
    let row23 = vtrnq_s32(rows[2], rows[3]);
    [
        vcombine_s32(vget_low_s32(row01.0), vget_low_s32(row23.0)),
        vcombine_s32(vget_low_s32(row01.1), vget_low_s32(row23.1)),
        vcombine_s32(vget_high_s32(row01.0), vget_high_s32(row23.0)),
        vcombine_s32(vget_high_s32(row01.1), vget_high_s32(row23.1)),
    ]
}

#[target_feature(enable = "neon")]
fn ftransform_wht(src: &[i16; 256], out: &mut [i16; 16]) {
    // column i holds the DC values 4 * n + i
    let column = |i: usize| {
        let v = vdup_n_s16(src[i * 16]);
        let v = vset_lane_s16::<1>(src[(4 + i) * 16], v);
        let v = vset_lane_s16::<2>(src[(8 + i) * 16], v);
        vset_lane_s16::<3>(src[(12 + i) * 16], v)
    };
    let (in0, in1, in2, in3) = (column(0), column(1), column(2), column(3));

    // a0 = in[0 * 16] + in[2 * 16]
    // a1 = in[1 * 16] + in[3 * 16]
    // a2 = in[1 * 16] - in[3 * 16]
    // a3 = in[0 * 16] - in[2 * 16]
    let a0 = vaddl_s16(in0, in2);
    let a1 = vaddl_s16(in1, in3);
    let a2 = vsubl_s16(in1, in3);
    let a3 = vsubl_s16(in0, in2);
    let tmp = transpose4x4_s32([
        vaddq_s32(a0, a1),
        vaddq_s32(a3, a2),
        vsubq_s32(a3, a2),
        vsubq_s32(a0, a1),
    ]);

    // a0 = tmp[0 + i] + tmp[ 8 + i]
    // a1 = tmp[4 + i] + tmp[12 + i]
    // a2 = tmp[4 + i] - tmp[12 + i]
    // a3 = tmp[0 + i] - tmp[ 8 + i]
    let a0 = vaddq_s32(tmp[0], tmp[2]);
    let a1 = vaddq_s32(tmp[1], tmp[3]);
    let a2 = vsubq_s32(tmp[1], tmp[3]);
    let a3 = vsubq_s32(tmp[0], tmp[2]);
    let b0 = vhaddq_s32(a0, a1); // (a0 + a1) >> 1
    let b1 = vhaddq_s32(a3, a2); // (a3 + a2) >> 1
    let b2 = vhsubq_s32(a3, a2); // (a3 - a2) >> 1
    let b3 = vhsubq_s32(a0, a1); // (a0 - a1) >> 1
    store_s16(out, vcombine_s16(vmovn_s32(b0), vmovn_s32(b1)));
    store_s16(&mut out[8..], vcombine_s16(vmovn_s32(b2), vmovn_s32(b3)));
}

//------------------------------------------------------------------------------
// Texture distortion
//
// We try to match the spectral content (weighted) between source and
// reconstructed samples.

// a 0123, b 0123
// a 4567, b 4567
// a 89ab, b 89ab
// a cdef, b cdef
//
// transpose
//
// a 048c, b 048c
// a 159d, b 159d
// a 26ae, b 26ae
// a 37bf, b 37bf
//
#[inline]
#[target_feature(enable = "neon")]
fn disto_transpose4x4(v: [int16x8_t; 4]) -> [int16x8_t; 4] {
    let tmp0 = vtrnq_s16(v[0], v[1]);
    let tmp1 = vtrnq_s16(v[2], v[3]);
    let tmp2 = vtrnq_s32(vreinterpretq_s32_s16(tmp0.0), vreinterpretq_s32_s16(tmp1.0));
    let tmp3 = vtrnq_s32(vreinterpretq_s32_s16(tmp0.1), vreinterpretq_s32_s16(tmp1.1));
    [
        vreinterpretq_s16_s32(tmp2.0),
        vreinterpretq_s16_s32(tmp3.0),
        vreinterpretq_s16_s32(tmp2.1),
        vreinterpretq_s16_s32(tmp3.1),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn disto_horizontal_pass(v: [int16x8_t; 4]) -> [int16x8_t; 4] {
    // {a0, a1} = {in[0] + in[2], in[1] + in[3]}
    // {a3, a2} = {in[0] - in[2], in[1] - in[3]}
    let a0 = vaddq_s16(v[0], v[2]);
    let a1 = vaddq_s16(v[1], v[3]);
    let a3 = vsubq_s16(v[0], v[2]);
    let a2 = vsubq_s16(v[1], v[3]);
    // tmp[0] = a0 + a1
    // tmp[1] = a3 + a2
    // tmp[2] = a3 - a2
    // tmp[3] = a0 - a1
    [
        vabsq_s16(vaddq_s16(a0, a1)),
        vabsq_s16(vaddq_s16(a3, a2)),
        vabdq_s16(a3, a2),
        vabdq_s16(a0, a1),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn disto_vertical_pass(v: [uint8x8_t; 4]) -> [int16x8_t; 4] {
    let a0 = vreinterpretq_s16_u16(vaddl_u8(v[0], v[2]));
    let a1 = vreinterpretq_s16_u16(vaddl_u8(v[1], v[3]));
    let a2 = vreinterpretq_s16_u16(vsubl_u8(v[1], v[3]));
    let a3 = vreinterpretq_s16_u16(vsubl_u8(v[0], v[2]));
    [
        vaddq_s16(a0, a1),
        vaddq_s16(a3, a2),
        vsubq_s16(a3, a2),
        vsubq_s16(a0, a1),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn disto_load_w(w: &[u16; 16]) -> [int16x8_t; 2] {
    [
        vreinterpretq_s16_u16(load_u16(w)),
        vreinterpretq_s16_u16(load_u16(&w[8..])),
    ]
}

/// The four products of a row of weights, without the final sum, for the
/// low and the high half of `v`.
#[inline]
#[target_feature(enable = "neon")]
fn disto_sum(v: [int16x8_t; 4], w: [int16x8_t; 2]) -> [int32x4_t; 2] {
    // The rows of the weights are the same as their columns: the sums of the
    // products are too if two rows and columns change places, in both.
    let [a0, a1, a2, a3] = [
        zip_low(v[0], v[1]),
        zip_low(v[2], v[3]),
        zip_high(v[0], v[1]),
        zip_high(v[2], v[3]),
    ];
    let sum = |a: int16x8_t, b: int16x8_t| {
        let sum = vmull_s16(vget_low_s16(w[0]), vget_low_s16(a));
        let sum = vmlal_high_s16(sum, w[0], a);
        let sum = vmlal_s16(sum, vget_low_s16(w[1]), vget_low_s16(b));
        vmlal_high_s16(sum, w[1], b)
    };
    [sum(a0, a1), sum(a2, a3)]
}

// Hadamard transform
// Returns the weighted sum of the absolute value of transformed coefficients.
// w[] contains a row-major 4 by 4 symmetric matrix.
#[inline]
#[target_feature(enable = "neon")]
fn disto4x4(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    // load data a, b
    let (a, b) = (&a[..3 * BPS + 4], &b[..3 * BPS + 4]);
    let row = |y: usize| {
        let v = vset_lane_u32::<1>(row4(b, y), vdup_n_u32(row4(a, y)));
        vreinterpret_u8_u32(v)
    };
    let rows = [row(0), row(1), row(2), row(3)];

    // Vertical pass first to avoid a transpose (vertical and horizontal passes
    // are commutative because w/WEIGHT_Y is symmetric) and subsequent
    // transpose.
    let v = disto_vertical_pass(rows);
    let w = disto_load_w(w);
    // horizontal pass
    let h = disto_horizontal_pass(disto_transpose4x4(v));
    let [a, b] = disto_sum(h, w);
    vaddvq_s32(vsubq_s32(a, b)).abs() >> 5
}

// The sum of the distortions of 16 blocks, four at a time.
#[target_feature(enable = "neon")]
fn disto16x16(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    let (a, b) = (&a[..15 * BPS + 16], &b[..15 * BPS + 16]);
    let w = disto_load_w(w);
    let mut sum = vdupq_n_s32(0);
    for y in 0..4 {
        let load = |p: &[u8], i: usize| load16(&p[(4 * y + i) * BPS..]);
        let a = [load(a, 0), load(a, 1), load(a, 2), load(a, 3)];
        let b = [load(b, 0), load(b, 1), load(b, 2), load(b, 3)];
        let transform = |rows: [uint8x8_t; 4]| {
            disto_horizontal_pass(disto_transpose4x4(disto_vertical_pass(rows)))
        };
        // Two blocks of a and of b give the difference of their weighted sums.
        let two = |a: [uint8x8_t; 4], b: [uint8x8_t; 4]| {
            let (a, b) = (transform(a), transform(b));
            let diff = [
                vsubq_s16(a[0], b[0]),
                vsubq_s16(a[1], b[1]),
                vsubq_s16(a[2], b[2]),
                vsubq_s16(a[3], b[3]),
            ];
            let [first, second] = disto_sum(diff, w);
            vpaddq_s32(first, second)
        };
        let low = two(a.map(|v| vget_low_u8(v)), b.map(|v| vget_low_u8(v)));
        let high = two(a.map(|v| vget_high_u8(v)), b.map(|v| vget_high_u8(v)));
        let blocks = vabsq_s32(vpaddq_s32(low, high));
        sum = vsraq_n_s32::<5>(sum, blocks);
    }
    vaddvq_s32(sum)
}

//------------------------------------------------------------------------------

#[target_feature(enable = "neon")]
fn collect_histogram(
    reference: &[u8],
    pred: &[u8],
    start_block: usize,
    end_block: usize,
) -> Vp8Histogram {
    let max_coeff_thresh = vdupq_n_u8(MAX_COEFF_THRESH as u8);
    let mut bins = Bins::new();
    let mut add = |out: &[i16; 16]| {
        // Convert coefficients to bin.
        let low = vreinterpretq_u16_s16(vabsq_s16(load_s16(out)));
        let high = vreinterpretq_u16_s16(vabsq_s16(load_s16(&out[8..])));
        let v = vqshrn_high_n_u16::<3>(vqshrn_n_u16::<3>(low), high);
        store16(bins.next(), vminq_u8(v, max_coeff_thresh));
    };
    let mut blocks = &DSP_SCAN[start_block..end_block];
    while let [scan, rest @ ..] = blocks {
        blocks = rest;
        let (reference, pred) = (&reference[*scan..], &pred[*scan..]);
        if let [next, rest @ ..] = blocks
            && *next == scan + 4
        {
            blocks = rest;
            let mut out = [0i16; 32];
            ftransform2(reference, pred, &mut out);
            out.as_chunks().0.iter().for_each(&mut add);
        } else {
            let mut out = [0i16; 16];
            ftransform(reference, pred, &mut out);
            add(&out);
        }
    }

    let last_bin = bins
        .blocks()
        .iter()
        .fold(vdupq_n_u8(0), |max, bins| vmaxq_u8(max, load16(bins)));
    bins.histogram(vmaxvq_u8(last_bin), |bin| {
        let bin = vdupq_n_u8(bin);
        let mut counts = vdupq_n_u8(0);
        for bins in bins.groups::<4>() {
            let [a, b, c, d] = [0, 1, 2, 3].map(|i| vceqq_u8(load16(&bins[i]), bin));
            // Each match is -1.
            counts = vsubq_u8(counts, vaddq_u8(vaddq_u8(a, b), vaddq_u8(c, d)));
        }
        vaddlvq_u8(counts).into()
    })
}

//------------------------------------------------------------------------------
// Metric

#[inline]
#[target_feature(enable = "neon")]
fn square_sum(a: uint8x16_t, b: uint8x16_t) -> uint32x4_t {
    let abs_diff = vabdq_u8(a, b);
    let prod1 = vmull_u8(vget_low_u8(abs_diff), vget_low_u8(abs_diff));
    let prod2 = vmull_u8(vget_high_u8(abs_diff), vget_high_u8(abs_diff));
    // pair-wise adds and widen
    vaddq_u32(vpaddlq_u16(prod1), vpaddlq_u16(prod2))
}

#[inline]
#[target_feature(enable = "neon")]
fn sse16(a: &[u8], b: &[u8], height: usize) -> i32 {
    let (a, b) = (&a[..(height - 1) * BPS + 16], &b[..(height - 1) * BPS + 16]);
    let mut sum = vdupq_n_u32(0);
    for y in 0..height {
        let (a, b) = (load16(&a[y * BPS..]), load16(&b[y * BPS..]));
        sum = vaddq_u32(sum, square_sum(a, b));
    }
    vaddvq_u32(sum) as i32
}

#[target_feature(enable = "neon")]
fn sse16x16(a: &[u8], b: &[u8]) -> i32 {
    sse16(a, b, 16)
}

#[target_feature(enable = "neon")]
fn sse16x8(a: &[u8], b: &[u8]) -> i32 {
    sse16(a, b, 8)
}

#[target_feature(enable = "neon")]
fn sse8x8(a: &[u8], b: &[u8]) -> i32 {
    let (a, b) = (&a[..7 * BPS + 8], &b[..7 * BPS + 8]);
    let mut sum = vdupq_n_u32(0);
    for y in 0..8 {
        let abs_diff = vabd_u8(load8(&a[y * BPS..]), load8(&b[y * BPS..]));
        sum = vpadalq_u16(sum, vmull_u8(abs_diff, abs_diff));
    }
    vaddvq_u32(sum) as i32
}

#[target_feature(enable = "neon")]
fn sse4x4(a: &[u8], b: &[u8]) -> i32 {
    vaddvq_u32(square_sum(load4x4(a), load4x4(b))) as i32
}

//------------------------------------------------------------------------------
// Quantization

#[inline]
#[target_feature(enable = "neon")]
fn quantize(input: &mut [i16; 16], mtx: &Vp8Matrix, offset: usize) -> int16x8_t {
    let factors = Factors {
        sharpen: load_u16(&mtx.sharpen[offset..]),
        iq: load_u16(&mtx.iq[offset..]),
        bias: [
            load_u32(&mtx.bias[offset..]),
            load_u32(&mtx.bias[offset + 4..]),
        ],
    };
    let q = load_u16(&mtx.q[offset..]);
    let levels = quantize_eight(load_s16(&input[offset..]), &factors);
    store_s16(
        &mut input[offset..],
        vmulq_s16(levels, vreinterpretq_s16_u16(q)),
    );
    levels
}

/// What eight coefficients are quantised with.
#[derive(Clone, Copy)]
struct Factors {
    sharpen: uint16x8_t,
    iq: uint16x8_t,
    bias: [uint32x4_t; 2],
}

#[inline]
#[target_feature(enable = "neon")]
fn quantize_eight(a: int16x8_t, factors: &Factors) -> int16x8_t {
    let iq = factors.iq;
    let b = vreinterpretq_u16_s16(vabsq_s16(a)); // coeff = abs(in)
    let sign = vshrq_n_s16::<15>(a); // sign
    let c = vaddq_u16(b, factors.sharpen); // + sharpen
    let m0 = vmull_u16(vget_low_u16(c), vget_low_u16(iq));
    let m1 = vmull_u16(vget_high_u16(c), vget_high_u16(iq));
    let m2 = vhaddq_u32(m0, factors.bias[0]);
    let m3 = vhaddq_u32(m1, factors.bias[1]); // (coeff * iQ + bias) >> 1
    const { assert!(QFIX == 17) }; // this function can't work as is if QFIX != 16+1
    let c0 = vcombine_u16(vshrn_n_u32::<16>(m2), vshrn_n_u32::<16>(m3)); // QFIX=17 = 16+1
    let c1 = vminq_u16(c0, vdupq_n_u16(MAX_LEVEL as u16));
    let c2 = veorq_s16(vreinterpretq_s16_u16(c1), sign);
    vsubq_s16(c2, sign) // restore sign
}

const SHUFFLES: [[u8; 16]; 2] = [
    [0, 1, 2, 3, 8, 9, 16, 17, 10, 11, 4, 5, 6, 7, 12, 13],
    [
        18, 19, 24, 25, 26, 27, 20, 21, 14, 15, 22, 23, 28, 29, 30, 31,
    ],
];

/// Gives the levels, in zigzag order.
#[inline]
#[target_feature(enable = "neon")]
fn do_quantize_block(
    input: &mut [i16; 16],
    out: &mut [i16; 16],
    mtx: &Vp8Matrix,
) -> [int16x8_t; 2] {
    let out0 = quantize(input, mtx, 0);
    let out1 = quantize(input, mtx, 8);
    store_levels(out0, out1, out)
}

/// Stores levels in zigzag order, and returns them.
#[inline]
#[target_feature(enable = "neon")]
fn store_levels(low: int16x8_t, high: int16x8_t, out: &mut [i16; 16]) -> [int16x8_t; 2] {
    let levels = zigzag(vreinterpretq_u16_s16(low), vreinterpretq_u16_s16(high));
    let levels = levels.map(|v| vreinterpretq_s16_u16(v));
    store_s16(out, levels[0]);
    store_s16(&mut out[8..], levels[1]);
    levels
}

#[target_feature(enable = "neon")]
fn quantize_block(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    let [out0, out1] = do_quantize_block(input, out, mtx);
    // test zeros
    vmaxvq_u16(vreinterpretq_u16_s16(vorrq_s16(out0, out1))) != 0
}

/// Quantises two blocks and returns the numbers of levels that are not zero.
#[inline]
#[target_feature(enable = "neon")]
fn quantize2_blocks(input: &mut [i16; 32], out: &mut [i16; 32], mtx: &Vp8Matrix) -> [u8; 2] {
    let [input_a, input_b] = input.as_chunks_mut().0 else {
        unreachable!()
    };
    let [out_a, out_b] = out.as_chunks_mut().0 else {
        unreachable!()
    };
    count_levels(
        do_quantize_block(input_a, out_a, mtx),
        do_quantize_block(input_b, out_b, mtx),
    )
}

/// The numbers of the levels of two blocks that are not zero.
#[inline]
#[target_feature(enable = "neon")]
fn count_levels(a: [int16x8_t; 2], b: [int16x8_t; 2]) -> [u8; 2] {
    // Each level that is not zero counts as -1.
    let set = |v: [int16x8_t; 2]| {
        let v = vqmovn_high_s16(vqmovn_s16(v[0]), v[1]);
        vreinterpretq_s8_u8(vtstq_s8(v, v))
    };
    let sums = vpaddq_s8(set(a), set(b));
    let sums = vpaddq_s8(sums, sums);
    let counts = vnegq_s16(vpaddlq_s8(vpaddq_s8(sums, sums)));
    vget_lane_u16::<0>(vreinterpret_u16_s8(vmovn_s16(counts))).to_le_bytes()
}

/// Puts values in zigzag order.
#[inline]
#[target_feature(enable = "neon")]
fn zigzag(low: uint16x8_t, high: uint16x8_t) -> [uint16x8_t; 2] {
    let all = uint8x16x2_t(vreinterpretq_u8_u16(low), vreinterpretq_u8_u16(high));
    [
        vreinterpretq_u16_u8(vqtbl2q_u8(all, load16(&SHUFFLES[0]))),
        vreinterpretq_u16_u8(vqtbl2q_u8(all, load16(&SHUFFLES[1]))),
    ]
}

/// The same as the portable version.
#[target_feature(enable = "neon")]
fn trellis_quantize_block(input: &mut [i16; 16], out: &mut [i16; 16], params: &Trellis) -> u32 {
    /// A bit for each position in its byte of a mask.
    const BYTE_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    /// A bit for each position.
    const BITS: [u16; 16] = {
        let mut bits = [0; 16];
        let mut n = 0;
        while n < 16 {
            bits[n] = 1 << n;
            n += 1;
        }
        bits
    };
    // The inverse of `SHUFFLES`.
    const UNSHUFFLES: [[u8; 16]; 2] = {
        let mut inverse = [[0; 16]; 2];
        let mut n = 0;
        while n < 32 {
            let to = SHUFFLES[n / 16][n % 16] as usize;
            inverse[to / 16][to % 16] = n as u8;
            n += 1;
        }
        inverse
    };

    let mtx = params.mtx;
    let bits = [load_u16(&BITS), load_u16(&BITS[8..])];
    let inputs = [load_s16(input), load_s16(&input[8..])];
    let inputs = inputs.map(|v| vreinterpretq_u16_s16(v));
    let inputs = zigzag(inputs[0], inputs[1]).map(|v| vreinterpretq_s16_u16(v));
    let sharpen = zigzag(load_u16(&mtx.sharpen), load_u16(&mtx.sharpen[8..]));

    let mut block = TrellisCoeffs {
        coeffs: [0; 16],
        levels: [0; 16],
    };
    let thresh = vdupq_n_u16(mtx.q[1] / 2);
    let mut prepare = |half: usize| {
        let v = vreinterpretq_u16_s16(vabsq_s16(inputs[half]));
        let coeff = vaddq_u16(v, sharpen[half]);
        let iq = load_u16(&mtx.iq[8 * half..]);
        let m0 = vmull_u16(vget_low_u16(coeff), vget_low_u16(iq));
        let m1 = vmull_high_u16(coeff, iq);
        const { assert!(QFIX == 17) }; // else the shifts would not be by 16
        let level = vshrn_high_n_u32::<16>(vshrn_n_u32::<16>(m0), m1);
        let level = vminq_u16(level, vdupq_n_u16(MAX_TWICE_LEVEL));
        store_u16(&mut block.coeffs[8 * half..], coeff);
        store_u16(&mut block.levels[8 * half..], level);
        (level, vcgtq_u16(v, thresh))
    };
    let ((level0, interesting0), (level1, interesting1)) = (prepare(0), prepare(1));
    // A byte for each position.
    let zero = vceqzq_u8(vqmovn_high_u16(vqmovn_u16(level0), level1));
    let interesting = vuzp1q_u8(
        vreinterpretq_u8_u16(interesting0),
        vreinterpretq_u8_u16(interesting1),
    );
    // Both masks, two bytes each.
    let byte_bits = load16(&BYTE_BITS);
    let add = |a: uint8x16_t, b: uint8x16_t| {
        // The compiler makes more of an addition of bits that it knows.
        let sums = vpaddq_u8(opaque_u8(a), opaque_u8(b));
        opaque_u8(sums)
    };
    let sums = add(vbicq_u8(byte_bits, zero), vandq_u8(byte_bits, interesting));
    let sums = add(sums, sums);
    let sums = add(sums, sums);
    let nonzero = vgetq_lane_u16::<0>(vreinterpretq_u16_u8(sums))
        .to_le()
        .into();
    let interesting = vgetq_lane_u16::<1>(vreinterpretq_u16_u8(sums))
        .to_le()
        .into();

    let path = search(
        params,
        &block,
        positions(params.first, nonzero, interesting),
    );
    if path == 0 {
        *input = [0; 16];
        *out = [0; 16];
        return 0; // skip!
    }

    // The positions of the path.
    let coded = vdupq_n_u16((path >> 16) as u16 & (0xffff << params.first));
    let path = vdupq_n_u16(path as u16);
    let finish = |half: usize, level: uint16x8_t| {
        let level = vsubq_u16(vshrq_n_u16::<1>(level), vtstq_u16(path, bits[half])); // + 1 if set
        let level = vandq_u16(level, vtstq_u16(coded, bits[half]));
        let sign = vshrq_n_s16::<15>(inputs[half]);
        let level = vsubq_s16(veorq_s16(vreinterpretq_s16_u16(level), sign), sign);
        (vreinterpretq_u8_s16(level), vceqzq_s16(level))
    };
    let ((out0, zero0), (out1, zero1)) = (finish(0, level0), finish(1, level1));
    store_s16(out, vreinterpretq_s16_u8(out0));
    store_s16(&mut out[8..], vreinterpretq_s16_u8(out1));
    let all_out = uint8x16x2_t(out0, out1);
    for (half, input) in input.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let level = vqtbl2q_u8(all_out, load16(&UNSHUFFLES[half]));
        let q = vreinterpretq_s16_u16(load_u16(&mtx.q[8 * half..]));
        store_s16(input, vmulq_s16(vreinterpretq_s16_u8(level), q));
    }
    // Each level that is zero counts as -1.
    let zeros = vreinterpretq_s16_u16(vaddq_u16(zero0, zero1));
    (16 + i32::from(vaddvq_s16(zeros))) as u32
}

//------------------------------------------------------------------------------
// All predictions of a 4x4 block

/// The rows of a 4x4 block, twice next to each other.
#[inline]
#[target_feature(enable = "neon")]
fn load4x4_twice(src: &[u8]) -> [uint8x8_t; 4] {
    let src = &src[..3 * BPS + 4];
    let row = |y: usize| vreinterpret_u8_u32(vdup_n_u32(row4(src, y)));
    [row(0), row(1), row(2), row(3)]
}

#[target_feature(enable = "neon")]
fn transform_modes(src: &[u8], preds: &[u8], out: &mut I4Coeffs) {
    let src = load4x4_twice(src);
    let k = multipliers();
    for (out, pair) in out.as_chunks_mut::<2>().0.iter_mut().zip(I4_PAIRS) {
        let rows = ftransform_rows(src, load4x8(&preds[pair..]), k);
        store_two_blocks(rows, out.as_flattened_mut());
    }
}

#[target_feature(enable = "neon")]
fn quantize_modes(
    coeffs: &mut I4Coeffs,
    levels: &mut I4Coeffs,
    mtx: &Vp8Matrix,
) -> [u8; NUM_BMODES] {
    let mut nonzero = [0; NUM_BMODES];
    let coeffs = coeffs.as_chunks_mut::<2>().0.iter_mut();
    let levels = levels.as_chunks_mut::<2>().0.iter_mut();
    let counts = nonzero.as_chunks_mut::<2>().0;
    for (([a, b], [out_a, out_b]), counts) in coeffs.zip(levels).zip(counts) {
        *counts = count_levels(
            do_quantize_block(a, out_a, mtx),
            do_quantize_block(b, out_b, mtx),
        );
    }
    nonzero
}

/// The squared errors of two blocks side by side, two sums for each.
#[inline]
#[target_feature(enable = "neon")]
fn sse_rows(a: [uint8x8_t; 4], b: [uint8x8_t; 4]) -> uint32x4_t {
    let square = |y: usize| {
        let abs_diff = vabd_u8(a[y], b[y]);
        vmull_u8(abs_diff, abs_diff)
    };
    let sum = vpaddlq_u16(square(0));
    let sum = vpadalq_u16(sum, square(1));
    let sum = vpadalq_u16(sum, square(2));
    vpadalq_u16(sum, square(3))
}

/// The weighted sums of the transforms of two blocks side by side.
#[inline]
#[target_feature(enable = "neon")]
fn disto_rows(rows: [uint8x8_t; 4], w: [int16x8_t; 2]) -> int32x2_t {
    let v = disto_transpose4x4(disto_vertical_pass(rows));
    let [a, b] = disto_sum(disto_horizontal_pass(v), w);
    let sums = vpaddq_s32(a, b);
    vget_low_s32(vpaddq_s32(sums, sums))
}

/// The source block for `score_pair`.
#[derive(Clone, Copy)]
struct Source {
    rows: [uint8x8_t; 4],
    /// The weights, and the weighted sums of the block, twice.
    texture: Option<([int16x8_t; 2], int32x2_t)>,
    /// The factors of the transforms.
    k: int16x8_t,
}

impl Source {
    #[inline]
    #[target_feature(enable = "neon")]
    fn new(src: &[u8], weights: Option<&[u16; 16]>) -> Self {
        let rows = load4x4_twice(src);
        let texture = weights.map(|w| {
            let w = disto_load_w(w).map(|v| opaque(v));
            (w, disto_rows(rows, w))
        });
        let k = multipliers();
        Self { rows, texture, k }
    }
}

/// Adds the inverse transforms of two blocks to their predictions, and measures the
/// results. Those are the blocks `2 * n` and `2 * n + 1` of `out`.
#[inline]
#[target_feature(enable = "neon")]
fn score_pair(
    source: &Source,
    preds: [uint8x8_t; 4],
    coeffs: [int16x8_t; 4],
    out: &mut I4Scores,
    n: usize,
) {
    let rows = itransform_rows(preds, coeffs, source.k);
    let top = vreinterpretq_u32_u8(vcombine_u8(rows[0], rows[1]));
    let bottom = vreinterpretq_u32_u8(vcombine_u8(rows[2], rows[3]));
    let [first, second] = &mut out.samples.as_chunks_mut().0[n];
    let first = first.as_flattened_mut();
    let second = second.as_flattened_mut();
    store16(first, vreinterpretq_u8_u32(vuzp1q_u32(top, bottom)));
    store16(second, vreinterpretq_u8_u32(vuzp2q_u32(top, bottom)));

    let sums = sse_rows(source.rows, rows);
    let sums = vreinterpretq_s32_u32(vpaddq_u32(sums, sums));
    out.sse.as_chunks_mut().0[n] = [vgetq_lane_s32::<0>(sums), vgetq_lane_s32::<1>(sums)];
    out.disto.as_chunks_mut().0[n] = if let Some((w, sums)) = source.texture {
        let diff = vshr_n_s32::<5>(vabd_s32(disto_rows(rows, w), sums));
        [vget_lane_s32::<0>(diff), vget_lane_s32::<1>(diff)]
    } else {
        [0; 2]
    };
}

#[target_feature(enable = "neon")]
fn score_modes(
    src: &[u8],
    preds: &[u8],
    coeffs: &I4Coeffs,
    weights: Option<&[u16; 16]>,
    out: &mut I4Scores,
) {
    let source = Source::new(src, weights);
    let pairs = coeffs.as_chunks::<2>().0.iter().zip(I4_PAIRS);
    for (n, (coeffs, pair)) in pairs.enumerate() {
        let coeffs = load_two_blocks(coeffs.as_flattened());
        score_pair(&source, load4x8(&preds[pair..]), coeffs, out, n);
    }
}

#[target_feature(enable = "neon")]
fn sse_modes(src: &[u8], preds: &[u8]) -> [i32; NUM_BMODES] {
    let src = load4x4_twice(src);
    let mut sse = [0; NUM_BMODES];
    for (sse, pair) in sse.as_chunks_mut::<2>().0.iter_mut().zip(I4_PAIRS) {
        let preds = &preds[pair..][..3 * BPS + 8];
        let row = |y: usize| load8(&preds[y * BPS..]);
        let sums = sse_rows(src, [row(0), row(1), row(2), row(3)]);
        let sums = vreinterpretq_s32_u32(vpaddq_u32(sums, sums));
        *sse = [vgetq_lane_s32::<0>(sums), vgetq_lane_s32::<1>(sums)];
    }
    sse
}

//------------------------------------------------------------------------------
// Predictions

#[target_feature(enable = "neon")]
fn intra4_preds(dst: &mut [u8], edge: &[u8]) {
    // 0   1   2   3   4   5   6   7   8   9  10  11  12  13
    //     L   K   J   I   X   A   B   C   D   E   F   G   H
    //    -5  -4  -3  -2  -1   0   1   2   3   4   5   6   7
    #[rustfmt::skip]
    const LOOKUP_TBL1: [[u8; 16]; 4] = [
        [ 0,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 12, 12],
        [ 3,  3,  3,  3,  2,  2,  2,  2,  1,  1,  1,  1,  0,  0,  0,  0],
        [ 4, 20, 21, 22,  3, 18,  2, 17,  3, 19,  4, 20,  2, 17,  1, 16],
        [ 2, 18,  3, 19,  1, 16, 31, 31,  1, 17,  2, 18, 31, 31, 31, 31],
    ];
    #[rustfmt::skip]
    const LOOKUP_TBL2: [[u8; 16]; 4] = [
        [20, 21, 22, 23,  5,  6,  7,  8, 22, 23, 24, 25,  6,  7,  8,  9],
        [19, 20, 21, 22, 20, 21, 22, 23, 23, 24, 25, 26, 22, 23, 24, 25],
        [18, 19, 20, 21, 19,  5,  6,  7, 24, 25, 26, 27,  7,  8,  9, 26],
        [17, 18, 19, 20, 18, 20, 21, 22, 25, 26, 27, 28, 23, 24, 25, 27],
    ];
    #[rustfmt::skip]
    const LOOKUP_TBL3: [[u8; 16]; 4] = [
        [30, 30, 30, 30,  0,  0,  0,  0, 21, 22, 23, 24, 19, 19, 19, 19],
        [30, 30, 30, 30,  0,  0,  0,  0, 21, 22, 23, 24, 18, 18, 18, 18],
        [30, 30, 30, 30,  0,  0,  0,  0, 21, 22, 23, 24, 17, 17, 17, 17],
        [30, 30, 30, 30,  0,  0,  0,  0, 21, 22, 23, 24, 16, 16, 16, 16],
    ];

    let edge = &edge[..16];
    let dst = &mut dst[..I4HD4 + 3 * BPS + 8];
    let preload = load16(edge);

    let a = vqtbl1q_u8(preload, load16(&LOOKUP_TBL1[0]));
    let b = preload;
    let c = vextq_u8::<2>(a, a);

    let avg3_all = vrhaddq_u8(vhaddq_u8(a, c), b);
    let avg2_all = vrhaddq_u8(a, b);

    let preload_x8 = vset_lane_u8::<3>(edge[0], vget_low_u8(c));
    let dc = ((vaddlv_u8(preload_x8) + 4) >> 3) as u8;

    let avg3_all = vsetq_lane_u8::<15>(edge[0], avg3_all);
    let avg3_all = vsetq_lane_u8::<14>(dc, avg3_all);

    let combined = uint8x16x2_t(avg2_all, avg3_all);

    let sub_a = vdup_n_u8(edge[4]);

    // preload = {a,b,c,d,...} => full_b = {d,d,d,d,c,c,c,c,b,b,b,b,a,a,a,a}
    let full_b = vqtbl1q_u8(preload, load16(&LOOKUP_TBL1[1]));
    // sub_c = {A,B,C,D,A,B,C,D}
    let sub_c = vreinterpret_u8_u32(vdup_n_u32(row4(&edge[5..], 0)));

    let sub = vsubl_u8(sub_c, sub_a);
    let sum_lo = vaddw_u8(sub, vget_low_u8(full_b));
    let res_lo = vreinterpret_u32_u8(vqmovun_s16(vreinterpretq_s16_u16(sum_lo)));
    let sum_hi = vaddw_u8(sub, vget_high_u8(full_b));
    let res_hi = vreinterpret_u32_u8(vqmovun_s16(vreinterpretq_s16_u16(sum_hi)));
    let tm = [
        vget_lane_u32::<0>(res_lo),
        vget_lane_u32::<1>(res_lo),
        vget_lane_u32::<0>(res_hi),
        vget_lane_u32::<1>(res_hi),
    ];

    for y in 0..4 {
        // DC4, VE4, HE4, TM4
        let r = vqtbl2q_u8(combined, load16(&LOOKUP_TBL3[y]));
        let r = vreinterpretq_u8_u32(vsetq_lane_u32::<1>(tm[y], vreinterpretq_u32_u8(r)));
        store16(&mut dst[I4DC4 + BPS * y..], r);

        // RD4, VR4, LD4, VL4
        let r = vqtbl2q_u8(combined, load16(&LOOKUP_TBL2[y]));
        store16(&mut dst[I4RD4 + BPS * y..], r);
    }

    // HD4, HU4
    let result0 = vqtbl2q_u8(combined, load16(&LOOKUP_TBL1[2]));
    let result1 = vqtbl2q_u8(combined, load16(&LOOKUP_TBL1[3]));
    store8(&mut dst[I4HD4..], vget_low_u8(result0));
    store8(&mut dst[I4HD4 + BPS..], vget_high_u8(result0));
    store8(&mut dst[I4HD4 + BPS * 2..], vget_low_u8(result1));
    store8(&mut dst[I4HD4 + BPS * 3..], vget_high_u8(result1));
}

#[inline]
#[target_feature(enable = "neon")]
fn fill(dst: &mut [u8], v: uint8x16_t) {
    let dst = &mut dst[..15 * BPS + 16];
    for y in 0..16 {
        store16(&mut dst[BPS * y..], v);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn horizontal_pred16(dst: &mut [u8], left: Option<&[u8]>) {
    let Some(left) = left else {
        return fill(dst, vdupq_n_u8(129));
    };
    let dst = &mut dst[..15 * BPS + 16];
    for (y, &v) in left[1..17].iter().enumerate() {
        store16(&mut dst[BPS * y..], vdupq_n_u8(v));
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn vertical_pred16(dst: &mut [u8], top: Option<&[u8]>) {
    match top {
        Some(top) => fill(dst, load16(top)),
        None => fill(dst, vdupq_n_u8(127)),
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn dc_mode(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>) {
    let s = match (left, top) {
        (Some(left), Some(top)) => {
            let dc = vaddlvq_u8(load16(top)) + vaddlvq_u8(load16(&left[1..]));
            vqrshrnh_n_u16::<5>(dc)
        }
        (None, Some(side)) => vqrshrnh_n_u16::<4>(vaddlvq_u8(load16(side))),
        (Some(left), None) => vqrshrnh_n_u16::<4>(vaddlvq_u8(load16(&left[1..]))),
        // No top, no left, nothing.
        (None, None) => 0x80,
    };
    fill(dst, vdupq_n_u8(s));
}

#[inline]
#[target_feature(enable = "neon")]
fn true_motion(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>) {
    let (left, top) = match (left, top) {
        (Some(left), Some(top)) => (left, top),
        // True motion without left samples (hence: with default 129 value) is
        // equivalent to VE prediction where you just copy the top samples.
        // Note that if top samples are not available, the default value is then
        // 129, and not 127 as in the VerticalPred case.
        (None, Some(_)) => return vertical_pred16(dst, top),
        (None, None) => return fill(dst, vdupq_n_u8(129)),
        (Some(_), None) => return horizontal_pred16(dst, left),
    };

    // Neither left nor top are missing.
    let a = vdupq_n_u16(left[0].into());
    let inner = load16(top);
    let dst = &mut dst[..15 * BPS + 16];
    for (y, &outer) in left[1..17].iter().enumerate() {
        let outer = vdup_n_u8(outer);
        let r1 = vqsubq_u16(vaddl_u8(outer, vget_low_u8(inner)), a);
        let d1 = vqmovun_s16(vreinterpretq_s16_u16(r1));
        let r2 = vqsubq_u16(vaddl_u8(outer, vget_high_u8(inner)), a);
        let d2 = vqmovun_s16(vreinterpretq_s16_u16(r2));
        store16(&mut dst[BPS * y..], vcombine_u8(d1, d2));
    }
}

#[target_feature(enable = "neon")]
fn intra16_preds(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>) {
    dc_mode(&mut dst[I16DC16..], left, top);
    vertical_pred16(&mut dst[I16VE16..], top);
    horizontal_pred16(&mut dst[I16HE16..], left);
    true_motion(&mut dst[I16TM16..], left, top);
}

/// The rows of a prediction of U and, to the right of it, V.
#[inline]
#[target_feature(enable = "neon")]
fn fill_uv(dst: &mut [u8], row: impl Fn(usize) -> uint8x16_t) {
    let dst = &mut dst[..7 * BPS + 16];
    for y in 0..8 {
        store16(&mut dst[BPS * y..], row(y));
    }
}

#[target_feature(enable = "neon")]
fn intra_chroma_preds(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>) {
    // The samples of U and V, the first eight and the others, and those at the
    // top left.
    let left = left.map(|left| {
        let left: &[u8] = &left[..25];
        (
            vcombine_u8(load8(&left[1..]), load8(&left[17..])),
            [left[0], left[16]],
        )
    });
    let top = top.map(|top| load16(top));
    let both = |[u, v]: [u8; 2]| vcombine_u8(vdup_n_u8(u), vdup_n_u8(v));

    // DC
    let sums = |v| [vaddlv_u8(vget_low_u8(v)), vaddlv_u8(vget_high_u8(v))];
    let dc = match (left.map(|(left, _)| sums(left)), top.map(sums)) {
        (Some(left), Some(top)) => [0, 1].map(|i| (left[i] + top[i] + 8) >> 4),
        (Some(sums), None) | (None, Some(sums)) => sums.map(|sum| (sum + 4) >> 3),
        (None, None) => [0x80; 2],
    };
    let dc = both(dc.map(|dc| dc as u8));
    fill_uv(&mut dst[C8DC8..], |_| dc);

    // Vertical
    let above = top.unwrap_or(vdupq_n_u8(127));
    fill_uv(&mut dst[C8VE8..], |_| above);

    // Horizontal, and true motion: see `true_motion` for the edges.
    let Some((left, corners)) = left else {
        let above = top.unwrap_or(vdupq_n_u8(129));
        fill_uv(&mut dst[C8HE8..], |_| vdupq_n_u8(129));
        return fill_uv(&mut dst[C8TM8..], |_| above);
    };
    const FIRST_ROW: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8];
    let first_row = load16(&FIRST_ROW);
    let before = |y: usize| vqtbl1q_u8(left, vaddq_u8(first_row, vdupq_n_u8(y as u8)));
    fill_uv(&mut dst[C8HE8..], before);
    let Some(top) = top else {
        return fill_uv(&mut dst[C8TM8..], before);
    };
    let corners = both(corners);
    let u = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(top), vget_low_u8(corners)));
    let v = vreinterpretq_s16_u16(vsubl_high_u8(top, corners));
    fill_uv(&mut dst[C8TM8..], |y| {
        let before = before(y);
        let u = vreinterpretq_s16_u16(vaddw_u8(vreinterpretq_u16_s16(u), vget_low_u8(before)));
        let v = vreinterpretq_s16_u16(vaddw_high_u8(vreinterpretq_u16_s16(v), before));
        vqmovun_high_s16(vqmovun_s16(u), v)
    });
}

//------------------------------------------------------------------------------
// Cost of coefficients

#[target_feature(enable = "neon")]
fn last_non_zero(coeffs: &[i16; 16]) -> i32 {
    const POSITION: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let minus_one = vdupq_n_s16(-1);
    let eob_0 = vtstq_s16(load_s16(coeffs), minus_one);
    let eob_1 = vtstq_s16(load_s16(&coeffs[8..]), minus_one);
    let eob = vcombine_u8(vqmovn_u16(eob_0), vqmovn_u16(eob_1));
    let masked = vandq_u8(eob, load16(&POSITION));
    i32::from(vmaxvq_u8(masked)) - 1
}

#[target_feature(enable = "neon")]
fn get_residual_cost(ctx0: usize, res: &Vp8Residual) -> i32 {
    const POSITION: [u16; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    // The context of a coefficient is the previous level, clamped to [0..2].
    // The clamped levels and contexts give the place of the cost at once.
    let abs = |n: usize| vreinterpretq_u16_s16(vabsq_s16(load_s16(&res.coeffs[n..])));
    let (e0, e1) = (abs(0), abs(8));
    let two = vdupq_n_u16(2);
    let (c0, c1) = (vminq_u16(e0, two), vminq_u16(e1, two));
    let end = vdupq_n_s16((res.last + 1) as i16);
    let place = |e: uint16x8_t, ctx: uint16x8_t, n: usize| {
        let level = vminq_u16(e, vdupq_n_u16(MAX_VARIABLE_LEVEL as u16));
        let level = vaddq_u16(level, load_u16(&BAND_START[n..]));
        let place = vmlaq_n_u16(level, ctx, CTX_STRIDE);
        let position = vreinterpretq_s16_u16(load_u16(&POSITION[n..]));
        vandq_u16(place, vcltq_s16(position, end))
    };
    let mut places = [0u16; 16];
    store_u16(
        &mut places,
        place(e0, vextq_u16::<7>(vdupq_n_u16(0), c0), 0),
    );
    store_u16(&mut places[8..], place(e1, vextq_u16::<7>(c0, c1), 8));
    let has_shared = vmaxvq_u16(vmaxq_u16(e0, e1)) >= MAX_VARIABLE_LEVEL as u16;
    // SAFETY: a place is 0 or the sum of the start of a band, a context of at
    // most 2 and a level of at most `MAX_VARIABLE_LEVEL`, as `CostArray` has them.
    unsafe { residual_cost_at(ctx0, res, &mut places, has_shared) }
}

//------------------------------------------------------------------------------

/// The kernels. They need NEON.
pub(super) const TABLE: EncDsp = EncDsp {
    itransform: kernel!(itransform(r: &[u8], i: &[i16], d: &mut [u8], two: bool)),
    ftransform: kernel!(ftransform(s: &[u8], r: &[u8], o: &mut [i16])),
    ftransform2: kernel!(ftransform2(s: &[u8], r: &[u8], o: &mut [i16])),
    ftransform_wht: kernel!(ftransform_wht(i: &[i16; 256], o: &mut [i16; 16])),
    pred_luma4: kernel!(intra4_preds(d: &mut [u8], e: &[u8])),
    pred_luma16: kernel!(intra16_preds(d: &mut [u8], l: Option<&[u8]>, t: Option<&[u8]>)),
    pred_chroma8: kernel!(intra_chroma_preds(d: &mut [u8], l: Option<&[u8]>, t: Option<&[u8]>)),
    sse16x16: kernel!(sse16x16(a: &[u8], b: &[u8]) -> i32),
    sse16x8: kernel!(sse16x8(a: &[u8], b: &[u8]) -> i32),
    sse8x8: kernel!(sse8x8(a: &[u8], b: &[u8]) -> i32),
    sse4x4: kernel!(sse4x4(a: &[u8], b: &[u8]) -> i32),
    tdisto4x4: kernel!(disto4x4(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32),
    tdisto16x16: kernel!(disto16x16(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32),
    quantize_block: kernel!(quantize_block(i: &mut [i16; 16], o: &mut [i16; 16], m: &Vp8Matrix) -> bool),
    quantize2_blocks: kernel!(quantize2_blocks(i: &mut [i16; 32], o: &mut [i16; 32], m: &Vp8Matrix) -> [u8; 2]),
    quantize_block_wht: kernel!(quantize_block(i: &mut [i16; 16], o: &mut [i16; 16], m: &Vp8Matrix) -> bool),
    trellis_quantize_block: kernel!(trellis_quantize_block(i: &mut [i16; 16], o: &mut [i16; 16], t: &Trellis) -> u32),
    transform_modes: kernel!(transform_modes(s: &[u8], p: &[u8], o: &mut I4Coeffs)),
    quantize_modes: kernel!(quantize_modes(c: &mut I4Coeffs, l: &mut I4Coeffs, m: &Vp8Matrix) -> [u8; NUM_BMODES]),
    score_modes: kernel!(score_modes(s: &[u8], p: &[u8], c: &I4Coeffs, w: Option<&[u16; 16]>, o: &mut I4Scores)),
    sse_modes: kernel!(sse_modes(s: &[u8], p: &[u8]) -> [i32; NUM_BMODES]),
    collect_histogram: kernel!(collect_histogram(r: &[u8], p: &[u8], s: usize, e: usize) -> Vp8Histogram),
    get_residual_cost: kernel!(get_residual_cost(c: usize, r: &Vp8Residual) -> i32),
    last_non_zero: kernel!(last_non_zero(c: &[i16; 16]) -> i32),
    ..PORTABLE
};
