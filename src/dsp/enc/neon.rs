// Ported from libwebp 1.6.0 (4fa2191): src/dsp/enc_neon.c, src/dsp/cost_neon.c, src/dsp/neon.h
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; only the AArch64
// variants; pointers became slices; the zigzag reordering looks up 16 bytes at
// a time.

//! The lossy encoder's kernels for AArch64 NEON.

use std::arch::aarch64::*;

use super::cost::residual_cost_from_levels;
use super::*;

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

#[target_feature(enable = "neon")]
fn itransform(reference: &[u8], input: &[i16], dst: &mut [u8], do_two: bool) {
    itransform_one(reference, input, dst);
    if do_two {
        itransform_one(&reference[4..], &input[16..], &mut dst[4..]);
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

#[target_feature(enable = "neon")]
fn ftransform2(src: &[u8], reference: &[u8], out: &mut [i16]) {
    ftransform(src, reference, out);
    ftransform(&src[4..], &reference[4..], &mut out[16..]);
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
fn disto_load_w(w: &[u16; 16]) -> [int16x4_t; 4] {
    let w07 = vreinterpretq_s16_u16(load_u16(w));
    let w8f = vreinterpretq_s16_u16(load_u16(&w[8..]));
    [
        vget_low_s16(w07),
        vget_high_s16(w07),
        vget_low_s16(w8f),
        vget_high_s16(w8f),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn disto_sum(v: [int16x8_t; 4], w: [int16x4_t; 4]) -> i32 {
    // sum += w[ 0] * abs(b0);
    // sum += w[ 4] * abs(b1);
    // sum += w[ 8] * abs(b2);
    // sum += w[12] * abs(b3);
    let sum0 = vmull_s16(w[0], vget_low_s16(v[0]));
    let sum1 = vmull_s16(w[1], vget_low_s16(v[1]));
    let sum2 = vmull_s16(w[2], vget_low_s16(v[2]));
    let sum3 = vmull_s16(w[3], vget_low_s16(v[3]));
    let sum0 = vmlsl_s16(sum0, w[0], vget_high_s16(v[0]));
    let sum1 = vmlsl_s16(sum1, w[1], vget_high_s16(v[1]));
    let sum2 = vmlsl_s16(sum2, w[2], vget_high_s16(v[2]));
    let sum3 = vmlsl_s16(sum3, w[3], vget_high_s16(v[3]));

    let sum0 = vaddq_s32(sum0, sum1);
    let sum2 = vaddq_s32(sum2, sum3);
    vaddvq_s32(vaddq_s32(sum0, sum2))
}

// Hadamard transform
// Returns the weighted sum of the absolute value of transformed coefficients.
// w[] contains a row-major 4 by 4 symmetric matrix.
#[inline]
#[target_feature(enable = "neon")]
fn disto4x4(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    // load data a, b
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
    disto_sum(h, w).abs() >> 5
}

#[target_feature(enable = "neon")]
fn disto16x16(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    let mut d = 0;
    for y in (0..16 * BPS).step_by(4 * BPS) {
        for x in (0..16).step_by(4) {
            d += disto4x4(&a[x + y..], &b[x + y..], w);
        }
    }
    d
}

//------------------------------------------------------------------------------

#[target_feature(enable = "neon")]
fn collect_histogram(
    reference: &[u8],
    pred: &[u8],
    start_block: usize,
    end_block: usize,
) -> Vp8Histogram {
    let max_coeff_thresh = vdupq_n_u16(MAX_COEFF_THRESH as u16);
    let mut distribution = [0i32; MAX_COEFF_THRESH + 1];
    for &scan in &DSP_SCAN[start_block..end_block] {
        let mut out = [0i16; 16];
        ftransform(&reference[scan..], &pred[scan..], &mut out);
        for out in out.as_chunks_mut::<8>().0 {
            let a = vreinterpretq_u16_s16(vabsq_s16(load_s16(out)));
            let a = vminq_u16(vshrq_n_u16::<3>(a), max_coeff_thresh);
            store_s16(out, vreinterpretq_s16_u16(a));
        }
        // Convert coefficients to bin.
        for &k in &out {
            distribution[k as usize] += 1;
        }
    }
    set_histogram_data(&distribution)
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
    let sharp = load_u16(&mtx.sharpen[offset..]);
    let q = load_u16(&mtx.q[offset..]);
    let iq = load_u16(&mtx.iq[offset..]);
    let bias0 = load_u32(&mtx.bias[offset..]);
    let bias1 = load_u32(&mtx.bias[offset + 4..]);

    let a = load_s16(&input[offset..]); // in
    let b = vreinterpretq_u16_s16(vabsq_s16(a)); // coeff = abs(in)
    let sign = vshrq_n_s16::<15>(a); // sign
    let c = vaddq_u16(b, sharp); // + sharpen
    let m0 = vmull_u16(vget_low_u16(c), vget_low_u16(iq));
    let m1 = vmull_u16(vget_high_u16(c), vget_high_u16(iq));
    let m2 = vhaddq_u32(m0, bias0);
    let m3 = vhaddq_u32(m1, bias1); // (coeff * iQ + bias) >> 1
    const { assert!(QFIX == 17) }; // this function can't work as is if QFIX != 16+1
    let c0 = vcombine_u16(vshrn_n_u32::<16>(m2), vshrn_n_u32::<16>(m3)); // QFIX=17 = 16+1
    let c1 = vminq_u16(c0, vdupq_n_u16(MAX_LEVEL as u16));
    let c2 = veorq_s16(vreinterpretq_s16_u16(c1), sign);
    let c3 = vsubq_s16(c2, sign); // restore sign
    let c4 = vmulq_s16(c3, vreinterpretq_s16_u16(q));
    store_s16(&mut input[offset..], c4);
    c3
}

const SHUFFLES: [[u8; 16]; 2] = [
    [0, 1, 2, 3, 8, 9, 16, 17, 10, 11, 4, 5, 6, 7, 12, 13],
    [
        18, 19, 24, 25, 26, 27, 20, 21, 14, 15, 22, 23, 28, 29, 30, 31,
    ],
];

#[inline]
#[target_feature(enable = "neon")]
fn quantize_block(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    let out0 = quantize(input, mtx, 0);
    let out1 = quantize(input, mtx, 8);
    let all_out = uint8x16x2_t(vreinterpretq_u8_s16(out0), vreinterpretq_u8_s16(out1));
    // Zigzag reordering
    let low = vqtbl2q_u8(all_out, load16(&SHUFFLES[0]));
    let high = vqtbl2q_u8(all_out, load16(&SHUFFLES[1]));
    store_s16(out, vreinterpretq_s16_u8(low));
    store_s16(&mut out[8..], vreinterpretq_s16_u8(high));
    // test zeros
    vmaxvq_u8(vorrq_u8(low, high)) != 0
}

#[target_feature(enable = "neon")]
fn quantize2_blocks(input: &mut [i16; 32], out: &mut [i16; 32], mtx: &Vp8Matrix) -> u32 {
    let mut nz = 0;
    let blocks = input.as_chunks_mut().0.iter_mut();
    for (n, (input, out)) in blocks.zip(out.as_chunks_mut().0).enumerate() {
        nz |= u32::from(quantize_block(input, out, mtx)) << n;
    }
    nz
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
    // precompute clamped levels and contexts, packed to 8b.
    let e0 = vreinterpretq_u16_s16(vabsq_s16(load_s16(res.coeffs)));
    let e1 = vreinterpretq_u16_s16(vabsq_s16(load_s16(&res.coeffs[8..])));
    let f = vcombine_u8(vqmovn_u16(e0), vqmovn_u16(e1));
    let mut ctxs = [0u8; 16];
    let mut levels = [0u8; 16];
    let mut abs_levels = [0i16; 16];
    store16(&mut ctxs, vminq_u8(f, vdupq_n_u8(2))); // context = 0,1,2
    // clamp_level in [0..67]
    store16(
        &mut levels,
        vminq_u8(f, vdupq_n_u8(MAX_VARIABLE_LEVEL as u8)),
    );
    store_s16(&mut abs_levels, vreinterpretq_s16_u16(e0));
    store_s16(&mut abs_levels[8..], vreinterpretq_s16_u16(e1));
    residual_cost_from_levels(ctx0, res, &ctxs, &levels, &abs_levels)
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
    sse16x16: kernel!(sse16x16(a: &[u8], b: &[u8]) -> i32),
    sse16x8: kernel!(sse16x8(a: &[u8], b: &[u8]) -> i32),
    sse8x8: kernel!(sse8x8(a: &[u8], b: &[u8]) -> i32),
    sse4x4: kernel!(sse4x4(a: &[u8], b: &[u8]) -> i32),
    tdisto4x4: kernel!(disto4x4(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32),
    tdisto16x16: kernel!(disto16x16(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32),
    quantize_block: kernel!(quantize_block(i: &mut [i16; 16], o: &mut [i16; 16], m: &Vp8Matrix) -> bool),
    quantize2_blocks: kernel!(quantize2_blocks(i: &mut [i16; 32], o: &mut [i16; 32], m: &Vp8Matrix) -> u32),
    quantize_block_wht: kernel!(quantize_block(i: &mut [i16; 16], o: &mut [i16; 16], m: &Vp8Matrix) -> bool),
    collect_histogram: kernel!(collect_histogram(r: &[u8], p: &[u8], s: usize, e: usize) -> Vp8Histogram),
    get_residual_cost: kernel!(get_residual_cost(c: usize, r: &Vp8Residual) -> i32),
    last_non_zero: kernel!(last_non_zero(c: &[i16; 16]) -> i32),
    ..PORTABLE
};
