// Ported from libwebp 1.6.0 (4fa2191): src/dsp/dec_neon.c, src/dsp/neon.h
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, from the intrinsics and the
// AArch64 branches only; 32-bit lanes are loaded and stored through unaligned
// scalar accesses; the transform of three coefficients carries 32 bits; the
// filters of all vertical edges in one are new.

//! The lossy decoder's kernels for AArch64 NEON.
//!
//! The full transform works on 16-bit values and saturates where the portable
//! one carries 32 bits. The two agree for coefficients within
//! [`MAX_COEFF_16`](super::MAX_COEFF_16), and [`DecDsp`] gives it no others.

use std::arch::aarch64::*;

use super::portable::{transform_ac3_mul1, transform_ac3_mul2};
use super::{BPS, DecDsp};

/// Puts every kernel of this file into `dsp`.
pub(super) fn init(dsp: &mut DecDsp) {
    dsp.transform_one = transform_one;
    dsp.transform_two = transform_two;
    dsp.transform_ac3 = transform_ac3;
    dsp.transform_dc = transform_dc;
    dsp.transform_wht = transform_wht;

    dsp.v_filter16 = v_filter16;
    dsp.v_filter16i = v_filter16i;
    dsp.h_filter16 = h_filter16;
    dsp.h_filter16i = h_filter16i;
    dsp.v_filter8 = v_filter8;
    dsp.v_filter8i = v_filter8i;
    dsp.h_filter8 = h_filter8;
    dsp.h_filter8i = h_filter8i;
    dsp.h_filters16 = Some(h_filters16);
    dsp.h_filters8 = Some(h_filters8);
    dsp.simple_v_filter16 = simple_v_filter16;
    dsp.simple_h_filter16 = simple_h_filter16;
    dsp.simple_v_filter16i = simple_v_filter16i;
    dsp.simple_h_filter16i = simple_h_filter16i;

    dsp.pred_luma4[0] = dc4;
    dsp.pred_luma4[1] = tm4;
    dsp.pred_luma4[2] = ve4;
    dsp.pred_luma4[4] = rd4;
    dsp.pred_luma4[6] = ld4;

    dsp.pred_luma16 = [
        dc16_top_left,
        tm16,
        ve16,
        he16,
        dc16_no_top,
        dc16_no_left,
        dc16_no_top_left,
    ];
    dsp.pred_chroma8 = [
        dc8uv,
        tm8uv,
        ve8uv,
        he8uv,
        dc8uv_no_top,
        dc8uv_no_left,
        dc8uv_no_top_left,
    ];
}

//------------------------------------------------------------------------------
// Loads and stores. `stride` is signed so that an edge can be reached from
// both sides.

/// Loads four bytes into 32-bit lane `LANE` of `v`.
///
/// # Safety
///
/// Four bytes are readable at `p`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_lane<const LANE: i32>(p: *const u8, v: uint32x4_t) -> uint32x4_t {
    // SAFETY: the caller guarantees four readable bytes; the read is
    // unaligned.
    let word = unsafe { p.cast::<u32>().read_unaligned() };
    vsetq_lane_u32::<LANE>(word, v)
}

/// Loads two four-byte rows, `BPS` apart.
///
/// # Safety
///
/// Four bytes are readable at `p` and at `p + BPS`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_4x2(p: *const u8) -> uint8x8_t {
    // SAFETY: the caller guarantees both rows; the reads are unaligned.
    let (row0, row1) = unsafe {
        (
            p.cast::<u32>().read_unaligned(),
            p.add(BPS).cast::<u32>().read_unaligned(),
        )
    };
    vreinterpret_u8_u32(vset_lane_u32::<1>(row1, vdup_n_u32(row0)))
}

/// Stores the first four bytes of `v`.
///
/// # Safety
///
/// Four bytes are writable at `p`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_4(p: *mut u8, v: uint8x8_t) {
    // SAFETY: the caller guarantees four writable bytes; the write is
    // unaligned.
    unsafe {
        p.cast::<u32>()
            .write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(v)));
    }
}

/// Four columns of sixteen pixels, two on each side of `src`.
///
/// # Safety
///
/// For sixteen rows from `src`, `stride` apart, the two bytes before and the
/// two from it are readable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_4x16(src: *const u8, stride: isize) -> [uint8x16_t; 4] {
    let mut input = [vdupq_n_u32(0); 4];
    // SAFETY: rows 0 to 15 are loaded, four bytes from two before `src` each,
    // which the caller guarantees.
    unsafe {
        let src = src.sub(2);
        for (i, v) in input.iter_mut().enumerate() {
            let i = i as isize;
            *v = load_lane::<0>(src.offset(i * stride), *v);
            *v = load_lane::<1>(src.offset((i + 4) * stride), *v);
            *v = load_lane::<2>(src.offset((i + 8) * stride), *v);
            *v = load_lane::<3>(src.offset((i + 12) * stride), *v);
        }
    }
    // Transpose four 4x4 parts.
    let [in0, in1, in2, in3] = input;
    let row01 = vtrnq_u8(vreinterpretq_u8_u32(in0), vreinterpretq_u8_u32(in1));
    let row23 = vtrnq_u8(vreinterpretq_u8_u32(in2), vreinterpretq_u8_u32(in3));
    let row02 = vtrnq_u16(vreinterpretq_u16_u8(row01.0), vreinterpretq_u16_u8(row23.0));
    let row13 = vtrnq_u16(vreinterpretq_u16_u8(row01.1), vreinterpretq_u16_u8(row23.1));
    [
        vreinterpretq_u8_u16(row02.0),
        vreinterpretq_u8_u16(row13.0),
        vreinterpretq_u8_u16(row02.1),
        vreinterpretq_u8_u16(row13.1),
    ]
}

/// Eight columns of sixteen pixels, four on each side of `src`: p3 to q3.
///
/// # Safety
///
/// For sixteen rows from `src`, `stride` apart, the four bytes before and the
/// four from it are readable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_8x16(src: *const u8, stride: isize) -> [uint8x16_t; 8] {
    // SAFETY: the two loads cover the bytes from four before `src` to four
    // after it, which the caller guarantees.
    let ([p3, p2, p1, p0], [q0, q1, q2, q3]) =
        unsafe { (load_4x16(src.sub(2), stride), load_4x16(src.add(2), stride)) };
    [p3, p2, p1, p0, q0, q1, q2, q3]
}

/// Four rows of sixteen pixels, two on each side of `src`.
///
/// # Safety
///
/// Sixteen bytes are readable in the two rows before `src` and the two from
/// it.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_16x4(src: *const u8, stride: isize) -> [uint8x16_t; 4] {
    // SAFETY: the caller guarantees the four rows.
    unsafe {
        [
            vld1q_u8(src.offset(-2 * stride)),
            vld1q_u8(src.offset(-stride)),
            vld1q_u8(src),
            vld1q_u8(src.offset(stride)),
        ]
    }
}

/// Eight rows of sixteen pixels, four on each side of `src`: p3 to q3.
///
/// # Safety
///
/// Sixteen bytes are readable in the four rows before `src` and the four from
/// it.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_16x8(src: *const u8, stride: isize) -> [uint8x16_t; 8] {
    // SAFETY: the two loads cover the four rows on each side of `src`, which
    // the caller guarantees.
    let ([p3, p2, p1, p0], [q0, q1, q2, q3]) = unsafe {
        (
            load_16x4(src.offset(-2 * stride), stride),
            load_16x4(src.offset(2 * stride), stride),
        )
    };
    [p3, p2, p1, p0, q0, q1, q2, q3]
}

/// Eight rows on each side of the edge, with the U samples in the low half of
/// each register and the V samples in the high half.
///
/// # Safety
///
/// Eight bytes are readable in the four rows before `u` and `v` and the four
/// from them.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_8x8x2(u: *const u8, v: *const u8, stride: isize) -> [uint8x16_t; 8] {
    let mut rows = [vdupq_n_u8(0); 8];
    for (i, row) in rows.iter_mut().enumerate() {
        let delta = (i as isize - 4) * stride;
        // SAFETY: rows -4 to 3 are loaded, which the caller guarantees.
        *row = unsafe { vcombine_u8(vld1_u8(u.offset(delta)), vld1_u8(v.offset(delta))) };
    }
    rows
}

/// As [`load_8x8x2`], for columns.
///
/// # Safety
///
/// For eight rows from `u` and from `v`, the four bytes before and the four
/// from it are readable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_8x8x2t(u: *const u8, v: *const u8, stride: isize) -> [uint8x16_t; 8] {
    let mut rows = [vdupq_n_u8(0); 8];
    for (i, row) in rows.iter_mut().enumerate() {
        let delta = i as isize * stride - 4;
        // SAFETY: rows 0 to 7 are loaded, eight bytes from four before the
        // edge each, which the caller guarantees.
        *row = unsafe { vcombine_u8(vld1_u8(u.offset(delta)), vld1_u8(v.offset(delta))) };
    }
    transpose_8x8x2(rows)
}

/// Transposes the 8x8 pixels in each half.
#[inline]
#[target_feature(enable = "neon")]
fn transpose_8x8x2(rows: [uint8x16_t; 8]) -> [uint8x16_t; 8] {
    let [row0, row1, row2, row3, row4, row5, row6, row7] = rows;
    // Perform two side-by-side 8x8 transposes
    // u00 u01 u02 u03 u04 u05 u06 u07 | v00 v01 v02 v03 v04 v05 v06 v07
    // u10 u11 u12 u13 u14 u15 u16 u17 | v10 v11 v12 ...
    // ...
    // u70 u71 u72 u73 u74 u75 u76 u77 | v70 v71 v72 ...
    let row01 = vtrnq_u8(row0, row1);
    let row23 = vtrnq_u8(row2, row3);
    let row45 = vtrnq_u8(row4, row5);
    let row67 = vtrnq_u8(row6, row7);
    let row02 = vtrnq_u16(vreinterpretq_u16_u8(row01.0), vreinterpretq_u16_u8(row23.0));
    let row13 = vtrnq_u16(vreinterpretq_u16_u8(row01.1), vreinterpretq_u16_u8(row23.1));
    let row46 = vtrnq_u16(vreinterpretq_u16_u8(row45.0), vreinterpretq_u16_u8(row67.0));
    let row57 = vtrnq_u16(vreinterpretq_u16_u8(row45.1), vreinterpretq_u16_u8(row67.1));
    let row04 = vtrnq_u32(
        vreinterpretq_u32_u16(row02.0),
        vreinterpretq_u32_u16(row46.0),
    );
    let row26 = vtrnq_u32(
        vreinterpretq_u32_u16(row02.1),
        vreinterpretq_u32_u16(row46.1),
    );
    let row15 = vtrnq_u32(
        vreinterpretq_u32_u16(row13.0),
        vreinterpretq_u32_u16(row57.0),
    );
    let row37 = vtrnq_u32(
        vreinterpretq_u32_u16(row13.1),
        vreinterpretq_u32_u16(row57.1),
    );
    [
        vreinterpretq_u8_u32(row04.0),
        vreinterpretq_u8_u32(row15.0),
        vreinterpretq_u8_u32(row26.0),
        vreinterpretq_u8_u32(row37.0),
        vreinterpretq_u8_u32(row04.1),
        vreinterpretq_u8_u32(row15.1),
        vreinterpretq_u8_u32(row26.1),
        vreinterpretq_u8_u32(row37.1),
    ]
}

/// Stores two columns of eight pixels.
///
/// # Safety
///
/// Two bytes are writable in each of the eight rows from `dst`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_2x8(v: uint8x8x2_t, dst: *mut u8, stride: isize) {
    // SAFETY: the caller guarantees two bytes in rows 0 to 7.
    unsafe {
        vst2_lane_u8::<0>(dst, v);
        vst2_lane_u8::<1>(dst.offset(stride), v);
        vst2_lane_u8::<2>(dst.offset(2 * stride), v);
        vst2_lane_u8::<3>(dst.offset(3 * stride), v);
        vst2_lane_u8::<4>(dst.offset(4 * stride), v);
        vst2_lane_u8::<5>(dst.offset(5 * stride), v);
        vst2_lane_u8::<6>(dst.offset(6 * stride), v);
        vst2_lane_u8::<7>(dst.offset(7 * stride), v);
    }
}

/// Stores two columns of sixteen pixels, one on each side of `dst`.
///
/// # Safety
///
/// In each of the sixteen rows from `dst`, the byte before it and the one at
/// it are writable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_2x16(p0: uint8x16_t, q0: uint8x16_t, dst: *mut u8, stride: isize) {
    let lo = uint8x8x2_t(vget_low_u8(p0), vget_low_u8(q0));
    let hi = uint8x8x2_t(vget_high_u8(p0), vget_high_u8(q0));
    // SAFETY: the caller guarantees both bytes in rows 0 to 15.
    unsafe {
        store_2x8(lo, dst.sub(1), stride);
        store_2x8(hi, dst.offset(8 * stride - 1), stride);
    }
}

/// Stores four columns of eight pixels.
///
/// # Safety
///
/// Four bytes are writable in each of the eight rows from `dst`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_4x8(v: uint8x8x4_t, dst: *mut u8, stride: isize) {
    // SAFETY: the caller guarantees four bytes in rows 0 to 7.
    unsafe {
        vst4_lane_u8::<0>(dst, v);
        vst4_lane_u8::<1>(dst.offset(stride), v);
        vst4_lane_u8::<2>(dst.offset(2 * stride), v);
        vst4_lane_u8::<3>(dst.offset(3 * stride), v);
        vst4_lane_u8::<4>(dst.offset(4 * stride), v);
        vst4_lane_u8::<5>(dst.offset(5 * stride), v);
        vst4_lane_u8::<6>(dst.offset(6 * stride), v);
        vst4_lane_u8::<7>(dst.offset(7 * stride), v);
    }
}

/// Stores p1, p0, q0 and q1 as columns of sixteen pixels around `dst`.
///
/// # Safety
///
/// In each of the sixteen rows from `dst`, the two bytes before it and the two
/// from it are writable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_4x16(v: [uint8x16_t; 4], dst: *mut u8, stride: isize) {
    let [p1, p0, q0, q1] = v;
    let lo = uint8x8x4_t(
        vget_low_u8(p1),
        vget_low_u8(p0),
        vget_low_u8(q0),
        vget_low_u8(q1),
    );
    let hi = uint8x8x4_t(
        vget_high_u8(p1),
        vget_high_u8(p0),
        vget_high_u8(q0),
        vget_high_u8(q1),
    );
    // SAFETY: the caller guarantees the four bytes in rows 0 to 15.
    unsafe {
        store_4x8(lo, dst.sub(2), stride);
        store_4x8(hi, dst.offset(8 * stride - 2), stride);
    }
}

/// Stores a row on each side of the edge at `dst`.
///
/// # Safety
///
/// Sixteen bytes are writable in the row before `dst` and at it.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_16x2(p0: uint8x16_t, q0: uint8x16_t, dst: *mut u8, stride: isize) {
    // SAFETY: the caller guarantees both rows.
    unsafe {
        vst1q_u8(dst.offset(-stride), p0);
        vst1q_u8(dst, q0);
    }
}

/// Stores p1, p0, q0 and q1 as rows around `dst`.
///
/// # Safety
///
/// Sixteen bytes are writable in the two rows before `dst` and the two from
/// it.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_16x4(v: [uint8x16_t; 4], dst: *mut u8, stride: isize) {
    let [p1, p0, q0, q1] = v;
    // SAFETY: the caller guarantees the four rows.
    unsafe {
        store_16x2(p1, p0, dst.offset(-stride), stride);
        store_16x2(q0, q1, dst.offset(stride), stride);
    }
}

/// Stores a row on each side of the edge in both chroma planes. The registers
/// hold U in their low half and V in their high half.
///
/// # Safety
///
/// Eight bytes are writable in the rows before `u` and `v` and at them.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_8x2x2(p0: uint8x16_t, q0: uint8x16_t, u: *mut u8, v: *mut u8, stride: isize) {
    // SAFETY: the caller guarantees both rows of both planes.
    unsafe {
        vst1_u8(u.offset(-stride), vget_low_u8(p0));
        vst1_u8(u, vget_low_u8(q0));
        vst1_u8(v.offset(-stride), vget_high_u8(p0));
        vst1_u8(v, vget_high_u8(q0));
    }
}

/// Stores three columns on each side of the edge in one chroma plane.
///
/// # Safety
///
/// In each of the eight rows from `dst`, the three bytes before it and the
/// three from it are writable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_6x8(p: uint8x8x3_t, q: uint8x8x3_t, dst: *mut u8, stride: isize) {
    macro_rules! store_lane {
        ($lane:literal) => {
            // SAFETY: the caller guarantees the six bytes in rows 0 to 7.
            unsafe {
                let row = dst.offset($lane * stride);
                vst3_lane_u8::<$lane>(row.sub(3), p);
                vst3_lane_u8::<$lane>(row, q);
            }
        };
    }
    store_lane!(0);
    store_lane!(1);
    store_lane!(2);
    store_lane!(3);
    store_lane!(4);
    store_lane!(5);
    store_lane!(6);
    store_lane!(7);
}

/// Zero-extends to 16 bits.
#[inline]
#[target_feature(enable = "neon")]
fn convert_u8_to_s16(v: uint8x8_t) -> int16x8_t {
    vreinterpretq_s16_u16(vmovl_u8(v))
}

/// Descales the four rows of a transform, with rounding, and adds them to the
/// 4x4 block at `dst`.
///
/// # Safety
///
/// Four bytes are readable and writable in each of four rows, `BPS` apart,
/// from `dst`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn add_4x4(row01: int16x8_t, row23: int16x8_t, dst: *mut u8) {
    // SAFETY: rows 0 to 3 of four bytes are read and written, which the caller
    // guarantees.
    unsafe {
        let dst01 = convert_u8_to_s16(load_4x2(dst));
        let dst23 = convert_u8_to_s16(load_4x2(dst.add(2 * BPS)));
        let out01 = vqmovun_s16(vrsraq_n_s16::<3>(dst01, row01));
        let out23 = vqmovun_s16(vrsraq_n_s16::<3>(dst23, row23));
        store_4(dst, out01);
        store_4(dst.add(BPS), vext_u8::<4>(out01, out01));
        store_4(dst.add(2 * BPS), out23);
        store_4(dst.add(3 * BPS), vext_u8::<4>(out23, out23));
    }
}

//------------------------------------------------------------------------------
// Simple In-loop filtering (Paragraph 15.2)

/// `abs(p0 - q0) * 2 + abs(p1 - q1) / 2 <= thresh`.
#[inline]
#[target_feature(enable = "neon")]
fn needs_filter(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    thresh: i32,
) -> uint8x16_t {
    let thresh_v = vdupq_n_u8(thresh as u8);
    let a_p0_q0 = vabdq_u8(p0, q0);
    let a_p1_q1 = vabdq_u8(p1, q1);
    let a_p0_q0_2 = vqaddq_u8(a_p0_q0, a_p0_q0);
    let a_p1_q1_2 = vshrq_n_u8::<1>(a_p1_q1);
    let sum = vqaddq_u8(a_p0_q0_2, a_p1_q1_2);
    vcgeq_u8(thresh_v, sum)
}

#[inline]
#[target_feature(enable = "neon")]
fn flip_sign(v: uint8x16_t) -> int8x16_t {
    vreinterpretq_s8_u8(veorq_u8(v, vdupq_n_u8(0x80)))
}

#[inline]
#[target_feature(enable = "neon")]
fn flip_sign_back(v: int8x16_t) -> uint8x16_t {
    veorq_u8(vreinterpretq_u8_s8(v), vdupq_n_u8(0x80))
}

/// `(p1 - q1) + 3 * (q0 - p0)`.
#[inline]
#[target_feature(enable = "neon")]
fn get_base_delta(p1: int8x16_t, p0: int8x16_t, q0: int8x16_t, q1: int8x16_t) -> int8x16_t {
    let q0_p0 = vqsubq_s8(q0, p0);
    let p1_q1 = vqsubq_s8(p1, q1);
    let s1 = vqaddq_s8(p1_q1, q0_p0);
    let s2 = vqaddq_s8(q0_p0, s1);
    vqaddq_s8(q0_p0, s2)
}

/// `3 * (q0 - p0)`.
#[inline]
#[target_feature(enable = "neon")]
fn get_base_delta0(p0: int8x16_t, q0: int8x16_t) -> int8x16_t {
    let q0_p0 = vqsubq_s8(q0, p0);
    let s1 = vqaddq_s8(q0_p0, q0_p0);
    vqaddq_s8(q0_p0, s1)
}

/// The new p0 and q0, still signed.
#[inline]
#[target_feature(enable = "neon")]
fn apply_filter2_no_flip(
    p0s: int8x16_t,
    q0s: int8x16_t,
    delta: int8x16_t,
) -> (int8x16_t, int8x16_t) {
    let delta_p3 = vqaddq_s8(delta, vdupq_n_s8(3));
    let delta_p4 = vqaddq_s8(delta, vdupq_n_s8(4));
    let delta3 = vshrq_n_s8::<3>(delta_p3);
    let delta4 = vshrq_n_s8::<3>(delta_p4);
    (vqaddq_s8(p0s, delta3), vqsubq_s8(q0s, delta4))
}

/// The new p0 and q0.
#[inline]
#[target_feature(enable = "neon")]
fn do_filter2(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    mask: uint8x16_t,
) -> (uint8x16_t, uint8x16_t) {
    let p1s = flip_sign(p1);
    let p0s = flip_sign(p0);
    let q0s = flip_sign(q0);
    let q1s = flip_sign(q1);
    let delta0 = get_base_delta(p1s, p0s, q0s, q1s);
    let delta1 = vandq_s8(delta0, vreinterpretq_s8_u8(mask));
    let (op0, oq0) = apply_filter2_no_flip(p0s, q0s, delta1);
    (flip_sign_back(op0), flip_sign_back(oq0))
}

/// # Safety
///
/// Sixteen bytes are readable and writable in the two rows before `p` and the
/// two from it.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn simple_v_edge16(p: *mut u8, stride: isize, thresh: i32) {
    // SAFETY: rows -2 to 1 are read and rows -1 and 0 written, which the
    // caller guarantees.
    unsafe {
        let [p1, p0, q0, q1] = load_16x4(p, stride);
        let mask = needs_filter(p1, p0, q0, q1, thresh);
        let (op0, oq0) = do_filter2(p1, p0, q0, q1, mask);
        store_16x2(op0, oq0, p, stride);
    }
}

/// # Safety
///
/// In sixteen rows from `p`, the two bytes before it and the two from it are
/// readable and writable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn simple_h_edge16(p: *mut u8, stride: isize, thresh: i32) {
    // SAFETY: columns -2 to 1 of sixteen rows are read and columns -1 and 0
    // written, which the caller guarantees.
    unsafe {
        let [p1, p0, q0, q1] = load_4x16(p, stride);
        let mask = needs_filter(p1, p0, q0, q1, thresh);
        let (op0, oq0) = do_filter2(p1, p0, q0, q1, mask);
        store_2x16(op0, oq0, p, stride);
    }
}

#[target_feature(enable = "neon")]
unsafe fn simple_v_filter16(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    // SAFETY: `SimpleFilterFn` promises four rows of sixteen bytes on each side
    // of `off`.
    unsafe { simple_v_edge16(buf.as_mut_ptr().add(off), stride as isize, thresh) }
}

#[target_feature(enable = "neon")]
unsafe fn simple_h_filter16(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    // SAFETY: `SimpleFilterFn` promises four bytes before `off` and sixteen
    // rows of sixteen bytes from it.
    unsafe { simple_h_edge16(buf.as_mut_ptr().add(off), stride as isize, thresh) }
}

#[target_feature(enable = "neon")]
unsafe fn simple_v_filter16i(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    let stride = stride as isize;
    for k in 1..4 {
        // SAFETY: the edges are at rows 4, 8 and 12 of the sixteen
        // `SimpleFilterFn` promises, and two rows on each side are touched.
        unsafe {
            simple_v_edge16(
                buf.as_mut_ptr().add(off).offset(4 * k * stride),
                stride,
                thresh,
            )
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn simple_h_filter16i(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    for k in 1..4 {
        // SAFETY: the edges are at columns 4, 8 and 12 of the sixteen
        // `SimpleFilterFn` promises, and two columns on each side are touched.
        unsafe { simple_h_edge16(buf.as_mut_ptr().add(off + 4 * k), stride as isize, thresh) }
    }
}

//------------------------------------------------------------------------------
// Complex In-loop filtering (Paragraph 15.3)

/// The three limits of the complex filter.
#[derive(Clone, Copy)]
struct Limits {
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
}

#[inline]
#[target_feature(enable = "neon")]
fn needs_hev(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    hev_thresh: i32,
) -> uint8x16_t {
    let hev_thresh_v = vdupq_n_u8(hev_thresh as u8);
    let a_max = vmaxq_u8(vabdq_u8(p1, p0), vabdq_u8(q1, q0));
    vcgtq_u8(a_max, hev_thresh_v)
}

/// Which pixels to filter, and which of those have a high edge variance, from
/// p3 to q3.
#[inline]
#[target_feature(enable = "neon")]
fn masks(v: [uint8x16_t; 8], limits: Limits) -> (uint8x16_t, uint8x16_t) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = v;
    let ithresh_v = vdupq_n_u8(limits.ithresh as u8);
    let max1 = vmaxq_u8(vabdq_u8(p3, p2), vabdq_u8(p2, p1));
    let max2 = vmaxq_u8(vabdq_u8(p1, p0), vabdq_u8(q3, q2));
    let max3 = vmaxq_u8(vabdq_u8(q2, q1), vabdq_u8(q1, q0));
    let max123 = vmaxq_u8(vmaxq_u8(max1, max2), max3);
    let mask2 = vcgeq_u8(ithresh_v, max123);
    let mask1 = needs_filter(p1, p0, q0, q1, limits.thresh);
    (
        vandq_u8(mask1, mask2),
        needs_hev(p1, p0, q0, q1, limits.hev_thresh),
    )
}

/// The 4-points filter: p1, p0, q0 and q1.
#[inline]
#[target_feature(enable = "neon")]
fn apply_filter4(
    p1: int8x16_t,
    p0: int8x16_t,
    q0: int8x16_t,
    q1: int8x16_t,
    delta0: int8x16_t,
) -> [uint8x16_t; 4] {
    let delta1 = vqaddq_s8(delta0, vdupq_n_s8(4));
    let delta2 = vqaddq_s8(delta0, vdupq_n_s8(3));
    let a1 = vshrq_n_s8::<3>(delta1);
    let a2 = vshrq_n_s8::<3>(delta2);
    let a3 = vrshrq_n_s8::<1>(a1); // a3 = (a1 + 1) >> 1
    [
        flip_sign_back(vqaddq_s8(p1, a3)), // clip(p1 + a3)
        flip_sign_back(vqaddq_s8(p0, a2)), // clip(p0 + a2)
        flip_sign_back(vqsubq_s8(q0, a1)), // clip(q0 - a1)
        flip_sign_back(vqsubq_s8(q1, a3)), // clip(q1 - a3)
    ]
}

/// The filter of inner edges, from p3 to q3 to the new p1, p0, q0 and q1.
#[inline]
#[target_feature(enable = "neon")]
fn do_filter4(v: [uint8x16_t; 8], limits: Limits) -> [uint8x16_t; 4] {
    let (mask, hev_mask) = masks(v, limits);
    let [_, _, p1, p0, q0, q1, _, _] = v;
    let p1s = flip_sign(p1);
    let p0s = flip_sign(p0);
    let q0s = flip_sign(q0);
    let q1s = flip_sign(q1);
    let simple_lf_mask = vandq_u8(mask, hev_mask);

    // The simple filter, on pixels with high edge variance.
    let delta = get_base_delta(p1s, p0s, q0s, q1s);
    let simple_lf_delta = vandq_s8(delta, vreinterpretq_s8_u8(simple_lf_mask));
    let (p0s, q0s) = apply_filter2_no_flip(p0s, q0s, simple_lf_delta);

    // The complex filter, on the others.
    let delta0 = get_base_delta0(p0s, q0s);
    // (mask & hev_mask) ^ mask = mask & !hev_mask
    let complex_lf_mask = veorq_u8(simple_lf_mask, mask);
    let complex_lf_delta = vandq_s8(delta0, vreinterpretq_s8_u8(complex_lf_mask));
    apply_filter4(p1s, p0s, q0s, q1s, complex_lf_delta)
}

/// The filter of macroblock edges, from p3 to q3 to the new p2, p1, p0, q0, q1
/// and q2.
#[inline]
#[target_feature(enable = "neon")]
fn do_filter6(v: [uint8x16_t; 8], limits: Limits) -> [uint8x16_t; 6] {
    let (mask, hev_mask) = masks(v, limits);
    let [_, p2, p1, p0, q0, q1, q2, _] = v;
    let p2s = flip_sign(p2);
    let p1s = flip_sign(p1);
    let p0s = flip_sign(p0);
    let q0s = flip_sign(q0);
    let q1s = flip_sign(q1);
    let q2s = flip_sign(q2);
    let simple_lf_mask = vandq_u8(mask, hev_mask);
    let delta0 = get_base_delta(p1s, p0s, q0s, q1s);

    // The simple filter, on pixels with high edge variance.
    let simple_lf_delta = vandq_s8(delta0, vreinterpretq_s8_u8(simple_lf_mask));
    let (p0s, q0s) = apply_filter2_no_flip(p0s, q0s, simple_lf_delta);

    // The complex filter, on the others.
    // (mask & hev_mask) ^ mask = mask & !hev_mask
    let complex_lf_mask = veorq_u8(simple_lf_mask, mask);
    let delta = vandq_s8(delta0, vreinterpretq_s8_u8(complex_lf_mask));

    // We have to compute: X = (9*a+63) >> 7, Y = (18*a+63)>>7, Z = (27*a+63) >> 7
    // Turns out, there's a common sub-expression S=9 * a - 1 that can be used
    // with the special vqrshrn_n_s16 rounding-shift-and-narrow instruction:
    //   X = (S + 64) >> 7, Y = (S + 32) >> 6, Z = (18 * a + S + 64) >> 7
    let delta_lo = vget_low_s8(delta);
    let delta_hi = vget_high_s8(delta);
    let cst9 = vdup_n_s8(9);
    let cstm1 = vdupq_n_s16(-1);
    let cst18 = vdup_n_s8(18);
    let s_lo = vmlal_s8(cstm1, cst9, delta_lo); // S = 9 * a - 1
    let s_hi = vmlal_s8(cstm1, cst9, delta_hi);
    let z_lo = vmlal_s8(s_lo, cst18, delta_lo); // S + 18 * a
    let z_hi = vmlal_s8(s_hi, cst18, delta_hi);
    let a3 = vcombine_s8(vqrshrn_n_s16::<7>(s_lo), vqrshrn_n_s16::<7>(s_hi));
    let a2 = vcombine_s8(vqrshrn_n_s16::<6>(s_lo), vqrshrn_n_s16::<6>(s_hi));
    let a1 = vcombine_s8(vqrshrn_n_s16::<7>(z_lo), vqrshrn_n_s16::<7>(z_hi));
    [
        flip_sign_back(vqaddq_s8(p2s, a3)), // clip(p2 + a3)
        flip_sign_back(vqaddq_s8(p1s, a2)), // clip(p1 + a2)
        flip_sign_back(vqaddq_s8(p0s, a1)), // clip(p0 + a1)
        flip_sign_back(vqsubq_s8(q0s, a1)), // clip(q0 - a1)
        flip_sign_back(vqsubq_s8(q1s, a2)), // clip(q1 - a2)
        flip_sign_back(vqsubq_s8(q2s, a3)), // clip(q2 - a3)
    ]
}

// on macroblock edges

#[target_feature(enable = "neon")]
unsafe fn v_filter16(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let limits = Limits {
        thresh,
        ithresh,
        hev_thresh,
    };
    let stride = stride as isize;
    // SAFETY: `LumaFilterFn` promises four rows of sixteen bytes on each side of
    // `off`. Rows -4 to 3 are read, -3 to 2 written.
    unsafe {
        let p = buf.as_mut_ptr().add(off);
        let [p2, p1, p0, q0, q1, q2] = do_filter6(load_16x8(p, stride), limits);
        store_16x2(p2, p1, p.offset(-2 * stride), stride);
        store_16x2(p0, q0, p, stride);
        store_16x2(q1, q2, p.offset(2 * stride), stride);
    }
}

#[target_feature(enable = "neon")]
unsafe fn h_filter16(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let limits = Limits {
        thresh,
        ithresh,
        hev_thresh,
    };
    let stride = stride as isize;
    // SAFETY: `LumaFilterFn` promises four bytes before `off` and sixteen rows
    // of sixteen bytes from it. Columns -4 to 3 are read, -3 to 2 written.
    unsafe {
        let p = buf.as_mut_ptr().add(off);
        let [p2, p1, p0, q0, q1, q2] = do_filter6(load_8x16(p, stride), limits);
        store_2x16(p2, p1, p.sub(2), stride);
        store_2x16(p0, q0, p, stride);
        store_2x16(q1, q2, p.add(2), stride);
    }
}

// on three inner edges

#[target_feature(enable = "neon")]
unsafe fn v_filter16i(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let limits = Limits {
        thresh,
        ithresh,
        hev_thresh,
    };
    let stride = stride as isize;
    // SAFETY: `LumaFilterFn` promises sixteen rows of sixteen bytes from
    // `off`. Rows 0 to 15 are read, 2 to 13 written.
    unsafe {
        let mut p = buf.as_mut_ptr().add(off);
        let [mut p3, mut p2, mut p1, mut p0] = load_16x4(p.offset(2 * stride), stride);
        for _ in 0..3 {
            p = p.offset(4 * stride);
            let [q0, q1, q2, q3] = load_16x4(p.offset(2 * stride), stride);
            let out = do_filter4([p3, p2, p1, p0, q0, q1, q2, q3], limits);
            store_16x4(out, p, stride);
            // What was just filtered lies before the next edge.
            [_, _, p3, p2] = out;
            p1 = q2;
            p0 = q3;
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn h_filter16i(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let limits = Limits {
        thresh,
        ithresh,
        hev_thresh,
    };
    let stride = stride as isize;
    // SAFETY: `LumaFilterFn` promises sixteen rows of sixteen bytes from
    // `off`. Columns 0 to 15 are read, 2 to 13 written.
    unsafe {
        let mut p = buf.as_mut_ptr().add(off);
        let [mut p3, mut p2, mut p1, mut p0] = load_4x16(p.add(2), stride);
        for _ in 0..3 {
            p = p.add(4);
            let [q0, q1, q2, q3] = load_4x16(p.add(2), stride);
            let out = do_filter4([p3, p2, p1, p0, q0, q1, q2, q3], limits);
            store_4x16(out, p, stride);
            // What was just filtered lies before the next edge.
            [_, _, p3, p2] = out;
            p1 = q2;
            p0 = q3;
        }
    }
}

// on the macroblock edge and the three inner ones
//
// Loading and storing single columns costs more than filtering them. The
// macroblock is transposed as a whole instead, and written in whole rows, which
// is how the filters of the horizontal edges read it next.

/// Transposes 16x16 pixels.
#[inline]
#[target_feature(enable = "neon")]
fn transpose_16x16(mut rows: [uint8x16_t; 16]) -> [uint8x16_t; 16] {
    // The numbers of a pixel's row and column are four bits each. Each pass
    // moves the first bit of the eight to the end, and four swap the numbers.
    for _ in 0..4 {
        let mut next = rows;
        for i in 0..8 {
            next[2 * i] = vzip1q_u8(rows[i], rows[i + 8]);
            next[2 * i + 1] = vzip2q_u8(rows[i], rows[i + 8]);
        }
        rows = next;
    }
    rows
}

/// Stores four columns of sixteen pixels: rows 0 to 7 from `r0`, then 8 to 15
/// from `r8`.
///
/// # Safety
///
/// Four bytes are writable in each of the eight rows from `r0` and from `r8`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_columns(columns: [uint8x16_t; 4], r0: *mut u8, r8: *mut u8, stride: isize) {
    let [c0, c1, c2, c3] = columns;
    let (even, odd) = (vzipq_u8(c0, c2), vzipq_u8(c1, c3));
    let (first, last) = (vzipq_u8(even.0, odd.0), vzipq_u8(even.1, odd.1));
    for (p, four) in [
        (r0, first.0),
        (r0.wrapping_offset(4 * stride), first.1),
        (r8, last.0),
        (r8.wrapping_offset(4 * stride), last.1),
    ] {
        let four = vreinterpretq_u32_u8(four);
        // SAFETY: rows 0 to 3 and 4 to 7 of what the caller guarantees at `r0`
        // and at `r8`.
        unsafe {
            vst1q_lane_u32::<0>(p.cast(), four);
            vst1q_lane_u32::<1>(p.offset(stride).cast(), four);
            vst1q_lane_u32::<2>(p.offset(2 * stride).cast(), four);
            vst1q_lane_u32::<3>(p.offset(3 * stride).cast(), four);
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn h_filters16(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let limits = Limits {
        thresh,
        ithresh,
        hev_thresh,
    };
    let stride = stride as isize;
    // SAFETY: `LumaFilterFn` promises four bytes before `off` and sixteen rows
    // of sixteen bytes from it. These are read and written, columns -4, 14 and 15
    // as they were.
    unsafe {
        let p = buf.as_mut_ptr().add(off);
        let mut columns = [vdupq_n_u8(0); 16];
        for (y, row) in columns.iter_mut().enumerate() {
            *row = vld1q_u8(p.offset(y as isize * stride));
        }
        columns = transpose_16x16(columns);
        let [p3, p2, p1, p0] = load_4x16(p.sub(2), stride);

        let [c0, c1, c2, c3, ..] = columns;
        let outer = Limits {
            thresh: thresh + 4,
            ..limits
        };
        let [p2, p1, p0, c0, c1, c2] = do_filter6([p3, p2, p1, p0, c0, c1, c2, c3], outer);
        [columns[0], columns[1], columns[2]] = [c0, c1, c2];
        for x in [4, 8, 12] {
            let [c0, c1, c2, c3, c4, c5, c6, c7] = *columns[x - 4..].first_chunk().unwrap();
            let out = do_filter4([c0, c1, c2, c3, c4, c5, c6, c7], limits);
            columns[x - 2..x + 2].copy_from_slice(&out);
        }

        store_columns(
            [p3, p2, p1, p0],
            p.sub(4),
            p.sub(4).offset(8 * stride),
            stride,
        );
        for (y, row) in transpose_16x16(columns).into_iter().enumerate() {
            vst1q_u8(p.offset(y as isize * stride), row);
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn h_filters8(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let limits = Limits {
        thresh,
        ithresh,
        hev_thresh,
    };
    let stride = stride as isize;
    // SAFETY: `ChromaFilterFn` promises, in each plane, four bytes before `off`
    // and eight rows of eight bytes from it. These are read and written, columns
    // -4, 6 and 7 as they were.
    unsafe {
        let u = u.as_mut_ptr().add(off);
        let v = v.as_mut_ptr().add(off);
        // Four columns before the edge and eight after it.
        let [before @ .., _, _, _, _] = load_8x8x2t(u, v, stride);
        let after = load_8x8x2t(u.add(4), v.add(4), stride);

        let [p3, p2, p1, p0] = before;
        let [c0, c1, c2, c3, c4, c5, c6, c7] = after;
        let outer = Limits {
            thresh: thresh + 4,
            ..limits
        };
        let [p2, p1, p0, c0, c1, c2] = do_filter6([p3, p2, p1, p0, c0, c1, c2, c3], outer);
        let [c2, c3, c4, c5] = do_filter4([c0, c1, c2, c3, c4, c5, c6, c7], limits);

        store_columns([p3, p2, p1, p0], u.sub(4), v.sub(4), stride);
        let rows = transpose_8x8x2([c0, c1, c2, c3, c4, c5, c6, c7]);
        for (y, row) in rows.into_iter().enumerate() {
            let delta = y as isize * stride;
            vst1_u8(u.offset(delta), vget_low_u8(row));
            vst1_u8(v.offset(delta), vget_high_u8(row));
        }
    }
}

// 8-pixels wide variant, for chroma filtering

#[target_feature(enable = "neon")]
unsafe fn v_filter8(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let limits = Limits {
        thresh,
        ithresh,
        hev_thresh,
    };
    let stride = stride as isize;
    // SAFETY: `ChromaFilterFn` promises, in each plane, four rows before `off`
    // and eight rows of eight bytes from it. Rows -4 to 3 are read, -3 to 2
    // written.
    unsafe {
        let u = u.as_mut_ptr().add(off);
        let v = v.as_mut_ptr().add(off);
        let [p2, p1, p0, q0, q1, q2] = do_filter6(load_8x8x2(u, v, stride), limits);
        let two = 2 * stride;
        store_8x2x2(p2, p1, u.offset(-two), v.offset(-two), stride);
        store_8x2x2(p0, q0, u, v, stride);
        store_8x2x2(q1, q2, u.offset(two), v.offset(two), stride);
    }
}

#[target_feature(enable = "neon")]
unsafe fn v_filter8i(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let limits = Limits {
        thresh,
        ithresh,
        hev_thresh,
    };
    let stride = stride as isize;
    // SAFETY: `ChromaFilterFn` promises eight rows of eight bytes from `off`
    // in each plane. Rows 0 to 7 are read, 2 to 5 written.
    unsafe {
        let u = u.as_mut_ptr().add(off).offset(4 * stride);
        let v = v.as_mut_ptr().add(off).offset(4 * stride);
        let [p1, p0, q0, q1] = do_filter4(load_8x8x2(u, v, stride), limits);
        store_8x2x2(p1, p0, u.offset(-stride), v.offset(-stride), stride);
        store_8x2x2(q0, q1, u.offset(stride), v.offset(stride), stride);
    }
}

#[target_feature(enable = "neon")]
unsafe fn h_filter8(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let limits = Limits {
        thresh,
        ithresh,
        hev_thresh,
    };
    let stride = stride as isize;
    // SAFETY: `ChromaFilterFn` promises, in each plane, four bytes before
    // `off` and eight rows of eight bytes from it. Columns -4 to 3 are read,
    // -3 to 2 written.
    unsafe {
        let u = u.as_mut_ptr().add(off);
        let v = v.as_mut_ptr().add(off);
        let [p2, p1, p0, q0, q1, q2] = do_filter6(load_8x8x2t(u, v, stride), limits);
        store_6x8(
            uint8x8x3_t(vget_low_u8(p2), vget_low_u8(p1), vget_low_u8(p0)),
            uint8x8x3_t(vget_low_u8(q0), vget_low_u8(q1), vget_low_u8(q2)),
            u,
            stride,
        );
        store_6x8(
            uint8x8x3_t(vget_high_u8(p2), vget_high_u8(p1), vget_high_u8(p0)),
            uint8x8x3_t(vget_high_u8(q0), vget_high_u8(q1), vget_high_u8(q2)),
            v,
            stride,
        );
    }
}

#[target_feature(enable = "neon")]
unsafe fn h_filter8i(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let limits = Limits {
        thresh,
        ithresh,
        hev_thresh,
    };
    let stride = stride as isize;
    // SAFETY: `ChromaFilterFn` promises eight rows of eight bytes from `off`
    // in each plane. Columns 0 to 7 are read, 2 to 5 written.
    unsafe {
        let u = u.as_mut_ptr().add(off + 4);
        let v = v.as_mut_ptr().add(off + 4);
        let [p1, p0, q0, q1] = do_filter4(load_8x8x2t(u, v, stride), limits);
        store_4x8(
            uint8x8x4_t(
                vget_low_u8(p1),
                vget_low_u8(p0),
                vget_low_u8(q0),
                vget_low_u8(q1),
            ),
            u.sub(2),
            stride,
        );
        store_4x8(
            uint8x8x4_t(
                vget_high_u8(p1),
                vget_high_u8(p0),
                vget_high_u8(q0),
                vget_high_u8(q1),
            ),
            v.sub(2),
            stride,
        );
    }
}

//------------------------------------------------------------------------------
// Inverse transforms (Paragraph 14.4)

// Technically these are unsigned but vqdmulh is only available in signed.
// vqdmulh returns high half (effectively >> 16) but also doubles the value,
// changing the >> 16 to >> 15 and requiring an additional >> 1.
// We use this to our advantage with C2. The canonical value is 35468.
// However, the high bit is set so treating it as signed will give incorrect
// results. We avoid this by down shifting by 1 here to clear the highest bit.
// Combined with the doubling effect of vqdmulh we get >> 16.
// This can not be applied to C1 because the lowest bit is set. Down shifting
// the constant would reduce precision.
const C1: i16 = 20091;
const C2: i16 = (35468 / 2) as i16;

/// One pass of the transform over the four rows held in two registers.
/// Exact within [`MAX_COEFF_16`](super::MAX_COEFF_16); beyond it the sums
/// saturate.
#[inline]
#[target_feature(enable = "neon")]
fn transform_pass(rows: int16x8x2_t) -> int16x8x2_t {
    let int16x8x2_t(row01, row23) = rows;
    // {rows} = in0 | in4
    //          in8 | in12
    // B1 = in4 | in12
    let b1 = vcombine_s16(vget_high_s16(row01), vget_high_s16(row23));
    // C0 = C1 * in4 | C1 * in12
    // C1 = C2 * in4 | C2 * in12
    let c0 = vsraq_n_s16::<1>(b1, vqdmulhq_n_s16(b1, C1));
    let c1 = vqdmulhq_n_s16(b1, C2);
    let a = vqadd_s16(vget_low_s16(row01), vget_low_s16(row23)); // in0 + in8
    let b = vqsub_s16(vget_low_s16(row01), vget_low_s16(row23)); // in0 - in8
    // c = C2 * in4 - C1 * in12
    // d = C1 * in4 + C2 * in12
    let c = vqsub_s16(vget_low_s16(c1), vget_high_s16(c0));
    let d = vqadd_s16(vget_low_s16(c0), vget_high_s16(c1));
    let d0 = vcombine_s16(a, b); // D0 = a | b
    let d1 = vcombine_s16(d, c); // D1 = d | c
    let e0 = vqaddq_s16(d0, d1); // a+d | b+c
    let e_tmp = vqsubq_s16(d0, d1); // a-d | b-c
    let e1 = vcombine_s16(vget_high_s16(e_tmp), vget_low_s16(e_tmp));
    // Transpose.
    let tmp0 = vzipq_s16(e0, e1);
    vzipq_s16(tmp0.0, tmp0.1)
}

/// # Safety
///
/// Four bytes are readable and writable in each of four rows, `BPS` apart,
/// from `dst`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn transform_block(coeffs: &[i16; 16], dst: *mut u8) {
    // SAFETY: `coeffs` holds the sixteen values loaded; the caller guarantees
    // the block at `dst`.
    unsafe {
        let rows = int16x8x2_t(
            vld1q_s16(coeffs.as_ptr()),
            vld1q_s16(coeffs.as_ptr().add(8)),
        );
        let int16x8x2_t(row01, row23) = transform_pass(transform_pass(rows));
        add_4x4(row01, row23, dst);
    }
}

#[target_feature(enable = "neon")]
unsafe fn transform_one(coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
    // SAFETY: `TransformFn` promises the four rows of four bytes at `off`.
    unsafe { transform_block(coeffs, dst.as_mut_ptr().add(off)) }
}

#[target_feature(enable = "neon")]
unsafe fn transform_two(coeffs: &[i16; 32], dst: &mut [u8], off: usize) {
    let (blocks, _) = coeffs.as_chunks::<16>();
    // SAFETY: `TransformTwoFn` promises four rows of eight bytes at `off`.
    unsafe {
        let dst = dst.as_mut_ptr().add(off);
        transform_block(&blocks[0], dst);
        transform_block(&blocks[1], dst.add(4));
    }
}

#[target_feature(enable = "neon")]
unsafe fn transform_dc(coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
    let dc = vdupq_n_s16(coeffs[0]);
    // SAFETY: `TransformFn` promises the four rows of four bytes at `off`.
    unsafe { add_4x4(dc, dc, dst.as_mut_ptr().add(off)) }
}

/// The transform when only coefficients 0, 1 and 4 are non-zero. Equal to the
/// portable one for every coefficient: the sums have 32 bits, and one that
/// saturates when narrowed is far outside a pixel's range either way.
#[target_feature(enable = "neon")]
unsafe fn transform_ac3(coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
    // Without the rounder, which `add_4x4` adds.
    let a = i32::from(coeffs[0]);
    let c4 = transform_ac3_mul2(i32::from(coeffs[4]));
    let d4 = transform_ac3_mul1(i32::from(coeffs[4]));
    let c1 = transform_ac3_mul2(i32::from(coeffs[1]));
    let d1 = transform_ac3_mul1(i32::from(coeffs[1]));
    let cd = [d1, c1, -c1, -d1];
    // SAFETY: `cd` is the four values loaded.
    let cd = unsafe { vld1q_s32(cd.as_ptr()) };
    let row = |dc: i32| vqmovn_s32(vaddq_s32(vdupq_n_s32(dc), cd));
    let m0_m1 = vcombine_s16(row(a + d4), row(a + c4));
    let m2_m3 = vcombine_s16(row(a - c4), row(a - d4));
    // SAFETY: `TransformFn` promises the four rows of four bytes at `off`.
    unsafe { add_4x4(m0_m1, m2_m3, dst.as_mut_ptr().add(off)) }
}

//------------------------------------------------------------------------------

#[inline]
#[target_feature(enable = "neon")]
fn transpose_4x4(rows: [int32x4_t; 4]) -> [int32x4_t; 4] {
    let [row0, row1, row2, row3] = rows;
    let row02l = vcombine_s32(vget_low_s32(row0), vget_low_s32(row2));
    let row02h = vcombine_s32(vget_high_s32(row0), vget_high_s32(row2));
    let row13l = vcombine_s32(vget_low_s32(row1), vget_low_s32(row3));
    let row13h = vcombine_s32(vget_high_s32(row1), vget_high_s32(row3));
    let out01 = vtrnq_s32(row02l, row13l);
    let out23 = vtrnq_s32(row02h, row13h);
    [out01.0, out01.1, out23.0, out23.1]
}

#[target_feature(enable = "neon")]
unsafe fn transform_wht(coeffs: &[i16; 16], out: &mut [i16; 256]) {
    let p = coeffs.as_ptr();
    // SAFETY: four times four of the sixteen coefficients are loaded.
    let (in00_03, in04_07, in08_11, in12_15) = unsafe {
        (
            vld1_s16(p),
            vld1_s16(p.add(4)),
            vld1_s16(p.add(8)),
            vld1_s16(p.add(12)),
        )
    };
    let a0 = vaddl_s16(in00_03, in12_15); // in[0..3] + in[12..15]
    let a1 = vaddl_s16(in04_07, in08_11); // in[4..7] + in[8..11]
    let a2 = vsubl_s16(in04_07, in08_11); // in[4..7] - in[8..11]
    let a3 = vsubl_s16(in00_03, in12_15); // in[0..3] - in[12..15]
    // Arrange the temporary results column-wise.
    let [tmp0, tmp1, tmp2, tmp3] = transpose_4x4([
        vaddq_s32(a0, a1),
        vaddq_s32(a3, a2),
        vsubq_s32(a0, a1),
        vsubq_s32(a3, a2),
    ]);

    let dc = vaddq_s32(tmp0, vdupq_n_s32(3)); // add rounder
    let a0 = vaddq_s32(dc, tmp3);
    let a1 = vaddq_s32(tmp1, tmp2);
    let a2 = vsubq_s32(tmp1, tmp2);
    let a3 = vsubq_s32(dc, tmp3);
    // Right shift the results by 3, and keep the low half as the portable
    // version does.
    let rows = [
        vshrn_n_s32::<3>(vaddq_s32(a0, a1)),
        vshrn_n_s32::<3>(vaddq_s32(a3, a2)),
        vshrn_n_s32::<3>(vsubq_s32(a0, a1)),
        vshrn_n_s32::<3>(vsubq_s32(a3, a2)),
    ];
    for (i, row) in rows.into_iter().enumerate() {
        out[16 * i] = vget_lane_s16::<0>(row);
        out[16 * i + 64] = vget_lane_s16::<1>(row);
        out[16 * i + 128] = vget_lane_s16::<2>(row);
        out[16 * i + 192] = vget_lane_s16::<3>(row);
    }
}

//------------------------------------------------------------------------------
// Intra predictions. `dst` is the block's first pixel in all of them, and
// `PredictFn` promises the row above, the column to the left, and as many rows
// as the block has, less one, plus eight bytes or the block's width.

/// The pixel left of row `y`, in every lane.
///
/// # Safety
///
/// The byte before row `y` of `dst` is readable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn dup_left(dst: *const u8, y: usize) -> uint8x8_t {
    // SAFETY: the caller guarantees the byte.
    unsafe { vld1_dup_u8(dst.add(y * BPS).sub(1)) }
}

/// The sum of the pixels left of rows `y` to `y + 7`, in the first lane.
///
/// # Safety
///
/// Eight bytes are readable from one before each of those rows of `dst`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn sum_left8(dst: *const u8, y: usize) -> uint16x8_t {
    let mut sum = vdupq_n_u16(0);
    for y in (y..y + 8).step_by(2) {
        // SAFETY: the caller guarantees the eight bytes of each row.
        let pair = unsafe {
            vaddl_u8(
                vld1_u8(dst.add(y * BPS).sub(1)),
                vld1_u8(dst.add((y + 1) * BPS).sub(1)),
            )
        };
        sum = vaddq_u16(sum, pair);
    }
    sum
}

// 4x4

#[target_feature(enable = "neon")]
unsafe fn dc4(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above and, for each row, the byte
    // before it and seven more.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let a = vld1_u8(dst.sub(BPS)); // top row
        let p0 = vpaddl_u8(a); // cascading summation of the top
        let p1 = vpadd_u16(p0, p0);
        let l0 = vld1_u8(dst.sub(1));
        let l1 = vld1_u8(dst.add(BPS - 1));
        let l2 = vld1_u8(dst.add(2 * BPS - 1));
        let l3 = vld1_u8(dst.add(3 * BPS - 1));
        let s01 = vaddq_u16(vaddl_u8(l0, l1), vaddl_u8(l2, l3));
        let sum = vaddq_u16(s01, vcombine_u16(p1, p1));
        let dc = vdup_lane_u8::<0>(vrshrn_n_u16::<3>(sum)); // (sum + 4) >> 3
        for y in 0..4 {
            store_4(dst.add(y * BPS), dc);
        }
    }
}

/// TrueMotion (4x4 + 8x8).
///
/// # Safety
///
/// As [`super::PredictFn`], for a block of `SIZE` rows, 4 or 8, at `dst`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn true_motion<const SIZE: usize>(dst: *mut u8) {
    // SAFETY: the caller guarantees the row above with the byte before it, the
    // byte before each row, and `SIZE` bytes in each row.
    unsafe {
        let tl = vld1_dup_u8(dst.sub(BPS + 1)); // top-left pixel 'A[-1]'
        let t = vld1_u8(dst.sub(BPS)); // top row 'A[0..3]'
        let d = vsubl_u8(t, tl); // A[c] - A[-1]
        for y in 0..SIZE {
            // L[r] + A[c] - A[-1]
            let r = vreinterpretq_s16_u16(vaddw_u8(d, dup_left(dst, y)));
            let row = vqmovun_s16(r);
            if SIZE == 4 {
                store_4(dst.add(y * BPS), row);
            } else {
                vst1_u8(dst.add(y * BPS), row);
            }
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn tm4(buf: &mut [u8], off: usize) {
    // SAFETY: the promise of `PredictFn` for four rows.
    unsafe { true_motion::<4>(buf.as_mut_ptr().add(off)) }
}

#[target_feature(enable = "neon")]
unsafe fn ve4(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above and the byte before it, and
    // four bytes in each row.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let abcdefgh = vld1_u8(dst.sub(BPS + 1)); // top row
        let a0 = vreinterpret_u64_u8(abcdefgh);
        let bcdefgh0 = vreinterpret_u8_u64(vshr_n_u64::<8>(a0));
        let cdefgh00 = vreinterpret_u8_u64(vshr_n_u64::<16>(a0));
        let b = vhadd_u8(abcdefgh, cdefgh00);
        let avg = vrhadd_u8(b, bcdefgh0);
        for y in 0..4 {
            store_4(dst.add(y * BPS), avg);
        }
    }
}

/// Down-right.
#[target_feature(enable = "neon")]
unsafe fn rd4(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above and the byte before it, the
    // byte before each row, and four bytes in each row.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let xabcd_u8 = vld1_u8(dst.sub(BPS + 1));
        let xabc_high = vshl_n_u64::<32>(vreinterpret_u64_u8(xabcd_u8));
        let i = u64::from(dst.sub(1).read());
        let j = u64::from(dst.add(BPS - 1).read());
        let k = u64::from(dst.add(2 * BPS - 1).read());
        let l = u64::from(dst.add(3 * BPS - 1).read());
        let lkji = vcreate_u64(l | (k << 8) | (j << 16) | (i << 24));
        let lkjixabc = vorr_u64(lkji, xabc_high);
        let kjixabc = vreinterpret_u8_u64(vshr_n_u64::<8>(lkjixabc));
        let jixabc = vreinterpret_u8_u64(vshr_n_u64::<16>(lkjixabc));
        let d = vget_lane_u8::<4>(xabcd_u8);
        let jixabcd = vset_lane_u8::<6>(d, jixabc);
        let avg1 = vhadd_u8(jixabcd, vreinterpret_u8_u64(lkjixabc));
        let avg2 = vrhadd_u8(avg1, kjixabc);
        let avg2_u64 = vreinterpret_u64_u8(avg2);
        store_4(dst.add(3 * BPS), avg2);
        store_4(
            dst.add(2 * BPS),
            vreinterpret_u8_u64(vshr_n_u64::<8>(avg2_u64)),
        );
        store_4(
            dst.add(BPS),
            vreinterpret_u8_u64(vshr_n_u64::<16>(avg2_u64)),
        );
        store_4(dst, vreinterpret_u8_u64(vshr_n_u64::<24>(avg2_u64)));
    }
}

/// Down-left.
#[target_feature(enable = "neon")]
unsafe fn ld4(buf: &mut [u8], off: usize) {
    // SAFETY: the row above holds more than the ten bytes read from it, and
    // `PredictFn` promises four bytes in each row.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let abcdefgh = vld1_u8(dst.sub(BPS));
        let bcdefgh0 = vld1_u8(dst.sub(BPS - 1));
        let cdefgh00 = vld1_u8(dst.sub(BPS - 2));
        let cdefghh0 = vset_lane_u8::<6>(dst.sub(BPS - 7).read(), cdefgh00);
        let avg1 = vhadd_u8(abcdefgh, cdefghh0);
        let avg2 = vrhadd_u8(avg1, bcdefgh0);
        let avg2_u64 = vreinterpret_u64_u8(avg2);
        store_4(dst, avg2);
        store_4(dst.add(BPS), vreinterpret_u8_u64(vshr_n_u64::<8>(avg2_u64)));
        store_4(
            dst.add(2 * BPS),
            vreinterpret_u8_u64(vshr_n_u64::<16>(avg2_u64)),
        );
        store_4(
            dst.add(3 * BPS),
            vreinterpret_u8_u64(vshr_n_u64::<24>(avg2_u64)),
        );
    }
}

//------------------------------------------------------------------------------
// Chroma

#[target_feature(enable = "neon")]
unsafe fn ve8uv(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above and eight bytes in each row.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let top = vld1_u8(dst.sub(BPS));
        for y in 0..8 {
            vst1_u8(dst.add(y * BPS), top);
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn he8uv(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the byte before each row and eight bytes in
    // it.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        for y in 0..8 {
            vst1_u8(dst.add(y * BPS), dup_left(dst, y));
        }
    }
}

/// # Safety
///
/// As [`super::PredictFn`], for a block of eight rows at `dst`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn dc8<const TOP: bool, const LEFT: bool>(dst: *mut u8) {
    // SAFETY: the caller guarantees the row above and, for each row, the byte
    // before it and eight more.
    unsafe {
        let mut sum = vdupq_n_u16(0);
        if TOP {
            sum = vdupq_n_u16(vaddlv_u8(vld1_u8(dst.sub(BPS))));
        }
        if LEFT {
            sum = vaddq_u16(sum, sum_left8(dst, 0));
        }
        let dc0 = match (TOP, LEFT) {
            (true, true) => vrshrn_n_u16::<4>(sum),
            (true, false) | (false, true) => vrshrn_n_u16::<3>(sum),
            (false, false) => vdup_n_u8(0x80),
        };
        let dc = vdup_lane_u8::<0>(dc0);
        for y in 0..8 {
            vst1_u8(dst.add(y * BPS), dc);
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn dc8uv(buf: &mut [u8], off: usize) {
    // SAFETY: the promise of `PredictFn` for eight rows.
    unsafe { dc8::<true, true>(buf.as_mut_ptr().add(off)) }
}

#[target_feature(enable = "neon")]
unsafe fn dc8uv_no_top(buf: &mut [u8], off: usize) {
    // SAFETY: the promise of `PredictFn` for eight rows.
    unsafe { dc8::<false, true>(buf.as_mut_ptr().add(off)) }
}

#[target_feature(enable = "neon")]
unsafe fn dc8uv_no_left(buf: &mut [u8], off: usize) {
    // SAFETY: the promise of `PredictFn` for eight rows.
    unsafe { dc8::<true, false>(buf.as_mut_ptr().add(off)) }
}

#[target_feature(enable = "neon")]
unsafe fn dc8uv_no_top_left(buf: &mut [u8], off: usize) {
    // SAFETY: the promise of `PredictFn` for eight rows.
    unsafe { dc8::<false, false>(buf.as_mut_ptr().add(off)) }
}

#[target_feature(enable = "neon")]
unsafe fn tm8uv(buf: &mut [u8], off: usize) {
    // SAFETY: the promise of `PredictFn` for eight rows.
    unsafe { true_motion::<8>(buf.as_mut_ptr().add(off)) }
}

//------------------------------------------------------------------------------
// 16x16

#[target_feature(enable = "neon")]
unsafe fn ve16(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above and sixteen bytes in each
    // row.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let top = vld1q_u8(dst.sub(BPS));
        for y in 0..16 {
            vst1q_u8(dst.add(y * BPS), top);
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn he16(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the byte before each row and sixteen bytes
    // in it.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        for y in 0..16 {
            let row = dst.add(y * BPS);
            vst1q_u8(row, vld1q_dup_u8(row.sub(1)));
        }
    }
}

/// # Safety
///
/// As [`super::PredictFn`], for a block of sixteen rows at `dst`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn dc16<const TOP: bool, const LEFT: bool>(dst: *mut u8) {
    // SAFETY: the caller guarantees the row above and, for each row, the byte
    // before it and sixteen more.
    unsafe {
        let mut sum = vdupq_n_u16(0);
        if TOP {
            sum = vdupq_n_u16(vaddlvq_u8(vld1q_u8(dst.sub(BPS))));
        }
        if LEFT {
            sum = vaddq_u16(sum, vaddq_u16(sum_left8(dst, 0), sum_left8(dst, 8)));
        }
        let dc0 = match (TOP, LEFT) {
            (true, true) => vrshrn_n_u16::<5>(sum),
            (true, false) | (false, true) => vrshrn_n_u16::<4>(sum),
            (false, false) => vdup_n_u8(0x80),
        };
        let dc = vdupq_lane_u8::<0>(dc0);
        for y in 0..16 {
            vst1q_u8(dst.add(y * BPS), dc);
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn dc16_top_left(buf: &mut [u8], off: usize) {
    // SAFETY: the promise of `PredictFn` for sixteen rows.
    unsafe { dc16::<true, true>(buf.as_mut_ptr().add(off)) }
}

#[target_feature(enable = "neon")]
unsafe fn dc16_no_top(buf: &mut [u8], off: usize) {
    // SAFETY: the promise of `PredictFn` for sixteen rows.
    unsafe { dc16::<false, true>(buf.as_mut_ptr().add(off)) }
}

#[target_feature(enable = "neon")]
unsafe fn dc16_no_left(buf: &mut [u8], off: usize) {
    // SAFETY: the promise of `PredictFn` for sixteen rows.
    unsafe { dc16::<true, false>(buf.as_mut_ptr().add(off)) }
}

#[target_feature(enable = "neon")]
unsafe fn dc16_no_top_left(buf: &mut [u8], off: usize) {
    // SAFETY: the promise of `PredictFn` for sixteen rows.
    unsafe { dc16::<false, false>(buf.as_mut_ptr().add(off)) }
}

#[target_feature(enable = "neon")]
unsafe fn tm16(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above and the byte before it, the
    // byte before each row, and sixteen bytes in each row.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let tl = vld1_dup_u8(dst.sub(BPS + 1)); // top-left pixel 'A[-1]'
        let t = vld1q_u8(dst.sub(BPS)); // top row 'A[0..15]'
        // A[c] - A[-1]
        let d_lo = vsubl_u8(vget_low_u8(t), tl);
        let d_hi = vsubl_u8(vget_high_u8(t), tl);
        for y in 0..16 {
            // L[r] + A[c] - A[-1]
            let l = dup_left(dst, y);
            let r_lo = vreinterpretq_s16_u16(vaddw_u8(d_lo, l));
            let r_hi = vreinterpretq_s16_u16(vaddw_u8(d_hi, l));
            // Saturate and store the result.
            vst1q_u8(
                dst.add(y * BPS),
                vcombine_u8(vqmovun_s16(r_lo), vqmovun_s16(r_hi)),
            );
        }
    }
}
