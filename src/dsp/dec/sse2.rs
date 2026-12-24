// Ported from libwebp 1.6.0 (4fa2191): src/dsp/dec_sse2.c,
// src/dsp/common_sse2.h
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; pixels move through
// functions by value instead of through macros and pointers; the transform of
// three coefficients carries 32 bits; the transform of one, that of the
// second-order block, `dc4`, `he8uv` and the filters of all vertical edges in
// one are new; what `avx2.rs` compiles again is always inlined.

//! The lossy decoder's kernels for x86 SSE2.
//!
//! The full transform works on 16-bit values and wraps where the portable one
//! carries 32 bits. The two agree for coefficients within
//! [`MAX_COEFF_16`](super::MAX_COEFF_16), and [`DecDsp`] gives it no others.
//!
//! What is `inline(always)` here has no instruction set of its own, so that it gets
//! that of `avx2.rs` there. With one, the compiler would be free to compile it once
//! and make the AVX2 kernel a jump to that. So are the larger functions the kernels
//! are made of; the small ones cost less than a call and are always inlined.

use crate::dsp::sse::*;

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
    dsp.h_filter16 = h_filter16;
    dsp.v_filter8 = v_filter8;
    dsp.h_filter8 = h_filter8;
    dsp.v_filter16i = v_filter16i;
    dsp.h_filter16i = h_filter16i;
    dsp.v_filter8i = v_filter8i;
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
    dsp.pred_luma4[5] = vr4;
    dsp.pred_luma4[6] = ld4;
    dsp.pred_luma4[7] = vl4;

    dsp.pred_luma16 = [
        dc16,
        tm16,
        ve16,
        he16,
        dc16_no_top,
        dc16_no_left,
        dc16_no_top_left,
    ];
    dsp.pred_chroma8[0] = dc8uv;
    dsp.pred_chroma8[1] = tm8uv;
    dsp.pred_chroma8[2] = ve8uv;
    dsp.pred_chroma8[3] = he8uv;
    dsp.pred_chroma8[4] = dc8uv_no_top;
    dsp.pred_chroma8[5] = dc8uv_no_left;
    dsp.pred_chroma8[6] = dc8uv_no_top_left;
}

/// `0x80` in every byte: what turns unsigned bytes into signed ones and back.
const SIGN_BIT: i8 = -0x80;

/// Reads four bytes.
///
/// # Safety
///
/// Four bytes are readable at `p`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn load_4(p: *const u8) -> __m128i {
    // SAFETY: the caller guarantees four readable bytes; the read is
    // unaligned.
    _mm_cvtsi32_si128(unsafe { p.cast::<i32>().read_unaligned() })
}

/// Writes the first four bytes of `v`.
///
/// # Safety
///
/// Four bytes are writable at `p`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn store_4(p: *mut u8, v: __m128i) {
    // SAFETY: the caller guarantees four writable bytes; the write is
    // unaligned.
    unsafe { p.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(v)) }
}

//------------------------------------------------------------------------------
// Transforms (Paragraph 14.4)

/// Transposes two 4x4 matrices of 16-bit values, side by side.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn transpose_2_4x4_16b(rows: [__m128i; 4]) -> [__m128i; 4] {
    let [in0, in1, in2, in3] = rows;
    // a00 a01 a02 a03   b00 b01 b02 b03
    // a10 a11 a12 a13   b10 b11 b12 b13
    // a20 a21 a22 a23   b20 b21 b22 b23
    // a30 a31 a32 a33   b30 b31 b32 b33
    let transpose0_0 = _mm_unpacklo_epi16(in0, in1);
    let transpose0_1 = _mm_unpacklo_epi16(in2, in3);
    let transpose0_2 = _mm_unpackhi_epi16(in0, in1);
    let transpose0_3 = _mm_unpackhi_epi16(in2, in3);
    let transpose1_0 = _mm_unpacklo_epi32(transpose0_0, transpose0_1);
    let transpose1_1 = _mm_unpacklo_epi32(transpose0_2, transpose0_3);
    let transpose1_2 = _mm_unpackhi_epi32(transpose0_0, transpose0_1);
    let transpose1_3 = _mm_unpackhi_epi32(transpose0_2, transpose0_3);
    [
        _mm_unpacklo_epi64(transpose1_0, transpose1_1),
        _mm_unpackhi_epi64(transpose1_0, transpose1_1),
        _mm_unpacklo_epi64(transpose1_2, transpose1_3),
        _mm_unpackhi_epi64(transpose1_2, transpose1_3),
    ]
}

/// One pass of the transform, without the transpose.
///
/// This uses 16-bit fixed point versions of two multiply constants:
///    K1 = sqrt(2) * cos (pi/8) ~= 85627 / 2^16
///    K2 = sqrt(2) * sin (pi/8) ~= 35468 / 2^16
///
/// To be able to use signed 16-bit integers, we use the following trick to
/// have constants within range:
/// - Associated constants are obtained by subtracting the 16-bit fixed point
///   version of one: k = K - (1 << 16), so k1 = 20091 and k2 = -30068.
/// - The multiplication of a variable by a constant becomes the sum of the
///   variable and the multiplication of that variable by the associated
///   constant: (x * K) >> 16 = ((x * k) >> 16) + x
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn transform_pass(rows: [__m128i; 4]) -> [__m128i; 4] {
    let [in0, in1, in2, in3] = rows;
    let k1 = _mm_set1_epi16(20091);
    let k2 = _mm_set1_epi16(-30068);
    let a = _mm_add_epi16(in0, in2);
    let b = _mm_sub_epi16(in0, in2);
    // c = MUL(in1, K2) - MUL(in3, K1) = MUL(in1, k2) - MUL(in3, k1) + in1 - in3
    let c1 = _mm_mulhi_epi16(in1, k2);
    let c2 = _mm_mulhi_epi16(in3, k1);
    let c3 = _mm_sub_epi16(in1, in3);
    let c4 = _mm_sub_epi16(c1, c2);
    let c = _mm_add_epi16(c3, c4);
    // d = MUL(in1, K1) + MUL(in3, K2) = MUL(in1, k1) + MUL(in3, k2) + in1 + in3
    let d1 = _mm_mulhi_epi16(in1, k1);
    let d2 = _mm_mulhi_epi16(in3, k2);
    let d3 = _mm_add_epi16(in1, in3);
    let d4 = _mm_add_epi16(d1, d2);
    let d = _mm_add_epi16(d3, d4);
    [
        _mm_add_epi16(a, d),
        _mm_add_epi16(b, c),
        _mm_sub_epi16(b, c),
        _mm_sub_epi16(a, d),
    ]
}

/// Both passes, giving the rows to add to the prediction.
#[inline(always)]
unsafe fn transform(coeffs: [__m128i; 4]) -> [__m128i; 4] {
    // SAFETY: the caller has SSE2.
    unsafe {
        let [t0, t1, t2, t3] = transpose_2_4x4_16b(transform_pass(coeffs));
        let dc = _mm_add_epi16(t0, _mm_set1_epi16(4));
        let [t0, t1, t2, t3] = transform_pass([dc, t1, t2, t3]);
        transpose_2_4x4_16b([
            _mm_srai_epi16::<3>(t0),
            _mm_srai_epi16::<3>(t1),
            _mm_srai_epi16::<3>(t2),
            _mm_srai_epi16::<3>(t3),
        ])
    }
}

/// Adds a row of the transform to pixels.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn add_row(pixels: __m128i, row: __m128i) -> __m128i {
    let sum = _mm_add_epi16(_mm_unpacklo_epi8(pixels, _mm_setzero_si128()), row);
    _mm_packus_epi16(sum, sum)
}

#[inline(always)]
pub(super) unsafe fn transform_one(coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
    let p = coeffs.as_ptr();
    // SAFETY: four times four of the sixteen coefficients are loaded, and
    // `TransformFn` promises the four rows of four bytes at `off`.
    unsafe {
        let rows = transform([
            _mm_loadl_epi64(p.cast()),
            _mm_loadl_epi64(p.add(4).cast()),
            _mm_loadl_epi64(p.add(8).cast()),
            _mm_loadl_epi64(p.add(12).cast()),
        ]);
        let dst = dst.as_mut_ptr().add(off);
        for (y, row) in rows.into_iter().enumerate() {
            let dst = dst.add(y * BPS);
            store_4(dst, add_row(load_4(dst), row));
        }
    }
}

#[inline(always)]
pub(super) unsafe fn transform_two(coeffs: &[i16; 32], dst: &mut [u8], off: usize) {
    let p = coeffs.as_ptr();
    // SAFETY: row `y` loads coefficients `4 * y` to `4 * y + 3` and as many
    // from 16 on, all below 32, and `TransformTwoFn` promises four rows of
    // eight bytes at `off`.
    unsafe {
        let mut input = [_mm_setzero_si128(); 4];
        for (y, row) in input.iter_mut().enumerate() {
            *row = _mm_unpacklo_epi64(
                _mm_loadl_epi64(p.add(4 * y).cast()),
                _mm_loadl_epi64(p.add(16 + 4 * y).cast()),
            );
        }
        let rows = transform(input);
        let dst = dst.as_mut_ptr().add(off);
        for (y, row) in rows.into_iter().enumerate() {
            let dst = dst.add(y * BPS);
            _mm_storel_epi64(dst.cast(), add_row(_mm_loadl_epi64(dst.cast()), row));
        }
    }
}

/// The sixteen pixels of a 4x4 block.
///
/// # Safety
///
/// Four bytes are readable in each of four rows, `BPS` apart, from `dst`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn load_block(dst: *const u8) -> __m128i {
    // SAFETY: the caller guarantees rows 0 to 3.
    unsafe {
        let rows01 = _mm_unpacklo_epi32(load_4(dst), load_4(dst.add(BPS)));
        let rows23 = _mm_unpacklo_epi32(load_4(dst.add(2 * BPS)), load_4(dst.add(3 * BPS)));
        _mm_unpacklo_epi64(rows01, rows23)
    }
}

/// The transform when only coefficients 0, 1 and 4 are non-zero. Equal to the
/// portable one for every coefficient.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn transform_ac3(coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
    let a = i32::from(coeffs[0]) + 4;
    let c4 = transform_ac3_mul2(i32::from(coeffs[4]));
    let d4 = transform_ac3_mul1(i32::from(coeffs[4]));
    let c1 = transform_ac3_mul2(i32::from(coeffs[1]));
    let d1 = transform_ac3_mul1(i32::from(coeffs[1]));
    let cd = _mm_setr_epi32(d1, c1, -c1, -d1);
    let row = |dc: i32| _mm_srai_epi32::<3>(_mm_add_epi32(_mm_set1_epi32(dc), cd));
    let rows01 = _mm_packs_epi32(row(a + d4), row(a + c4));
    let rows23 = _mm_packs_epi32(row(a - c4), row(a - d4));
    let zero = _mm_setzero_si128();
    // SAFETY: `TransformFn` promises the four rows of four bytes at `off`.
    unsafe {
        let dst = dst.as_mut_ptr().add(off);
        let pixels = load_block(dst);
        let rows01 = _mm_adds_epi16(_mm_unpacklo_epi8(pixels, zero), rows01);
        let rows23 = _mm_adds_epi16(_mm_unpackhi_epi8(pixels, zero), rows23);
        store_4x4(_mm_packus_epi16(rows01, rows23), dst, BPS as isize);
    }
}

/// The transform when only the first coefficient is non-zero.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn transform_dc(coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
    // Within 4096, so that it has an opposite.
    let dc = _mm_set1_epi16(((i32::from(coeffs[0]) + 4) >> 3) as i16);
    let zero = _mm_setzero_si128();
    // What to add and what to subtract. One of them is zero.
    let more = _mm_packus_epi16(dc, dc);
    let less = _mm_sub_epi16(zero, dc);
    let less = _mm_packus_epi16(less, less);
    // SAFETY: `TransformFn` promises the four rows of four bytes at `off`.
    unsafe {
        let dst = dst.as_mut_ptr().add(off);
        let pixels = _mm_subs_epu8(_mm_adds_epu8(load_block(dst), more), less);
        store_4x4(pixels, dst, BPS as isize);
    }
}

/// Spreads the second-order luma block over the first coefficient of the
/// sixteen luma blocks. With sums of 32 bits, of which the low half is kept, as
/// in the portable version.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn transform_wht(coeffs: &[i16; 16], out: &mut [i16; 256]) {
    // One pass over four columns, without the last sums' order.
    let pass = |[v0, v1, v2, v3]: [__m128i; 4]| {
        let a0 = _mm_add_epi32(v0, v3);
        let a1 = _mm_add_epi32(v1, v2);
        let a2 = _mm_sub_epi32(v1, v2);
        let a3 = _mm_sub_epi32(v0, v3);
        [
            _mm_add_epi32(a0, a1),
            _mm_add_epi32(a3, a2),
            _mm_sub_epi32(a0, a1),
            _mm_sub_epi32(a3, a2),
        ]
    };
    let p = coeffs.as_ptr();
    let row = |y: usize| {
        // SAFETY: four of the sixteen coefficients, as `y` is at most 3.
        let row = unsafe { _mm_loadl_epi64(p.add(4 * y).cast()) };
        _mm_srai_epi32::<16>(_mm_unpacklo_epi16(row, row))
    };
    let [r0, r1, r2, r3] = pass([row(0), row(1), row(2), row(3)]);
    // Arrange the temporary results column-wise.
    let (t0, t1) = (_mm_unpacklo_epi32(r0, r1), _mm_unpacklo_epi32(r2, r3));
    let (t2, t3) = (_mm_unpackhi_epi32(r0, r1), _mm_unpackhi_epi32(r2, r3));
    let dc = _mm_unpacklo_epi64(t0, t1);
    let rows = pass([
        _mm_add_epi32(dc, _mm_set1_epi32(3)), // w/ rounder
        _mm_unpackhi_epi64(t0, t1),
        _mm_unpacklo_epi64(t2, t3),
        _mm_unpackhi_epi64(t2, t3),
    ]);
    for (i, row) in rows.into_iter().enumerate() {
        let mut values = [0i32; 4];
        // SAFETY: `values` is 16 writable bytes, and the store needs no
        // alignment.
        unsafe { _mm_storeu_si128(values.as_mut_ptr().cast(), _mm_srai_epi32::<3>(row)) }
        for (k, value) in values.into_iter().enumerate() {
            out[16 * i + 64 * k] = value as i16;
        }
    }
}

//------------------------------------------------------------------------------
// Loop Filter (Paragraph 15)

/// abs(p - q) = subs(p - q) OR subs(q - p)
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn abs_diff(p: __m128i, q: __m128i) -> __m128i {
    _mm_or_si128(_mm_subs_epu8(q, p), _mm_subs_epu8(p, q))
}

/// Shifts each signed byte right by 3 bits.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn signed_shift_8b(x: __m128i) -> __m128i {
    let zero = _mm_setzero_si128();
    let lo = _mm_srai_epi16::<{ 3 + 8 }>(_mm_unpacklo_epi8(zero, x));
    let hi = _mm_srai_epi16::<{ 3 + 8 }>(_mm_unpackhi_epi8(zero, x));
    _mm_packs_epi16(lo, hi)
}

/// Unsigned to signed bytes, or back.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn flip_sign(v: __m128i) -> __m128i {
    _mm_xor_si128(v, _mm_set1_epi8(SIGN_BIT))
}

/// Set where neither `abs(p1 - p0)` nor `abs(q1 - q0)` is above `hev_thresh`.
/// The pixels are unsigned.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn get_not_hev(p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i, hev_thresh: i32) -> __m128i {
    let t_max = _mm_max_epu8(abs_diff(p1, p0), abs_diff(q1, q0));
    let t_max_h = _mm_subs_epu8(t_max, _mm_set1_epi8(hev_thresh as i8));
    _mm_cmpeq_epi8(t_max_h, _mm_setzero_si128())
}

/// `p1 - q1 + 3 * (q0 - p0)`, on signed pixels.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn get_base_delta(p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i) -> __m128i {
    // beware of addition order, for saturation!
    let p1_q1 = _mm_subs_epi8(p1, q1); // p1 - q1
    let q0_p0 = _mm_subs_epi8(q0, p0); // q0 - p0
    let s1 = _mm_adds_epi8(p1_q1, q0_p0); // p1 - q1 + 1 * (q0 - p0)
    let s2 = _mm_adds_epi8(q0_p0, s1); // p1 - q1 + 2 * (q0 - p0)
    _mm_adds_epi8(q0_p0, s2) // p1 - q1 + 3 * (q0 - p0)
}

/// The new p0 and q0, on signed pixels.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn do_simple_filter(p0: __m128i, q0: __m128i, fl: __m128i) -> (__m128i, __m128i) {
    let v3 = signed_shift_8b(_mm_adds_epi8(fl, _mm_set1_epi8(3)));
    let v4 = signed_shift_8b(_mm_adds_epi8(fl, _mm_set1_epi8(4)));
    (_mm_adds_epi8(p0, v3), _mm_subs_epi8(q0, v4))
}

/// Updates values of 2 pixels at MB edge during complex filtering:
/// q = q - delta and p = p + delta; where delta = [(a_hi >> 7), (a_lo >> 7)].
/// The pixels are signed on input and unsigned on output.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn update_2_pixels(p: __m128i, q: __m128i, a0_lo: __m128i, a0_hi: __m128i) -> (__m128i, __m128i) {
    let a1_lo = _mm_srai_epi16::<7>(a0_lo);
    let a1_hi = _mm_srai_epi16::<7>(a0_hi);
    let delta = _mm_packs_epi16(a1_lo, a1_hi);
    (
        flip_sign(_mm_adds_epi8(p, delta)),
        flip_sign(_mm_subs_epi8(q, delta)),
    )
}

/// Set where `abs(p0 - q0) * 2 + abs(p1 - q1) / 2 <= thresh`, on unsigned
/// pixels.
#[inline(always)]
unsafe fn needs_filter(p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i, thresh: i32) -> __m128i {
    // SAFETY: the caller has SSE2.
    unsafe {
        let m_thresh = _mm_set1_epi8(thresh as i8);
        let t1 = abs_diff(p1, q1); // abs(p1 - q1)
        let t2 = _mm_and_si128(t1, _mm_set1_epi8(0xfe_u8 as i8)); // set lsb of each byte to zero
        let t3 = _mm_srli_epi16::<1>(t2); // abs(p1 - q1) / 2

        let t4 = abs_diff(p0, q0); // abs(p0 - q0)
        let t5 = _mm_adds_epu8(t4, t4); // abs(p0 - q0) * 2
        let t6 = _mm_adds_epu8(t5, t3); // abs(p0-q0)*2 + abs(p1-q1)/2

        let t7 = _mm_subs_epu8(t6, m_thresh); // mask <= m_thresh
        _mm_cmpeq_epi8(t7, _mm_setzero_si128())
    }
}

//------------------------------------------------------------------------------
// Edge filtering functions. The pixels are unsigned.

/// Applies the simple filter: the new p0 and q0.
#[inline(always)]
unsafe fn do_filter2(
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    thresh: i32,
) -> (__m128i, __m128i) {
    // SAFETY: the caller has SSE2.
    unsafe {
        let mask = needs_filter(p1, p0, q0, q1, thresh);
        let (p0s, q0s) = (flip_sign(p0), flip_sign(q0));
        let a = get_base_delta(flip_sign(p1), p0s, q0s, flip_sign(q1));
        // mask filter values we don't care about
        let (p0s, q0s) = do_simple_filter(p0s, q0s, _mm_and_si128(a, mask));
        (flip_sign(p0s), flip_sign(q0s))
    }
}

/// Applies filter on 4 pixels (p1, p0, q0 and q1).
#[inline(always)]
unsafe fn do_filter4(pixels: [__m128i; 4], mask: __m128i, hev_thresh: i32) -> [__m128i; 4] {
    // SAFETY: the caller has SSE2.
    unsafe {
        let [p1, p0, q0, q1] = pixels;
        let not_hev = get_not_hev(p1, p0, q0, q1, hev_thresh);

        // convert to signed values
        let (p1, p0) = (flip_sign(p1), flip_sign(p0));
        let (q0, q1) = (flip_sign(q0), flip_sign(q1));

        let t1 = _mm_subs_epi8(p1, q1); // p1 - q1
        let t1 = _mm_andnot_si128(not_hev, t1); // hev(p1 - q1)
        let t2 = _mm_subs_epi8(q0, p0); // q0 - p0
        let t1 = _mm_adds_epi8(t1, t2); // hev(p1 - q1) + 1 * (q0 - p0)
        let t1 = _mm_adds_epi8(t1, t2); // hev(p1 - q1) + 2 * (q0 - p0)
        let t1 = _mm_adds_epi8(t1, t2); // hev(p1 - q1) + 3 * (q0 - p0)
        let t1 = _mm_and_si128(t1, mask); // mask filter values we don't care about

        // (3 * (q0 - p0) + hev(p1 - q1) + 3) >> 3
        let t2 = signed_shift_8b(_mm_adds_epi8(t1, _mm_set1_epi8(3)));
        // (3 * (q0 - p0) + hev(p1 - q1) + 4) >> 3
        let t3 = signed_shift_8b(_mm_adds_epi8(t1, _mm_set1_epi8(4)));
        let p0 = _mm_adds_epi8(p0, t2); // p0 += t2
        let q0 = _mm_subs_epi8(q0, t3); // q0 -= t3

        // this is equivalent to signed (a + 1) >> 1 calculation
        let t2 = _mm_add_epi8(t3, _mm_set1_epi8(SIGN_BIT));
        let t3 = _mm_avg_epu8(t2, _mm_setzero_si128());
        let t3 = _mm_sub_epi8(t3, _mm_set1_epi8(64));

        let t3 = _mm_and_si128(not_hev, t3); // if !hev
        let q1 = _mm_subs_epi8(q1, t3); // q1 -= t3
        let p1 = _mm_adds_epi8(p1, t3); // p1 += t3
        [flip_sign(p1), flip_sign(p0), flip_sign(q0), flip_sign(q1)]
    }
}

/// Applies filter on 6 pixels (p2, p1, p0, q0, q1 and q2).
#[inline(always)]
unsafe fn do_filter6(pixels: [__m128i; 6], mask: __m128i, hev_thresh: i32) -> [__m128i; 6] {
    // SAFETY: the caller has SSE2.
    unsafe {
        let [p2, p1, p0, q0, q1, q2] = pixels;
        let zero = _mm_setzero_si128();
        let not_hev = get_not_hev(p1, p0, q0, q1, hev_thresh);

        let (p2, p1, p0) = (flip_sign(p2), flip_sign(p1), flip_sign(p0));
        let (q0, q1, q2) = (flip_sign(q0), flip_sign(q1), flip_sign(q2));
        let a = get_base_delta(p1, p0, q0, q1);

        // do simple filter on pixels with hev
        let m = _mm_andnot_si128(not_hev, mask);
        let (p0, q0) = do_simple_filter(p0, q0, _mm_and_si128(a, m));

        // do strong filter on pixels with not hev
        let k9 = _mm_set1_epi16(0x0900);
        let k63 = _mm_set1_epi16(63);

        let m = _mm_and_si128(not_hev, mask);
        let f = _mm_and_si128(a, m);

        let f_lo = _mm_unpacklo_epi8(zero, f);
        let f_hi = _mm_unpackhi_epi8(zero, f);

        let f9_lo = _mm_mulhi_epi16(f_lo, k9); // Filter (lo) * 9
        let f9_hi = _mm_mulhi_epi16(f_hi, k9); // Filter (hi) * 9

        let a2_lo = _mm_add_epi16(f9_lo, k63); // Filter * 9 + 63
        let a2_hi = _mm_add_epi16(f9_hi, k63); // Filter * 9 + 63

        let a1_lo = _mm_add_epi16(a2_lo, f9_lo); // Filter * 18 + 63
        let a1_hi = _mm_add_epi16(a2_hi, f9_hi); // Filter * 18 + 63

        let a0_lo = _mm_add_epi16(a1_lo, f9_lo); // Filter * 27 + 63
        let a0_hi = _mm_add_epi16(a1_hi, f9_hi); // Filter * 27 + 63

        let (p2, q2) = update_2_pixels(p2, q2, a2_lo, a2_hi);
        let (p1, q1) = update_2_pixels(p1, q1, a1_lo, a1_hi);
        let (p0, q0) = update_2_pixels(p0, q0, a0_lo, a0_hi);
        [p2, p1, p0, q0, q1, q2]
    }
}

/// Reads 8 rows of four pixels: the first two columns, then the last two.
///
/// # Safety
///
/// Four bytes are readable in each of the eight rows from `b`.
#[inline(always)]
unsafe fn load_8x4(b: *const u8, stride: isize) -> (__m128i, __m128i) {
    // SAFETY: the caller has SSE2 and guarantees rows 0 to 7.
    unsafe {
        let row = |y: isize| b.offset(y * stride).cast::<i32>().read_unaligned();
        // A0 = 63 62 61 60 23 22 21 20 43 42 41 40 03 02 01 00
        // A1 = 73 72 71 70 33 32 31 30 53 52 51 50 13 12 11 10
        let a0 = _mm_set_epi32(row(6), row(2), row(4), row(0));
        let a1 = _mm_set_epi32(row(7), row(3), row(5), row(1));

        // B0 = 53 43 52 42 51 41 50 40 13 03 12 02 11 01 10 00
        // B1 = 73 63 72 62 71 61 70 60 33 23 32 22 31 21 30 20
        let b0 = _mm_unpacklo_epi8(a0, a1);
        let b1 = _mm_unpackhi_epi8(a0, a1);

        // C0 = 33 23 13 03 32 22 12 02 31 21 11 01 30 20 10 00
        // C1 = 73 63 53 43 72 62 52 42 71 61 51 41 70 60 50 40
        let c0 = _mm_unpacklo_epi16(b0, b1);
        let c1 = _mm_unpackhi_epi16(b0, b1);

        // 71 61 51 41 31 21 11 01 70 60 50 40 30 20 10 00
        // 73 63 53 43 33 23 13 03 72 62 52 42 32 22 12 02
        (_mm_unpacklo_epi32(c0, c1), _mm_unpackhi_epi32(c0, c1))
    }
}

/// Four columns of sixteen pixels: eight rows from `r0`, then eight from `r8`.
///
/// # Safety
///
/// Four bytes are readable in each of the eight rows from `r0` and from `r8`.
#[inline(always)]
unsafe fn load_16x4(r0: *const u8, r8: *const u8, stride: isize) -> [__m128i; 4] {
    // SAFETY: the caller has SSE2 and makes the promise of `load_8x4` for both.
    unsafe {
        let ((lo01, lo23), (hi01, hi23)) = (load_8x4(r0, stride), load_8x4(r8, stride));
        [
            _mm_unpacklo_epi64(lo01, hi01),
            _mm_unpackhi_epi64(lo01, hi01),
            _mm_unpacklo_epi64(lo23, hi23),
            _mm_unpackhi_epi64(lo23, hi23),
        ]
    }
}

/// Stores the sixteen bytes of `x` as four rows.
///
/// # Safety
///
/// Four bytes are writable in each of the four rows from `dst`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn store_4x4(x: __m128i, dst: *mut u8, stride: isize) {
    // SAFETY: the caller guarantees rows 0 to 3.
    unsafe {
        store_4(dst, x);
        store_4(dst.offset(stride), _mm_srli_si128::<4>(x));
        store_4(dst.offset(2 * stride), _mm_srli_si128::<8>(x));
        store_4(dst.offset(3 * stride), _mm_srli_si128::<12>(x));
    }
}

/// Transposes four columns back and stores them.
///
/// # Safety
///
/// Four bytes are writable in each of the eight rows from `r0` and from `r8`.
#[inline(always)]
unsafe fn store_16x4(columns: [__m128i; 4], r0: *mut u8, r8: *mut u8, stride: isize) {
    // SAFETY: the caller has SSE2. The stores are rows 0 to 3 and 4 to 7 of what
    // it guarantees at `r0` and at `r8`.
    unsafe {
        let [p1, p0, q0, q1] = columns;
        // p0 = 71 70 61 60 51 50 41 40 31 30 21 20 11 10 01 00
        // p1 = f1 f0 e1 e0 d1 d0 c1 c0 b1 b0 a1 a0 91 90 81 80
        let p0_s = _mm_unpacklo_epi8(p1, p0);
        let p1_s = _mm_unpackhi_epi8(p1, p0);

        // q0 = 73 72 63 62 53 52 43 42 33 32 23 22 13 12 03 02
        // q1 = f3 f2 e3 e2 d3 d2 c3 c2 b3 b2 a3 a2 93 92 83 82
        let q0_s = _mm_unpacklo_epi8(q0, q1);
        let q1_s = _mm_unpackhi_epi8(q0, q1);

        // 33 32 31 30 23 22 21 20 13 12 11 10 03 02 01 00
        // 73 72 71 70 63 62 61 60 53 52 51 50 43 42 41 40
        store_4x4(_mm_unpacklo_epi16(p0_s, q0_s), r0, stride);
        store_4x4(
            _mm_unpackhi_epi16(p0_s, q0_s),
            r0.offset(4 * stride),
            stride,
        );

        // b3 b2 b1 b0 a3 a2 a1 a0 93 92 91 90 83 82 81 80
        // f3 f2 f1 f0 e3 e2 e1 e0 d3 d2 d1 d0 c3 c2 c1 c0
        store_4x4(_mm_unpacklo_epi16(p1_s, q1_s), r8, stride);
        store_4x4(
            _mm_unpackhi_epi16(p1_s, q1_s),
            r8.offset(4 * stride),
            stride,
        );
    }
}

/// Loads four rows of sixteen pixels.
///
/// # Safety
///
/// Sixteen bytes are readable in each of the four rows from `p`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn load_rows(p: *const u8, stride: isize) -> [__m128i; 4] {
    // SAFETY: the caller guarantees rows 0 to 3.
    unsafe {
        [
            _mm_loadu_si128(p.cast()),
            _mm_loadu_si128(p.offset(stride).cast()),
            _mm_loadu_si128(p.offset(2 * stride).cast()),
            _mm_loadu_si128(p.offset(3 * stride).cast()),
        ]
    }
}

/// Stores rows of sixteen pixels from `p` on.
///
/// # Safety
///
/// Sixteen bytes are writable in each of the `N` rows from `p`.
#[inline(always)]
unsafe fn store_rows<const N: usize>(rows: [__m128i; N], p: *mut u8, stride: isize) {
    for (y, row) in rows.into_iter().enumerate() {
        // SAFETY: the caller guarantees rows 0 to `N - 1`.
        unsafe { _mm_storeu_si128(p.offset(y as isize * stride).cast(), row) }
    }
}

/// Loads four rows of eight pixels of each chroma plane, U in the low half.
///
/// # Safety
///
/// Eight bytes are readable in each of the four rows from `u` and from `v`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn load_uv_rows(u: *const u8, v: *const u8, stride: isize) -> [__m128i; 4] {
    let mut rows = [_mm_setzero_si128(); 4];
    for (y, row) in rows.iter_mut().enumerate() {
        let delta = y as isize * stride;
        // SAFETY: the caller guarantees rows 0 to 3 of both planes.
        *row = unsafe {
            _mm_unpacklo_epi64(
                _mm_loadl_epi64(u.offset(delta).cast()),
                _mm_loadl_epi64(v.offset(delta).cast()),
            )
        };
    }
    rows
}

/// Stores rows as [`load_uv_rows`] loads them.
///
/// # Safety
///
/// Eight bytes are writable in each of the `N` rows from `u` and from `v`.
#[inline(always)]
unsafe fn store_uv_rows<const N: usize>(rows: [__m128i; N], u: *mut u8, v: *mut u8, stride: isize) {
    for (y, row) in rows.into_iter().enumerate() {
        let delta = y as isize * stride;
        // SAFETY: the caller guarantees rows 0 to `N - 1` of both planes.
        unsafe {
            _mm_storel_epi64(u.offset(delta).cast(), row);
            _mm_storel_epi64(v.offset(delta).cast(), _mm_srli_si128::<8>(row));
        }
    }
}

//------------------------------------------------------------------------------
// Simple In-loop filtering (Paragraph 15.2)

/// # Safety
///
/// Sixteen bytes are readable and writable in the two rows before `p` and the
/// two from it.
#[inline(always)]
unsafe fn simple_v_edge16(p: *mut u8, stride: isize, thresh: i32) {
    // SAFETY: rows -2 to 1 are read and rows -1 and 0 written, which the
    // caller guarantees.
    unsafe {
        let [p1, p0, q0, q1] = load_rows(p.offset(-2 * stride), stride);
        let (p0, q0) = do_filter2(p1, p0, q0, q1, thresh);
        store_rows([p0, q0], p.offset(-stride), stride);
    }
}

/// # Safety
///
/// In sixteen rows from `p`, the two bytes before it and the two from it are
/// readable and writable.
#[inline(always)]
unsafe fn simple_h_edge16(p: *mut u8, stride: isize, thresh: i32) {
    // SAFETY: columns -2 to 1 of sixteen rows are read and written, which the
    // caller guarantees.
    unsafe {
        let b = p.sub(2); // beginning of p1
        let b8 = b.offset(8 * stride);
        let [p1, p0, q0, q1] = load_16x4(b, b8, stride);
        let (p0, q0) = do_filter2(p1, p0, q0, q1, thresh);
        store_16x4([p1, p0, q0, q1], b, b8, stride);
    }
}

#[inline(always)]
pub(super) unsafe fn simple_v_filter16(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    // SAFETY: `SimpleFilterFn` promises four rows of sixteen bytes on each side
    // of `off`.
    unsafe { simple_v_edge16(buf.as_mut_ptr().add(off), stride as isize, thresh) }
}

#[inline(always)]
pub(super) unsafe fn simple_h_filter16(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    // SAFETY: `SimpleFilterFn` promises four bytes before `off` and sixteen
    // rows of sixteen bytes from it.
    unsafe { simple_h_edge16(buf.as_mut_ptr().add(off), stride as isize, thresh) }
}

#[inline(always)]
pub(super) unsafe fn simple_v_filter16i(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    for k in 1..4 {
        // SAFETY: the edges are at rows 4, 8 and 12 of the sixteen
        // `SimpleFilterFn` promises, and two rows on each side are touched.
        unsafe {
            simple_v_edge16(
                buf.as_mut_ptr().add(off + 4 * k * stride),
                stride as isize,
                thresh,
            );
        }
    }
}

#[inline(always)]
pub(super) unsafe fn simple_h_filter16i(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    for k in 1..4 {
        // SAFETY: the edges are at columns 4, 8 and 12 of the sixteen
        // `SimpleFilterFn` promises, and two columns on each side are touched.
        unsafe { simple_h_edge16(buf.as_mut_ptr().add(off + 4 * k), stride as isize, thresh) }
    }
}

//------------------------------------------------------------------------------
// Complex In-loop filtering (Paragraph 15.3)

/// The largest difference between neighbours among four pixels.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn max_diff(p3: __m128i, p2: __m128i, p1: __m128i, p0: __m128i) -> __m128i {
    let m = _mm_max_epu8(abs_diff(p1, p0), abs_diff(p3, p2));
    _mm_max_epu8(m, abs_diff(p2, p1))
}

/// Set for the pixels to filter, from p3 to q3.
#[inline(always)]
unsafe fn complex_mask(p: [__m128i; 4], q: [__m128i; 4], thresh: i32, ithresh: i32) -> __m128i {
    // SAFETY: the caller has SSE2.
    unsafe {
        let [p3, p2, p1, p0] = p;
        let [q0, q1, q2, q3] = q;
        let max = _mm_max_epu8(max_diff(p3, p2, p1, p0), max_diff(q3, q2, q1, q0));
        let diff = _mm_subs_epu8(max, _mm_set1_epi8(ithresh as i8));
        let thresh_mask = _mm_cmpeq_epi8(diff, _mm_setzero_si128());
        _mm_and_si128(thresh_mask, needs_filter(p1, p0, q0, q1, thresh))
    }
}

// on macroblock edges

#[inline(always)]
pub(super) unsafe fn v_filter16(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    // SAFETY: `LumaFilterFn` promises four rows of sixteen bytes on each side
    // of `off`. Rows -4 to 3 are read, -3 to 2 written.
    unsafe {
        let p = buf.as_mut_ptr().add(off);
        let before = load_rows(p.offset(-4 * stride), stride);
        let after = load_rows(p, stride);
        let mask = complex_mask(before, after, thresh, ithresh);
        let ([_, p2, p1, p0], [q0, q1, q2, _]) = (before, after);
        let rows = do_filter6([p2, p1, p0, q0, q1, q2], mask, hev_thresh);
        store_rows(rows, p.offset(-3 * stride), stride);
    }
}

/// # Safety
///
/// For the eight rows from `r0` and the eight from `r8`, the four bytes before
/// and the four from there are readable and writable.
#[inline(always)]
unsafe fn h_edge(
    r0: *mut u8,
    r8: *mut u8,
    stride: isize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    // SAFETY: columns -4 to 3 are read and written, which the caller
    // guarantees.
    unsafe {
        let (b0, b8) = (r0.sub(4), r8.sub(4));
        let before = load_16x4(b0, b8, stride);
        let after = load_16x4(r0, r8, stride);
        let mask = complex_mask(before, after, thresh, ithresh);
        let ([p3, p2, p1, p0], [q0, q1, q2, q3]) = (before, after);
        let [p2, p1, p0, q0, q1, q2] = do_filter6([p2, p1, p0, q0, q1, q2], mask, hev_thresh);
        store_16x4([p3, p2, p1, p0], b0, b8, stride);
        store_16x4([q0, q1, q2, q3], r0, r8, stride);
    }
}

#[inline(always)]
pub(super) unsafe fn h_filter16(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    // SAFETY: `LumaFilterFn` promises four bytes before `off` and sixteen rows
    // of sixteen bytes from it, so four bytes on each side of every row.
    unsafe {
        let p = buf.as_mut_ptr().add(off);
        h_edge(p, p.offset(8 * stride), stride, thresh, ithresh, hev_thresh);
    }
}

// on three inner edges

#[inline(always)]
pub(super) unsafe fn v_filter16i(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    // SAFETY: `LumaFilterFn` promises sixteen rows of sixteen bytes from
    // `off`. Rows 0 to 15 are read, 2 to 13 written.
    unsafe {
        let mut p = buf.as_mut_ptr().add(off);
        let mut before = load_rows(p, stride);
        for _ in 0..3 {
            p = p.offset(4 * stride);
            let after = load_rows(p, stride);
            let mask = complex_mask(before, after, thresh, ithresh);
            let ([_, _, p1, p0], [q0, q1, q2, q3]) = (before, after);
            let [p1, p0, q0, q1] = do_filter4([p1, p0, q0, q1], mask, hev_thresh);
            store_rows([p1, p0, q0, q1], p.offset(-2 * stride), stride);
            // What was just filtered lies before the next edge.
            before = [q0, q1, q2, q3];
        }
    }
}

#[inline(always)]
pub(super) unsafe fn h_filter16i(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    // SAFETY: `LumaFilterFn` promises sixteen rows of sixteen bytes from
    // `off`. Columns 0 to 15 are read, 2 to 13 written.
    unsafe {
        let mut p = buf.as_mut_ptr().add(off);
        let mut before = load_16x4(p, p.offset(8 * stride), stride);
        for _ in 0..3 {
            p = p.add(4);
            let after = load_16x4(p, p.offset(8 * stride), stride);
            let mask = complex_mask(before, after, thresh, ithresh);
            let ([_, _, p1, p0], [q0, q1, q2, q3]) = (before, after);
            let [p1, p0, q0, q1] = do_filter4([p1, p0, q0, q1], mask, hev_thresh);
            let b = p.sub(2); // beginning of p1
            store_16x4([p1, p0, q0, q1], b, b.offset(8 * stride), stride);
            // What was just filtered lies before the next edge.
            before = [q0, q1, q2, q3];
        }
    }
}

// on the macroblock edge and the three inner ones
//
// The macroblock is transposed as a whole and written in whole rows, which is
// how the filters of the horizontal edges read it next. A load of sixteen bytes
// that were just stored in parts would have to wait for them.

/// Transposes 16x16 pixels.
#[inline(always)]
unsafe fn transpose_16x16(mut rows: [__m128i; 16]) -> [__m128i; 16] {
    // SAFETY: the caller has SSE2.
    unsafe {
        // The numbers of a pixel's row and column are four bits each. Each pass
        // moves the first bit of the eight to the end, and four swap the numbers.
        for _ in 0..4 {
            let mut next = rows;
            for i in 0..8 {
                next[2 * i] = _mm_unpacklo_epi8(rows[i], rows[i + 8]);
                next[2 * i + 1] = _mm_unpackhi_epi8(rows[i], rows[i + 8]);
            }
            rows = next;
        }
        rows
    }
}

/// Transposes the 8x8 pixels in each half.
#[inline(always)]
unsafe fn transpose_8x8x2(rows: [__m128i; 8]) -> [__m128i; 8] {
    // SAFETY: the caller has SSE2.
    unsafe {
        let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
        // Two of the result's rows for a half in each register.
        let pairs = |r01, r23, r45, r67| {
            let lo03 = _mm_unpacklo_epi16(r01, r23);
            let hi03 = _mm_unpackhi_epi16(r01, r23);
            let lo47 = _mm_unpacklo_epi16(r45, r67);
            let hi47 = _mm_unpackhi_epi16(r45, r67);
            [
                _mm_unpacklo_epi32(lo03, lo47),
                _mm_unpackhi_epi32(lo03, lo47),
                _mm_unpacklo_epi32(hi03, hi47),
                _mm_unpackhi_epi32(hi03, hi47),
            ]
        };
        let [a01, a23, a45, a67] = pairs(
            _mm_unpacklo_epi8(r0, r1),
            _mm_unpacklo_epi8(r2, r3),
            _mm_unpacklo_epi8(r4, r5),
            _mm_unpacklo_epi8(r6, r7),
        );
        let [b01, b23, b45, b67] = pairs(
            _mm_unpackhi_epi8(r0, r1),
            _mm_unpackhi_epi8(r2, r3),
            _mm_unpackhi_epi8(r4, r5),
            _mm_unpackhi_epi8(r6, r7),
        );
        [
            _mm_unpacklo_epi64(a01, b01),
            _mm_unpackhi_epi64(a01, b01),
            _mm_unpacklo_epi64(a23, b23),
            _mm_unpackhi_epi64(a23, b23),
            _mm_unpacklo_epi64(a45, b45),
            _mm_unpackhi_epi64(a45, b45),
            _mm_unpacklo_epi64(a67, b67),
            _mm_unpackhi_epi64(a67, b67),
        ]
    }
}

#[inline(always)]
pub(super) unsafe fn h_filters16(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    // SAFETY: `LumaFilterFn` promises four bytes before `off` and sixteen rows
    // of sixteen bytes from it. These are read and written, columns -4, 14 and 15
    // as they were.
    unsafe {
        let p = buf.as_mut_ptr().add(off);
        let (b0, b8) = (p.sub(4), p.sub(4).offset(8 * stride));
        let mut columns = [_mm_setzero_si128(); 16];
        for (y, row) in columns.iter_mut().enumerate() {
            *row = _mm_loadu_si128(p.offset(y as isize * stride).cast());
        }
        columns = transpose_16x16(columns);
        let before = load_16x4(b0, b8, stride);

        let [c0, c1, c2, c3, ..] = columns;
        let mask = complex_mask(before, [c0, c1, c2, c3], thresh + 4, ithresh);
        let [p3, p2, p1, p0] = before;
        let [p2, p1, p0, c0, c1, c2] = do_filter6([p2, p1, p0, c0, c1, c2], mask, hev_thresh);
        [columns[0], columns[1], columns[2]] = [c0, c1, c2];
        for x in [4, 8, 12] {
            let before = [
                columns[x - 4],
                columns[x - 3],
                columns[x - 2],
                columns[x - 1],
            ];
            let after = [columns[x], columns[x + 1], columns[x + 2], columns[x + 3]];
            let mask = complex_mask(before, after, thresh, ithresh);
            let ([_, _, p1, p0], [q0, q1, _, _]) = (before, after);
            let out = do_filter4([p1, p0, q0, q1], mask, hev_thresh);
            columns[x - 2..x + 2].copy_from_slice(&out);
        }

        store_16x4([p3, p2, p1, p0], b0, b8, stride);
        store_rows(transpose_16x16(columns), p, stride);
    }
}

#[inline(always)]
pub(super) unsafe fn h_filters8(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    // SAFETY: `ChromaFilterFn` promises, in each plane, four bytes before `off`
    // and eight rows of eight bytes from it. These are read and written, columns
    // -4, 6 and 7 as they were.
    unsafe {
        let u = u.as_mut_ptr().add(off);
        let v = v.as_mut_ptr().add(off);
        let before = load_16x4(u.sub(4), v.sub(4), stride);
        let [r0, r1, r2, r3] = load_uv_rows(u, v, stride);
        let [r4, r5, r6, r7] = load_uv_rows(u.offset(4 * stride), v.offset(4 * stride), stride);
        let columns = transpose_8x8x2([r0, r1, r2, r3, r4, r5, r6, r7]);

        let [c0, c1, c2, c3, c4, c5, c6, c7] = columns;
        let mask = complex_mask(before, [c0, c1, c2, c3], thresh + 4, ithresh);
        let [p3, p2, p1, p0] = before;
        let [p2, p1, p0, c0, c1, c2] = do_filter6([p2, p1, p0, c0, c1, c2], mask, hev_thresh);
        let mask = complex_mask([c0, c1, c2, c3], [c4, c5, c6, c7], thresh, ithresh);
        let [c2, c3, c4, c5] = do_filter4([c2, c3, c4, c5], mask, hev_thresh);

        store_16x4([p3, p2, p1, p0], u.sub(4), v.sub(4), stride);
        let rows = transpose_8x8x2([c0, c1, c2, c3, c4, c5, c6, c7]);
        store_uv_rows(rows, u, v, stride);
    }
}

// 8-pixels wide variant, for chroma filtering

#[inline(always)]
pub(super) unsafe fn v_filter8(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    // SAFETY: `ChromaFilterFn` promises, in each plane, four rows before `off`
    // and eight rows of eight bytes from it. Rows -4 to 3 are read, -3 to 2
    // written.
    unsafe {
        let u = u.as_mut_ptr().add(off);
        let v = v.as_mut_ptr().add(off);
        let before = load_uv_rows(u.offset(-4 * stride), v.offset(-4 * stride), stride);
        let after = load_uv_rows(u, v, stride);
        let mask = complex_mask(before, after, thresh, ithresh);
        let ([_, p2, p1, p0], [q0, q1, q2, _]) = (before, after);
        let rows = do_filter6([p2, p1, p0, q0, q1, q2], mask, hev_thresh);
        store_uv_rows(rows, u.offset(-3 * stride), v.offset(-3 * stride), stride);
    }
}

#[inline(always)]
pub(super) unsafe fn h_filter8(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    // SAFETY: `ChromaFilterFn` promises, in each plane, four bytes before
    // `off` and eight rows of eight bytes from it, so four bytes on each side
    // of every row.
    unsafe {
        h_edge(
            u.as_mut_ptr().add(off),
            v.as_mut_ptr().add(off),
            stride as isize,
            thresh,
            ithresh,
            hev_thresh,
        );
    }
}

#[inline(always)]
pub(super) unsafe fn v_filter8i(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    // SAFETY: `ChromaFilterFn` promises eight rows of eight bytes from `off`
    // in each plane. Rows 0 to 7 are read, 2 to 5 written.
    unsafe {
        let u = u.as_mut_ptr().add(off);
        let v = v.as_mut_ptr().add(off);
        let before = load_uv_rows(u, v, stride);
        let after = load_uv_rows(u.offset(4 * stride), v.offset(4 * stride), stride);
        let mask = complex_mask(before, after, thresh, ithresh);
        let ([_, _, p1, p0], [q0, q1, _, _]) = (before, after);
        let rows = do_filter4([p1, p0, q0, q1], mask, hev_thresh);
        store_uv_rows(rows, u.offset(2 * stride), v.offset(2 * stride), stride);
    }
}

#[inline(always)]
pub(super) unsafe fn h_filter8i(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    // SAFETY: `ChromaFilterFn` promises eight rows of eight bytes from `off`
    // in each plane. Columns 0 to 7 are read, 2 to 5 written.
    unsafe {
        let u = u.as_mut_ptr().add(off);
        let v = v.as_mut_ptr().add(off);
        let before = load_16x4(u, v, stride);
        let after = load_16x4(u.add(4), v.add(4), stride);
        let mask = complex_mask(before, after, thresh, ithresh);
        let ([_, _, p1, p0], [q0, q1, _, _]) = (before, after);
        let columns = do_filter4([p1, p0, q0, q1], mask, hev_thresh);
        store_16x4(columns, u.add(2), v.add(2), stride);
    }
}

//------------------------------------------------------------------------------
// Intra predictions. `dst` is the block's first pixel in all of them, and
// `PredictFn` promises the row above, the column to the left, and as many rows
// as the block has, less one, plus eight bytes or the block's width.

// 4x4 predictions

/// `(a + 2 * b + c + 2) >> 2`, as `(AC + b + 1) >> 1` where
/// `AC = (a + c) >> 1 = [(a + c + 1) >> 1] - [(a^c) & 1]`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn avg3(a: __m128i, b: __m128i, c: __m128i) -> __m128i {
    let lsb = _mm_and_si128(_mm_xor_si128(a, c), _mm_set1_epi8(1));
    let ac = _mm_subs_epu8(_mm_avg_epu8(a, c), lsb);
    _mm_avg_epu8(ac, b)
}

/// Vertical.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn dc4(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above, the column to the left and
    // four rows of four bytes.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let top = _mm_sad_epu8(load_4(dst.sub(BPS)), _mm_setzero_si128());
        let dc = (_mm_cvtsi128_si32(top) + sum_left(dst, 4) + 4) >> 3;
        for y in 0..4 {
            store_4(dst.add(y * BPS), _mm_set1_epi8(dc as i8));
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn ve4(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above and the byte before it, and
    // four bytes in each row.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let abcdefgh = _mm_loadl_epi64(dst.sub(BPS + 1).cast());
        let bcdefgh0 = _mm_srli_si128::<1>(abcdefgh);
        let cdefgh00 = _mm_srli_si128::<2>(abcdefgh);
        let avg = avg3(abcdefgh, bcdefgh0, cdefgh00);
        for y in 0..4 {
            store_4(dst.add(y * BPS), avg);
        }
    }
}

/// Down-Left.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn ld4(buf: &mut [u8], off: usize) {
    // SAFETY: the row above holds more than the eight bytes read from it, and
    // `PredictFn` promises four bytes in each row.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let abcdefgh = _mm_loadl_epi64(dst.sub(BPS).cast());
        let bcdefgh0 = _mm_srli_si128::<1>(abcdefgh);
        let cdefgh00 = _mm_srli_si128::<2>(abcdefgh);
        let h = i32::from(dst.sub(BPS - 7).read());
        let cdefghh0 = _mm_insert_epi16::<3>(cdefgh00, h);
        let abcdefg = avg3(abcdefgh, bcdefgh0, cdefghh0);
        store_4(dst, abcdefg);
        store_4(dst.add(BPS), _mm_srli_si128::<1>(abcdefg));
        store_4(dst.add(2 * BPS), _mm_srli_si128::<2>(abcdefg));
        store_4(dst.add(3 * BPS), _mm_srli_si128::<3>(abcdefg));
    }
}

/// Vertical-Right.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn vr4(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above and the byte before it, the
    // byte before each row, and four bytes in each row.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let i = i32::from(dst.sub(1).read());
        let j = i32::from(dst.add(BPS - 1).read());
        let k = i32::from(dst.add(2 * BPS - 1).read());
        let x = i32::from(dst.sub(BPS + 1).read());
        let xabcd = _mm_loadl_epi64(dst.sub(BPS + 1).cast());
        let abcd0 = _mm_srli_si128::<1>(xabcd);
        let abcd = _mm_avg_epu8(xabcd, abcd0);
        let ixabcd = _mm_insert_epi16::<0>(_mm_slli_si128::<1>(xabcd), i | (x << 8));
        let efgh = avg3(ixabcd, xabcd, abcd0);
        store_4(dst, abcd);
        store_4(dst.add(BPS), efgh);
        store_4(dst.add(2 * BPS), _mm_slli_si128::<1>(abcd));
        store_4(dst.add(3 * BPS), _mm_slli_si128::<1>(efgh));

        // these two are hard to implement in SSE2, so we keep the C-version:
        dst.add(2 * BPS).write(((j + 2 * i + x + 2) >> 2) as u8);
        dst.add(3 * BPS).write(((k + 2 * j + i + 2) >> 2) as u8);
    }
}

/// Vertical-Left.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn vl4(buf: &mut [u8], off: usize) {
    // SAFETY: the row above holds more than the eight bytes read from it, and
    // `PredictFn` promises four bytes in each row.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let abcdefgh = _mm_loadl_epi64(dst.sub(BPS).cast());
        let bcdefgh_ = _mm_srli_si128::<1>(abcdefgh);
        let cdefgh__ = _mm_srli_si128::<2>(abcdefgh);
        // (a + 2 * b + c + 2) >> 2 = (AB + BC + 1) >> 1 - (ab|bc)&lsb
        //   where: AB = (a + b + 1) >> 1,   BC = (b + c + 1) >> 1
        //   and ab = a ^ b, bc = b ^ c, lsb = (AB^BC)&1
        let avg1 = _mm_avg_epu8(abcdefgh, bcdefgh_);
        let avg2 = _mm_avg_epu8(cdefgh__, bcdefgh_);
        let avg3 = _mm_avg_epu8(avg1, avg2);
        let lsb1 = _mm_and_si128(_mm_xor_si128(avg1, avg2), _mm_set1_epi8(1));
        let ab = _mm_xor_si128(abcdefgh, bcdefgh_);
        let bc = _mm_xor_si128(cdefgh__, bcdefgh_);
        let abbc = _mm_or_si128(ab, bc);
        let lsb2 = _mm_and_si128(abbc, lsb1);
        let avg4 = _mm_subs_epu8(avg3, lsb2);
        let extra_out = _mm_cvtsi128_si32(_mm_srli_si128::<4>(avg4));
        store_4(dst, avg1);
        store_4(dst.add(BPS), avg4);
        store_4(dst.add(2 * BPS), _mm_srli_si128::<1>(avg1));
        store_4(dst.add(3 * BPS), _mm_srli_si128::<1>(avg4));

        // these two are hard to get and irregular
        dst.add(2 * BPS + 3).write(extra_out as u8);
        dst.add(3 * BPS + 3).write((extra_out >> 8) as u8);
    }
}

/// Down-right.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn rd4(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above and the byte before it, the
    // byte before each row, and four bytes in each row.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let xabcd = _mm_loadl_epi64(dst.sub(BPS + 1).cast());
        let xabcd_high = _mm_slli_si128::<4>(xabcd);
        let i = u32::from(dst.sub(1).read());
        let j = u32::from(dst.add(BPS - 1).read());
        let k = u32::from(dst.add(2 * BPS - 1).read());
        let l = u32::from(dst.add(3 * BPS - 1).read());
        let lkji = _mm_cvtsi32_si128((l | (k << 8) | (j << 16) | (i << 24)) as i32);
        let lkjixabcd = _mm_or_si128(lkji, xabcd_high);
        let kjixabcd_ = _mm_srli_si128::<1>(lkjixabcd);
        let jixabcd__ = _mm_srli_si128::<2>(lkjixabcd);
        let abcdefg = avg3(jixabcd__, kjixabcd_, lkjixabcd);
        store_4(dst.add(3 * BPS), abcdefg);
        store_4(dst.add(2 * BPS), _mm_srli_si128::<1>(abcdefg));
        store_4(dst.add(BPS), _mm_srli_si128::<2>(abcdefg));
        store_4(dst, _mm_srli_si128::<3>(abcdefg));
    }
}

/// The pixel left of row `y`, less the one left of the row above the block, in
/// every 16-bit lane.
///
/// # Safety
///
/// The byte before the row above `dst` and the one before row `y` are
/// readable.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn true_motion_base(dst: *const u8, y: usize) -> __m128i {
    // SAFETY: the caller guarantees both bytes.
    let (left, top_left) = unsafe { (dst.add(y * BPS).sub(1).read(), dst.sub(BPS + 1).read()) };
    _mm_set1_epi16(i16::from(left) - i16::from(top_left))
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn tm4(buf: &mut [u8], off: usize) {
    let zero = _mm_setzero_si128();
    // SAFETY: `PredictFn` promises the row above and the byte before it, the
    // byte before each row, and four bytes in each row.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let top_base = _mm_unpacklo_epi8(load_4(dst.sub(BPS)), zero);
        for y in 0..4 {
            let sum = _mm_add_epi16(true_motion_base(dst, y), top_base);
            store_4(dst.add(y * BPS), _mm_packus_epi16(sum, zero));
        }
    }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn tm8uv(buf: &mut [u8], off: usize) {
    let zero = _mm_setzero_si128();
    // SAFETY: as in `tm4`, for eight rows of eight bytes.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let top_base = _mm_unpacklo_epi8(_mm_loadl_epi64(dst.sub(BPS).cast()), zero);
        for y in 0..8 {
            let sum = _mm_add_epi16(true_motion_base(dst, y), top_base);
            _mm_storel_epi64(dst.add(y * BPS).cast(), _mm_packus_epi16(sum, zero));
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn tm16(buf: &mut [u8], off: usize) {
    let zero = _mm_setzero_si128();
    // SAFETY: as in `tm4`, for sixteen rows of sixteen bytes.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let top_values = _mm_loadu_si128(dst.sub(BPS).cast());
        let top_base_0 = _mm_unpacklo_epi8(top_values, zero);
        let top_base_1 = _mm_unpackhi_epi8(top_values, zero);
        for y in 0..16 {
            let base = true_motion_base(dst, y);
            let out_0 = _mm_add_epi16(base, top_base_0);
            let out_1 = _mm_add_epi16(base, top_base_1);
            _mm_storeu_si128(dst.add(y * BPS).cast(), _mm_packus_epi16(out_0, out_1));
        }
    }
}

//------------------------------------------------------------------------------
// Luma 16x16

/// Fills a 16x16 block with `values`.
///
/// # Safety
///
/// Sixteen bytes are writable in each of sixteen rows, `BPS` apart, from
/// `dst`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn put16(values: __m128i, dst: *mut u8) {
    for y in 0..16 {
        // SAFETY: the caller guarantees rows 0 to 15.
        unsafe { _mm_storeu_si128(dst.add(y * BPS).cast(), values) }
    }
}

/// Fills an 8x8 block with the first half of `values`.
///
/// # Safety
///
/// Eight bytes are writable in each of eight rows, `BPS` apart, from `dst`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn put8x8uv(values: __m128i, dst: *mut u8) {
    for y in 0..8 {
        // SAFETY: the caller guarantees rows 0 to 7.
        unsafe { _mm_storel_epi64(dst.add(y * BPS).cast(), values) }
    }
}

/// The sum of the pixels left of the first `rows` rows.
///
/// # Safety
///
/// The byte before each of those rows of `dst` is readable.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn sum_left(dst: *const u8, rows: usize) -> i32 {
    let mut sum = 0;
    for y in 0..rows {
        // SAFETY: the caller guarantees the byte.
        sum += i32::from(unsafe { dst.add(y * BPS).sub(1).read() });
    }
    sum
}

/// The sum of the sixteen pixels above the block.
///
/// # Safety
///
/// The sixteen bytes `BPS` before `dst` are readable.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn sum_top16(dst: *const u8) -> i32 {
    // SAFETY: the caller guarantees the sixteen bytes.
    let top = unsafe { _mm_loadu_si128(dst.sub(BPS).cast()) };
    let sad8x2 = _mm_sad_epu8(top, _mm_setzero_si128());
    // sum the two sads: sad8x2[0:1] + sad8x2[8:9]
    _mm_cvtsi128_si32(_mm_add_epi16(sad8x2, _mm_shuffle_epi32::<2>(sad8x2)))
}

/// The sum of the eight pixels above the block.
///
/// # Safety
///
/// The eight bytes `BPS` before `dst` are readable.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn sum_top8(dst: *const u8) -> i32 {
    // SAFETY: the caller guarantees the eight bytes.
    let top = unsafe { _mm_loadl_epi64(dst.sub(BPS).cast()) };
    _mm_cvtsi128_si32(_mm_sad_epu8(top, _mm_setzero_si128()))
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn ve16(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above and sixteen rows of sixteen
    // bytes.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        put16(_mm_loadu_si128(dst.sub(BPS).cast()), dst);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn he16(buf: &mut [u8], off: usize) {
    for y in 0..16 {
        // SAFETY: `PredictFn` promises the byte before each of the sixteen
        // rows and sixteen bytes in it.
        unsafe {
            let dst = buf.as_mut_ptr().add(off + y * BPS);
            let values = _mm_set1_epi8(dst.sub(1).read() as i8);
            _mm_storeu_si128(dst.cast(), values);
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn dc16(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above, the column to the left and
    // sixteen rows of sixteen bytes.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let dc = sum_top16(dst) + sum_left(dst, 16) + 16;
        put16(_mm_set1_epi8((dc >> 5) as i8), dst);
    }
}

/// DC with top samples unavailable.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn dc16_no_top(buf: &mut [u8], off: usize) {
    // SAFETY: as in `dc16`.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let dc = sum_left(dst, 16) + 8;
        put16(_mm_set1_epi8((dc >> 4) as i8), dst);
    }
}

/// DC with left samples unavailable.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn dc16_no_left(buf: &mut [u8], off: usize) {
    // SAFETY: as in `dc16`.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let dc = sum_top16(dst) + 8;
        put16(_mm_set1_epi8((dc >> 4) as i8), dst);
    }
}

/// DC with no top and left samples.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn dc16_no_top_left(buf: &mut [u8], off: usize) {
    // SAFETY: as in `dc16`.
    unsafe { put16(_mm_set1_epi8(SIGN_BIT), buf.as_mut_ptr().add(off)) }
}

//------------------------------------------------------------------------------
// Chroma

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn ve8uv(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above and eight rows of eight bytes.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        put8x8uv(_mm_loadl_epi64(dst.sub(BPS).cast()), dst);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn he8uv(buf: &mut [u8], off: usize) {
    for y in 0..8 {
        // SAFETY: `PredictFn` promises eight rows of eight bytes and the byte
        // before each.
        unsafe {
            let dst = buf.as_mut_ptr().add(off + y * BPS);
            let left = _mm_set1_epi8(dst.sub(1).read() as i8);
            _mm_storel_epi64(dst.cast(), left);
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn dc8uv(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above, the column to the left and
    // eight rows of eight bytes.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let dc = sum_top8(dst) + sum_left(dst, 8) + 8;
        put8x8uv(_mm_set1_epi8((dc >> 4) as i8), dst);
    }
}

/// DC with no left samples.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn dc8uv_no_left(buf: &mut [u8], off: usize) {
    // SAFETY: as in `dc8uv`.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let dc = sum_top8(dst) + 4;
        put8x8uv(_mm_set1_epi8((dc >> 3) as i8), dst);
    }
}

/// DC with no top samples.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn dc8uv_no_top(buf: &mut [u8], off: usize) {
    // SAFETY: as in `dc8uv`.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let dc = sum_left(dst, 8) + 4;
        put8x8uv(_mm_set1_epi8((dc >> 3) as i8), dst);
    }
}

/// DC with nothing.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn dc8uv_no_top_left(buf: &mut [u8], off: usize) {
    // SAFETY: as in `dc8uv`.
    unsafe { put8x8uv(_mm_set1_epi8(SIGN_BIT), buf.as_mut_ptr().add(off)) }
}
