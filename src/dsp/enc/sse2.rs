// Ported from libwebp 1.6.0 (4fa2191): src/dsp/enc_sse2.c,
// src/dsp/cost_sse2.c, src/dsp/ssim_sse2.c, src/dsp/common_sse2.h
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; pointers became slices;
// rows of 4x4 blocks are loaded 4 bytes at a time, so that nothing is read past
// a block; the 4x4 predictions that have no vector code are the portable ones;
// squared errors are accumulated 16 bytes a step; the texture distortion of a
// macroblock takes four blocks at a time; the histogram transforms blocks in
// pairs and only counts the bins that matter; the residual cost computes the
// place of each cost with vectors, and the fixed costs are part of the others;
// the source of a 4x4 block is loaded and transformed once for its ten
// predictions; what is around the trellis search is new; the quantisation of two
// blocks counts their levels; bounds are checked once for a block; what `avx2.rs`
// compiles again is always inlined; the quantiser multiplies in a way of its own
// on WebAssembly.

//! The lossy encoder's kernels for x86 SSE2.

// `intra4_trials` is for `sse41.rs` too, where `weighted_sums` is unsafe.
#![allow(unused_unsafe)]

use crate::dsp::sse::*;

use super::cost::{BAND_START, CTX_STRIDE, residual_cost_at};
use super::ssim::{DistoStats, ssim_from_stats};
use super::trellis::{MAX_TWICE_LEVEL, TrellisCoeffs, positions, search};
use super::*;

/// The immediate of a shuffle that picks the lanes `z`, `y`, `x`, `w`, from the
/// highest to the lowest.
pub(super) const fn shuffle(z: i32, y: i32, x: i32, w: i32) -> i32 {
    (z << 6) | (y << 4) | (x << 2) | w
}

//------------------------------------------------------------------------------
// Kernels for more than one instruction set
//
// A function with `#[target_feature]` cannot be `#[inline(always)]`, and one that
// is only `#[inline]` may stay a call. Called from a kernel of a newer set, it
// would then be the code of the older set. So what is compiled again for AVX2 has
// its body in an `#[inline(always)]` function that names no instruction set and
// takes that of its caller, and so have the larger parts of it. A closure in a
// body has no instruction set either, and may stay a call: use none for what
// needs more than SSE2.

/// Defines kernels as such bodies compiled for an instruction set, which has to
/// include the one that the bodies need.
macro_rules! compile_for {
    ($feature:literal: $($name:ident = $body:path = ($($arg:ident: $ty:ty),*) $(-> $ret:ty)?;)*) => {
        $(
            #[inline]
            #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = $feature))]
            pub(super) fn $name($($arg: $ty),*) $(-> $ret)? {
                // SAFETY: this function has the instructions that the body needs.
                unsafe { $body($($arg),*) }
            }
        )*
    };
}
pub(super) use compile_for;

compile_for! { "sse2":
    ftransform = ftransform_body = (src: &[u8], reference: &[u8], out: &mut [i16]);
    ftransform_wht = ftransform_wht_body = (input: &[i16; 256], out: &mut [i16; 16]);
    intra16_preds = intra16_preds_body = (dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>);
    intra_chroma_preds = intra_chroma_preds_body =
        (dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>);
    get_residual_cost = get_residual_cost_body = (ctx0: usize, res: &Vp8Residual) -> i32;
    last_non_zero = last_non_zero_body = (coeffs: &[i16; 16]) -> i32;
}

//------------------------------------------------------------------------------
// Loads and stores

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn load16(src: &[u8]) -> __m128i {
    let src = &src[..16];
    // SAFETY: `src` is 16 bytes and the load needs no alignment.
    unsafe { _mm_loadu_si128(src.as_ptr().cast()) }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn load8(src: &[u8]) -> __m128i {
    let src = &src[..8];
    // SAFETY: `src` is 8 bytes and the load needs no alignment.
    unsafe { _mm_loadl_epi64(src.as_ptr().cast()) }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn load4(src: &[u8]) -> __m128i {
    let src = &src[..4];
    _mm_cvtsi32_si128(i32::from_ne_bytes([src[0], src[1], src[2], src[3]]))
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn store16(dst: &mut [u8], v: __m128i) {
    let dst = &mut dst[..16];
    // SAFETY: `dst` is 16 writable bytes and the store needs no alignment.
    unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), v) }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn store8(dst: &mut [u8], v: __m128i) {
    let dst = &mut dst[..8];
    // SAFETY: `dst` is 8 writable bytes and the store needs no alignment.
    unsafe { _mm_storel_epi64(dst.as_mut_ptr().cast(), v) }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn store4(dst: &mut [u8], v: __m128i) {
    dst[..4].copy_from_slice(&_mm_cvtsi128_si32(v).to_ne_bytes());
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn load_s16(src: &[i16]) -> __m128i {
    let src = &src[..8];
    // SAFETY: `src` is 8 values, 16 bytes, and the load needs no alignment.
    unsafe { _mm_loadu_si128(src.as_ptr().cast()) }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn store_s16(dst: &mut [i16], v: __m128i) {
    let dst = &mut dst[..8];
    // SAFETY: `dst` is 8 writable values, 16 bytes, and the store needs no
    // alignment.
    unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), v) }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn load_u16(src: &[u16]) -> __m128i {
    let src = &src[..8];
    // SAFETY: `src` is 8 values, 16 bytes, and the load needs no alignment.
    unsafe { _mm_loadu_si128(src.as_ptr().cast()) }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn store_u16(dst: &mut [u16], v: __m128i) {
    let dst = &mut dst[..8];
    // SAFETY: `dst` is 8 writable values, 16 bytes, and the store needs no
    // alignment.
    unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), v) }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn load_u32(src: &[u32]) -> __m128i {
    let src = &src[..4];
    // SAFETY: `src` is 4 values, 16 bytes, and the load needs no alignment.
    unsafe { _mm_loadu_si128(src.as_ptr().cast()) }
}

/// Stores the lower two 32-bit values.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn store_two_s32(dst: &mut [i32; 2], v: __m128i) {
    // SAFETY: `dst` is 8 writable bytes and the store needs no alignment.
    unsafe { _mm_storel_epi64(dst.as_mut_ptr().cast(), v) }
}

/// The sum of the four 32-bit values of `a`, then that of `b`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn two_sums(a: __m128i, b: __m128i) -> __m128i {
    let sums = _mm_add_epi32(_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
    _mm_add_epi32(sums, _mm_srli_si128::<8>(sums))
}

/// The sum of the four 32-bit values.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn horizontal_add32b(m: __m128i) -> i32 {
    let b = _mm_add_epi32(m, _mm_srli_si128::<8>(m));
    let c = _mm_add_epi32(b, _mm_srli_si128::<4>(b));
    _mm_cvtsi128_si32(c)
}

// Return the sum of all the 8b in the register.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn horizontal_add8b(a: __m128i) -> i32 {
    let sad8x2 = _mm_sad_epu8(a, _mm_setzero_si128());
    // sum the two sads: sad8x2[0:1] + sad8x2[8:9]
    let sum = _mm_add_epi32(sad8x2, _mm_shuffle_epi32::<2>(sad8x2));
    _mm_cvtsi128_si32(sum)
}

// Transpose two 4x4 16b matrices horizontally stored in registers.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn transpose_2_4x4_16b(v: [__m128i; 4]) -> [__m128i; 4] {
    // Transpose the two 4x4.
    // a00 a01 a02 a03   b00 b01 b02 b03
    // a10 a11 a12 a13   b10 b11 b12 b13
    // a20 a21 a22 a23   b20 b21 b22 b23
    // a30 a31 a32 a33   b30 b31 b32 b33
    let transpose0_0 = _mm_unpacklo_epi16(v[0], v[1]);
    let transpose0_1 = _mm_unpacklo_epi16(v[2], v[3]);
    let transpose0_2 = _mm_unpackhi_epi16(v[0], v[1]);
    let transpose0_3 = _mm_unpackhi_epi16(v[2], v[3]);
    // a00 a10 a01 a11   a02 a12 a03 a13
    // a20 a30 a21 a31   a22 a32 a23 a33
    // b00 b10 b01 b11   b02 b12 b03 b13
    // b20 b30 b21 b31   b22 b32 b23 b33
    let transpose1_0 = _mm_unpacklo_epi32(transpose0_0, transpose0_1);
    let transpose1_1 = _mm_unpacklo_epi32(transpose0_2, transpose0_3);
    let transpose1_2 = _mm_unpackhi_epi32(transpose0_0, transpose0_1);
    let transpose1_3 = _mm_unpackhi_epi32(transpose0_2, transpose0_3);
    // a00 a10 a20 a30 a01 a11 a21 a31
    // b00 b10 b20 b30 b01 b11 b21 b31
    // a02 a12 a22 a32 a03 a13 a23 a33
    // b02 b12 a22 b32 b03 b13 b23 b33
    [
        _mm_unpacklo_epi64(transpose1_0, transpose1_1),
        _mm_unpackhi_epi64(transpose1_0, transpose1_1),
        _mm_unpacklo_epi64(transpose1_2, transpose1_3),
        _mm_unpackhi_epi64(transpose1_2, transpose1_3),
    ]
    // a00 a10 a20 a30   b00 b10 b20 b30
    // a01 a11 a21 a31   b01 b11 b21 b31
    // a02 a12 a22 a32   b02 b12 b22 b32
    // a03 a13 a23 a33   b03 b13 b23 b33
}

//------------------------------------------------------------------------------
// Transforms (Paragraph 14.4)

// This implementation makes use of 16-bit fixed point versions of two
// multiply constants:
//    K1 = sqrt(2) * cos (pi/8) ~= 85627 / 2^16
//    K2 = sqrt(2) * sin (pi/8) ~= 35468 / 2^16
//
// To be able to use signed 16-bit integers, we use the following trick to
// have constants within range:
// - Associated constants are obtained by subtracting the 16-bit fixed point
//   version of one:
//      k = K - (1 << 16)  =>  K = k + (1 << 16)
//      K1 = 85267  =>  k1 =  20091
//      K2 = 35468  =>  k2 = -30068
// - The multiplication of a variable by a constant become the sum of the
//   variable and the multiplication of that variable by the associated
//   constant:
//      (x * K) >> 16 = (x * (k + (1 << 16))) >> 16 = ((x * k ) >> 16) + x
pub(super) const K1: i16 = 20091;
pub(super) const K2: i16 = -30068;

// Does one inverse transform.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn itransform_one(reference: &[u8], input: &[i16], dst: &mut [u8]) {
    // One check for each buffer.
    let (reference, input) = (&reference[..3 * BPS + 4], &input[..16]);
    let dst = &mut dst[..3 * BPS + 4];
    let k1k2 = _mm_set_epi16(K2, K2, K2, K2, K1, K1, K1, K1);
    let k2k1 = _mm_set_epi16(K1, K1, K1, K1, K2, K2, K2, K2);
    let zero = _mm_setzero_si128();
    let zero_four = _mm_set_epi16(0, 0, 0, 0, 4, 4, 4, 4);

    // One pass over [v0 v1] and [v2 v3], before the transpose.
    let pass = |v01: __m128i, v23: __m128i, v1: __m128i, v3: __m128i| {
        // First pass, c and d calculations are longer because of the "trick"
        // multiplications.
        // c = MUL(v1, K2) - MUL(v3, K1) = MUL(v1, k2) - MUL(v3, k1) + v1 - v3
        // d = MUL(v1, K1) + MUL(v3, K2) = MUL(v1, k1) + MUL(v3, k2) + v1 + v3
        let a_d3 = _mm_add_epi16(v01, v23);
        let b_c3 = _mm_sub_epi16(v01, v23);
        let c1d1 = _mm_mulhi_epi16(v1, k2k1);
        let c2d2 = _mm_mulhi_epi16(v3, k1k2);
        let c3 = _mm_unpackhi_epi64(b_c3, b_c3);
        let c4 = _mm_sub_epi16(c1d1, c2d2);
        let c = _mm_add_epi16(c3, c4);
        let d4u = _mm_add_epi16(c1d1, c2d2);
        let du = _mm_add_epi16(a_d3, d4u);
        let d = _mm_unpackhi_epi64(du, du);

        // Second pass.
        let comb_ab = _mm_unpacklo_epi64(a_d3, b_c3);
        let comb_dc = _mm_unpacklo_epi64(d, c);

        let tmp01 = _mm_add_epi16(comb_ab, comb_dc);
        let tmp32 = _mm_sub_epi16(comb_ab, comb_dc);
        let tmp23 = _mm_shuffle_epi32::<{ shuffle(1, 0, 3, 2) }>(tmp32);
        (tmp01, tmp23)
    };
    let transpose = |v01: __m128i, v23: __m128i| {
        let transpose_0 = _mm_unpacklo_epi16(v01, v23);
        let transpose_1 = _mm_unpackhi_epi16(v01, v23);
        // a00 a20 a01 a21   a02 a22 a03 a23
        // a10 a30 a11 a31   a12 a32 a13 a33
        (
            _mm_unpacklo_epi16(transpose_0, transpose_1),
            _mm_unpackhi_epi16(transpose_0, transpose_1),
        )
        // a00 a10 a20 a30   a01 a11 a21 a31
        // a02 a12 a22 a32   a03 a13 a23 a33
    };

    // Load and concatenate the transform coefficients.
    let in01 = load_s16(input);
    let in23 = load_s16(&input[8..]);
    // a00 a10 a20 a30   a01 a11 a21 a31
    // a02 a12 a22 a32   a03 a13 a23 a33

    // Vertical pass and subsequent transpose.
    let in1 = _mm_unpackhi_epi64(in01, in01);
    let in3 = _mm_unpackhi_epi64(in23, in23);
    let (tmp01, tmp23) = pass(in01, in23, in1, in3);
    let (t01, t23) = transpose(tmp01, tmp23);

    // Horizontal pass and subsequent transpose.
    let t1 = _mm_unpackhi_epi64(t01, t01);
    let t3 = _mm_unpackhi_epi64(t23, t23);
    let dc = _mm_add_epi16(t01, zero_four);
    let (tmp01, tmp23) = pass(dc, t23, t1, t3);
    let shifted01 = _mm_srai_epi16::<3>(tmp01);
    let shifted23 = _mm_srai_epi16::<3>(tmp23);
    let (t01, t23) = transpose(shifted01, shifted23);

    // Add inverse transform to 'reference' and store.
    let ref01 = _mm_unpacklo_epi32(load4(reference), load4(&reference[BPS..]));
    let ref23 = _mm_unpacklo_epi32(load4(&reference[2 * BPS..]), load4(&reference[3 * BPS..]));
    // Convert to 16b.
    let ref01 = _mm_unpacklo_epi8(ref01, zero);
    let ref23 = _mm_unpacklo_epi8(ref23, zero);
    // Add the inverse transform(s).
    let ref01 = _mm_add_epi16(ref01, t01);
    let ref23 = _mm_add_epi16(ref23, t23);
    // Unsigned saturate to 8b.
    let ref0123 = _mm_packus_epi16(ref01, ref23);
    // Store four bytes/pixels per line.
    store4(dst, ref0123);
    store4(&mut dst[BPS..], _mm_srli_si128::<4>(ref0123));
    store4(&mut dst[2 * BPS..], _mm_srli_si128::<8>(ref0123));
    store4(&mut dst[3 * BPS..], _mm_srli_si128::<12>(ref0123));
}

// Does two inverse transforms. Gives the rows of what is to be added to the
// reference, each with four values of the first block, then four of the second.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn itransform_rows(input: &[i16]) -> [__m128i; 4] {
    let input = &input[..32];
    let k1 = _mm_set1_epi16(K1);
    let k2 = _mm_set1_epi16(K2);

    let pass = |in0: __m128i, in1: __m128i, in2: __m128i, in3: __m128i| {
        // First pass, c and d calculations are longer because of the "trick"
        // multiplications.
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

        // Second pass.
        [
            _mm_add_epi16(a, d),
            _mm_add_epi16(b, c),
            _mm_sub_epi16(b, c),
            _mm_sub_epi16(a, d),
        ]
    };

    // Load and concatenate the transform coefficients (we'll do two inverse
    // transforms in parallel).
    let tmp0 = load_s16(input);
    let tmp1 = load_s16(&input[8..]);
    let tmp2 = load_s16(&input[16..]);
    let tmp3 = load_s16(&input[24..]);
    let in0 = _mm_unpacklo_epi64(tmp0, tmp2);
    let in1 = _mm_unpackhi_epi64(tmp0, tmp2);
    let in2 = _mm_unpacklo_epi64(tmp1, tmp3);
    let in3 = _mm_unpackhi_epi64(tmp1, tmp3);
    // a00 a10 a20 a30   b00 b10 b20 b30
    // a01 a11 a21 a31   b01 b11 b21 b31
    // a02 a12 a22 a32   b02 b12 b22 b32
    // a03 a13 a23 a33   b03 b13 b23 b33

    // Vertical pass and subsequent transpose.
    let t = transpose_2_4x4_16b(pass(in0, in1, in2, in3));

    // Horizontal pass and subsequent transpose.
    let dc = _mm_add_epi16(t[0], _mm_set1_epi16(4));
    let tmp = pass(dc, t[1], t[2], t[3]);
    transpose_2_4x4_16b([
        _mm_srai_epi16::<3>(tmp[0]),
        _mm_srai_epi16::<3>(tmp[1]),
        _mm_srai_epi16::<3>(tmp[2]),
        _mm_srai_epi16::<3>(tmp[3]),
    ])
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn itransform_two(reference: &[u8], input: &[i16], dst: &mut [u8]) {
    let reference = &reference[..3 * BPS + 8];
    let dst = &mut dst[..3 * BPS + 8];
    // Add inverse transform to 'reference' and store.
    let zero = _mm_setzero_si128();
    for (y, t) in itransform_rows(input).into_iter().enumerate() {
        // Load eight bytes/pixels per line and convert to 16b.
        let row = _mm_unpacklo_epi8(load8(&reference[y * BPS..]), zero);
        // Add the inverse transform(s).
        let row = _mm_add_epi16(row, t);
        // Unsigned saturate to 8b.
        store8(&mut dst[y * BPS..], _mm_packus_epi16(row, row));
    }
}

// Does one or two inverse transforms.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn itransform(reference: &[u8], input: &[i16], dst: &mut [u8], do_two: bool) {
    if do_two {
        itransform_two(reference, input, dst);
    } else {
        itransform_one(reference, input, dst);
    }
}

#[inline(always)]
unsafe fn ftransform_pass1(in01: __m128i, in23: __m128i) -> (__m128i, __m128i) {
    // SAFETY: the caller has SSE2.
    unsafe {
        let k937 = _mm_set1_epi32(937);
        let k1812 = _mm_set1_epi32(1812);

        let k88p = _mm_set_epi16(8, 8, 8, 8, 8, 8, 8, 8);
        let k88m = _mm_set_epi16(-8, 8, -8, 8, -8, 8, -8, 8);
        let k5352_2217p = _mm_set_epi16(2217, 5352, 2217, 5352, 2217, 5352, 2217, 5352);
        let k5352_2217m = _mm_set_epi16(-5352, 2217, -5352, 2217, -5352, 2217, -5352, 2217);

        // in01 = 00 01 10 11 02 03 12 13
        // in23 = 20 21 30 31 22 23 32 33
        let shuf01_p = _mm_shufflehi_epi16::<{ shuffle(2, 3, 0, 1) }>(in01);
        let shuf23_p = _mm_shufflehi_epi16::<{ shuffle(2, 3, 0, 1) }>(in23);
        // 00 01 10 11 03 02 13 12
        // 20 21 30 31 23 22 33 32
        let s01 = _mm_unpacklo_epi64(shuf01_p, shuf23_p);
        let s32 = _mm_unpackhi_epi64(shuf01_p, shuf23_p);
        // 00 01 10 11 20 21 30 31
        // 03 02 13 12 23 22 33 32
        let a01 = _mm_add_epi16(s01, s32);
        let a32 = _mm_sub_epi16(s01, s32);
        // [d0 + d3 | d1 + d2 | ...] = [a0 a1 | a0' a1' | ... ]
        // [d0 - d3 | d1 - d2 | ...] = [a3 a2 | a3' a2' | ... ]

        let tmp0 = _mm_madd_epi16(a01, k88p); // [ (a0 + a1) << 3, ... ]
        let tmp2 = _mm_madd_epi16(a01, k88m); // [ (a0 - a1) << 3, ... ]
        let tmp1_1 = _mm_madd_epi16(a32, k5352_2217p);
        let tmp3_1 = _mm_madd_epi16(a32, k5352_2217m);
        let tmp1_2 = _mm_add_epi32(tmp1_1, k1812);
        let tmp3_2 = _mm_add_epi32(tmp3_1, k937);
        let tmp1 = _mm_srai_epi32::<9>(tmp1_2);
        let tmp3 = _mm_srai_epi32::<9>(tmp3_2);
        let s03 = _mm_packs_epi32(tmp0, tmp2);
        let s12 = _mm_packs_epi32(tmp1, tmp3);
        let s_lo = _mm_unpacklo_epi16(s03, s12); // 0 1 0 1 0 1...
        let s_hi = _mm_unpackhi_epi16(s03, s12); // 2 3 2 3 2 3
        let v23 = _mm_unpackhi_epi32(s_lo, s_hi);
        let out01 = _mm_unpacklo_epi32(s_lo, s_hi);
        let out32 = _mm_shuffle_epi32::<{ shuffle(1, 0, 3, 2) }>(v23); // 3 2 3 2 3 2..
        (out01, out32)
    }
}

#[inline(always)]
unsafe fn ftransform_pass2(v01: __m128i, v32: __m128i, out: &mut [i16]) {
    // SAFETY: the caller has SSE2.
    unsafe {
        let zero = _mm_setzero_si128();
        let seven = _mm_set1_epi16(7);
        let k5352_2217 = _mm_set_epi16(5352, 2217, 5352, 2217, 5352, 2217, 5352, 2217);
        let k2217_5352 = _mm_set_epi16(2217, -5352, 2217, -5352, 2217, -5352, 2217, -5352);
        let k12000_plus_one = _mm_set1_epi32(12000 + (1 << 16));
        let k51000 = _mm_set1_epi32(51000);

        // Same operations are done on the (0,3) and (1,2) pairs.
        // a3 = v0 - v3
        // a2 = v1 - v2
        let a32 = _mm_sub_epi16(v01, v32);
        let a22 = _mm_unpackhi_epi64(a32, a32);

        let b23 = _mm_unpacklo_epi16(a22, a32);
        let c1 = _mm_madd_epi16(b23, k5352_2217);
        let c3 = _mm_madd_epi16(b23, k2217_5352);
        let d1 = _mm_add_epi32(c1, k12000_plus_one);
        let d3 = _mm_add_epi32(c3, k51000);
        let e1 = _mm_srai_epi32::<16>(d1);
        let e3 = _mm_srai_epi32::<16>(d3);
        // f1 = ((b3 * 5352 + b2 * 2217 + 12000) >> 16)
        // f3 = ((b3 * 2217 - b2 * 5352 + 51000) >> 16)
        let f1 = _mm_packs_epi32(e1, e1);
        let f3 = _mm_packs_epi32(e3, e3);
        // g1 = f1 + (a3 != 0);
        // The compare will return (0xffff, 0) for (==0, !=0). To turn that into the
        // desired (0, 1), we add one earlier through k12000_plus_one.
        // -> g1 = f1 + 1 - (a3 == 0)
        let g1 = _mm_add_epi16(f1, _mm_cmpeq_epi16(a32, zero));

        // a0 = v0 + v3
        // a1 = v1 + v2
        let a01 = _mm_add_epi16(v01, v32);
        let a01_plus_7 = _mm_add_epi16(a01, seven);
        let a11 = _mm_unpackhi_epi64(a01, a01);
        let c0 = _mm_add_epi16(a01_plus_7, a11);
        let c2 = _mm_sub_epi16(a01_plus_7, a11);
        // d0 = (a0 + a1 + 7) >> 4;
        // d2 = (a0 - a1 + 7) >> 4;
        let d0 = _mm_srai_epi16::<4>(c0);
        let d2 = _mm_srai_epi16::<4>(c2);

        store_s16(out, _mm_unpacklo_epi64(d0, g1));
        store_s16(&mut out[8..], _mm_unpacklo_epi64(d2, f3));
    }
}

#[inline(always)]
pub(super) unsafe fn ftransform_body(src: &[u8], reference: &[u8], out: &mut [i16]) {
    // SAFETY: the caller has SSE2.
    unsafe {
        // One check for each buffer.
        let (src, reference) = (&src[..3 * BPS + 4], &reference[..3 * BPS + 4]);
        let out = &mut out[..16];
        let zero = _mm_setzero_si128();
        // Two rows as 16b, their pixels in the order 00 01 10 11 02 03 12 13.
        let rows = |src: &[u8], y: usize| {
            let row0 = load4(&src[y * BPS..]);
            let row1 = load4(&src[(y + 1) * BPS..]);
            _mm_unpacklo_epi8(_mm_unpacklo_epi16(row0, row1), zero)
        };

        // Compute the difference.
        let row01 = _mm_sub_epi16(rows(src, 0), rows(reference, 0));
        let row23 = _mm_sub_epi16(rows(src, 2), rows(reference, 2));

        // First pass
        let (v01, v32) = ftransform_pass1(row01, row23);

        // Second pass
        ftransform_pass2(v01, v32, out);
    }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn ftransform2(src: &[u8], reference: &[u8], out: &mut [i16]) {
    let src = &src[..3 * BPS + 8];
    let zero = _mm_setzero_si128();
    let row = |y: usize| _mm_unpacklo_epi8(load8(&src[y * BPS..]), zero);
    ftransform2_rows([row(0), row(1), row(2), row(3)], reference, out);
}

/// Two forward transforms, of 16-bit rows with four pixels of the first block,
/// then four of the second.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn ftransform2_rows(src: [__m128i; 4], reference: &[u8], out: &mut [i16]) {
    let reference = &reference[..3 * BPS + 8];
    let out = &mut out[..32];
    let zero = _mm_setzero_si128();
    // Load ref, convert to 16b and compute the difference.
    // -> 00 01 02 03  00' 01' 02' 03'
    let diff = |y: usize| {
        let reference = _mm_unpacklo_epi8(load8(&reference[y * BPS..]), zero);
        _mm_sub_epi16(src[y], reference)
    };
    let (diff0, diff1, diff2, diff3) = (diff(0), diff(1), diff(2), diff(3));

    // Unpack and shuffle
    // 00 01 02 03   0 0 0 0
    // 10 11 12 13   0 0 0 0
    // 20 21 22 23   0 0 0 0
    // 30 31 32 33   0 0 0 0
    let shuf01l = _mm_unpacklo_epi32(diff0, diff1);
    let shuf23l = _mm_unpacklo_epi32(diff2, diff3);
    let shuf01h = _mm_unpackhi_epi32(diff0, diff1);
    let shuf23h = _mm_unpackhi_epi32(diff2, diff3);

    // SAFETY: this function has SSE2.
    unsafe {
        // First pass
        let (v01l, v32l) = ftransform_pass1(shuf01l, shuf23l);
        let (v01h, v32h) = ftransform_pass1(shuf01h, shuf23h);

        // Second pass
        ftransform_pass2(v01l, v32l, out);
        ftransform_pass2(v01h, v32h, &mut out[16..]);
    }
}

#[inline(always)]
unsafe fn ftransform_wht_row(input: &[i16]) -> __m128i {
    // SAFETY: the caller has SSE2.
    unsafe {
        let mult = _mm_set_epi16(-1, 1, -1, 1, 1, 1, 1, 1);
        let src0 = _mm_cvtsi32_si128(input[0].into());
        let src1 = _mm_cvtsi32_si128(input[16].into());
        let src2 = _mm_cvtsi32_si128(input[2 * 16].into());
        let src3 = _mm_cvtsi32_si128(input[3 * 16].into());
        let a01 = _mm_unpacklo_epi16(src0, src1); // A0 A1 | ...
        let a23 = _mm_unpacklo_epi16(src2, src3); // A2 A3 | ...
        let b0 = _mm_adds_epi16(a01, a23); // a0 | a1 | ...
        let b1 = _mm_subs_epi16(a01, a23); // a3 | a2 | ...
        let c0 = _mm_unpacklo_epi32(b0, b1); // a0 | a1 | a3 | a2 | ...
        let c1 = _mm_unpacklo_epi32(b1, b0); // a3 | a2 | a0 | a1 | ...
        let d = _mm_unpacklo_epi64(c0, c1); // a0 a1 a3 a2 a3 a2 a0 a1
        _mm_madd_epi16(d, mult)
    }
}

#[inline(always)]
pub(super) unsafe fn ftransform_wht_body(input: &[i16; 256], out: &mut [i16; 16]) {
    // SAFETY: the caller has SSE2.
    unsafe {
        // Input is 12b signed.
        // Rows are 14b signed.
        let row0 = ftransform_wht_row(input);
        let row1 = ftransform_wht_row(&input[64..]);
        let row2 = ftransform_wht_row(&input[2 * 64..]);
        let row3 = ftransform_wht_row(&input[3 * 64..]);

        // The a* are 15b signed.
        let a0 = _mm_add_epi32(row0, row2);
        let a1 = _mm_add_epi32(row1, row3);
        let a2 = _mm_sub_epi32(row1, row3);
        let a3 = _mm_sub_epi32(row0, row2);
        let a0a3 = _mm_packs_epi32(a0, a3);
        let a1a2 = _mm_packs_epi32(a1, a2);

        // The b* are 16b signed.
        let b0b1 = _mm_add_epi16(a0a3, a1a2);
        let b3b2 = _mm_sub_epi16(a0a3, a1a2);
        let tmp_b2b3 = _mm_unpackhi_epi64(b3b2, b3b2);
        let b2b3 = _mm_unpacklo_epi64(tmp_b2b3, b3b2);

        store_s16(out, _mm_srai_epi16::<1>(b0b1));
        store_s16(&mut out[8..], _mm_srai_epi16::<1>(b2b3));
    }
}

//------------------------------------------------------------------------------
// Compute susceptibility based on DCT-coeff histograms:
// the higher, the "easier" the macroblock is to compress.

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn abs16(v: __m128i) -> __m128i {
    _mm_max_epi16(v, _mm_sub_epi16(_mm_setzero_si128(), v))
}

/// The last bin that is not empty.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn last_bin(bins: &Bins) -> u8 {
    let max = |max, bins: &[u8; 16]| _mm_max_epu8(max, load16(bins));
    let v = bins.blocks().iter().fold(_mm_setzero_si128(), max);
    let v = _mm_max_epu8(v, _mm_srli_si128::<8>(v));
    let v = _mm_max_epu8(v, _mm_srli_si128::<4>(v));
    let v = _mm_max_epu8(v, _mm_srli_si128::<2>(v));
    let v = _mm_max_epu8(v, _mm_srli_si128::<1>(v));
    _mm_cvtsi128_si32(v) as u8
}

/// The histogram of `bins`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn histogram(bins: &Bins) -> Vp8Histogram {
    let zero = _mm_setzero_si128();
    bins.histogram(last_bin(bins), |bin| {
        let bin = _mm_set1_epi8(bin as i8);
        let mut counts = zero;
        for bins in bins.groups::<4>() {
            let [a, b, c, d] = [0, 1, 2, 3].map(|i| _mm_cmpeq_epi8(load16(&bins[i]), bin));
            // Each match is -1.
            let sum = _mm_add_epi8(_mm_add_epi8(a, b), _mm_add_epi8(c, d));
            counts = _mm_sub_epi8(counts, sum);
        }
        let counts = _mm_sad_epu8(counts, zero);
        _mm_cvtsi128_si32(_mm_add_epi32(counts, _mm_unpackhi_epi64(counts, counts)))
    })
}

/// Takes the first block off `blocks`, or the first two if the second one is to
/// the right of the first. Gives the offset of the first and whether there are
/// two.
#[inline(always)]
pub(super) fn next_blocks(blocks: &mut &[usize]) -> Option<(usize, bool)> {
    let (&scan, rest) = blocks.split_first()?;
    *blocks = rest;
    let two = rest.first() == Some(&(scan + 4));
    if two {
        *blocks = &rest[1..];
    }
    Some((scan, two))
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn collect_histogram(
    reference: &[u8],
    pred: &[u8],
    start_block: usize,
    end_block: usize,
) -> Vp8Histogram {
    let max_coeff_thresh = _mm_set1_epi8(MAX_COEFF_THRESH as i8);
    let mut bins = Bins::new();
    let mut blocks = &DSP_SCAN[start_block..end_block];
    while let Some((scan, two)) = next_blocks(&mut blocks) {
        let mut out = [0i16; 32];
        let out = if two {
            ftransform2(&reference[scan..], &pred[scan..], &mut out);
            &mut out[..]
        } else {
            ftransform(&reference[scan..], &pred[scan..], &mut out);
            &mut out[..16]
        };

        // Convert coefficients to bin.
        for out in out.as_chunks::<16>().0 {
            // v = abs(out) >> 3
            let [low, high] = [0, 8].map(|i| _mm_srai_epi16::<3>(abs16(load_s16(&out[i..]))));
            // bin = min(v, MAX_COEFF_THRESH)
            let v = _mm_min_epu8(_mm_packus_epi16(low, high), max_coeff_thresh);
            store16(bins.next(), v);
        }
    }
    histogram(&bins)
}

//------------------------------------------------------------------------------
// Intra predictions

/// Fills a `SIZE` by `SIZE` block with rows of `values`.
#[inline(always)]
unsafe fn put<const SIZE: usize>(dst: &mut [u8], values: __m128i) {
    // SAFETY: the caller has SSE2.
    unsafe {
        // One check for all the rows.
        let dst = &mut dst[..(SIZE - 1) * BPS + SIZE];
        for y in 0..SIZE {
            store_row::<SIZE>(&mut dst[y * BPS..], values);
        }
    }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn store_row<const SIZE: usize>(dst: &mut [u8], values: __m128i) {
    if SIZE == 8 {
        store8(dst, values);
    } else {
        store16(dst, values);
    }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn load_row<const SIZE: usize>(src: &[u8]) -> __m128i {
    if SIZE == 8 { load8(src) } else { load16(src) }
}

#[inline(always)]
unsafe fn vertical_pred<const SIZE: usize>(dst: &mut [u8], top: Option<&[u8]>) {
    // SAFETY: the caller has SSE2.
    unsafe {
        // One `put` for both cases, which keeps this small enough to be inlined.
        let values = match top {
            Some(top) => load_row::<SIZE>(top),
            None => _mm_set1_epi8(127),
        };
        put::<SIZE>(dst, values);
    }
}

#[inline(always)]
unsafe fn horizontal_pred<const SIZE: usize>(dst: &mut [u8], left: Option<&[u8]>) {
    // SAFETY: the caller has SSE2.
    unsafe {
        let Some(left) = left else {
            return put::<SIZE>(dst, _mm_set1_epi8(129u8 as i8));
        };
        let dst = &mut dst[..(SIZE - 1) * BPS + SIZE];
        for (y, &v) in left[1..=SIZE].iter().enumerate() {
            store_row::<SIZE>(&mut dst[y * BPS..], _mm_set1_epi8(v as i8));
        }
    }
}

#[inline(always)]
unsafe fn tm<const SIZE: usize>(dst: &mut [u8], left: &[u8], top: &[u8]) {
    // SAFETY: the caller has SSE2.
    unsafe {
        let dst = &mut dst[..(SIZE - 1) * BPS + SIZE];
        let zero = _mm_setzero_si128();
        let top_values = load_row::<SIZE>(top);
        let top_base_0 = _mm_unpacklo_epi8(top_values, zero);
        let top_base_1 = _mm_unpackhi_epi8(top_values, zero);
        for (y, &v) in left[1..=SIZE].iter().enumerate() {
            let base = _mm_set1_epi16(i16::from(v) - i16::from(left[0]));
            let out_0 = _mm_add_epi16(base, top_base_0);
            let out_1 = _mm_add_epi16(base, top_base_1);
            store_row::<SIZE>(&mut dst[y * BPS..], _mm_packus_epi16(out_0, out_1));
        }
    }
}

#[inline(always)]
unsafe fn true_motion<const SIZE: usize>(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>) {
    // SAFETY: the caller has SSE2.
    unsafe {
        match (left, top) {
            (Some(left), Some(top)) => tm::<SIZE>(dst, left, top),
            (Some(_), None) => horizontal_pred::<SIZE>(dst, left),
            // true motion without left samples (hence: with default 129 value)
            // is equivalent to VE prediction where you just copy the top samples.
            // Note that if top samples are not available, the default value is
            // then 129, and not 127 as in the VerticalPred case.
            (None, Some(_)) => vertical_pred::<SIZE>(dst, top),
            (None, None) => put::<SIZE>(dst, _mm_set1_epi8(129u8 as i8)),
        }
    }
}

#[inline(always)]
unsafe fn dc_mode<const SIZE: usize>(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>) {
    // SAFETY: the caller has SSE2.
    unsafe {
        let shift = if SIZE == 8 { 3 } else { 4 };
        let sum = |side: &[u8]| horizontal_add8b(load_row::<SIZE>(side));
        let dc = match (left, top) {
            // top and left present
            (Some(left), Some(top)) => (sum(top) + sum(&left[1..]) + (1 << shift)) >> (shift + 1),
            // top, but no left
            (None, Some(top)) => (sum(top) + (1 << (shift - 1))) >> shift,
            // left but no top
            (Some(left), None) => (sum(&left[1..]) + (1 << (shift - 1))) >> shift,
            // no top, no left, nothing.
            (None, None) => 0x80,
        };
        put::<SIZE>(dst, _mm_set1_epi8(dc as i8));
    }
}

//------------------------------------------------------------------------------
// 4x4 predictions

// We use the following 8b-arithmetic tricks:
//     (a + 2 * b + c + 2) >> 2 = (AC + b + 1) >> 1
//   where: AC = (a + c) >> 1 = [(a + c + 1) >> 1] - [(a^c) & 1]
// and:
//     (a + 2 * b + c + 2) >> 2 = (AB + BC + 1) >> 1 - (ab|bc)&lsb
//   where: AC = (a + b + 1) >> 1,   BC = (b + c + 1) >> 1
//   and ab = a ^ b, bc = b ^ c, lsb = (AC^BC)&1

/// `(a + 2 * b + c + 2) >> 2`, by the first trick.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn avg3(a: __m128i, b: __m128i, c: __m128i) -> __m128i {
    let avg1 = _mm_avg_epu8(a, c);
    let lsb = _mm_and_si128(_mm_xor_si128(a, c), _mm_set1_epi8(1));
    let avg2 = _mm_subs_epu8(avg1, lsb);
    _mm_avg_epu8(avg2, b)
}

// vertical
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn ve4(dst: &mut [u8], edge: &[u8]) {
    let abcdefgh = load8(&edge[4..]);
    let bcdefgh0 = _mm_srli_si128::<1>(abcdefgh);
    let cdefgh00 = _mm_srli_si128::<2>(abcdefgh);
    let avg = avg3(abcdefgh, bcdefgh0, cdefgh00);
    for y in 0..4 {
        store4(&mut dst[y * BPS..], avg);
    }
}

// Down-Left
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn ld4(dst: &mut [u8], edge: &[u8]) {
    let abcdefgh = load8(&edge[5..]);
    let bcdefgh0 = _mm_srli_si128::<1>(abcdefgh);
    let cdefgh00 = _mm_srli_si128::<2>(abcdefgh);
    let cdefghh0 = _mm_insert_epi16::<3>(cdefgh00, edge[12].into());
    let abcdefg = avg3(abcdefgh, bcdefgh0, cdefghh0);
    store4(dst, abcdefg);
    store4(&mut dst[BPS..], _mm_srli_si128::<1>(abcdefg));
    store4(&mut dst[2 * BPS..], _mm_srli_si128::<2>(abcdefg));
    store4(&mut dst[3 * BPS..], _mm_srli_si128::<3>(abcdefg));
}

// Vertical-Right
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn vr4(dst: &mut [u8], edge: &[u8]) {
    let [k, j, i, x] = [1, 2, 3, 4].map(|at| i32::from(edge[at]));
    let xabcd = load8(&edge[4..]);
    let abcd0 = _mm_srli_si128::<1>(xabcd);
    let abcd = _mm_avg_epu8(xabcd, abcd0);
    let ixabcd = _mm_insert_epi16::<0>(_mm_slli_si128::<1>(xabcd), i | (x << 8));
    let efgh = avg3(ixabcd, xabcd, abcd0);
    store4(dst, abcd);
    store4(&mut dst[BPS..], efgh);
    store4(&mut dst[2 * BPS..], _mm_slli_si128::<1>(abcd));
    store4(&mut dst[3 * BPS..], _mm_slli_si128::<1>(efgh));

    // these two are hard to implement in SSE2, so we keep the portable version:
    dst[2 * BPS] = portable::avg3(j, i, x);
    dst[3 * BPS] = portable::avg3(k, j, i);
}

// Vertical-Left
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn vl4(dst: &mut [u8], edge: &[u8]) {
    let one = _mm_set1_epi8(1);
    let abcdefgh = load8(&edge[5..]);
    let bcdefgh_ = _mm_srli_si128::<1>(abcdefgh);
    let cdefgh__ = _mm_srli_si128::<2>(abcdefgh);
    let avg1 = _mm_avg_epu8(abcdefgh, bcdefgh_);
    let avg2 = _mm_avg_epu8(cdefgh__, bcdefgh_);
    let avg3 = _mm_avg_epu8(avg1, avg2);
    let lsb1 = _mm_and_si128(_mm_xor_si128(avg1, avg2), one);
    let ab = _mm_xor_si128(abcdefgh, bcdefgh_);
    let bc = _mm_xor_si128(cdefgh__, bcdefgh_);
    let abbc = _mm_or_si128(ab, bc);
    let lsb2 = _mm_and_si128(abbc, lsb1);
    let avg4 = _mm_subs_epu8(avg3, lsb2);
    let extra_out = _mm_cvtsi128_si32(_mm_srli_si128::<4>(avg4)) as u32;
    store4(dst, avg1);
    store4(&mut dst[BPS..], avg4);
    store4(&mut dst[2 * BPS..], _mm_srli_si128::<1>(avg1));
    store4(&mut dst[3 * BPS..], _mm_srli_si128::<1>(avg4));

    // these two are hard to get and irregular
    dst[3 + 2 * BPS] = extra_out as u8;
    dst[3 + 3 * BPS] = (extra_out >> 8) as u8;
}

// Down-right
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn rd4(dst: &mut [u8], edge: &[u8]) {
    let lkjixabc = load8(edge);
    let lkjixabcd = _mm_insert_epi16::<4>(lkjixabc, edge[8].into());
    let kjixabcd_ = _mm_srli_si128::<1>(lkjixabcd);
    let jixabcd__ = _mm_srli_si128::<2>(lkjixabcd);
    let abcdefg = avg3(jixabcd__, kjixabcd_, lkjixabcd);
    store4(&mut dst[3 * BPS..], abcdefg);
    store4(&mut dst[2 * BPS..], _mm_srli_si128::<1>(abcdefg));
    store4(&mut dst[BPS..], _mm_srli_si128::<2>(abcdefg));
    store4(dst, _mm_srli_si128::<3>(abcdefg));
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn tm4(dst: &mut [u8], edge: &[u8]) {
    let zero = _mm_setzero_si128();
    let top_base = _mm_unpacklo_epi8(load4(&edge[5..]), zero);
    for y in 0..4 {
        let base = _mm_set1_epi16(i16::from(edge[3 - y]) - i16::from(edge[4]));
        let out = _mm_packus_epi16(_mm_add_epi16(base, top_base), zero);
        store4(&mut dst[y * BPS..], out);
    }
}

// luma 4x4 prediction
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn intra4_preds(dst: &mut [u8], edge: &[u8]) {
    portable::dc4(&mut dst[I4DC4..], edge);
    tm4(&mut dst[I4TM4..], edge);
    ve4(&mut dst[I4VE4..], edge);
    portable::he4(&mut dst[I4HE4..], edge);
    rd4(&mut dst[I4RD4..], edge);
    vr4(&mut dst[I4VR4..], edge);
    ld4(&mut dst[I4LD4..], edge);
    vl4(&mut dst[I4VL4..], edge);
    portable::hd4(&mut dst[I4HD4..], edge);
    portable::hu4(&mut dst[I4HU4..], edge);
}

// Chroma 8x8 prediction (paragraph 12.2)
#[inline(always)]
pub(super) unsafe fn intra_chroma_preds_body(
    dst: &mut [u8],
    left: Option<&[u8]>,
    top: Option<&[u8]>,
) {
    // SAFETY: the caller has SSE2.
    unsafe {
        // U block, then V block
        for (x, left_at) in [(0, 0), (8, 16)] {
            let dst = &mut dst[x..];
            let left = left.map(|left| &left[left_at..]);
            let top = top.map(|top| &top[x..]);
            dc_mode::<8>(&mut dst[C8DC8..], left, top);
            vertical_pred::<8>(&mut dst[C8VE8..], top);
            horizontal_pred::<8>(&mut dst[C8HE8..], left);
            true_motion::<8>(&mut dst[C8TM8..], left, top);
        }
    }
}

// luma 16x16 prediction (paragraph 12.3)
#[inline(always)]
pub(super) unsafe fn intra16_preds_body(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>) {
    // SAFETY: the caller has SSE2.
    unsafe {
        dc_mode::<16>(&mut dst[I16DC16..], left, top);
        vertical_pred::<16>(&mut dst[I16VE16..], top);
        horizontal_pred::<16>(&mut dst[I16HE16..], left);
        true_motion::<16>(&mut dst[I16TM16..], left, top);
    }
}

//------------------------------------------------------------------------------
// Metric

/// The squared differences of 16 bytes, as four partial sums.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn subtract_and_square(a: __m128i, b: __m128i) -> __m128i {
    // take abs(a-b) in 8b
    let a_b = _mm_subs_epu8(a, b);
    let b_a = _mm_subs_epu8(b, a);
    let abs_a_b = _mm_or_si128(a_b, b_a);
    // zero-extend to 16b
    let zero = _mm_setzero_si128();
    let c0 = _mm_unpacklo_epi8(abs_a_b, zero);
    let c1 = _mm_unpackhi_epi8(abs_a_b, zero);
    // multiply with self
    _mm_add_epi32(_mm_madd_epi16(c0, c0), _mm_madd_epi16(c1, c1))
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn sse_16xn(a: &[u8], b: &[u8], height: usize) -> i32 {
    let mut sum = _mm_setzero_si128();
    for y in 0..height {
        let (a, b) = (load16(&a[y * BPS..]), load16(&b[y * BPS..]));
        sum = _mm_add_epi32(sum, subtract_and_square(a, b));
    }
    horizontal_add32b(sum)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn sse16x16(a: &[u8], b: &[u8]) -> i32 {
    sse_16xn(a, b, 16)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn sse16x8(a: &[u8], b: &[u8]) -> i32 {
    sse_16xn(a, b, 8)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn sse8x8(a: &[u8], b: &[u8]) -> i32 {
    let zero = _mm_setzero_si128();
    let mut sum = zero;
    for y in 0..8 {
        let a = _mm_unpacklo_epi8(load8(&a[y * BPS..]), zero);
        let b = _mm_unpacklo_epi8(load8(&b[y * BPS..]), zero);
        // subtract
        let c = _mm_subs_epi16(a, b);
        // multiply/accumulate with self
        sum = _mm_add_epi32(sum, _mm_madd_epi16(c, c));
    }
    horizontal_add32b(sum)
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn sse4x4(a: &[u8], b: &[u8]) -> i32 {
    let zero = _mm_setzero_si128();
    let mut sum = zero;
    for y in [0, 2] {
        // Combine pair of lines and convert to 16b.
        let a = _mm_unpacklo_epi32(load4(&a[y * BPS..]), load4(&a[(y + 1) * BPS..]));
        let b = _mm_unpacklo_epi32(load4(&b[y * BPS..]), load4(&b[(y + 1) * BPS..]));
        let a = _mm_unpacklo_epi8(a, zero);
        let b = _mm_unpacklo_epi8(b, zero);
        // subtract, square and accumulate
        let d = _mm_subs_epi16(a, b);
        sum = _mm_add_epi32(sum, _mm_madd_epi16(d, d));
    }
    horizontal_add32b(sum)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn mean16x4(reference: &[u8], dc: &mut [u32; 4]) {
    let mask = _mm_set1_epi16(0x00ff);
    let mut sum = _mm_setzero_si128();
    for y in 0..4 {
        let a = load16(&reference[y * BPS..]);
        let b = _mm_srli_epi16::<8>(a); // hi byte
        let c = _mm_and_si128(a, mask); // lo byte
        sum = _mm_add_epi32(sum, _mm_add_epi32(b, c));
    }
    let mut tmp = [0i16; 8];
    store_s16(&mut tmp, sum);
    for (dc, tmp) in dc.iter_mut().zip(tmp.as_chunks::<2>().0) {
        *dc = tmp[0] as u32 + tmp[1] as u32;
    }
}

//------------------------------------------------------------------------------
// Texture distortion
//
// We try to match the spectral content (weighted) between source and
// reconstructed samples.

/// One Hadamard pass over two 4x4 blocks.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn hadamard_pass(tmp: [__m128i; 4]) -> [__m128i; 4] {
    // Calculate a and b (two 4x4 at once).
    let a0 = _mm_add_epi16(tmp[0], tmp[2]);
    let a1 = _mm_add_epi16(tmp[1], tmp[3]);
    let a2 = _mm_sub_epi16(tmp[1], tmp[3]);
    let a3 = _mm_sub_epi16(tmp[0], tmp[2]);
    [
        _mm_add_epi16(a0, a1),
        _mm_add_epi16(a3, a2),
        _mm_sub_epi16(a3, a2),
        _mm_sub_epi16(a0, a1),
    ]
}

/// The sum of the values of each register, without its sign and shifted right by
/// 5.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn abs_sums(d0: __m128i, d1: __m128i, d2: __m128i, d3: __m128i) -> __m128i {
    let d01 = _mm_add_epi32(_mm_unpacklo_epi32(d0, d1), _mm_unpackhi_epi32(d0, d1));
    let d23 = _mm_add_epi32(_mm_unpacklo_epi32(d2, d3), _mm_unpackhi_epi32(d2, d3));
    let sums = _mm_add_epi32(_mm_unpacklo_epi64(d01, d23), _mm_unpackhi_epi64(d01, d23));
    let sign = _mm_srai_epi32::<31>(sums);
    _mm_srai_epi32::<5>(_mm_sub_epi32(_mm_xor_si128(sums, sign), sign))
}

// Hadamard transform
// Returns the weighted sums of the absolute value of transformed coefficients,
// each in four parts.
// The rows hold four pixels of one picture, then four of the other.
// w[] contains a row-major 4 by 4 symmetric matrix.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn weighted_sums(rows: [__m128i; 4], w: &[u16; 16]) -> [__m128i; 2] {
    // a00 a01 a02 a03   b00 b01 b02 b03
    // a10 a11 a12 a13   b10 b11 b12 b13
    // a20 a21 a22 a23   b20 b21 b22 b23
    // a30 a31 a32 a33   b30 b31 b32 b33

    // Vertical pass first to avoid a transpose (vertical and horizontal passes
    // are commutative because w/WEIGHT_Y is symmetric) and subsequent transpose.
    let tmp = transpose_2_4x4_16b(hadamard_pass(rows));

    // Horizontal pass and weighted sums.
    let w_0 = load_u16(w);
    let w_8 = load_u16(&w[8..]);
    let b = hadamard_pass(tmp);

    // Separate the transforms of the two pictures.
    let a_b0 = abs16(_mm_unpacklo_epi64(b[0], b[1]));
    let a_b2 = abs16(_mm_unpacklo_epi64(b[2], b[3]));
    let b_b0 = abs16(_mm_unpackhi_epi64(b[0], b[1]));
    let b_b2 = abs16(_mm_unpackhi_epi64(b[2], b[3]));

    // weighted sums
    let a_sum = _mm_add_epi32(_mm_madd_epi16(a_b0, w_0), _mm_madd_epi16(a_b2, w_8));
    let b_sum = _mm_add_epi32(_mm_madd_epi16(b_b0, w_0), _mm_madd_epi16(b_b2, w_8));
    [a_sum, b_sum]
}

/// The difference of the weighted sums, in four parts.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn ttransform(rows: [__m128i; 4], w: &[u16; 16]) -> __m128i {
    let [a_sum, b_sum] = weighted_sums(rows, w);
    _mm_sub_epi32(a_sum, b_sum)
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn disto4x4(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    let (a, b) = (&a[..3 * BPS + 4], &b[..3 * BPS + 4]);
    // Load and combine inputs (we'll do two transforms in parallel).
    let row = |y: usize| {
        let in_ab = _mm_unpacklo_epi32(load4(&a[y * BPS..]), load4(&b[y * BPS..]));
        _mm_unpacklo_epi8(in_ab, _mm_setzero_si128())
    };
    let diff = ttransform([row(0), row(1), row(2), row(3)], w);
    horizontal_add32b(diff).abs() >> 5
}

// The sum of the distortions of 16 blocks, four at a time.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn disto16x16(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    let (a, b) = (&a[..15 * BPS + 16], &b[..15 * BPS + 16]);
    let zero = _mm_setzero_si128();
    let mut sum = zero;
    for y in 0..4 {
        // The rows of blocks 0 and 1, then those of blocks 2 and 3, each block
        // of `a` followed by the one of `b`.
        let mut low = [zero; 4];
        let mut high = [zero; 4];
        for i in 0..4 {
            let at = (4 * y + i) * BPS;
            let (a, b) = (load16(&a[at..]), load16(&b[at..]));
            low[i] = _mm_unpacklo_epi32(a, b);
            high[i] = _mm_unpackhi_epi32(a, b);
        }
        let first = |in_ab: __m128i| _mm_unpacklo_epi8(in_ab, zero);
        let second = |in_ab: __m128i| _mm_unpackhi_epi8(in_ab, zero);
        let d0 = ttransform(low.map(&first), w);
        let d1 = ttransform(low.map(&second), w);
        let d2 = ttransform(high.map(first), w);
        let d3 = ttransform(high.map(second), w);
        sum = _mm_add_epi32(sum, abs_sums(d0, d1, d2, d3));
    }
    horizontal_add32b(sum)
}

//------------------------------------------------------------------------------
// Quantization

/// `min((coeff * iq + bias) >> QFIX, MAX_LEVEL)` for the 8 values at `offset`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn quantdiv8(coeff: __m128i, mtx: &Vp8Matrix, offset: usize) -> __m128i {
    let iq = load_u16(&mtx.iq[offset..]);
    // doing calculations with 32b precision (QFIX=17)
    // out = (coeff * iQ)
    #[cfg(target_arch = "wasm32")]
    let [out_00, out_04] = products_epu16(coeff, iq);
    #[cfg(not(target_arch = "wasm32"))]
    let [out_00, out_04] = {
        let coeff_iq_h = _mm_mulhi_epu16(coeff, iq);
        let coeff_iq_l = _mm_mullo_epi16(coeff, iq);
        [
            _mm_unpacklo_epi16(coeff_iq_l, coeff_iq_h),
            _mm_unpackhi_epi16(coeff_iq_l, coeff_iq_h),
        ]
    };
    // out = (coeff * iQ + B)
    let out_00 = _mm_add_epi32(out_00, load_u32(&mtx.bias[offset..]));
    let out_04 = _mm_add_epi32(out_04, load_u32(&mtx.bias[offset + 4..]));
    // out = QUANTDIV(coeff, iQ, B, QFIX)
    const SHIFT: i32 = QFIX as i32;
    let out_00 = _mm_srai_epi32::<SHIFT>(out_00);
    let out_04 = _mm_srai_epi32::<SHIFT>(out_04);

    // pack result as 16b
    let out = _mm_packs_epi32(out_00, out_04);

    // if (coeff > 2047) coeff = 2047
    _mm_min_epi16(out, _mm_set1_epi16(MAX_LEVEL as i16))
}

/// Puts values in zigzag order.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn zigzag(low: __m128i, high: __m128i) -> [__m128i; 2] {
    // The zigzag pattern can almost be reproduced with a small sequence of
    // shuffles. After it, we only need to swap the 7th (ending up in third
    // position instead of twelfth) and 8th values.
    let z0 = _mm_shufflehi_epi16::<{ shuffle(2, 1, 3, 0) }>(low);
    let z0 = _mm_shuffle_epi32::<{ shuffle(3, 1, 2, 0) }>(z0);
    let z0 = _mm_shufflehi_epi16::<{ shuffle(3, 1, 0, 2) }>(z0);
    let z8 = _mm_shufflelo_epi16::<{ shuffle(3, 0, 2, 1) }>(high);
    let z8 = _mm_shuffle_epi32::<{ shuffle(3, 1, 2, 0) }>(z8);
    let z8 = _mm_shufflelo_epi16::<{ shuffle(1, 3, 2, 0) }>(z8);
    swap_3_and_12(z0, z8)
}

/// The inverse of `zigzag`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn unzigzag(z0: __m128i, z8: __m128i) -> [__m128i; 2] {
    let [low, high] = swap_3_and_12(z0, z8);
    let low = _mm_shufflehi_epi16::<{ shuffle(3, 0, 2, 1) }>(low);
    let low = _mm_shuffle_epi32::<{ shuffle(3, 1, 2, 0) }>(low);
    let low = _mm_shufflehi_epi16::<{ shuffle(1, 3, 2, 0) }>(low);
    let high = _mm_shufflelo_epi16::<{ shuffle(2, 1, 3, 0) }>(high);
    let high = _mm_shuffle_epi32::<{ shuffle(3, 1, 2, 0) }>(high);
    let high = _mm_shufflelo_epi16::<{ shuffle(3, 1, 0, 2) }>(high);
    [low, high]
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn swap_3_and_12(low: __m128i, high: __m128i) -> [__m128i; 2] {
    let (third, twelfth) = (_mm_extract_epi16::<3>(low), _mm_extract_epi16::<4>(high));
    [
        _mm_insert_epi16::<3>(low, twelfth),
        _mm_insert_epi16::<4>(high, third),
    ]
}

/// Gives the levels saturated to bytes, in zigzag order.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn do_quantize_block(
    input: &mut [i16; 16],
    out: &mut [i16; 16],
    sharpen: Option<&[u16; 16]>,
    mtx: &Vp8Matrix,
) -> __m128i {
    // Quantises the 8 values at `offset`, in natural order.
    let mut half = |offset: usize| {
        let in0 = load_s16(&input[offset..]);
        // extract sign(in)  (0x0000 if positive, 0xffff if negative)
        let sign = _mm_cmpgt_epi16(_mm_setzero_si128(), in0);
        // coeff = abs(in) = (in ^ sign) - sign
        let mut coeff = _mm_sub_epi16(_mm_xor_si128(in0, sign), sign);
        // coeff = abs(in) + sharpen
        if let Some(sharpen) = sharpen {
            coeff = _mm_add_epi16(coeff, load_u16(&sharpen[offset..]));
        }
        // out = (coeff * iQ + B) >> QFIX
        let out = quantdiv8(coeff, mtx, offset);
        // get sign back (if (sign[j]) out_n = -out_n)
        let out = _mm_sub_epi16(_mm_xor_si128(out, sign), sign);
        // in = out * Q
        let q = load_u16(&mtx.q[offset..]);
        store_s16(&mut input[offset..], _mm_mullo_epi16(out, q));
        out
    };

    // zigzag the output before storing it.
    let [out_z0, out_z8] = zigzag(half(0), half(8));
    store_s16(out, out_z0);
    store_s16(&mut out[8..], out_z8);

    _mm_packs_epi16(out_z0, out_z8)
}

// detect if all 'out' values are zeroes or not
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn any_non_zero(v: __m128i) -> bool {
    _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())) != 0xffff
}

/// The number of bytes that are not zero.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn count_non_zero(v: __m128i) -> u8 {
    horizontal_add8b(_mm_min_epu8(v, _mm_set1_epi8(1))) as u8
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn quantize_block(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    any_non_zero(do_quantize_block(input, out, Some(&mtx.sharpen), mtx))
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn quantize_block_wht(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    any_non_zero(do_quantize_block(input, out, None, mtx))
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn quantize2_blocks(input: &mut [i16; 32], out: &mut [i16; 32], mtx: &Vp8Matrix) -> [u8; 2] {
    let mut counts = [0; 2];
    let blocks = input
        .as_chunks_mut()
        .0
        .iter_mut()
        .zip(out.as_chunks_mut().0);
    for (count, (input, out)) in counts.iter_mut().zip(blocks) {
        *count = count_non_zero(do_quantize_block(input, out, Some(&mtx.sharpen), mtx));
    }
    counts
}

//------------------------------------------------------------------------------
// Cost of coefficients

#[inline(always)]
pub(super) unsafe fn last_non_zero_body(coeffs: &[i16; 16]) -> i32 {
    // SAFETY: the caller has SSE2.
    unsafe {
        // Use SSE2 to compare 16 values with a single instruction.
        let m0 = _mm_packs_epi16(load_s16(coeffs), load_s16(&coeffs[8..]));
        let m1 = _mm_cmpeq_epi8(m0, _mm_setzero_si128());
        // Get the comparison results as a bitmask into 16bits. Negate the mask to get
        // the position of entries that are not equal to zero.
        let mask = 0xffff ^ _mm_movemask_epi8(m1) as u32;
        // The position of the most significant non-zero bit indicates the position of
        // the last non-zero value.
        31 - mask.leading_zeros() as i32
    }
}

#[inline(always)]
pub(super) unsafe fn get_residual_cost_body(ctx0: usize, res: &Vp8Residual) -> i32 {
    // SAFETY: the caller has SSE2.
    unsafe {
        const POSITION: [u16; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        // Levels do not exceed MAX_LEVEL. The mask makes sure that they are
        // positive: the absolute value of -32768 is not. This matters to the signed
        // comparisons below, and to the unchecked reads.
        let mask = _mm_set1_epi16(MAX_LEVEL as i16);
        let e0 = _mm_and_si128(abs16(load_s16(res.coeffs)), mask);
        let e1 = _mm_and_si128(abs16(load_s16(&res.coeffs[8..])), mask);

        // The context of a coefficient is the previous level, clamped to [0..2].
        // The clamped levels and contexts give the place of the cost at once.
        let two = _mm_set1_epi16(2);
        let (c0, c1) = (_mm_min_epi16(e0, two), _mm_min_epi16(e1, two));
        let ctx0to7 = _mm_slli_si128::<2>(c0);
        let ctx8to15 = _mm_or_si128(_mm_slli_si128::<2>(c1), _mm_srli_si128::<14>(c0));
        let end = _mm_set1_epi16((res.last + 1) as i16);
        let place = |e: __m128i, ctx: __m128i, n: usize| {
            let level = _mm_min_epi16(e, _mm_set1_epi16(MAX_VARIABLE_LEVEL as i16));
            let level = _mm_add_epi16(level, load_u16(&BAND_START[n..]));
            let ctx = _mm_mullo_epi16(ctx, _mm_set1_epi16(CTX_STRIDE as i16));
            let is_coded = _mm_cmpgt_epi16(end, load_u16(&POSITION[n..]));
            _mm_and_si128(_mm_add_epi16(level, ctx), is_coded)
        };
        let mut places = [0u16; 16];
        store_u16(&mut places, place(e0, ctx0to7, 0));
        store_u16(&mut places[8..], place(e1, ctx8to15, 8));
        let shared = _mm_cmpgt_epi16(
            _mm_max_epi16(e0, e1),
            _mm_set1_epi16(MAX_VARIABLE_LEVEL as i16 - 1),
        );
        let has_shared = _mm_movemask_epi8(shared) != 0;
        // SAFETY: a place is 0 or the sum of the start of a band, a context of at
        // most 2 and a level of at most `MAX_VARIABLE_LEVEL`, as `CostArray` has them.
        unsafe { residual_cost_at(ctx0, res, &mut places, has_shared) }
    }
}

//------------------------------------------------------------------------------
// SSIM / PSNR

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn accumulate_sse(src1: &[u8], src2: &[u8]) -> u32 {
    let (chunks1, rest1) = src1.as_chunks::<16>();
    let (chunks2, rest2) = src2.as_chunks::<16>();
    let mut sum = _mm_setzero_si128();
    for (a, b) in chunks1.iter().zip(chunks2) {
        sum = _mm_add_epi32(sum, subtract_and_square(load16(a), load16(b)));
    }
    (horizontal_add32b(sum) as u32).wrapping_add(ssim::accumulate_sse(rest1, rest2))
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn horizontal_add16b(m: __m128i) -> u32 {
    let mut tmp = [0i16; 8];
    store_s16(&mut tmp, _mm_add_epi16(m, _mm_srli_si128::<8>(m)));
    tmp[..4].iter().map(|&v| u32::from(v as u16)).sum()
}

/// The first 8 bytes of a row, of which the last has no weight. Only 7 need to
/// exist.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn load7(src: &[u8]) -> __m128i {
    if src.len() >= 8 {
        return load8(src);
    }
    let mut row = [0; 8];
    row[..7].copy_from_slice(&src[..7]);
    load8(&row)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn ssim_get(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> f64 {
    let zero = _mm_setzero_si128();
    // 16b accums
    let mut xm = zero;
    let mut ym = zero;
    // 32b accums
    let mut xxm = zero;
    let mut yym = zero;
    let mut xym = zero;
    let wx = _mm_set_epi16(0, 1, 2, 3, 4, 3, 2, 1);
    for (y, weight) in [1, 2, 3, 4, 3, 2, 1].into_iter().enumerate() {
        // compute row weight (Wx * Wy)
        let w = _mm_mullo_epi16(wx, _mm_set1_epi16(weight));
        // process 8 bytes at a time (7 bytes, actually)
        let a0 = load7(&src1[y * stride1..]);
        let b0 = load7(&src2[y * stride2..]);
        // convert to 16b and multiply by weight
        let a1 = _mm_unpacklo_epi8(a0, zero);
        let b1 = _mm_unpacklo_epi8(b0, zero);
        let wa1 = _mm_mullo_epi16(a1, w);
        let wb1 = _mm_mullo_epi16(b1, w);
        // accumulate
        xm = _mm_add_epi16(xm, wa1);
        ym = _mm_add_epi16(ym, wb1);
        xxm = _mm_add_epi32(xxm, _mm_madd_epi16(a1, wa1));
        xym = _mm_add_epi32(xym, _mm_madd_epi16(a1, wb1));
        yym = _mm_add_epi32(yym, _mm_madd_epi16(b1, wb1));
    }
    ssim_from_stats(&DistoStats {
        w: 0, // not used for a full window
        xm: horizontal_add16b(xm),
        ym: horizontal_add16b(ym),
        xxm: horizontal_add32b(xxm) as u32,
        xym: horizontal_add32b(xym) as u32,
        yym: horizontal_add32b(yym) as u32,
    })
}

//------------------------------------------------------------------------------
// All predictions of a 4x4 block

/// The rows of a block as 16-bit values, each twice, as two predictions are
/// next to each other.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn load4x4_twice(src: &[u8]) -> [__m128i; 4] {
    let src = &src[..3 * BPS + 4];
    let row = |y: usize| {
        let row = _mm_unpacklo_epi8(load4(&src[y * BPS..]), _mm_setzero_si128());
        _mm_unpacklo_epi64(row, row)
    };
    [row(0), row(1), row(2), row(3)]
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn transform_modes(src: &[u8], preds: &[u8], out: &mut I4Coeffs) {
    let src = load4x4_twice(src);
    for (out, pair) in out.as_chunks_mut::<2>().0.iter_mut().zip(I4_PAIRS) {
        ftransform2_rows(src, &preds[pair..], out.as_flattened_mut());
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn sse_modes(src: &[u8], preds: &[u8]) -> [i32; NUM_BMODES] {
    let zero = _mm_setzero_si128();
    let src = load4x4_twice(src);
    let mut sse = [0; NUM_BMODES];
    for (sse, pair) in sse.as_chunks_mut::<2>().0.iter_mut().zip(I4_PAIRS) {
        let preds = &preds[pair..][..3 * BPS + 8];
        let mut sum = zero;
        for (y, &src) in src.iter().enumerate() {
            let pred = _mm_unpacklo_epi8(load8(&preds[y * BPS..]), zero);
            let diff = _mm_sub_epi16(src, pred);
            sum = _mm_add_epi32(sum, _mm_madd_epi16(diff, diff));
        }
        // Each block has two of the sums.
        let sum = _mm_shuffle_epi32::<{ shuffle(3, 1, 2, 0) }>(sum);
        store_two_s32(sse, _mm_add_epi32(sum, _mm_srli_si128::<8>(sum)));
    }
    sse
}

/// The numbers of levels of the modes. They gather in registers: a load of all of
/// them would have to wait for the stores of single bytes.
#[derive(Default)]
pub(super) struct Counts(u128);

impl Counts {
    #[inline(always)]
    pub(super) fn push(&mut self, count: u8) {
        self.0 = self.0 >> 8 | u128::from(count) << (8 * (NUM_BMODES - 1));
    }

    /// The counts, which must be of all modes.
    #[inline(always)]
    pub(super) fn get(&self) -> [u8; NUM_BMODES] {
        let bytes = self.0.to_le_bytes();
        std::array::from_fn(|i| bytes[i])
    }
}

/// The other trials, made of the `do_quantize_block` and the `weighted_sums`
/// that are in scope and compiled for the same instructions as those.
macro_rules! intra4_trials {
    ($(#[$attr:meta])*) => {
        $(#[$attr])*
        fn quantize_modes(
            coeffs: &mut I4Coeffs,
            levels: &mut I4Coeffs,
            mtx: &Vp8Matrix,
        ) -> [u8; NUM_BMODES] {
            let mut counts = Counts::default();
            for (coeffs, levels) in coeffs.iter_mut().zip(levels) {
                let packed = do_quantize_block(coeffs, levels, Some(&mtx.sharpen), mtx);
                counts.push(count_non_zero(packed));
            }
            counts.get()
        }

        $(#[$attr])*
        fn score_modes(
            src: &[u8],
            preds: &[u8],
            coeffs: &I4Coeffs,
            weights: Option<&[u16; 16]>,
            out: &mut I4Scores,
        ) {
            let zero = _mm_setzero_si128();
            let src = &src[..3 * BPS + 4];
            let row = |y: usize| load4(&src[y * BPS..]);
            let texture = weights.map(|w| {
                let row = |y: usize| _mm_unpacklo_epi8(row(y), zero);
                // SAFETY: this function has the instructions it needs.
                let [sum, _] = unsafe { weighted_sums([row(0), row(1), row(2), row(3)], w) };
                (w, _mm_set1_epi32(horizontal_add32b(sum)))
            });
            // The sixteen pixels.
            let src = _mm_unpacklo_epi64(
                _mm_unpacklo_epi32(row(0), row(1)),
                _mm_unpacklo_epi32(row(2), row(3)),
            );
            let samples = out.samples.as_chunks_mut::<2>().0.iter_mut();
            let sse = out.sse.as_chunks_mut::<2>().0.iter_mut();
            let disto = out.disto.as_chunks_mut::<2>().0.iter_mut();
            let pairs = coeffs.as_chunks::<2>().0.iter().zip(I4_PAIRS);
            for (((coeffs, pair), samples), (sse, disto)) in pairs.zip(samples).zip(sse.zip(disto)) {
                let preds = &preds[pair..][..3 * BPS + 8];
                let diffs = itransform_rows(coeffs.as_flattened());
                let row = |y: usize| {
                    let pred = _mm_unpacklo_epi8(load8(&preds[y * BPS..]), zero);
                    _mm_add_epi16(pred, diffs[y])
                };
                // Two rows of both blocks each.
                let top = _mm_packus_epi16(row(0), row(1));
                let bottom = _mm_packus_epi16(row(2), row(3));
                let (top_ps, bottom_ps) = (_mm_castsi128_ps(top), _mm_castsi128_ps(bottom));
                let first = _mm_shuffle_ps::<{ shuffle(2, 0, 2, 0) }>(top_ps, bottom_ps);
                let second = _mm_shuffle_ps::<{ shuffle(3, 1, 3, 1) }>(top_ps, bottom_ps);
                let (first, second) = (_mm_castps_si128(first), _mm_castps_si128(second));
                store16(samples[0].as_flattened_mut(), first);
                store16(samples[1].as_flattened_mut(), second);

                let sums = two_sums(subtract_and_square(src, first), subtract_and_square(src, second));
                store_two_s32(sse, sums);
                *disto = [0; 2];
                if let Some((w, source)) = texture {
                    let rows = [
                        _mm_unpacklo_epi8(top, zero),
                        _mm_unpackhi_epi8(top, zero),
                        _mm_unpacklo_epi8(bottom, zero),
                        _mm_unpackhi_epi8(bottom, zero),
                    ];
                    // SAFETY: as above.
                    let [a_sum, b_sum] = unsafe { weighted_sums(rows, w) };
                    // abs(sum - source) >> 5
                    let diff = _mm_sub_epi32(two_sums(a_sum, b_sum), source);
                    let sign = _mm_srai_epi32::<31>(diff);
                    let diff = _mm_sub_epi32(_mm_xor_si128(diff, sign), sign);
                    store_two_s32(disto, _mm_srai_epi32::<5>(diff));
                }
            }
        }
    };
}
pub(super) use intra4_trials;

intra4_trials!(#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]);

//------------------------------------------------------------------------------
// Trellis quantisation

/// A bit for each position.
pub(super) const POSITION_BITS: [u16; 16] = {
    let mut bits = [0; 16];
    let mut n = 0;
    while n < 16 {
        bits[n] = 1 << n;
        n += 1;
    }
    bits
};

/// The same as the portable version, made of the `abs16`, `zigzag` and
/// `unzigzag` that are in scope and compiled for the same instructions as those.
macro_rules! trellis_quantizer {
    ($(#[$attr:meta])*) => {
        $(#[$attr])*
        fn trellis_quantize_block(
            input: &mut [i16; 16],
            out: &mut [i16; 16],
            params: &Trellis,
        ) -> u32 {
            let mtx = params.mtx;
            let zero = _mm_setzero_si128();
            let inputs = zigzag(load_s16(input), load_s16(&input[8..]));
            let sharpen = zigzag(load_u16(&mtx.sharpen), load_u16(&mtx.sharpen[8..]));
            let mut block = TrellisCoeffs {
                coeffs: [0; 16],
                levels: [0; 16],
            };
            let thresh = _mm_set1_epi16((mtx.q[1] / 2) as i16);
            let mut prepare = |half: usize| {
                let v = abs16(inputs[half]);
                let coeff = _mm_add_epi16(v, sharpen[half]);
                // The product of 16 bits each, less its lower half. All steps but
                // the first are the same, so their order does not matter.
                const { assert!(QFIX == 17) };
                let level = _mm_mulhi_epu16(coeff, load_u16(&mtx.iq[8 * half..]));
                // The unsigned minimum of the level and the largest one.
                let over = _mm_subs_epu16(level, _mm_set1_epi16(MAX_TWICE_LEVEL as i16));
                let level = _mm_sub_epi16(level, over);
                store_u16(&mut block.coeffs[8 * half..], coeff);
                store_u16(&mut block.levels[8 * half..], level);
                // Not zero where the coefficient is above the threshold.
                (level, _mm_subs_epu16(v, thresh))
            };
            let ((level0, above0), (level1, above1)) = (prepare(0), prepare(1));
            // The positions that are not zero. The packs keep that.
            let not_zero = |low: __m128i, high: __m128i| {
                let zeros = _mm_cmpeq_epi8(_mm_packs_epi16(low, high), zero);
                _mm_movemask_epi8(zeros) as u32 ^ 0xffff
            };
            let (nonzero, interesting) = (not_zero(level0, level1), not_zero(above0, above1));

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
            let coded = (path >> 16) & (0xffff << params.first);
            let finish = |half: usize, level: __m128i| {
                let bits = load_u16(&POSITION_BITS[8 * half..]);
                // -1 in the positions of a set.
                let mask = |positions: u32| {
                    _mm_cmpeq_epi16(_mm_and_si128(_mm_set1_epi16(positions as i16), bits), bits)
                };
                let level = _mm_sub_epi16(_mm_srli_epi16::<1>(level), mask(path)); // + 1 if set
                let level = _mm_and_si128(level, mask(coded));
                let sign = _mm_srai_epi16::<15>(inputs[half]);
                _mm_sub_epi16(_mm_xor_si128(level, sign), sign)
            };
            let (out0, out1) = (finish(0, level0), finish(1, level1));
            store_s16(out, out0);
            store_s16(&mut out[8..], out1);
            for (half, level) in unzigzag(out0, out1).into_iter().enumerate() {
                let q = load_u16(&mtx.q[8 * half..]);
                store_s16(&mut input[8 * half..], _mm_mullo_epi16(level, q));
            }
            not_zero(out0, out1).count_ones()
        }
    };
}
pub(super) use trellis_quantizer;

trellis_quantizer!(#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]);

//------------------------------------------------------------------------------

/// The kernels. They need SSE2.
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
    mean16x4: kernel!(mean16x4(r: &[u8], d: &mut [u32; 4])),
    quantize_block: kernel!(quantize_block(i: &mut [i16; 16], o: &mut [i16; 16], m: &Vp8Matrix) -> bool),
    quantize2_blocks: kernel!(quantize2_blocks(i: &mut [i16; 32], o: &mut [i16; 32], m: &Vp8Matrix) -> [u8; 2]),
    quantize_block_wht: kernel!(quantize_block_wht(i: &mut [i16; 16], o: &mut [i16; 16], m: &Vp8Matrix) -> bool),
    trellis_quantize_block: kernel!(trellis_quantize_block(i: &mut [i16; 16], o: &mut [i16; 16], t: &Trellis) -> u32),
    transform_modes: kernel!(transform_modes(s: &[u8], p: &[u8], o: &mut I4Coeffs)),
    quantize_modes: kernel!(quantize_modes(c: &mut I4Coeffs, l: &mut I4Coeffs, m: &Vp8Matrix) -> [u8; NUM_BMODES]),
    score_modes: kernel!(score_modes(s: &[u8], p: &[u8], c: &I4Coeffs, w: Option<&[u16; 16]>, o: &mut I4Scores)),
    // Every x86-64 CPU has SSE2, so the compiler uses it for this one.
    bound_modes: portable::bound_modes,
    sse_modes: kernel!(sse_modes(s: &[u8], p: &[u8]) -> [i32; NUM_BMODES]),
    collect_histogram: kernel!(collect_histogram(r: &[u8], p: &[u8], s: usize, e: usize) -> Vp8Histogram),
    get_residual_cost: kernel!(get_residual_cost(c: usize, r: &Vp8Residual) -> i32),
    last_non_zero: kernel!(last_non_zero(c: &[i16; 16]) -> i32),
    ssim_get: kernel!(ssim_get(a: &[u8], s: usize, b: &[u8], t: usize) -> f64),
    accumulate_sse: kernel!(accumulate_sse(a: &[u8], b: &[u8]) -> u32),
};
