// Ported from libwebp 1.6.0 (4fa2191): src/dsp/enc_sse41.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; pointers became slices;
// rows of 4x4 blocks are loaded 4 bytes at a time, so that nothing is read past
// a block; the texture distortion of a macroblock takes four blocks at a time;
// the histogram transforms blocks in pairs and counts on four sets of counters.

//! The lossy encoder's kernels for x86 SSE4.1. What is not here comes from
//! SSE2.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::sse2::{
    Counters, abs_sums, any_non_zero, ftransform, ftransform2, hadamard_pass, horizontal_add32b,
    itransform, load_s16, load_u16, load4, load16, next_blocks, quantdiv8, sse4x4, store_s16,
    transpose_2_4x4_16b,
};
use super::*;

//------------------------------------------------------------------------------
// Compute susceptibility based on DCT-coeff histograms.

#[target_feature(enable = "sse4.1")]
fn collect_histogram(
    reference: &[u8],
    pred: &[u8],
    start_block: usize,
    end_block: usize,
) -> Vp8Histogram {
    let max_coeff_thresh = _mm_set1_epi16(MAX_COEFF_THRESH as i16);
    let mut counters = Counters::new();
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

        // Convert coefficients to bin (within out[]).
        for out in out.as_chunks_mut::<8>().0 {
            // v = abs(out) >> 3
            let v = _mm_srai_epi16::<3>(_mm_abs_epi16(load_s16(out)));
            // bin = min(v, MAX_COEFF_THRESH)
            store_s16(out, _mm_min_epi16(v, max_coeff_thresh));
        }
        counters.add(out);
    }
    counters.histogram()
}

//------------------------------------------------------------------------------
// Texture distortion
//
// We try to match the spectral content (weighted) between source and
// reconstructed samples.

// Hadamard transform
// Returns the difference of the weighted sums of the absolute value of
// transformed coefficients, in four parts.
// The rows hold four pixels of one picture, then four of the other.
// w[] contains a row-major 4 by 4 symmetric matrix.
#[inline]
#[target_feature(enable = "sse4.1")]
fn ttransform(rows: [__m128i; 4], w: &[u16; 16]) -> __m128i {
    // a00 a01 a02 a03   b00 b01 b02 b03
    // a10 a11 a12 a13   b10 b11 b12 b13
    // a20 a21 a22 a23   b20 b21 b22 b23
    // a30 a31 a32 a33   b30 b31 b32 b33

    // Vertical pass first to avoid a transpose (vertical and horizontal passes
    // are commutative because w/WEIGHT_Y is symmetric) and subsequent transpose.
    let tmp = transpose_2_4x4_16b(hadamard_pass(rows));

    // Horizontal pass and difference of weighted sums.
    let w_0 = load_u16(w);
    let w_8 = load_u16(&w[8..]);
    let b = hadamard_pass(tmp);

    // Separate the transforms of the two pictures.
    let a_b0 = _mm_abs_epi16(_mm_unpacklo_epi64(b[0], b[1]));
    let a_b2 = _mm_abs_epi16(_mm_unpacklo_epi64(b[2], b[3]));
    let b_b0 = _mm_abs_epi16(_mm_unpackhi_epi64(b[0], b[1]));
    let b_b2 = _mm_abs_epi16(_mm_unpackhi_epi64(b[2], b[3]));

    // weighted sums
    let a_sum = _mm_add_epi32(_mm_madd_epi16(a_b0, w_0), _mm_madd_epi16(a_b2, w_8));
    let b_sum = _mm_add_epi32(_mm_madd_epi16(b_b0, w_0), _mm_madd_epi16(b_b2, w_8));

    // difference of weighted sums
    _mm_sub_epi32(a_sum, b_sum)
}

#[inline]
#[target_feature(enable = "sse4.1")]
pub(super) fn disto4x4(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    // Load and combine inputs (we'll do two transforms in parallel).
    let row = |y: usize| {
        let in_ab = _mm_unpacklo_epi32(load4(&a[y * BPS..]), load4(&b[y * BPS..]));
        _mm_cvtepu8_epi16(in_ab)
    };
    let diff = ttransform([row(0), row(1), row(2), row(3)], w);
    horizontal_add32b(diff).abs() >> 5
}

// The sum of the distortions of 16 blocks, four at a time.
#[target_feature(enable = "sse4.1")]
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
        let d0 = ttransform(low.map(|v| first(v)), w);
        let d1 = ttransform(low.map(|v| second(v)), w);
        let d2 = ttransform(high.map(|v| first(v)), w);
        let d3 = ttransform(high.map(|v| second(v)), w);
        sum = _mm_add_epi32(sum, abs_sums(d0, d1, d2, d3));
    }
    horizontal_add32b(sum)
}

//------------------------------------------------------------------------------
// Quantization

/// A constant for shuffling 16b words with `_mm_shuffle_epi8`. A lane of -1
/// becomes zero.
#[inline]
#[target_feature(enable = "sse4.1")]
fn pshufb_cst(lanes: [i16; 8]) -> __m128i {
    load_s16(&lanes.map(|lane| {
        if lane < 0 {
            -1
        } else {
            (2 * lane) | ((2 * lane + 1) << 8)
        }
    }))
}

#[inline]
#[target_feature(enable = "sse4.1")]
fn do_quantize_block(
    input: &mut [i16; 16],
    out: &mut [i16; 16],
    sharpen: Option<&[u16; 16]>,
    mtx: &Vp8Matrix,
) -> bool {
    // Quantises the 8 values at `offset`, in natural order.
    let mut half = |offset: usize| {
        let in0 = load_s16(&input[offset..]);
        // coeff = abs(in)
        let mut coeff = _mm_abs_epi16(in0);
        // coeff = abs(in) + sharpen
        if let Some(sharpen) = sharpen {
            coeff = _mm_add_epi16(coeff, load_u16(&sharpen[offset..]));
        }
        // out = (coeff * iQ + B) >> QFIX
        let out = quantdiv8(coeff, mtx, offset);
        // put sign back
        let out = _mm_sign_epi16(out, in0);
        // in = out * Q
        let q = load_u16(&mtx.q[offset..]);
        store_s16(&mut input[offset..], _mm_mullo_epi16(out, q));
        out
    };
    let out0 = half(0);
    let out8 = half(8);

    // zigzag the output before storing it. The re-ordering is:
    //    0 1 2 3 4 5 6 7 | 8  9 10 11 12 13 14 15
    // -> 0 1 4[8]5 2 3 6 | 9 12 13 10 [7]11 14 15
    // There's only two misplaced entries ([8] and [7]) that are crossing the
    // reg's boundaries.
    // We use pshufb instead of pshuflo/pshufhi.
    let cst_lo = pshufb_cst([0, 1, 4, -1, 5, 2, 3, 6]);
    let cst_7 = pshufb_cst([-1, -1, -1, -1, 7, -1, -1, -1]);
    let tmp_lo = _mm_shuffle_epi8(out0, cst_lo);
    let tmp_7 = _mm_shuffle_epi8(out0, cst_7); // extract #7
    let cst_hi = pshufb_cst([1, 4, 5, 2, -1, 3, 6, 7]);
    let cst_8 = pshufb_cst([-1, -1, -1, 0, -1, -1, -1, -1]);
    let tmp_hi = _mm_shuffle_epi8(out8, cst_hi);
    let tmp_8 = _mm_shuffle_epi8(out8, cst_8); // extract #8
    let out_z0 = _mm_or_si128(tmp_lo, tmp_8);
    let out_z8 = _mm_or_si128(tmp_hi, tmp_7);
    store_s16(out, out_z0);
    store_s16(&mut out[8..], out_z8);

    // detect if all 'out' values are zeroes or not
    any_non_zero(_mm_packs_epi16(out_z0, out_z8))
}

#[target_feature(enable = "sse4.1")]
fn quantize_block(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    do_quantize_block(input, out, Some(&mtx.sharpen), mtx)
}

#[target_feature(enable = "sse4.1")]
fn quantize_block_wht(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    do_quantize_block(input, out, None, mtx)
}

#[target_feature(enable = "sse4.1")]
fn quantize2_blocks(input: &mut [i16; 32], out: &mut [i16; 32], mtx: &Vp8Matrix) -> u32 {
    let mut nz = 0;
    let blocks = input.as_chunks_mut().0.iter_mut();
    for (n, (input, out)) in blocks.zip(out.as_chunks_mut().0).enumerate() {
        nz |= u32::from(quantize_block(input, out, mtx)) << n;
    }
    nz
}

//------------------------------------------------------------------------------
// All predictions of a 4x4 block

intra4_trials!(#[target_feature(enable = "sse4.1")]);

//------------------------------------------------------------------------------

/// The kernels. They need SSE4.1, and with it SSE2.
pub(super) const TABLE: EncDsp = EncDsp {
    tdisto4x4: kernel!(disto4x4(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32),
    tdisto16x16: kernel!(disto16x16(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32),
    quantize_block: kernel!(quantize_block(i: &mut [i16; 16], o: &mut [i16; 16], m: &Vp8Matrix) -> bool),
    quantize2_blocks: kernel!(quantize2_blocks(i: &mut [i16; 32], o: &mut [i16; 32], m: &Vp8Matrix) -> u32),
    quantize_block_wht: kernel!(quantize_block_wht(i: &mut [i16; 16], o: &mut [i16; 16], m: &Vp8Matrix) -> bool),
    transform_modes: kernel!(transform_modes(s: &[u8], p: &[u8], o: &mut I4Coeffs)),
    quantize_modes: kernel!(quantize_modes(c: &mut I4Coeffs, l: &mut I4Coeffs, m: &Vp8Matrix) -> [u8; NUM_BMODES]),
    score_modes: kernel!(score_modes(s: &[u8], p: &[u8], c: &I4Coeffs, w: Option<&[u16; 16]>, o: &mut I4Scores)),
    sse_modes: kernel!(sse_modes(s: &[u8], p: &[u8]) -> [i32; NUM_BMODES]),
    collect_histogram: kernel!(collect_histogram(r: &[u8], p: &[u8], s: usize, e: usize) -> Vp8Histogram),
    ..super::sse2::TABLE
};
