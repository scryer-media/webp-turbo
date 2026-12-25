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
// the histogram transforms blocks in pairs and only counts the bins that matter;
// the source of a 4x4 block is loaded and transformed once for its ten
// predictions; the 4x4 predictions by table lookups and what is around the
// trellis search are new; the quantisation of two blocks counts their levels;
// what `avx2.rs` compiles again is always inlined.

//! The lossy encoder's kernels for x86 SSE4.1. What is not here comes from
//! SSE2.

use crate::dsp::sse::*;

use super::sse2::{
    Counts, POSITION_BITS, abs_sums, any_non_zero, compile_for, count_non_zero, ftransform,
    ftransform2, hadamard_pass, histogram, horizontal_add8b, horizontal_add32b, intra4_trials,
    itransform_rows, load_s16, load_u16, load4, load8, load16, next_blocks, quantdiv8, shuffle,
    store_s16, store_two_s32, store_u16, store8, store16, subtract_and_square, transpose_2_4x4_16b,
    trellis_quantizer, two_sums,
};
use super::trellis::{MAX_TWICE_LEVEL, TrellisCoeffs, positions, search};
use super::*;

compile_for! { "sse4.1":
    disto4x4 = disto4x4_body = (a: &[u8], b: &[u8], w: &[u16; 16]) -> i32;
    intra4_preds = intra4_preds_body = (dst: &mut [u8], edge: &[u8]);
}

//------------------------------------------------------------------------------
// Compute susceptibility based on DCT-coeff histograms.

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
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
            let [low, high] =
                [0, 8].map(|i| _mm_srai_epi16::<3>(_mm_abs_epi16(load_s16(&out[i..]))));
            // bin = min(v, MAX_COEFF_THRESH)
            let v = _mm_min_epu8(_mm_packus_epi16(low, high), max_coeff_thresh);
            store16(bins.next(), v);
        }
    }
    histogram(&bins)
}

//------------------------------------------------------------------------------
// Texture distortion
//
// We try to match the spectral content (weighted) between source and
// reconstructed samples.

// Hadamard transform
// Returns the weighted sums of the absolute value of transformed coefficients,
// each in four parts.
// The rows hold four pixels of one picture, then four of the other.
// w[] contains a row-major 4 by 4 symmetric matrix.
#[inline(always)]
unsafe fn weighted_sums(rows: [__m128i; 4], w: &[u16; 16]) -> [__m128i; 2] {
    // SAFETY: the caller has SSE4.1.
    unsafe {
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
        let a_b0 = _mm_abs_epi16(_mm_unpacklo_epi64(b[0], b[1]));
        let a_b2 = _mm_abs_epi16(_mm_unpacklo_epi64(b[2], b[3]));
        let b_b0 = _mm_abs_epi16(_mm_unpackhi_epi64(b[0], b[1]));
        let b_b2 = _mm_abs_epi16(_mm_unpackhi_epi64(b[2], b[3]));

        // weighted sums
        let a_sum = _mm_add_epi32(_mm_madd_epi16(a_b0, w_0), _mm_madd_epi16(a_b2, w_8));
        let b_sum = _mm_add_epi32(_mm_madd_epi16(b_b0, w_0), _mm_madd_epi16(b_b2, w_8));
        [a_sum, b_sum]
    }
}

/// The difference of the weighted sums, in four parts.
#[inline(always)]
unsafe fn ttransform(rows: [__m128i; 4], w: &[u16; 16]) -> __m128i {
    // SAFETY: the caller has SSE4.1.
    unsafe {
        let [a_sum, b_sum] = weighted_sums(rows, w);
        _mm_sub_epi32(a_sum, b_sum)
    }
}

#[inline(always)]
pub(super) unsafe fn disto4x4_body(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    // SAFETY: the caller has SSE4.1.
    unsafe {
        let (a, b) = (&a[..3 * BPS + 4], &b[..3 * BPS + 4]);
        // Load and combine inputs (we'll do two transforms in parallel).
        let mut rows = [_mm_setzero_si128(); 4];
        for (y, row) in rows.iter_mut().enumerate() {
            let in_ab = _mm_unpacklo_epi32(load4(&a[y * BPS..]), load4(&b[y * BPS..]));
            *row = _mm_cvtepu8_epi16(in_ab);
        }
        let diff = ttransform(rows, w);
        horizontal_add32b(diff).abs() >> 5
    }
}

// The sum of the distortions of 16 blocks, four at a time.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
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
        // SAFETY: this function has SSE4.1.
        let d0 = unsafe { ttransform(low.map(&first), w) };
        let d1 = unsafe { ttransform(low.map(&second), w) };
        let d2 = unsafe { ttransform(high.map(first), w) };
        let d3 = unsafe { ttransform(high.map(second), w) };
        sum = _mm_add_epi32(sum, abs_sums(d0, d1, d2, d3));
    }
    horizontal_add32b(sum)
}

//------------------------------------------------------------------------------
// Quantization

/// A constant for shuffling 16b words with `_mm_shuffle_epi8`. A lane of -1
/// becomes zero.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn pshufb_cst(lanes: [i16; 8]) -> __m128i {
    load_s16(&lanes.map(|lane| {
        if lane < 0 {
            -1
        } else {
            (2 * lane) | ((2 * lane + 1) << 8)
        }
    }))
}

/// Puts values in zigzag order.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn zigzag(low: __m128i, high: __m128i) -> [__m128i; 2] {
    // The re-ordering is:
    //    0 1 2 3 4 5 6 7 | 8  9 10 11 12 13 14 15
    // -> 0 1 4[8]5 2 3 6 | 9 12 13 10 [7]11 14 15
    // There's only two misplaced entries ([8] and [7]) that are crossing the
    // reg's boundaries.
    // We use pshufb instead of pshuflo/pshufhi.
    let cst_lo = pshufb_cst([0, 1, 4, -1, 5, 2, 3, 6]);
    let cst_7 = pshufb_cst([-1, -1, -1, -1, 7, -1, -1, -1]);
    let cst_hi = pshufb_cst([1, 4, 5, 2, -1, 3, 6, 7]);
    let cst_8 = pshufb_cst([-1, -1, -1, 0, -1, -1, -1, -1]);
    [
        _mm_or_si128(_mm_shuffle_epi8(low, cst_lo), _mm_shuffle_epi8(high, cst_8)),
        _mm_or_si128(_mm_shuffle_epi8(high, cst_hi), _mm_shuffle_epi8(low, cst_7)),
    ]
}

/// The inverse of `zigzag`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn unzigzag(z0: __m128i, z8: __m128i) -> [__m128i; 2] {
    let cst_lo = pshufb_cst([0, 1, 5, 6, 2, 4, 7, -1]);
    let cst_7 = pshufb_cst([-1, -1, -1, -1, -1, -1, -1, 4]);
    let cst_hi = pshufb_cst([-1, 0, 3, 5, 1, 2, 6, 7]);
    let cst_8 = pshufb_cst([3, -1, -1, -1, -1, -1, -1, -1]);
    [
        _mm_or_si128(_mm_shuffle_epi8(z0, cst_lo), _mm_shuffle_epi8(z8, cst_7)),
        _mm_or_si128(_mm_shuffle_epi8(z8, cst_hi), _mm_shuffle_epi8(z0, cst_8)),
    ]
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn abs16(v: __m128i) -> __m128i {
    _mm_abs_epi16(v)
}

/// Gives the levels saturated to bytes, in zigzag order.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn do_quantize_block(
    input: &mut [i16; 16],
    out: &mut [i16; 16],
    sharpen: Option<&[u16; 16]>,
    mtx: &Vp8Matrix,
) -> __m128i {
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

    // zigzag the output before storing it.
    let [out_z0, out_z8] = zigzag(half(0), half(8));
    store_s16(out, out_z0);
    store_s16(&mut out[8..], out_z8);

    _mm_packs_epi16(out_z0, out_z8)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn quantize_block(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    any_non_zero(do_quantize_block(input, out, Some(&mtx.sharpen), mtx))
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn quantize_block_wht(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    any_non_zero(do_quantize_block(input, out, None, mtx))
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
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
// All predictions of a 4x4 block

intra4_trials!(#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]);

//------------------------------------------------------------------------------
// Trellis quantisation

trellis_quantizer!(#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]);

//------------------------------------------------------------------------------
// Predictions

/// For each entry of a table, where it comes from in two registers: the first
/// lookup gives zero for what is in the second register, and the other way
/// around.
const fn two_lookups<const N: usize>(table: [[u8; 16]; N]) -> [[[u8; 16]; 2]; N] {
    let mut res = [[[0x80; 16]; 2]; N];
    let mut n = 0;
    while n < 16 * N {
        let from = table[n / 16][n % 16];
        res[n / 16][from as usize / 16][n % 16] = from % 16;
        n += 1;
    }
    res
}

/// The bytes that `tables` pick from two registers.
#[inline(always)]
unsafe fn look_up([in2, in3]: [__m128i; 2], tables: &[[u8; 16]; 2]) -> __m128i {
    // SAFETY: the caller has SSE4.1.
    unsafe {
        _mm_or_si128(
            _mm_shuffle_epi8(in2, load16(&tables[0])),
            _mm_shuffle_epi8(in3, load16(&tables[1])),
        )
    }
}

/// All predictions of a 4x4 block, by table lookups in the averages of two and
/// of three neighbouring pixels of its edge. `edge` has 16 bytes, of which 13
/// are used.
#[inline(always)]
pub(super) unsafe fn intra4_preds_body(dst: &mut [u8], edge: &[u8]) {
    // SAFETY: the caller has SSE4.1.
    unsafe {
        // Entries of the averages of pixels n - 1 and n (n), and of those centred on
        // pixel n (16 + n). Pixel 0 is the bottom left one, 4 the corner, 12 the
        // last one on the top right. In place of the last averages:
        const DC: u8 = 30;
        const BOTTOM: u8 = 31;
        // The rows of DC4, TM4 (added later), VE4 and HE4.
        const FLAT: [[[u8; 16]; 2]; 4] = {
            let mut rows = [[0; 16]; 4];
            let mut n = 0;
            while n < 64 {
                let (y, x) = (n / 16, n % 16);
                rows[y][x] = match x / 4 {
                    0 | 1 => DC,
                    2 => 21 + x as u8 % 4,
                    _ => 19 - y as u8,
                };
                n += 1;
            }
            two_lookups(rows)
        };
        // The rows of RD4, VR4, LD4 and VL4.
        #[rustfmt::skip]
        const DIAGONAL: [[[u8; 16]; 2]; 4] = two_lookups([
            [20, 21, 22, 23,  5,  6,  7,  8, 22, 23, 24, 25,  6,  7,  8,  9],
            [19, 20, 21, 22, 20, 21, 22, 23, 23, 24, 25, 26, 22, 23, 24, 25],
            [18, 19, 20, 21, 19,  5,  6,  7, 24, 25, 26, 27,  7,  8,  9, 26],
            [17, 18, 19, 20, 18, 20, 21, 22, 25, 26, 27, 28, 23, 24, 25, 27],
        ]);
        // The rows of HD4 and HU4, two of them at a time.
        #[rustfmt::skip]
        const HORIZONTAL: [[[u8; 16]; 2]; 2] = two_lookups([
            [4, 20, 21, 22,  3, 18,  2, 17,  3, 19,  4, 20,  2, 17,  1, 16],
            [2, 18,  3, 19,  1, 16, BOTTOM, BOTTOM,  1, 17,  2, 18, BOTTOM, BOTTOM, BOTTOM, BOTTOM],
        ]);

        let edge = &edge[..16];
        let dst = &mut dst[..I4HD4 + 3 * BPS + 8];
        let zero = _mm_setzero_si128();
        let pixels = load16(edge);

        // The pixels before and behind each one; the ends are their own neighbours.
        #[rustfmt::skip]
        let before = _mm_shuffle_epi8(
            pixels,
            _mm_setr_epi8(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 12),
        );
        let behind = _mm_srli_si128::<2>(before);
        let avg2 = _mm_avg_epu8(before, pixels);
        // (before + 2 * pixel + behind + 2) >> 2, from a first average that is
        // rounded down.
        let odd = _mm_and_si128(_mm_xor_si128(before, behind), _mm_set1_epi8(1));
        let outer = _mm_sub_epi8(_mm_avg_epu8(before, behind), odd);
        let avg3 = _mm_avg_epu8(outer, pixels);
        // DC: the left and the top pixels, without the corner.
        let around = _mm_setr_epi8(-1, -1, -1, -1, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0);
        let dc = (horizontal_add8b(_mm_and_si128(pixels, around)) + 4) >> 3;
        let avg3 = _mm_insert_epi16::<7>(avg3, dc | (i32::from(edge[0]) << 8));

        // TM4: top + left - corner, two rows at a time.
        let top = _mm_unpacklo_epi8(load4(&edge[5..]), zero);
        let top = _mm_sub_epi16(top, _mm_set1_epi16(edge[4].into()));
        let top = _mm_unpacklo_epi64(top, top);
        #[rustfmt::skip]
        let (left01, left23) = (
            _mm_setr_epi8(3, -1, 3, -1, 3, -1, 3, -1, 2, -1, 2, -1, 2, -1, 2, -1),
            _mm_setr_epi8(1, -1, 1, -1, 1, -1, 1, -1, 0, -1, 0, -1, 0, -1, 0, -1),
        );
        let mut tm = _mm_packus_epi16(
            _mm_add_epi16(top, _mm_shuffle_epi8(pixels, left01)),
            _mm_add_epi16(top, _mm_shuffle_epi8(pixels, left23)),
        );

        let averages = [avg2, avg3];
        for y in 0..4 {
            // Row `y` of TM4 in the second place, instead of what is there.
            let row =
                _mm_blend_epi16::<0b1100>(look_up(averages, &FLAT[y]), _mm_slli_si128::<4>(tm));
            store16(&mut dst[I4DC4 + BPS * y..], row);
            tm = _mm_srli_si128::<4>(tm);
            store16(&mut dst[I4RD4 + BPS * y..], look_up(averages, &DIAGONAL[y]));
        }
        for (n, tables) in HORIZONTAL.iter().enumerate() {
            let rows = look_up(averages, tables);
            store8(&mut dst[I4HD4 + BPS * 2 * n..], rows);
            store8(
                &mut dst[I4HD4 + BPS * (2 * n + 1)..],
                _mm_unpackhi_epi64(rows, rows),
            );
        }
    }
}

//------------------------------------------------------------------------------

/// The portable one, compiled for this instruction set.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn bound_modes(
    nonzero: &[u8; NUM_BMODES],
    levels: &I4Coeffs,
    scores: &I4Scores,
    prices: &I4Prices,
    out: &mut I4Bounds,
) -> usize {
    portable::bound_modes(nonzero, levels, scores, prices, out)
}

/// The kernels. They need SSE4.1, and with it SSE2.
pub(super) const TABLE: EncDsp = EncDsp {
    pred_luma4: kernel!(intra4_preds(d: &mut [u8], e: &[u8])),
    tdisto4x4: kernel!(disto4x4(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32),
    tdisto16x16: kernel!(disto16x16(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32),
    quantize_block: kernel!(quantize_block(i: &mut [i16; 16], o: &mut [i16; 16], m: &Vp8Matrix) -> bool),
    quantize2_blocks: kernel!(quantize2_blocks(i: &mut [i16; 32], o: &mut [i16; 32], m: &Vp8Matrix) -> [u8; 2]),
    quantize_block_wht: kernel!(quantize_block_wht(i: &mut [i16; 16], o: &mut [i16; 16], m: &Vp8Matrix) -> bool),
    trellis_quantize_block: kernel!(trellis_quantize_block(i: &mut [i16; 16], o: &mut [i16; 16], t: &Trellis) -> u32),
    quantize_modes: kernel!(quantize_modes(c: &mut I4Coeffs, l: &mut I4Coeffs, m: &Vp8Matrix) -> [u8; NUM_BMODES]),
    score_modes: kernel!(score_modes(s: &[u8], p: &[u8], c: &I4Coeffs, w: Option<&[u16; 16]>, o: &mut I4Scores)),
    bound_modes: kernel!(bound_modes(n: &[u8; NUM_BMODES], l: &I4Coeffs, s: &I4Scores, p: &I4Prices, o: &mut I4Bounds) -> usize),
    collect_histogram: kernel!(collect_histogram(r: &[u8], p: &[u8], s: usize, e: usize) -> Vp8Histogram),
    ..super::sse2::TABLE
};
