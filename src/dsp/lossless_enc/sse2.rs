// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_enc_sse2.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; predictors 12 and 13 work on
// bytes; the predictors share one loop; the loops over histograms go one
// vector at a time; a mismatch is located from its mask.

//! The kernels for x86 SSE2.

// Where the target always has these instructions, the compiler asks for no
// `unsafe` to call the functions that use them.
#![allow(unused_unsafe)]

use crate::dsp::sse::*;

use super::{ARGB_BLACK, LosslessEncDsp, Multipliers, fast_slog2, portable};

/// Installs the kernels of this file.
///
/// # Safety
///
/// The CPU has SSE2.
pub(super) unsafe fn init(dsp: &mut LosslessEncDsp) {
    dsp.subtract_green = subtract_green;
    dsp.transform_color = transform_color;
    dsp.collect_color_blue = collect_color_blue;
    dsp.collect_color_red = collect_color_red;
    dsp.add_vector = add_vector;
    dsp.add_vector_eq = add_vector_eq;
    dsp.added_slog2 = added_slog2;
    dsp.vector_mismatch = vector_mismatch;
    dsp.bundle_color_map = bundle_color_map;
    dsp.predictors_sub = [
        predictor_sub::<0>,
        predictor_sub::<1>,
        predictor_sub::<2>,
        predictor_sub::<3>,
        predictor_sub::<4>,
        predictor_sub::<5>,
        predictor_sub::<6>,
        predictor_sub::<7>,
        predictor_sub::<8>,
        predictor_sub::<9>,
        predictor_sub::<10>,
        predictor_sub::<11>,
        predictor_sub::<12>,
        predictor_sub::<13>,
        predictor_sub::<0>, // <- padding sentinels
        predictor_sub::<0>,
    ];
}

fn subtract_green(argb_data: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE2.
    unsafe { subtract_green_sse2(argb_data) }
}

fn transform_color(m: &Multipliers, argb_data: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE2.
    unsafe { transform_color_sse2(m, argb_data) }
}

fn collect_color_blue(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_blue: i32,
    red_to_blue: i32,
    histo: &mut [u32; 256],
) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE2.
    unsafe {
        collect_color_blue_sse2(
            argb,
            stride,
            tile_width,
            tile_height,
            green_to_blue,
            red_to_blue,
            histo,
        )
    }
}

fn collect_color_red(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_red: i32,
    histo: &mut [u32; 256],
) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE2.
    unsafe { collect_color_red_sse2(argb, stride, tile_width, tile_height, green_to_red, histo) }
}

fn add_vector(a: &[u32], b: &[u32], out: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE2.
    unsafe { add_vector_sse2(a, b, out) }
}

fn add_vector_eq(a: &[u32], out: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE2.
    unsafe { add_vector_eq_sse2(a, out) }
}

fn added_slog2(x: &[u32; 256], y: &[u32; 256], slog2_y: &[u64; 256]) -> u64 {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE2.
    unsafe { added_slog2_sse2(x, y, slog2_y) }
}

#[inline]
pub(super) fn vector_mismatch(array1: &[u32], array2: &[u32]) -> usize {
    // SAFETY: either `init` handed this function out, and its caller promises
    // SSE2, or it is called directly, in a build for WebAssembly's vectors.
    unsafe { vector_mismatch_sse2(array1, array2) }
}

fn bundle_color_map(row: &[u8], xbits: u32, dst: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE2.
    unsafe { bundle_color_map_sse2(row, xbits, dst) }
}

fn predictor_sub<const MODE: usize>(input: &[u32], upper: &[u32], out: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE2.
    unsafe { predictor_sub_sse2::<MODE>(input, upper, out) }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn load(values: &[u32; 4]) -> __m128i {
    // SAFETY: the array holds the 16 bytes read, and the load needs no
    // alignment.
    unsafe { _mm_loadu_si128(values.as_ptr().cast()) }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn load_bytes(values: &[u8; 16]) -> __m128i {
    // SAFETY: the array holds the 16 bytes read, and the load needs no
    // alignment.
    unsafe { _mm_loadu_si128(values.as_ptr().cast()) }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn store(out: &mut [u32; 4], value: __m128i) {
    // SAFETY: the array holds the 16 bytes written, and the store needs no
    // alignment.
    unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), value) }
}

/// A sign-extended multiplying constant, pre-shifted by 5.
#[inline]
fn cst_5b(x: i32) -> i32 {
    i32::from(x as i8) << 3
}

/// Repeats a pair of 16-bit values.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn mk_cst_16(high: i32, low: i32) -> __m128i {
    _mm_set1_epi32((high << 16) | (low & 0xFFFF))
}

//------------------------------------------------------------------------------
// Subtract-Green Transform

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn subtract_green_sse2(argb_data: &mut [u32]) {
    let (chunks, rest) = argb_data.as_chunks_mut::<4>();
    for pixels in chunks {
        let input = load(pixels); // argb
        let a = _mm_srli_epi16::<8>(input); // 0 a 0 g
        let b = _mm_shufflelo_epi16::<0b10_10_00_00>(a);
        let c = _mm_shufflehi_epi16::<0b10_10_00_00>(b); // 0g0g
        store(pixels, _mm_sub_epi8(input, c));
    }
    portable::subtract_green(rest);
}

//------------------------------------------------------------------------------
// Color Transform

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn transform_color_sse2(m: &Multipliers, argb_data: &mut [u32]) {
    let mults_rb = mk_cst_16(
        cst_5b(i32::from(m.green_to_red)),
        cst_5b(i32::from(m.green_to_blue)),
    );
    let mults_b2 = mk_cst_16(cst_5b(i32::from(m.red_to_blue)), 0);
    let mask_ag = _mm_set1_epi32(0xFF00_FF00_u32 as i32); // alpha-green masks
    let mask_rb = _mm_set1_epi32(0x00FF_00FF); // red-blue masks
    let (chunks, rest) = argb_data.as_chunks_mut::<4>();
    for pixels in chunks {
        let input = load(pixels); // argb
        let a = _mm_and_si128(input, mask_ag); // a   0   g   0
        let b = _mm_shufflelo_epi16::<0b10_10_00_00>(a);
        let c = _mm_shufflehi_epi16::<0b10_10_00_00>(b); // g0g0
        let d = _mm_mulhi_epi16(c, mults_rb); // x dr  x db1
        let e = _mm_slli_epi16::<8>(input); // r 0   b   0
        let f = _mm_mulhi_epi16(e, mults_b2); // x db2 0   0
        let g = _mm_srli_epi32::<16>(f); // 0 0   x db2
        let h = _mm_add_epi8(g, d); // x dr  x  db
        let i = _mm_and_si128(h, mask_rb); // 0 dr  0  db
        store(pixels, _mm_sub_epi8(input, i));
    }
    portable::transform_color(m, rest);
}

//------------------------------------------------------------------------------

const SPAN: usize = 8;

/// Counts eight values, held in 16 bits each and all below 256.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn count(values: __m128i, histo: &mut [u32; 256]) {
    let mut unpacked = [0u16; SPAN];
    // SAFETY: the array holds the 16 bytes written, and the store needs no
    // alignment.
    unsafe { _mm_storeu_si128(unpacked.as_mut_ptr().cast(), values) }
    for value in unpacked {
        histo[usize::from(value) & 0xFF] += 1;
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn collect_color_blue_sse2(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_blue: i32,
    red_to_blue: i32,
    histo: &mut [u32; 256],
) {
    let mults_r = mk_cst_16(cst_5b(red_to_blue), 0);
    let mults_g = mk_cst_16(0, cst_5b(green_to_blue));
    let mask_g = _mm_set1_epi32(0x00_FF00); // green mask
    let mask_b = _mm_set1_epi32(0x00_00FF); // blue mask
    for row in argb.chunks(stride).take(tile_height) {
        let (pairs, _) = row[..tile_width].as_chunks::<4>().0.as_chunks::<2>();
        for [src0, src1] in pairs {
            let in0 = load(src0);
            let in1 = load(src1);
            let a0 = _mm_slli_epi16::<8>(in0); // r 0  | b 0
            let a1 = _mm_slli_epi16::<8>(in1);
            let b0 = _mm_and_si128(in0, mask_g); // 0 0  | g 0
            let b1 = _mm_and_si128(in1, mask_g);
            let c0 = _mm_mulhi_epi16(a0, mults_r); // x db | 0 0
            let c1 = _mm_mulhi_epi16(a1, mults_r);
            let d0 = _mm_mulhi_epi16(b0, mults_g); // 0 0  | x db
            let d1 = _mm_mulhi_epi16(b1, mults_g);
            let e0 = _mm_sub_epi8(in0, d0); // x x  | x b'
            let e1 = _mm_sub_epi8(in1, d1);
            let f0 = _mm_srli_epi32::<16>(c0); // 0 0  | x db
            let f1 = _mm_srli_epi32::<16>(c1);
            let g0 = _mm_sub_epi8(e0, f0); // 0 0  | x b'
            let g1 = _mm_sub_epi8(e1, f1);
            let h0 = _mm_and_si128(g0, mask_b); // 0 0  | 0 b
            let h1 = _mm_and_si128(g1, mask_b);
            count(_mm_packs_epi32(h0, h1), histo); // 0 b' | 0 b'
        }
    }
    let left_over = tile_width % SPAN;
    if left_over > 0 {
        portable::collect_color_blue(
            &argb[tile_width - left_over..],
            stride,
            left_over,
            tile_height,
            green_to_blue,
            red_to_blue,
            histo,
        );
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn collect_color_red_sse2(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_red: i32,
    histo: &mut [u32; 256],
) {
    let mults_g = mk_cst_16(0, cst_5b(green_to_red));
    let mask_g = _mm_set1_epi32(0x00_FF00); // green mask
    let mask = _mm_set1_epi32(0xFF);
    for row in argb.chunks(stride).take(tile_height) {
        let (pairs, _) = row[..tile_width].as_chunks::<4>().0.as_chunks::<2>();
        for [src0, src1] in pairs {
            let in0 = load(src0);
            let in1 = load(src1);
            let a0 = _mm_and_si128(in0, mask_g); // 0 0  | g 0
            let a1 = _mm_and_si128(in1, mask_g);
            let b0 = _mm_srli_epi32::<16>(in0); // 0 0  | x r
            let b1 = _mm_srli_epi32::<16>(in1);
            let c0 = _mm_mulhi_epi16(a0, mults_g); // 0 0  | x dr
            let c1 = _mm_mulhi_epi16(a1, mults_g);
            let e0 = _mm_sub_epi8(b0, c0); // x x  | x r'
            let e1 = _mm_sub_epi8(b1, c1);
            let f0 = _mm_and_si128(e0, mask); // 0 0  | 0 r'
            let f1 = _mm_and_si128(e1, mask);
            count(_mm_packs_epi32(f0, f1), histo);
        }
    }
    let left_over = tile_width % SPAN;
    if left_over > 0 {
        portable::collect_color_red(
            &argb[tile_width - left_over..],
            stride,
            left_over,
            tile_height,
            green_to_red,
            histo,
        );
    }
}

//------------------------------------------------------------------------------

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn add_vector_sse2(a: &[u32], b: &[u32], out: &mut [u32]) {
    let size = out.len().min(a.len()).min(b.len());
    let (a, a_rest) = a[..size].as_chunks::<4>();
    let (b, b_rest) = b[..size].as_chunks::<4>();
    let (out, out_rest) = out[..size].as_chunks_mut::<4>();
    for ((a, b), out) in a.iter().zip(b).zip(out) {
        store(out, _mm_add_epi32(load(a), load(b)));
    }
    portable::add_vector(a_rest, b_rest, out_rest);
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn add_vector_eq_sse2(a: &[u32], out: &mut [u32]) {
    let size = out.len().min(a.len());
    let (a, a_rest) = a[..size].as_chunks::<4>();
    let (out, out_rest) = out[..size].as_chunks_mut::<4>();
    for (a, out) in a.iter().zip(out) {
        let sum = _mm_add_epi32(load(a), load(out));
        store(out, sum);
    }
    portable::add_vector_eq(a_rest, out_rest);
}

//------------------------------------------------------------------------------
// Entropy

/// A bit for each of 16 counts, set where it is not zero.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn nonzero_mask(counts: &[u32; 16]) -> u32 {
    let (counts, _) = counts.as_chunks::<4>();
    let lo = _mm_packs_epi32(load(&counts[0]), load(&counts[1]));
    let hi = _mm_packs_epi32(load(&counts[2]), load(&counts[3]));
    let packed = _mm_packs_epi16(lo, hi);
    // Saturated, a count that is not zero stays so. One of 1 << 31 or more
    // turns negative, so compare with zero for equality.
    !(_mm_movemask_epi8(_mm_cmpeq_epi8(packed, _mm_setzero_si128())) as u32) & 0xFFFF
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn added_slog2_sse2(x: &[u32; 256], y: &[u32; 256], slog2_y: &[u64; 256]) -> u64 {
    let mut sum = 0u64;
    let y = y.as_chunks::<16>().0;
    let slog2_y = slog2_y.as_chunks::<16>().0;
    for ((x, y), slog2_y) in x.as_chunks::<16>().0.iter().zip(y).zip(slog2_y) {
        let mut mask = nonzero_mask(x);
        while mask != 0 {
            let j = mask.trailing_zeros() as usize % 16;
            sum = sum
                .wrapping_add(fast_slog2(x[j]))
                .wrapping_add(fast_slog2(x[j].wrapping_add(y[j])))
                .wrapping_sub(slog2_y[j]);
            mask &= mask - 1;
        }
    }
    sum
}

//------------------------------------------------------------------------------

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn vector_mismatch_sse2(array1: &[u32], array2: &[u32]) -> usize {
    let length = array1.len().min(array2.len());
    let (array1, array2) = (&array1[..length], &array2[..length]);
    let mut match_len = 0;
    let pairs1 = array1.as_chunks::<4>().0.as_chunks::<2>().0;
    let pairs2 = array2.as_chunks::<4>().0.as_chunks::<2>().0;
    for ([a0, a1], [b0, b1]) in pairs1.iter().zip(pairs2) {
        let equal0 = _mm_cmpeq_epi32(load(a0), load(b0));
        let equal1 = _mm_cmpeq_epi32(load(a1), load(b1));
        if _mm_movemask_epi8(_mm_and_si128(equal0, equal1)) != 0xFFFF {
            break;
        }
        match_len += 8;
    }
    let (chunks1, rest1) = array1[match_len..].as_chunks::<4>();
    let (chunks2, rest2) = array2[match_len..].as_chunks::<4>();
    for (values1, values2) in chunks1.iter().zip(chunks2) {
        let equal = _mm_cmpeq_epi32(load(values1), load(values2));
        let mask = _mm_movemask_epi8(equal) as u32;
        if mask != 0xFFFF {
            // Four bits for each value; the lowest zero is in the first that
            // differs.
            return match_len + (mask.trailing_ones() / 4) as usize;
        }
        match_len += 4;
    }
    match_len + portable::vector_mismatch(rest1, rest2)
}

/// Bundles multiple (1, 2, 4 or 8) pixels into a single pixel.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn bundle_color_map_sse2(row: &[u8], xbits: u32, dst: &mut [u32]) {
    let (chunks, rest) = row.as_chunks::<16>();
    match xbits {
        0 => {
            let ff = _mm_set1_epi16(0xFF00_u16 as i16);
            let zero = _mm_setzero_si128();
            // Store 0xff000000 | (row[x] << 8).
            for (row, dst) in chunks.iter().zip(dst.as_chunks_mut::<16>().0) {
                let input = load_bytes(row);
                let in_lo = _mm_unpacklo_epi8(zero, input);
                let in_hi = _mm_unpackhi_epi8(zero, input);
                let (dst, _) = dst.as_chunks_mut::<4>();
                store(&mut dst[0], _mm_unpacklo_epi16(in_lo, ff));
                store(&mut dst[1], _mm_unpackhi_epi16(in_lo, ff));
                store(&mut dst[2], _mm_unpacklo_epi16(in_hi, ff));
                store(&mut dst[3], _mm_unpackhi_epi16(in_hi, ff));
            }
        }
        1 => {
            let ff = _mm_set1_epi16(0xFF00_u16 as i16);
            let mul = _mm_set1_epi16(0x110);
            for (row, dst) in chunks.iter().zip(dst.as_chunks_mut::<8>().0) {
                // 0a0b | (where a/b are 4 bits).
                let input = load_bytes(row);
                let tmp = _mm_mullo_epi16(input, mul); // aba0
                let pack = _mm_and_si128(tmp, ff); // ab00
                let (dst, _) = dst.as_chunks_mut::<4>();
                store(&mut dst[0], _mm_unpacklo_epi16(pack, ff));
                store(&mut dst[1], _mm_unpackhi_epi16(pack, ff));
            }
        }
        2 => {
            let mask_or = _mm_set1_epi32(ARGB_BLACK as i32);
            let mul_cst = _mm_set1_epi16(0x0104);
            let mask_mul = _mm_set1_epi16(0x0F00);
            for (row, dst) in chunks.iter().zip(dst.as_chunks_mut::<4>().0) {
                // 000a000b000c000d | (where a/b/c/d are 2 bits).
                let input = load_bytes(row);
                let mul = _mm_mullo_epi16(input, mul_cst); // 00ab00b000cd00d0
                let tmp = _mm_and_si128(mul, mask_mul); // 00ab000000cd0000
                let shift = _mm_srli_epi32::<12>(tmp); // 00000000ab000000
                let pack = _mm_or_si128(shift, tmp); // 00000000abcd0000
                // Convert to 0xff00**00.
                store(dst, _mm_or_si128(pack, mask_or));
            }
        }
        _ => {
            debug_assert_eq!(xbits, 3);
            for (row, dst) in chunks.iter().zip(dst.as_chunks_mut::<2>().0) {
                // 0000000a00000000b... | (where a/b are 1 bit).
                let shift = _mm_slli_epi64::<7>(load_bytes(row));
                let bits = _mm_movemask_epi8(shift) as u32;
                dst[0] = ARGB_BLACK | ((bits & 0xFF) << 8);
                dst[1] = ARGB_BLACK | (bits & 0xFF00);
            }
        }
    }
    if !rest.is_empty() {
        portable::bundle_color_map(rest, xbits, &mut dst[(chunks.len() * 16) >> xbits..]);
    }
}

//------------------------------------------------------------------------------
// Batch version of Predictor Transform subtraction

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn average2(a0: __m128i, a1: __m128i) -> __m128i {
    // (a + b) >> 1 = ((a + b + 1) >> 1) - ((a ^ b) & 1)
    let ones = _mm_set1_epi8(1);
    let avg1 = _mm_avg_epu8(a0, a1);
    let one = _mm_and_si128(_mm_xor_si128(a0, a1), ones);
    _mm_sub_epi8(avg1, one)
}

/// The sum over each pixel's components of their absolute differences.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn get_sum_abs_diff32(a: __m128i, b: __m128i) -> __m128i {
    // We can unpack with any value on the upper 32 bits, provided it's the same
    // on both operands (so that their sum of abs diff is zero). Here we use a.
    let a_lo = _mm_unpacklo_epi32(a, a);
    let b_lo = _mm_unpacklo_epi32(b, a);
    let a_hi = _mm_unpackhi_epi32(a, a);
    let b_hi = _mm_unpackhi_epi32(b, a);
    let s_lo = _mm_sad_epu8(a_lo, b_lo);
    let s_hi = _mm_sad_epu8(a_hi, b_hi);
    _mm_packs_epi32(s_lo, s_hi)
}

/// Predictor11: select.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn select(l: __m128i, tl: __m128i, t: __m128i) -> __m128i {
    let pa = get_sum_abs_diff32(t, tl); // pa = sum |T-TL|
    let pb = get_sum_abs_diff32(l, tl); // pb = sum |L-TL|
    let mask = _mm_cmpgt_epi32(pb, pa);
    // pred = (pb > pa) ? L : T
    _mm_or_si128(_mm_and_si128(mask, l), _mm_andnot_si128(mask, t))
}

/// Predictor12: ClampedAddSubtractFull.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn clamped_add_subtract_full(l: __m128i, tl: __m128i, t: __m128i) -> __m128i {
    // One of the two differences is zero.
    let up = _mm_adds_epu8(l, _mm_subs_epu8(t, tl));
    _mm_subs_epu8(up, _mm_subs_epu8(tl, t))
}

/// Predictor13: ClampedAddSubtractHalf.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn clamped_add_subtract_half(l: __m128i, tl: __m128i, t: __m128i) -> __m128i {
    let avg = average2(l, t);
    // Half of an unsigned difference, which rounds towards zero either way.
    let half = |diff| _mm_and_si128(_mm_srli_epi16::<1>(diff), _mm_set1_epi8(0x7f));
    // One of the two differences is zero.
    let up = _mm_adds_epu8(avg, half(_mm_subs_epu8(avg, tl)));
    _mm_subs_epu8(up, half(_mm_subs_epu8(tl, avg)))
}

/// The prediction `MODE` from the pixels to the left, above to the left,
/// above, and above to the right.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn predictor<const MODE: usize>(l: __m128i, tl: __m128i, t: __m128i, tr: __m128i) -> __m128i {
    match MODE {
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => average2(average2(l, tr), t),
        6 => average2(l, tl),
        7 => average2(l, t),
        8 => average2(tl, t),
        9 => average2(t, tr),
        10 => average2(average2(t, tr), average2(l, tl)),
        11 => select(l, tl, t),
        12 => clamped_add_subtract_full(l, tl, t),
        13 => clamped_add_subtract_half(l, tl, t),
        _ => _mm_set1_epi32(ARGB_BLACK as i32),
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn predictor_sub_sse2<const MODE: usize>(input: &[u32], upper: &[u32], out: &mut [u32]) {
    let num_pixels = out.len();
    let src = input[1..=num_pixels].as_chunks::<4>().0;
    let left = &input[..num_pixels];
    // The first two predictors do not use the row above, which may be missing.
    let (top_left, top, top_right) = if MODE < 2 {
        (left, left, left)
    } else {
        (
            &upper[..num_pixels],
            &upper[1..=num_pixels],
            &upper[2..num_pixels + 2],
        )
    };
    let left = left.as_chunks::<4>().0;
    let top_left = top_left.as_chunks::<4>().0;
    let top = top.as_chunks::<4>().0;
    let top_right = top_right.as_chunks::<4>().0;
    let done = src.len() * 4;
    let neighbours = left.iter().zip(top_left).zip(top.iter().zip(top_right));
    for ((out, src), ((l, tl), (t, tr))) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src)
        .zip(neighbours)
    {
        let pred = predictor::<MODE>(load(l), load(tl), load(t), load(tr));
        store(out, _mm_sub_epi8(load(src), pred));
    }
    if done != num_pixels {
        portable::PREDICTORS_SUB[MODE](
            &input[done..],
            upper.get(done..).unwrap_or(&[]),
            &mut out[done..],
        );
    }
}
