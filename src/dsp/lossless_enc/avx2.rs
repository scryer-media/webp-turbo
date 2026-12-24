// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_enc_avx2.c
//
// Copyright 2025 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the predictors share one
// loop; the loops over histograms go one vector at a time; a mismatch is
// located from its mask; the pixels of large tiles are counted in several
// histograms.

//! The kernels for x86 AVX2.

// Where the target always has these instructions, the compiler asks for no
// `unsafe` to call the functions that use them.
#![allow(unused_unsafe)]

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{ARGB_BLACK, LosslessEncDsp, Multipliers, fast_slog2, portable, sse2, sse41};

/// Installs the kernels of this file.
///
/// # Safety
///
/// The CPU has AVX2.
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
    // AVX2.
    unsafe { subtract_green_avx2(argb_data) }
}

fn transform_color(m: &Multipliers, argb_data: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // AVX2.
    unsafe { transform_color_avx2(m, argb_data) }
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
    // AVX2.
    unsafe {
        collect_color_blue_avx2(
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
    // AVX2.
    unsafe { collect_color_red_avx2(argb, stride, tile_width, tile_height, green_to_red, histo) }
}

fn add_vector(a: &[u32], b: &[u32], out: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // AVX2.
    unsafe { add_vector_avx2(a, b, out) }
}

fn add_vector_eq(a: &[u32], out: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // AVX2.
    unsafe { add_vector_eq_avx2(a, out) }
}

fn added_slog2(x: &[u32; 256], y: &[u32; 256], slog2_y: &[u64; 256]) -> u64 {
    // SAFETY: only `init` hands this function out, and its caller promises
    // AVX2.
    unsafe { added_slog2_avx2(x, y, slog2_y) }
}

pub(super) fn vector_mismatch(array1: &[u32], array2: &[u32]) -> usize {
    // SAFETY: either `init` handed this function out, and its caller promises
    // AVX2, or it is called directly, in a build for CPUs that all have AVX2.
    unsafe { vector_mismatch_avx2(array1, array2) }
}

fn bundle_color_map(row: &[u8], xbits: u32, dst: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // AVX2.
    unsafe { bundle_color_map_avx2(row, xbits, dst) }
}

fn predictor_sub<const MODE: usize>(input: &[u32], upper: &[u32], out: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // AVX2.
    unsafe { predictor_sub_avx2::<MODE>(input, upper, out) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load(values: &[u32; 8]) -> __m256i {
    // SAFETY: the array holds the 32 bytes read, and the load needs no
    // alignment.
    unsafe { _mm256_loadu_si256(values.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_bytes(values: &[u8; 32]) -> __m256i {
    // SAFETY: the array holds the 32 bytes read, and the load needs no
    // alignment.
    unsafe { _mm256_loadu_si256(values.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store(out: &mut [u32; 8], value: __m256i) {
    // SAFETY: the array holds the 32 bytes written, and the store needs no
    // alignment.
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), value) }
}

/// A sign-extended multiplying constant, pre-shifted by 5.
#[inline]
fn cst_5b(x: i32) -> i32 {
    i32::from(x as i8) << 3
}

/// Repeats a pair of 16-bit values.
#[inline]
#[target_feature(enable = "avx2")]
fn mk_cst_16(high: i32, low: i32) -> __m256i {
    _mm256_set1_epi32((high << 16) | (low & 0xFFFF))
}

//------------------------------------------------------------------------------
// Subtract-Green Transform

#[target_feature(enable = "avx2")]
fn subtract_green_avx2(argb_data: &mut [u32]) {
    // The indices are within each half of the vector.
    let shuffle = _mm256_setr_epi8(
        1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1, 1, -1, 1, -1, 5, -1, 5, -1, 9,
        -1, 9, -1, 13, -1, 13, -1,
    );
    let (chunks, rest) = argb_data.as_chunks_mut::<8>();
    for pixels in chunks {
        let input = load(pixels); // argb
        let in_0g0g = _mm256_shuffle_epi8(input, shuffle);
        store(pixels, _mm256_sub_epi8(input, in_0g0g));
    }
    sse41::subtract_green_sse41(rest);
}

//------------------------------------------------------------------------------
// Color Transform

#[target_feature(enable = "avx2")]
fn transform_color_avx2(m: &Multipliers, argb_data: &mut [u32]) {
    let mults_rb = mk_cst_16(
        cst_5b(i32::from(m.green_to_red)),
        cst_5b(i32::from(m.green_to_blue)),
    );
    let mults_b2 = mk_cst_16(cst_5b(i32::from(m.red_to_blue)), 0);
    let mask_rb = _mm256_set1_epi32(0x00FF_00FF); // red-blue masks
    // The indices are within each half of the vector.
    let shuffle = _mm256_setr_epi8(
        -1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1, 1, -1, 1, -1, 5, -1, 5, -1,
        9, -1, 9, -1, 13, -1, 13,
    );
    let (chunks, rest) = argb_data.as_chunks_mut::<8>();
    for pixels in chunks {
        let input = load(pixels); // argb
        let a = _mm256_shuffle_epi8(input, shuffle); // g0g0
        let b = _mm256_mulhi_epi16(a, mults_rb); // x dr  x db1
        let c = _mm256_slli_epi16::<8>(input); // r 0   b   0
        let d = _mm256_mulhi_epi16(c, mults_b2); // x db2 0   0
        let e = _mm256_srli_epi32::<16>(d); // 0 0   x db2
        let f = _mm256_add_epi8(e, b); // x dr  x  db
        let g = _mm256_and_si256(f, mask_rb); // 0 dr  0  db
        store(pixels, _mm256_sub_epi8(input, g));
    }
    sse2::transform_color_sse2(m, rest);
}

//------------------------------------------------------------------------------

/// The new blue of each pixel if `BLUE` is set, or its new red, in the lowest
/// byte of the pixel.
#[inline]
#[target_feature(enable = "avx2")]
fn new_color<const BLUE: bool>(a: __m256i, mult: __m256i) -> __m256i {
    if BLUE {
        // The indices are within each half of the vector.
        let perm = _mm256_setr_epi8(
            -1, 1, -1, 2, -1, 5, -1, 6, -1, 9, -1, 10, -1, 13, -1, 14, -1, 1, -1, 2, -1, 5, -1, 6,
            -1, 9, -1, 10, -1, 13, -1, 14,
        );
        let b = _mm256_shuffle_epi8(a, perm);
        let c = _mm256_mulhi_epi16(b, mult);
        let d = _mm256_sub_epi16(a, c);
        _mm256_add_epi16(_mm256_srli_epi32::<16>(d), d)
    } else {
        let mask_g = _mm256_set1_epi32(0x0000_FF00);
        let b = _mm256_and_si256(a, mask_g);
        let c = _mm256_madd_epi16(b, mult);
        _mm256_srli_epi32::<16>(_mm256_sub_epi16(a, c))
    }
}

/// The pixels of a tile.
#[derive(Clone, Copy)]
struct Tile<'a> {
    argb: &'a [u32],
    stride: usize,
    width: usize,
    height: usize,
}

/// Counts the new blue or red of the pixels of a tile, but for the last ones of
/// each row that do not fill a vector.
#[inline]
#[target_feature(enable = "avx2")]
fn count_tile<const BLUE: bool>(tile: Tile<'_>, mult: __m256i, histo: &mut [u32; 256]) {
    // Values next to each other go to separate histograms where there are
    // enough of them: an increment of a count that was just stored has to wait
    // for it.
    match tile.width * tile.height {
        ..256 => count_rows::<BLUE, 1>(tile, mult, std::array::from_mut(histo)),
        256..1024 => {
            let mut parts = [[0; 256]; 2];
            count_rows::<BLUE, 2>(tile, mult, &mut parts);
            for part in &parts {
                add_vector_eq_avx2(part, histo);
            }
        }
        1024.. => {
            let mut parts = [[0; 256]; 4];
            count_rows::<BLUE, 4>(tile, mult, &mut parts);
            for part in &parts {
                add_vector_eq_avx2(part, histo);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn count_rows<const BLUE: bool, const PARTS: usize>(
    tile: Tile<'_>,
    mult: __m256i,
    parts: &mut [[u32; 256]; PARTS],
) {
    for row in tile.argb.chunks(tile.stride).take(tile.height) {
        for src in row[..tile.width].as_chunks::<8>().0 {
            let new = new_color::<BLUE>(load(src), mult);
            let mut unpacked = [0; 8];
            store(&mut unpacked, new);
            for (i, pixel) in unpacked.into_iter().enumerate() {
                parts[i % PARTS][pixel as usize & 0xFF] += 1;
            }
        }
    }
}

#[target_feature(enable = "avx2")]
fn collect_color_blue_avx2(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_blue: i32,
    red_to_blue: i32,
    histo: &mut [u32; 256],
) {
    let mult = mk_cst_16(cst_5b(red_to_blue) + 256, cst_5b(green_to_blue));
    let tile = Tile {
        argb,
        stride,
        width: tile_width,
        height: tile_height,
    };
    count_tile::<true>(tile, mult, histo);
    let left_over = tile_width % 8;
    if left_over > 0 {
        sse41::collect_color_blue_sse41(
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

#[target_feature(enable = "avx2")]
fn collect_color_red_avx2(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_red: i32,
    histo: &mut [u32; 256],
) {
    let mult = mk_cst_16(0, cst_5b(green_to_red));
    let tile = Tile {
        argb,
        stride,
        width: tile_width,
        height: tile_height,
    };
    count_tile::<false>(tile, mult, histo);
    let left_over = tile_width % 8;
    if left_over > 0 {
        sse41::collect_color_red_sse41(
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

#[target_feature(enable = "avx2")]
fn add_vector_avx2(a: &[u32], b: &[u32], out: &mut [u32]) {
    let size = out.len().min(a.len()).min(b.len());
    let (a, a_rest) = a[..size].as_chunks::<8>();
    let (b, b_rest) = b[..size].as_chunks::<8>();
    let (out, out_rest) = out[..size].as_chunks_mut::<8>();
    for ((a, b), out) in a.iter().zip(b).zip(out) {
        store(out, _mm256_add_epi32(load(a), load(b)));
    }
    portable::add_vector(a_rest, b_rest, out_rest);
}

#[target_feature(enable = "avx2")]
fn add_vector_eq_avx2(a: &[u32], out: &mut [u32]) {
    let size = out.len().min(a.len());
    let (a, a_rest) = a[..size].as_chunks::<8>();
    let (out, out_rest) = out[..size].as_chunks_mut::<8>();
    for (a, out) in a.iter().zip(out) {
        let sum = _mm256_add_epi32(load(a), load(out));
        store(out, sum);
    }
    portable::add_vector_eq(a_rest, out_rest);
}

//------------------------------------------------------------------------------
// Entropy

/// A bit for each of 32 counts, set where it is not zero.
#[inline]
#[target_feature(enable = "avx2")]
fn nonzero_mask(counts: &[u32; 32]) -> u32 {
    let (counts, _) = counts.as_chunks::<8>();
    let lo = _mm256_packs_epi32(load(&counts[0]), load(&counts[1]));
    let hi = _mm256_packs_epi32(load(&counts[2]), load(&counts[3]));
    let packed = _mm256_packs_epi16(lo, hi);
    // Packing works on each half of the vectors, so put the groups of four
    // back in order.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let ordered = _mm256_permutevar8x32_epi32(packed, order);
    // Saturated, a count that is not zero stays so. One of 1 << 31 or more
    // turns negative, so compare with zero for equality.
    !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(ordered, _mm256_setzero_si256())) as u32)
}

#[target_feature(enable = "avx2")]
fn added_slog2_avx2(x: &[u32; 256], y: &[u32; 256], slog2_y: &[u64; 256]) -> u64 {
    let mut sum = 0u64;
    let y = y.as_chunks::<32>().0;
    let slog2_y = slog2_y.as_chunks::<32>().0;
    for ((x, y), slog2_y) in x.as_chunks::<32>().0.iter().zip(y).zip(slog2_y) {
        let mut mask = nonzero_mask(x);
        while mask != 0 {
            let j = mask.trailing_zeros() as usize % 32;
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

#[target_feature(enable = "avx2")]
fn vector_mismatch_avx2(array1: &[u32], array2: &[u32]) -> usize {
    let length = array1.len().min(array2.len());
    let (array1, array2) = (&array1[..length], &array2[..length]);
    let mut match_len = 0;
    let pairs1 = array1.as_chunks::<8>().0.as_chunks::<2>().0;
    let pairs2 = array2.as_chunks::<8>().0.as_chunks::<2>().0;
    for ([a0, a1], [b0, b1]) in pairs1.iter().zip(pairs2) {
        let equal0 = _mm256_cmpeq_epi32(load(a0), load(b0));
        let equal1 = _mm256_cmpeq_epi32(load(a1), load(b1));
        // -1 if all bits are set.
        if _mm256_movemask_epi8(_mm256_and_si256(equal0, equal1)) != -1 {
            break;
        }
        match_len += 16;
    }
    let (chunks1, rest1) = array1[match_len..].as_chunks::<8>();
    let (chunks2, rest2) = array2[match_len..].as_chunks::<8>();
    for (values1, values2) in chunks1.iter().zip(chunks2) {
        let equal = _mm256_cmpeq_epi32(load(values1), load(values2));
        let mask = _mm256_movemask_epi8(equal) as u32;
        if mask != u32::MAX {
            // Four bits for each value; the lowest zero is in the first that
            // differs.
            return match_len + (mask.trailing_ones() / 4) as usize;
        }
        match_len += 8;
    }
    match_len + portable::vector_mismatch(rest1, rest2)
}

/// Bundles multiple (1, 2, 4 or 8) pixels into a single pixel.
#[target_feature(enable = "avx2")]
pub(super) fn bundle_color_map_avx2(row: &[u8], xbits: u32, dst: &mut [u32]) {
    let (chunks, rest) = row.as_chunks::<32>();
    match xbits {
        0 => {
            let ff = _mm256_set1_epi16(0xFF00_u16 as i16);
            let zero = _mm256_setzero_si256();
            // Store 0xff000000 | (row[x] << 8).
            for (row, dst) in chunks.iter().zip(dst.as_chunks_mut::<32>().0) {
                let input = load_bytes(row);
                let in_lo = _mm256_unpacklo_epi8(zero, input);
                let dst0 = _mm256_unpacklo_epi16(in_lo, ff);
                let dst1 = _mm256_unpackhi_epi16(in_lo, ff);
                let in_hi = _mm256_unpackhi_epi8(zero, input);
                let dst2 = _mm256_unpacklo_epi16(in_hi, ff);
                let dst3 = _mm256_unpackhi_epi16(in_hi, ff);
                // The low halves come first, then the high ones.
                let (dst, _) = dst.as_chunks_mut::<8>();
                store(&mut dst[0], _mm256_permute2x128_si256::<0x20>(dst0, dst1));
                store(&mut dst[1], _mm256_permute2x128_si256::<0x20>(dst2, dst3));
                store(&mut dst[2], _mm256_permute2x128_si256::<0x31>(dst0, dst1));
                store(&mut dst[3], _mm256_permute2x128_si256::<0x31>(dst2, dst3));
            }
        }
        1 => {
            let ff = _mm256_set1_epi16(0xFF00_u16 as i16);
            let mul = _mm256_set1_epi16(0x110);
            for (row, dst) in chunks.iter().zip(dst.as_chunks_mut::<16>().0) {
                // 0a0b | (where a/b are 4 bits).
                let input = load_bytes(row);
                let tmp = _mm256_mullo_epi16(input, mul); // aba0
                let pack = _mm256_and_si256(tmp, ff); // ab00
                let dst0 = _mm256_unpacklo_epi16(pack, ff);
                let dst1 = _mm256_unpackhi_epi16(pack, ff);
                let (dst, _) = dst.as_chunks_mut::<8>();
                store(&mut dst[0], _mm256_permute2x128_si256::<0x20>(dst0, dst1));
                store(&mut dst[1], _mm256_permute2x128_si256::<0x31>(dst0, dst1));
            }
        }
        2 => {
            let mask_or = _mm256_set1_epi32(ARGB_BLACK as i32);
            let mul_cst = _mm256_set1_epi16(0x0104);
            let mask_mul = _mm256_set1_epi16(0x0F00);
            for (row, dst) in chunks.iter().zip(dst.as_chunks_mut::<8>().0) {
                // 000a000b000c000d | (where a/b/c/d are 2 bits).
                let input = load_bytes(row);
                let mul = _mm256_mullo_epi16(input, mul_cst); // 00ab00b000cd00d0
                let tmp = _mm256_and_si256(mul, mask_mul); // 00ab000000cd0000
                let shift = _mm256_srli_epi32::<12>(tmp); // 00000000ab000000
                let pack = _mm256_or_si256(shift, tmp); // 00000000abcd0000
                // Convert to 0xff00**00.
                store(dst, _mm256_or_si256(pack, mask_or));
            }
        }
        _ => {
            debug_assert_eq!(xbits, 3);
            for (row, dst) in chunks.iter().zip(dst.as_chunks_mut::<4>().0) {
                // 0000000a00000000b... | (where a/b are 1 bit).
                let shift = _mm256_slli_epi64::<7>(load_bytes(row));
                let bits = _mm256_movemask_epi8(shift) as u32;
                for (dst, bits) in dst.iter_mut().zip(bits.to_le_bytes()) {
                    *dst = ARGB_BLACK | (u32::from(bits) << 8);
                }
            }
        }
    }
    if !rest.is_empty() {
        sse2::bundle_color_map_sse2(rest, xbits, &mut dst[(chunks.len() * 32) >> xbits..]);
    }
}

//------------------------------------------------------------------------------
// Batch version of Predictor Transform subtraction

#[inline]
#[target_feature(enable = "avx2")]
fn average2(a0: __m256i, a1: __m256i) -> __m256i {
    // (a + b) >> 1 = ((a + b + 1) >> 1) - ((a ^ b) & 1)
    let ones = _mm256_set1_epi8(1);
    let avg1 = _mm256_avg_epu8(a0, a1);
    let one = _mm256_and_si256(_mm256_xor_si256(a0, a1), ones);
    _mm256_sub_epi8(avg1, one)
}

/// The sum over each pixel's components of their absolute differences.
#[inline]
#[target_feature(enable = "avx2")]
fn get_sum_abs_diff32(a: __m256i, b: __m256i) -> __m256i {
    // We can unpack with any value on the upper 32 bits, provided it's the same
    // on both operands (so that their sum of abs diff is zero). Here we use a.
    let a_lo = _mm256_unpacklo_epi32(a, a);
    let b_lo = _mm256_unpacklo_epi32(b, a);
    let a_hi = _mm256_unpackhi_epi32(a, a);
    let b_hi = _mm256_unpackhi_epi32(b, a);
    let s_lo = _mm256_sad_epu8(a_lo, b_lo);
    let s_hi = _mm256_sad_epu8(a_hi, b_hi);
    _mm256_packs_epi32(s_lo, s_hi)
}

/// Predictor11: select.
#[inline]
#[target_feature(enable = "avx2")]
fn select(l: __m256i, tl: __m256i, t: __m256i) -> __m256i {
    let pa = get_sum_abs_diff32(t, tl); // pa = sum |T-TL|
    let pb = get_sum_abs_diff32(l, tl); // pb = sum |L-TL|
    let mask = _mm256_cmpgt_epi32(pb, pa);
    // pred = (pb > pa) ? L : T
    _mm256_or_si256(_mm256_and_si256(mask, l), _mm256_andnot_si256(mask, t))
}

/// Predictor12: ClampedAddSubtractFull.
#[inline]
#[target_feature(enable = "avx2")]
fn clamped_add_subtract_full(l: __m256i, tl: __m256i, t: __m256i) -> __m256i {
    let zero = _mm256_setzero_si256();
    let diff_lo = _mm256_sub_epi16(
        _mm256_unpacklo_epi8(t, zero),
        _mm256_unpacklo_epi8(tl, zero),
    );
    let diff_hi = _mm256_sub_epi16(
        _mm256_unpackhi_epi8(t, zero),
        _mm256_unpackhi_epi8(tl, zero),
    );
    let pred_lo = _mm256_add_epi16(_mm256_unpacklo_epi8(l, zero), diff_lo);
    let pred_hi = _mm256_add_epi16(_mm256_unpackhi_epi8(l, zero), diff_hi);
    _mm256_packus_epi16(pred_lo, pred_hi)
}

/// Half of the components for predictor 13, widened to 16 bits.
#[inline]
#[target_feature(enable = "avx2")]
fn add_subtract_half(l: __m256i, tl: __m256i, t: __m256i) -> __m256i {
    let avg = _mm256_srli_epi16::<1>(_mm256_add_epi16(t, l));
    let a1 = _mm256_sub_epi16(avg, tl);
    // Makes the shift below round towards zero.
    let bit_fix = _mm256_cmpgt_epi16(tl, avg);
    let a2 = _mm256_sub_epi16(a1, bit_fix);
    let a3 = _mm256_srai_epi16::<1>(a2);
    _mm256_add_epi16(avg, a3)
}

/// Predictor13: ClampedAddSubtractHalf.
#[inline]
#[target_feature(enable = "avx2")]
fn clamped_add_subtract_half(l: __m256i, tl: __m256i, t: __m256i) -> __m256i {
    let zero = _mm256_setzero_si256();
    let lo = add_subtract_half(
        _mm256_unpacklo_epi8(l, zero),
        _mm256_unpacklo_epi8(tl, zero),
        _mm256_unpacklo_epi8(t, zero),
    );
    let hi = add_subtract_half(
        _mm256_unpackhi_epi8(l, zero),
        _mm256_unpackhi_epi8(tl, zero),
        _mm256_unpackhi_epi8(t, zero),
    );
    _mm256_packus_epi16(lo, hi)
}

/// The prediction `MODE` from the pixels to the left, above to the left,
/// above, and above to the right.
#[inline]
#[target_feature(enable = "avx2")]
fn predictor<const MODE: usize>(l: __m256i, tl: __m256i, t: __m256i, tr: __m256i) -> __m256i {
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
        _ => _mm256_set1_epi32(ARGB_BLACK as i32),
    }
}

#[target_feature(enable = "avx2")]
fn predictor_sub_avx2<const MODE: usize>(input: &[u32], upper: &[u32], out: &mut [u32]) {
    let num_pixels = out.len();
    let src = input[1..=num_pixels].as_chunks::<8>().0;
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
    let left = left.as_chunks::<8>().0;
    let top_left = top_left.as_chunks::<8>().0;
    let top = top.as_chunks::<8>().0;
    let top_right = top_right.as_chunks::<8>().0;
    let done = src.len() * 8;
    let neighbours = left.iter().zip(top_left).zip(top.iter().zip(top_right));
    for ((out, src), ((l, tl), (t, tr))) in out
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(src)
        .zip(neighbours)
    {
        let pred = predictor::<MODE>(load(l), load(tl), load(t), load(tr));
        store(out, _mm256_sub_epi8(load(src), pred));
    }
    if done != num_pixels {
        sse2::predictor_sub_sse2::<MODE>(
            &input[done..],
            upper.get(done..).unwrap_or(&[]),
            &mut out[done..],
        );
    }
}
