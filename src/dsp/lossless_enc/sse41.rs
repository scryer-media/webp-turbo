// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_enc_sse41.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the loops over tiles count
// each vector before loading the next.

//! The kernels for x86 SSE4.1 that improve on those for SSE2.

// Where the target always has these instructions, the compiler asks for no
// `unsafe` to call the functions that use them.
#![allow(unused_unsafe)]

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{LosslessEncDsp, portable};

/// Installs the kernels of this file.
///
/// # Safety
///
/// The CPU has SSE4.1.
pub(super) unsafe fn init(dsp: &mut LosslessEncDsp) {
    dsp.extra_cost = extra_cost;
    dsp.subtract_green = subtract_green;
    dsp.collect_color_blue = collect_color_blue;
    dsp.collect_color_red = collect_color_red;
}

fn extra_cost(population: &[u32]) -> u32 {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE4.1.
    unsafe { extra_cost_sse41(population) }
}

fn subtract_green(argb_data: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE4.1.
    unsafe { subtract_green_sse41(argb_data) }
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
    // SSE4.1.
    unsafe {
        collect_color_blue_sse41(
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
    // SSE4.1.
    unsafe { collect_color_red_sse41(argb, stride, tile_width, tile_height, green_to_red, histo) }
}

#[inline]
#[target_feature(enable = "sse4.1")]
fn load(values: &[u32; 4]) -> __m128i {
    // SAFETY: the array holds the 16 bytes read, and the load needs no
    // alignment.
    unsafe { _mm_loadu_si128(values.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "sse4.1")]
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
#[target_feature(enable = "sse4.1")]
fn mk_cst_16(high: i32, low: i32) -> __m128i {
    _mm_set1_epi32((high << 16) | (low & 0xFFFF))
}

//------------------------------------------------------------------------------
// Cost operations.

#[inline]
#[target_feature(enable = "sse4.1")]
fn horizontal_sum(cost: __m128i) -> u32 {
    let cost = _mm_add_epi32(cost, _mm_srli_si128::<8>(cost));
    let cost = _mm_add_epi32(cost, _mm_srli_si128::<4>(cost));
    _mm_cvtsi128_si32(cost) as u32
}

#[target_feature(enable = "sse4.1")]
fn extra_cost_sse41(population: &[u32]) -> u32 {
    debug_assert_eq!(population.len() % 8, 0);
    let (first, rest) = population.split_at(8);
    let mut cost = _mm_set_epi32(
        first[7].wrapping_mul(2) as i32,
        first[6].wrapping_mul(2) as i32,
        first[5] as i32,
        first[4] as i32,
    );
    let mut w = _mm_set_epi32(6, 5, 4, 3);
    let four = _mm_set1_epi32(4);
    for [a0, a1] in rest.as_chunks::<4>().0.as_chunks::<2>().0 {
        let a2 = _mm_hadd_epi32(load(a0), load(a1));
        cost = _mm_add_epi32(_mm_mullo_epi32(a2, w), cost);
        w = _mm_add_epi32(w, four);
    }
    horizontal_sum(cost)
}

//------------------------------------------------------------------------------
// Subtract-Green Transform

#[target_feature(enable = "sse4.1")]
pub(super) fn subtract_green_sse41(argb_data: &mut [u32]) {
    let shuffle = _mm_setr_epi8(1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1);
    let (chunks, rest) = argb_data.as_chunks_mut::<4>();
    for pixels in chunks {
        let input = load(pixels);
        let in_0g0g = _mm_shuffle_epi8(input, shuffle);
        store(pixels, _mm_sub_epi8(input, in_0g0g));
    }
    portable::subtract_green(rest);
}

//------------------------------------------------------------------------------
// Color Transform

#[target_feature(enable = "sse4.1")]
pub(super) fn collect_color_blue_sse41(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_blue: i32,
    red_to_blue: i32,
    histo: &mut [u32; 256],
) {
    let mult = mk_cst_16(cst_5b(red_to_blue) + 256, cst_5b(green_to_blue));
    let perm = _mm_setr_epi8(-1, 1, -1, 2, -1, 5, -1, 6, -1, 9, -1, 10, -1, 13, -1, 14);
    for row in argb.chunks(stride).take(tile_height) {
        for src in row[..tile_width].as_chunks::<4>().0 {
            let a = load(src);
            let b = _mm_shuffle_epi8(a, perm);
            let c = _mm_mulhi_epi16(b, mult);
            let d = _mm_sub_epi16(a, c);
            let e = _mm_add_epi16(_mm_srli_epi32::<16>(d), d);
            histo[_mm_extract_epi8::<0>(e) as usize & 0xFF] += 1;
            histo[_mm_extract_epi8::<4>(e) as usize & 0xFF] += 1;
            histo[_mm_extract_epi8::<8>(e) as usize & 0xFF] += 1;
            histo[_mm_extract_epi8::<12>(e) as usize & 0xFF] += 1;
        }
    }
    let left_over = tile_width % 4;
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

#[target_feature(enable = "sse4.1")]
pub(super) fn collect_color_red_sse41(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_red: i32,
    histo: &mut [u32; 256],
) {
    let mult = mk_cst_16(0, cst_5b(green_to_red));
    let mask_g = _mm_set1_epi32(0x0000_FF00);
    for row in argb.chunks(stride).take(tile_height) {
        for src in row[..tile_width].as_chunks::<4>().0 {
            let a = load(src);
            let b = _mm_and_si128(a, mask_g);
            let c = _mm_madd_epi16(b, mult);
            let d = _mm_sub_epi16(a, c);
            histo[_mm_extract_epi8::<2>(d) as usize & 0xFF] += 1;
            histo[_mm_extract_epi8::<6>(d) as usize & 0xFF] += 1;
            histo[_mm_extract_epi8::<10>(d) as usize & 0xFF] += 1;
            histo[_mm_extract_epi8::<14>(d) as usize & 0xFF] += 1;
        }
    }
    let left_over = tile_width % 4;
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
