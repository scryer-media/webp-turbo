// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_enc_sse41.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the loops over tiles count
// each vector before loading the next, and the pixels of large tiles in several
// histograms.

//! The kernels for x86 SSE4.1 that improve on those for SSE2.

// Where the target always has these instructions, the compiler asks for no
// `unsafe` to call the functions that use them.
#![allow(unused_unsafe)]

use crate::dsp::sse::*;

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
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn load(values: &[u32; 4]) -> __m128i {
    // SAFETY: the array holds the 16 bytes read, and the load needs no
    // alignment.
    unsafe { _mm_loadu_si128(values.as_ptr().cast()) }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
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
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn mk_cst_16(high: i32, low: i32) -> __m128i {
    _mm_set1_epi32((high << 16) | (low & 0xFFFF))
}

//------------------------------------------------------------------------------
// Cost operations.

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn horizontal_sum(cost: __m128i) -> u32 {
    let cost = _mm_add_epi32(cost, _mm_srli_si128::<8>(cost));
    let cost = _mm_add_epi32(cost, _mm_srli_si128::<4>(cost));
    _mm_cvtsi128_si32(cost) as u32
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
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

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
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

/// The new blue of each pixel if `BLUE` is set, or its new red, in the lowest
/// byte of the pixel.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn new_color<const BLUE: bool>(a: __m128i, mult: __m128i) -> __m128i {
    if BLUE {
        let perm = _mm_setr_epi8(-1, 1, -1, 2, -1, 5, -1, 6, -1, 9, -1, 10, -1, 13, -1, 14);
        let b = _mm_shuffle_epi8(a, perm);
        let c = _mm_mulhi_epi16(b, mult);
        let d = _mm_sub_epi16(a, c);
        _mm_add_epi16(_mm_srli_epi32::<16>(d), d)
    } else {
        let mask_g = _mm_set1_epi32(0x0000_FF00);
        let b = _mm_and_si128(a, mask_g);
        let c = _mm_madd_epi16(b, mult);
        _mm_srli_epi32::<16>(_mm_sub_epi16(a, c))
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
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn count_tile<const BLUE: bool>(tile: Tile<'_>, mult: __m128i, histo: &mut [u32; 256]) {
    // Values next to each other go to separate histograms where there are
    // enough of them: an increment of a count that was just stored has to wait
    // for it.
    match tile.width * tile.height {
        ..256 => count_rows::<BLUE, 1>(tile, mult, std::array::from_mut(histo)),
        256..1024 => {
            let mut parts = [[0; 256]; 2];
            count_rows::<BLUE, 2>(tile, mult, &mut parts);
            for part in &parts {
                portable::add_vector_eq(part, histo);
            }
        }
        1024.. => {
            let mut parts = [[0; 256]; 4];
            count_rows::<BLUE, 4>(tile, mult, &mut parts);
            for part in &parts {
                portable::add_vector_eq(part, histo);
            }
        }
    }
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn count_rows<const BLUE: bool, const PARTS: usize>(
    tile: Tile<'_>,
    mult: __m128i,
    parts: &mut [[u32; 256]; PARTS],
) {
    for row in tile.argb.chunks(tile.stride).take(tile.height) {
        for src in row[..tile.width].as_chunks::<4>().0 {
            let new = new_color::<BLUE>(load(src), mult);
            parts[0][_mm_extract_epi8::<0>(new) as usize & 0xFF] += 1;
            parts[1 % PARTS][_mm_extract_epi8::<4>(new) as usize & 0xFF] += 1;
            parts[2 % PARTS][_mm_extract_epi8::<8>(new) as usize & 0xFF] += 1;
            parts[3 % PARTS][_mm_extract_epi8::<12>(new) as usize & 0xFF] += 1;
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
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
    let tile = Tile {
        argb,
        stride,
        width: tile_width,
        height: tile_height,
    };
    count_tile::<true>(tile, mult, histo);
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

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
pub(super) fn collect_color_red_sse41(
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
