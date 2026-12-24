// Ported from libwebp 1.6.0 (4fa2191): src/dsp/yuv_sse41.c,
// src/dsp/upsampling_sse41.c, src/dsp/common_sse41.h
//
// Copyright 2016 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; only the packing of RGB
// and BGR is here, the loops being those of the SSE2 kernels.

//! The upsampler and the sampler to RGB and BGR for x86 SSE4.1. Formats of four
//! bytes stay with SSE2, as in libwebp.

use crate::dsp::sse::*;

use super::portable::{self, Format};
use super::sse2::{Store, pack_planar, sample_row, store_24b, upsample_line_pair};
use super::{ChromaRows, RowPair, YuvDsp};

/// RGB, stored with byte shuffles.
struct Rgb;

impl Format for Rgb {
    const STEP: usize = <portable::Rgb as Format>::STEP;

    #[inline(always)]
    fn put(y: u8, u: u8, v: u8, dst: &mut [u8]) {
        portable::Rgb::put(y, u, v, dst);
    }
}

impl Store for Rgb {
    #[inline]
    #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
    unsafe fn store_32(r: [__m128i; 4], g: [__m128i; 4], b: [__m128i; 4], dst: *mut u8) {
        // SAFETY: the caller guarantees the 96 bytes.
        unsafe { store_24b(planar_to_24b(pack_planar(r, g, b)), dst) }
    }
}

/// BGR, stored with byte shuffles.
struct Bgr;

impl Format for Bgr {
    const STEP: usize = <portable::Bgr as Format>::STEP;

    #[inline(always)]
    fn put(y: u8, u: u8, v: u8, dst: &mut [u8]) {
        portable::Bgr::put(y, u, v, dst);
    }
}

impl Store for Bgr {
    #[inline]
    #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
    unsafe fn store_32(r: [__m128i; 4], g: [__m128i; 4], b: [__m128i; 4], dst: *mut u8) {
        // SAFETY: the caller guarantees the 96 bytes.
        unsafe { store_24b(planar_to_24b(pack_planar(b, g, r)), dst) }
    }
}

/// Shuffles two registers of a channel as A0 0 0 A1 0 0 A2 ...
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn spread(lo: __m128i, hi: __m128i, shuffles: [__m128i; 3]) -> [__m128i; 6] {
    let [shuff0, shuff1, shuff2] = shuffles;
    [
        _mm_shuffle_epi8(lo, shuff0),
        _mm_shuffle_epi8(lo, shuff1),
        _mm_shuffle_epi8(lo, shuff2),
        _mm_shuffle_epi8(hi, shuff0),
        _mm_shuffle_epi8(hi, shuff1),
        _mm_shuffle_epi8(hi, shuff2),
    ]
}

/// Packs `rrrr... rrrr... gggg... gggg... bbbb... bbbb...` as `rgbrgb...`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
#[rustfmt::skip]
fn planar_to_24b(planar: [__m128i; 6]) -> [__m128i; 6] {
    let [r0, r1, g0, g1, b0, b1] = planar;
    let r = spread(r0, r1, [
        _mm_set_epi8(5, -1, -1, 4, -1, -1, 3, -1, -1, 2, -1, -1, 1, -1, -1, 0),
        _mm_set_epi8(-1, 10, -1, -1, 9, -1, -1, 8, -1, -1, 7, -1, -1, 6, -1, -1),
        _mm_set_epi8(-1, -1, 15, -1, -1, 14, -1, -1, 13, -1, -1, 12, -1, -1, 11, -1),
    ]);
    // Same as before, just shifted to the left by one and including the right
    // padding.
    let g = spread(g0, g1, [
        _mm_set_epi8(-1, -1, 4, -1, -1, 3, -1, -1, 2, -1, -1, 1, -1, -1, 0, -1),
        _mm_set_epi8(10, -1, -1, 9, -1, -1, 8, -1, -1, 7, -1, -1, 6, -1, -1, 5),
        _mm_set_epi8(-1, 15, -1, -1, 14, -1, -1, 13, -1, -1, 12, -1, -1, 11, -1, -1),
    ]);
    let b = spread(b0, b1, [
        _mm_set_epi8(-1, 4, -1, -1, 3, -1, -1, 2, -1, -1, 1, -1, -1, 0, -1, -1),
        _mm_set_epi8(-1, -1, 9, -1, -1, 8, -1, -1, 7, -1, -1, 6, -1, -1, 5, -1),
        _mm_set_epi8(15, -1, -1, 14, -1, -1, 13, -1, -1, 12, -1, -1, 11, -1, -1, 10),
    ]);
    let mut out = r;
    for ((out, g), b) in out.iter_mut().zip(g).zip(b) {
        *out = _mm_or_si128(_mm_or_si128(*out, g), b);
    }
    out
}

kernels! {
    "sse4.1";
    upsample_rgb, sample_rgb: Rgb;
    upsample_bgr, sample_bgr: Bgr;
}
