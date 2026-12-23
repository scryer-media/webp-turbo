// Ported from libwebp 1.6.0 (4fa2191): src/dsp/alpha_processing_sse41.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{AlphaKernels, portable, sse2};
use crate::dsp::picture::x86::*;

/// Only for CPUs with SSE4.1, and so SSE2: `select` hands this out after
/// checking.
pub(super) static KERNELS: AlphaKernels = AlphaKernels {
    // SAFETY: this table is private to `alpha` and only returned when the CPU
    // has SSE4.1, the one feature the function needs.
    extract_alpha: |argb, argb_stride, width, height, alpha, alpha_stride| unsafe {
        extract_alpha(argb, argb_stride, width, height, alpha, alpha_stride)
    },
    ..sse2::KERNELS
};

#[target_feature(enable = "sse4.1")]
fn extract_alpha(
    argb: &[u8],
    argb_stride: usize,
    width: usize,
    height: usize,
    alpha: &mut [u8],
    alpha_stride: usize,
) -> bool {
    let mut mask = 0xFF;
    let mut mask16 = _mm_set1_epi8(-1);
    // Each takes the first byte of four pixels to its own quarter.
    let shuff = [
        _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 12, 8, 4, 0),
        _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 12, 8, 4, 0, -1, -1, -1, -1),
        _mm_set_epi8(-1, -1, -1, -1, 12, 8, 4, 0, -1, -1, -1, -1, -1, -1, -1, -1),
        _mm_set_epi8(12, 8, 4, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
    ];
    let rows = argb.chunks(argb_stride).zip(alpha.chunks_mut(alpha_stride));
    for (argb, alpha) in rows.take(height) {
        let alpha = &mut alpha[..width];
        let mut i = 0;
        // The three bytes after the last alpha value may be past the end of
        // `argb`, hence `<` rather than `<=`.
        while i + 16 < width {
            let b0 = _mm_shuffle_epi8(load_u8x16(argb, 4 * i), shuff[0]);
            let b1 = _mm_shuffle_epi8(load_u8x16(argb, 4 * i + 16), shuff[1]);
            let b2 = _mm_shuffle_epi8(load_u8x16(argb, 4 * i + 32), shuff[2]);
            let b3 = _mm_shuffle_epi8(load_u8x16(argb, 4 * i + 48), shuff[3]);
            let d0 = _mm_or_si128(_mm_or_si128(b0, b1), _mm_or_si128(b2, b3));
            store_u8x16(alpha, i, d0);
            mask16 = _mm_and_si128(mask16, d0);
            i += 16;
        }
        if i < width {
            mask &= portable::extract_alpha_row(&argb[4 * i..], &mut alpha[i..]);
        }
    }
    mask == 0xFF && sse2::all_ones(mask16)
}
