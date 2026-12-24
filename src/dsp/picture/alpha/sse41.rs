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
    // SAFETY: (both) this table is private to `alpha` and only returned when
    // the CPU has SSE4.1, the one feature these functions need.
    extract_alpha: |argb, argb_stride, width, height, alpha, alpha_stride| unsafe {
        extract_alpha(argb, argb_stride, width, height, alpha, alpha_stride)
    },
    // SAFETY: as above.
    pack_rgb24: |rgb, out| unsafe { pack_rgb24(rgb, out) },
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

/// Not in libwebp, which has this loop in C only.
#[target_feature(enable = "sse4.1")]
fn pack_rgb24(rgb: &[u8], out: &mut [u32]) {
    let width = out.len();
    let rgb = &rgb[..3 * width];
    // In memory a result is B, G, R, A.
    let order = _mm_setr_epi8(2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1);
    // The same for pixels that start 4 bytes into the register.
    let order_4 = _mm_setr_epi8(6, 5, 4, -1, 9, 8, 7, -1, 12, 11, 10, -1, 15, 14, 13, -1);
    let opaque = _mm_set1_epi32(0xFF00_0000_u32 as i32);
    let mut i = 0;
    while i + 16 <= width {
        // Four pixels take 12 bytes. The last four are read from 32, not 36,
        // so as to end with the last pixel.
        for (j, (offset, order)) in [(0, order), (12, order), (24, order), (32, order_4)]
            .into_iter()
            .enumerate()
        {
            let pixels = load_u8x16(rgb, 3 * i + offset);
            let argb = _mm_or_si128(_mm_shuffle_epi8(pixels, order), opaque);
            store_u32x4(out, i + 4 * j, argb);
        }
        i += 16;
    }
    portable::pack_rgb24(&rgb[3 * i..], &mut out[i..]);
}
