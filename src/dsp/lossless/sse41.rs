// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_sse41.c.
//
// Copyright 2021 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; only the kernels the decoder
// calls are here.

//! The kernels SSE4.1 improves on over SSE2.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::sse2::cst;
use super::{Multipliers, portable};

/// # Safety
///
/// As for [`super::TransformColorInverse`].
#[target_feature(enable = "sse4.1")]
pub(super) unsafe fn transform_color_inverse(
    m: Multipliers,
    src: *const u32,
    num_pixels: usize,
    dst: *mut u32,
) {
    let mults_rb = _mm_set1_epi32((cst(m.green_to_red) << 16) | (cst(m.green_to_blue) & 0xffff));
    let mults_b2 = _mm_set1_epi32(cst(m.red_to_blue));
    let mask_ag = _mm_set1_epi32(0xff00_ff00_u32 as i32);
    let perm1 = _mm_setr_epi8(-1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13);
    let perm2 = _mm_setr_epi8(-1, 2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1);
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 4` with `i + 4 <= num_pixels`, inside
    // both ranges, and the portable version gets what is left.
    unsafe {
        while i + 4 <= num_pixels {
            let a = _mm_loadu_si128(src.add(i).cast());
            let b = _mm_shuffle_epi8(a, perm1); // argb -> g0g0
            let c = _mm_mulhi_epi16(b, mults_rb);
            let d = _mm_add_epi8(a, c);
            let e = _mm_shuffle_epi8(d, perm2);
            let f = _mm_mulhi_epi16(e, mults_b2);
            let g = _mm_add_epi8(d, f);
            let out = _mm_blendv_epi8(g, a, mask_ag);
            _mm_storeu_si128(dst.add(i).cast(), out);
            i += 4;
        }
        portable::transform_color_inverse(m, src.add(i), num_pixels - i, dst.add(i));
    }
}

/// # Safety
///
/// As for [`super::Convert`], with three bytes per pixel.
#[target_feature(enable = "sse4.1")]
pub(super) unsafe fn convert_bgra_to_rgb(src: *const u32, num_pixels: usize, dst: *mut u8) {
    let perm0 = _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1);
    let perm1 = _mm_shuffle_epi32::<0x39>(perm0);
    let perm2 = _mm_shuffle_epi32::<0x4e>(perm0);
    let perm3 = _mm_shuffle_epi32::<0x93>(perm0);
    let mut i = 0;
    // SAFETY: a block is pixels `i..i + 16` with `i + 16 <= num_pixels`: four
    // registers of `src` and three of `dst`, inside both ranges. The portable
    // version gets what is left.
    unsafe {
        while i + 16 <= num_pixels {
            let a0 = _mm_shuffle_epi8(_mm_loadu_si128(src.add(i).cast()), perm0);
            let a1 = _mm_shuffle_epi8(_mm_loadu_si128(src.add(i + 4).cast()), perm1);
            let a2 = _mm_shuffle_epi8(_mm_loadu_si128(src.add(i + 8).cast()), perm2);
            let a3 = _mm_shuffle_epi8(_mm_loadu_si128(src.add(i + 12).cast()), perm3);
            let b0 = _mm_blend_epi16::<0xc0>(a0, a1);
            let b1 = _mm_blend_epi16::<0xf0>(a1, a2);
            let b2 = _mm_blend_epi16::<0xfc>(a2, a3);
            let out = dst.add(3 * i);
            _mm_storeu_si128(out.cast(), b0);
            _mm_storeu_si128(out.add(16).cast(), b1);
            _mm_storeu_si128(out.add(32).cast(), b2);
            i += 16;
        }
        portable::convert_bgra_to_rgb(src.add(i), num_pixels - i, dst.add(3 * i));
    }
}
