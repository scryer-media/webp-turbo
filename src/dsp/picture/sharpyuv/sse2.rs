// Ported from libwebp 1.6.0 (4fa2191): sharpyuv/sharpyuv_sse2.c
//
// Copyright 2022 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices.

use crate::dsp::sse::*;

use super::{SharpYuvKernels, gray_sse2, portable};
use crate::dsp::picture::x86::*;

/// Only for CPUs with SSE2: `select` hands this out after checking.
pub(super) static KERNELS: SharpYuvKernels = SharpYuvKernels {
    // SAFETY: (all six) this table is private to `sharpyuv` and only
    // returned when the CPU has SSE2, the one feature these functions need.
    update_y: |reference, src, dst, bit_depth| unsafe { update_y(reference, src, dst, bit_depth) },
    // SAFETY: as above.
    update_rgb: |reference, src, dst| unsafe { update_rgb(reference, src, dst) },
    // SAFETY: as above.
    filter_row: |a, b, best_y, out, bit_depth| unsafe {
        if bit_depth <= 10 {
            filter_row_16(a, b, best_y, out, bit_depth);
        } else {
            filter_row_32(a, b, best_y, out, bit_depth);
        }
    },
    // SAFETY: as above.
    gray: |rgb, y| unsafe { gray_sse2::gray(rgb, y) },
    // SAFETY: as above.
    average: |rows, out| unsafe { gray_sse2::average(rows, out) },
    // SAFETY: as above.
    subtract_gray: |rgb, dst| unsafe { gray_sse2::subtract_gray(rgb, dst) },
    interpolate: portable::interpolate,
    import_bytes: portable::import_bytes,
    luma_bytes: portable::luma_bytes,
    chroma_bytes: portable::chroma_bytes,
};

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn update_y(reference: &[u16], src: &[u16], dst: &mut [u16], bit_depth: u32) -> u64 {
    let len = dst.len();
    let zero = _mm_setzero_si128();
    let max = _mm_set1_epi16(((1 << bit_depth) - 1) as i16);
    let one = _mm_set1_epi16(1);
    let mut sum = zero;
    let mut i = 0;
    while i + 8 <= len {
        let a = load_u16x8(reference, i);
        let b = load_u16x8(src, i);
        let c = load_u16x8(dst, i);
        let d = _mm_sub_epi16(a, b); // The difference.
        let e = _mm_cmpgt_epi16(zero, d); // Its sign, -1 or 0.
        let f = _mm_add_epi16(c, d); // The new value.
        let g = _mm_or_si128(e, one); // -1 or 1.
        let h = _mm_max_epi16(_mm_min_epi16(f, max), zero);
        store_u16x8(dst, i, h);
        sum = _mm_add_epi32(sum, _mm_madd_epi16(d, g));
        i += 8;
    }
    let mut lanes = [0; 4];
    store_u32x4(&mut lanes, 0, sum);
    let diff: u64 = lanes.into_iter().map(u64::from).sum();
    diff + portable::update_y(&reference[i..], &src[i..], &mut dst[i..], bit_depth)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn update_rgb(reference: &[i16], src: &[i16], dst: &mut [i16]) {
    let len = dst.len();
    let mut i = 0;
    while i + 8 <= len {
        let d = _mm_sub_epi16(load_s16x8(reference, i), load_s16x8(src, i));
        let e = _mm_add_epi16(load_s16x8(dst, i), d);
        store_s16x8(dst, i, e);
        i += 8;
    }
    portable::update_rgb(&reference[i..], &src[i..], &mut dst[i..]);
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn filter_row_16(a: &[i16], b: &[i16], best_y: &[u16], out: &mut [u16], bit_depth: u32) {
    let len = out.len() / 2;
    let k_cst8 = _mm_set1_epi16(8);
    let max = _mm_set1_epi16(((1 << bit_depth) - 1) as i16);
    let zero = _mm_setzero_si128();
    let mut i = 0;
    while i + 8 <= len {
        let a0 = load_s16x8(a, i);
        let a1 = load_s16x8(a, i + 1);
        let b0 = load_s16x8(b, i);
        let b1 = load_s16x8(b, i + 1);
        let a0b1 = _mm_add_epi16(a0, b1);
        let a1b0 = _mm_add_epi16(a1, b0);
        let a0a1b0b1 = _mm_add_epi16(a0b1, a1b0);
        let a0a1b0b1_8 = _mm_add_epi16(a0a1b0b1, k_cst8);
        let a0b1_2 = _mm_add_epi16(a0b1, a0b1);
        let a1b0_2 = _mm_add_epi16(a1b0, a1b0);
        let c0 = _mm_srai_epi16::<3>(_mm_add_epi16(a0b1_2, a0a1b0b1_8));
        let c1 = _mm_srai_epi16::<3>(_mm_add_epi16(a1b0_2, a0a1b0b1_8));
        let e0 = _mm_srai_epi16::<1>(_mm_add_epi16(c1, a0));
        let e1 = _mm_srai_epi16::<1>(_mm_add_epi16(c0, a1));
        let f0 = _mm_unpacklo_epi16(e0, e1);
        let f1 = _mm_unpackhi_epi16(e0, e1);
        let h0 = _mm_add_epi16(load_u16x8(best_y, 2 * i), f0);
        let h1 = _mm_add_epi16(load_u16x8(best_y, 2 * i + 8), f1);
        let i0 = _mm_max_epi16(_mm_min_epi16(h0, max), zero);
        let i1 = _mm_max_epi16(_mm_min_epi16(h1, max), zero);
        store_u16x8(out, 2 * i, i0);
        store_u16x8(out, 2 * i + 8, i1);
        i += 8;
    }
    portable::filter_row(
        &a[i..],
        &b[i..],
        &best_y[2 * i..],
        &mut out[2 * i..],
        bit_depth,
    );
}

/// Loads four values and widens them to 32 bits.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn load_s16_to_s32(src: &[i16], at: usize) -> __m128i {
    let v = load_s16x4(src, at);
    _mm_srai_epi32::<16>(_mm_unpacklo_epi16(v, v))
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn filter_row_32(a: &[i16], b: &[i16], best_y: &[u16], out: &mut [u16], bit_depth: u32) {
    let len = out.len() / 2;
    let k_cst8 = _mm_set1_epi32(8);
    let max = _mm_set1_epi16(((1 << bit_depth) - 1) as i16);
    let zero = _mm_setzero_si128();
    let mut i = 0;
    while i + 4 <= len {
        let a0 = load_s16_to_s32(a, i);
        let a1 = load_s16_to_s32(a, i + 1);
        let b0 = load_s16_to_s32(b, i);
        let b1 = load_s16_to_s32(b, i + 1);
        let a0b1 = _mm_add_epi32(a0, b1);
        let a1b0 = _mm_add_epi32(a1, b0);
        let a0a1b0b1 = _mm_add_epi32(a0b1, a1b0);
        let a0a1b0b1_8 = _mm_add_epi32(a0a1b0b1, k_cst8);
        let a0b1_2 = _mm_add_epi32(a0b1, a0b1);
        let a1b0_2 = _mm_add_epi32(a1b0, a1b0);
        let c0 = _mm_srai_epi32::<3>(_mm_add_epi32(a0b1_2, a0a1b0b1_8));
        let c1 = _mm_srai_epi32::<3>(_mm_add_epi32(a1b0_2, a0a1b0b1_8));
        let e0 = _mm_srai_epi32::<1>(_mm_add_epi32(c1, a0));
        let e1 = _mm_srai_epi32::<1>(_mm_add_epi32(c0, a1));
        let f0 = _mm_unpacklo_epi32(e0, e1);
        let f1 = _mm_unpackhi_epi32(e0, e1);
        let g = load_u16x8(best_y, 2 * i);
        // The interpolated difference has at most 15 bits and a sample 14, so
        // the sum fits.
        let h_16 = _mm_adds_epi16(g, _mm_packs_epi32(f0, f1));
        let clipped = _mm_max_epi16(_mm_min_epi16(h_16, max), zero);
        store_u16x8(out, 2 * i, clipped);
        i += 4;
    }
    portable::filter_row(
        &a[i..],
        &b[i..],
        &best_y[2 * i..],
        &mut out[2 * i..],
        bit_depth,
    );
}
