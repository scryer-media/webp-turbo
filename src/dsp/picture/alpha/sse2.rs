// Ported from libwebp 1.6.0 (4fa2191): src/dsp/alpha_processing_sse2.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices; alpha is merged
// into packed pixels with a load and a store in place of a masked store;
// `pack_rgb24` is new.

use crate::dsp::sse::*;

use super::{AlphaKernels, portable};
use crate::dsp::picture::x86::*;

/// Only for CPUs with SSE2: `select` hands this out after checking.
pub(super) static KERNELS: AlphaKernels = AlphaKernels {
    // SAFETY: (all eleven) this table is private to `alpha` and only returned
    // when the CPU has SSE2, the one feature these functions need.
    mult_argb_row: |row, inverse| unsafe { mult_argb_row(row, inverse) },
    // SAFETY: as above.
    mult_row: |row, alpha, inverse| unsafe { mult_row(row, alpha, inverse) },
    // SAFETY: as above.
    apply_alpha_multiply: |rgba, alpha_first, width, height, stride| unsafe {
        apply_alpha_multiply(rgba, alpha_first, width, height, stride)
    },
    apply_alpha_multiply_4444: portable::apply_alpha_multiply_4444,
    // SAFETY: as above.
    dispatch_alpha: |alpha, alpha_stride, width, height, dst, dst_stride| unsafe {
        dispatch_alpha(alpha, alpha_stride, width, height, dst, dst_stride)
    },
    // SAFETY: as above.
    dispatch_alpha_to_green: |alpha, alpha_stride, width, height, dst, dst_stride| unsafe {
        dispatch_alpha_to_green(alpha, alpha_stride, width, height, dst, dst_stride)
    },
    // SAFETY: as above.
    extract_alpha: |argb, argb_stride, width, height, alpha, alpha_stride| unsafe {
        extract_alpha(argb, argb_stride, width, height, alpha, alpha_stride)
    },
    // SAFETY: as above.
    extract_green: |argb, alpha| unsafe { extract_green(argb, alpha) },
    // SAFETY: as above.
    has_alpha_8b: |src| unsafe { has_alpha_8b(src) },
    // SAFETY: as above.
    has_alpha_32b: |src, length| unsafe { has_alpha_32b(src, length) },
    // SAFETY: as above.
    alpha_replace: |row, color| unsafe { alpha_replace(row, color) },
    // SAFETY: as above.
    pack_rgb24: |rgb, out| unsafe { pack_rgb24(rgb, out) },
};

/// Opaque pixels out of the first 12 bytes, which are R, G, B four times. In
/// memory a result is B, G, R, A.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn argb_from_rgb(rgb: __m128i) -> __m128i {
    // Two pixels in each half, then one in each of its halves.
    let pairs = _mm_unpacklo_epi64(rgb, _mm_srli_si128::<6>(rgb));
    let even = _mm_and_si128(pairs, _mm_setr_epi32(0xFF_FFFF, 0, 0xFF_FFFF, 0));
    let odd = _mm_slli_epi64::<8>(pairs);
    let odd = _mm_and_si128(odd, _mm_setr_epi32(0, 0xFF_FFFF, 0, 0xFF_FFFF));
    let bgr = _mm_or_si128(even, odd);
    // Exchange R and B, the even bytes.
    let rb = _mm_and_si128(bgr, _mm_set1_epi32(0x00FF_00FF));
    let rb = _mm_shufflehi_epi16::<0b10_11_00_01>(_mm_shufflelo_epi16::<0b10_11_00_01>(rb));
    let g = _mm_and_si128(bgr, _mm_set1_epi32(0xFF00));
    let opaque = _mm_set1_epi32(0xFF00_0000_u32 as i32);
    _mm_or_si128(_mm_or_si128(rb, g), opaque)
}

/// Not in libwebp, which has this loop in C only.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn pack_rgb24(rgb: &[u8], out: &mut [u32]) {
    let width = out.len();
    let rgb = &rgb[..3 * width];
    let mut i = 0;
    while i + 16 <= width {
        // Four pixels take 12 bytes. The last four are read from 32, not 36,
        // so as to end with the last pixel.
        let last = _mm_srli_si128::<4>(load_u8x16(rgb, 3 * i + 32));
        store_u32x4(out, i, argb_from_rgb(load_u8x16(rgb, 3 * i)));
        store_u32x4(out, i + 4, argb_from_rgb(load_u8x16(rgb, 3 * i + 12)));
        store_u32x4(out, i + 8, argb_from_rgb(load_u8x16(rgb, 3 * i + 24)));
        store_u32x4(out, i + 12, argb_from_rgb(last));
        i += 16;
    }
    portable::pack_rgb24(&rgb[3 * i..], &mut out[i..]);
}

/// Whether every byte is 0xff.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn all_ones(v: __m128i) -> bool {
    _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_set1_epi8(-1))) == 0xFFFF
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn dispatch_alpha(
    alpha: &[u8],
    alpha_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u8],
    dst_stride: usize,
) -> bool {
    // The AND of all alpha values, which is 0xff only if each of them is.
    let mut mask = 0xFF;
    let mut mask16 = _mm_set1_epi8(-1);
    let zero = _mm_setzero_si128();
    let alpha_mask = _mm_set1_epi32(0xFF);
    let rows = alpha.chunks(alpha_stride).zip(dst.chunks_mut(dst_stride));
    for (alpha, dst) in rows.take(height) {
        let alpha = &alpha[..width];
        let mut i = 0;
        // The three bytes after the last alpha value may be past the end of
        // `dst`, hence `<` rather than `<=`.
        while i + 16 < width {
            let a0 = load_u8x16(alpha, i);
            let a1_lo = _mm_unpacklo_epi8(a0, zero);
            let a1_hi = _mm_unpackhi_epi8(a0, zero);
            let a2 = [
                _mm_unpacklo_epi16(a1_lo, zero),
                _mm_unpackhi_epi16(a1_lo, zero),
                _mm_unpacklo_epi16(a1_hi, zero),
                _mm_unpackhi_epi16(a1_hi, zero),
            ];
            for (j, a2) in a2.into_iter().enumerate() {
                let at = 4 * i + 16 * j;
                let rgb = _mm_andnot_si128(alpha_mask, load_u8x16(dst, at));
                store_u8x16(dst, at, _mm_or_si128(rgb, a2));
            }
            mask16 = _mm_and_si128(mask16, a0);
            i += 16;
        }
        if i < width {
            mask &= portable::dispatch_alpha_row(&alpha[i..], &mut dst[4 * i..]);
        }
    }
    mask != 0xFF || !all_ones(mask16)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn dispatch_alpha_to_green(
    alpha: &[u8],
    alpha_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u32],
    dst_stride: usize,
) {
    let zero = _mm_setzero_si128();
    let rows = alpha.chunks(alpha_stride).zip(dst.chunks_mut(dst_stride));
    for (alpha, dst) in rows.take(height) {
        let (alpha, dst) = (&alpha[..width], &mut dst[..width]);
        let mut i = 0;
        while i + 16 <= width {
            let a0 = load_u8x16(alpha, i);
            let a1 = _mm_unpacklo_epi8(zero, a0); // Note the zero first.
            let b1 = _mm_unpackhi_epi8(zero, a0);
            store_u32x4(dst, i, _mm_unpacklo_epi16(a1, zero));
            store_u32x4(dst, i + 4, _mm_unpackhi_epi16(a1, zero));
            store_u32x4(dst, i + 8, _mm_unpacklo_epi16(b1, zero));
            store_u32x4(dst, i + 12, _mm_unpackhi_epi16(b1, zero));
            i += 16;
        }
        portable::dispatch_alpha_to_green_row(&alpha[i..], &mut dst[i..]);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn extract_alpha(
    argb: &[u8],
    argb_stride: usize,
    width: usize,
    height: usize,
    alpha: &mut [u8],
    alpha_stride: usize,
) -> bool {
    let mut mask = 0xFF;
    let mut mask8 = _mm_set1_epi8(-1);
    let a_mask = _mm_set1_epi32(0xFF);
    let rows = argb.chunks(argb_stride).zip(alpha.chunks_mut(alpha_stride));
    for (argb, alpha) in rows.take(height) {
        let alpha = &mut alpha[..width];
        let mut i = 0;
        // As in `dispatch_alpha`, the last pixel may be cut short.
        while i + 8 < width {
            let b0 = _mm_and_si128(load_u8x16(argb, 4 * i), a_mask);
            let b1 = _mm_and_si128(load_u8x16(argb, 4 * i + 16), a_mask);
            let c0 = _mm_packs_epi32(b0, b1);
            let d0 = _mm_packus_epi16(c0, c0);
            store_u8x8(alpha, i, d0);
            mask8 = _mm_and_si128(mask8, d0);
            i += 8;
        }
        if i < width {
            mask &= portable::extract_alpha_row(&argb[4 * i..], &mut alpha[i..]);
        }
    }
    mask == 0xFF && all_ones(mask8)
}

/// The green channel of 8 pixels, as 16-bit values.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn green_16b(argb: &[u32], at: usize) -> __m128i {
    let mask = _mm_set1_epi32(0xFF);
    let b0 = _mm_srli_epi32::<8>(load_u32x4(argb, at));
    let b1 = _mm_srli_epi32::<8>(load_u32x4(argb, at + 4));
    _mm_packs_epi32(_mm_and_si128(b0, mask), _mm_and_si128(b1, mask))
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn extract_green(argb: &[u32], alpha: &mut [u8]) {
    let size = alpha.len();
    let argb = &argb[..size];
    let mut i = 0;
    while i + 16 <= size {
        let e = _mm_packus_epi16(green_16b(argb, i), green_16b(argb, i + 8));
        store_u8x16(alpha, i, e);
        i += 16;
    }
    if i + 8 <= size {
        let d = green_16b(argb, i);
        store_u8x8(alpha, i, _mm_packus_epi16(d, d));
        i += 8;
    }
    portable::extract_green(&argb[i..], &mut alpha[i..]);
}

/// Premultiplies the pixels in one register. `SHUFFLE` spreads alpha over the
/// colour channels, and moves a 0xff from the unused half of `k_mask` to its
/// own place.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn apply_alpha<const SHUFFLE: i32>(argb0: __m128i) -> __m128i {
    let zero = _mm_setzero_si128();
    let k_mult = _mm_set1_epi16(0x8081_u16 as i16);
    let k_mask = _mm_set_epi16(0, 0xFF, 0xFF, 0, 0, 0xFF, 0xFF, 0);
    let argb1_lo = _mm_unpacklo_epi8(argb0, zero);
    let argb1_hi = _mm_unpackhi_epi8(argb0, zero);
    let alpha0_lo = _mm_or_si128(argb1_lo, k_mask);
    let alpha0_hi = _mm_or_si128(argb1_hi, k_mask);
    let alpha1_lo = _mm_shufflelo_epi16::<SHUFFLE>(alpha0_lo);
    let alpha1_hi = _mm_shufflelo_epi16::<SHUFFLE>(alpha0_hi);
    let alpha2_lo = _mm_shufflehi_epi16::<SHUFFLE>(alpha1_lo);
    let alpha2_hi = _mm_shufflehi_epi16::<SHUFFLE>(alpha1_hi);
    // alpha2 = [ff a0 a0 a0][ff a1 a1 a1]
    let a0_lo = _mm_mullo_epi16(alpha2_lo, argb1_lo);
    let a0_hi = _mm_mullo_epi16(alpha2_hi, argb1_hi);
    let a1_lo = _mm_mulhi_epu16(a0_lo, k_mult);
    let a1_hi = _mm_mulhi_epu16(a0_hi, k_mult);
    let a2_lo = _mm_srli_epi16::<7>(a1_lo);
    let a2_hi = _mm_srli_epi16::<7>(a1_hi);
    _mm_packus_epi16(a2_lo, a2_hi)
}

/// Takes alpha from the last word of each pixel: `_MM_SHUFFLE(2, 3, 3, 3)`.
const ALPHA_LAST: i32 = 0b10_11_11_11;
/// Takes alpha from the first word of each pixel: `_MM_SHUFFLE(0, 0, 0, 1)`.
const ALPHA_FIRST: i32 = 0b00_00_00_01;

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn apply_alpha_multiply(
    rgba: &mut [u8],
    alpha_first: bool,
    width: usize,
    height: usize,
    stride: usize,
) {
    for row in rgba.chunks_mut(stride).take(height) {
        let row = &mut row[..4 * width];
        let mut i = 0;
        while i + 4 <= width {
            let argb = load_u8x16(row, 4 * i);
            let out = if alpha_first {
                apply_alpha::<ALPHA_FIRST>(argb)
            } else {
                apply_alpha::<ALPHA_LAST>(argb)
            };
            store_u8x16(row, 4 * i, out);
            i += 4;
        }
        portable::apply_alpha_multiply_row(&mut row[4 * i..], alpha_first);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn has_alpha_8b(src: &[u8]) -> bool {
    let mut i = 0;
    while i + 16 <= src.len() {
        if !all_ones(load_u8x16(src, i)) {
            return true;
        }
        i += 16;
    }
    portable::has_alpha_8b(&src[i..])
}

/// The first byte of each of 8 pixels, as 16-bit values.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn alpha_16b(src: &[u8], at: usize) -> __m128i {
    let alpha_mask = _mm_set1_epi32(0xFF);
    let b0 = _mm_and_si128(load_u8x16(src, at), alpha_mask);
    let b1 = _mm_and_si128(load_u8x16(src, at + 16), alpha_mask);
    _mm_packs_epi32(b0, b1)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn has_alpha_32b(src: &[u8], length: usize) -> bool {
    let mut i = 0;
    // The three bytes after the last alpha value may be past the end of `src`,
    // hence `<` rather than `<=`.
    while i + 16 < length {
        let c0 = alpha_16b(src, 4 * i);
        let c1 = alpha_16b(src, 4 * i + 32);
        if !all_ones(_mm_packus_epi16(c0, c1)) {
            return true;
        }
        i += 16;
    }
    while i + 8 < length {
        let c = alpha_16b(src, 4 * i);
        if !all_ones(_mm_packus_epi16(c, c)) {
            return true;
        }
        i += 8;
    }
    i < length && portable::has_alpha_32b(&src[4 * i..], length - i)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn alpha_replace(row: &mut [u32], color: u32) {
    let m_color = _mm_set1_epi32(color as i32);
    let zero = _mm_setzero_si128();
    let mut i = 0;
    while i + 4 <= row.len() {
        let a = load_u32x4(row, i);
        let transparent = _mm_cmpeq_epi32(_mm_srai_epi32::<24>(a), zero);
        let d = _mm_and_si128(transparent, m_color);
        let e = _mm_andnot_si128(transparent, a);
        store_u32x4(row, i, _mm_or_si128(d, e));
        i += 4;
    }
    portable::alpha_replace(&mut row[i..], color);
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn mult_argb_row(row: &mut [u32], inverse: bool) {
    let mut i = 0;
    if !inverse {
        let zero = _mm_setzero_si128();
        let k128 = _mm_set1_epi16(128);
        let k_mult = _mm_set1_epi16(0x0101);
        let k_mask = _mm_set_epi16(0, 0xFF, 0, 0, 0, 0xFF, 0, 0);
        while i + 2 <= row.len() {
            // a * x / 255 rounded to nearest is, with tmp = a * x + 128,
            // (tmp * 0x0101) >> 16.
            let a0 = load_u32x2(row, i);
            let a1 = _mm_unpacklo_epi8(a0, zero);
            let a2 = _mm_or_si128(a1, k_mask);
            let a3 = _mm_shufflelo_epi16::<ALPHA_LAST>(a2);
            let a4 = _mm_shufflehi_epi16::<ALPHA_LAST>(a3);
            // Here a4 = [ff a0 a0 a0][ff a1 a1 a1].
            let a5 = _mm_mullo_epi16(a4, a1);
            let a6 = _mm_add_epi16(a5, k128);
            let a7 = _mm_mulhi_epu16(a6, k_mult);
            store_u32x2(row, i, _mm_packus_epi16(a7, zero));
            i += 2;
        }
    }
    portable::mult_argb_row(&mut row[i..], inverse);
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn mult_row(row: &mut [u8], alpha: &[u8], inverse: bool) {
    let width = row.len();
    let alpha = &alpha[..width];
    let mut i = 0;
    if !inverse {
        let zero = _mm_setzero_si128();
        let k128 = _mm_set1_epi16(128);
        let k_mult = _mm_set1_epi16(0x0101);
        while i + 8 <= width {
            let v1 = _mm_unpacklo_epi8(load_u8x8(row, i), zero);
            let a1 = _mm_unpacklo_epi8(load_u8x8(alpha, i), zero);
            let v2 = _mm_mullo_epi16(v1, a1);
            let v3 = _mm_add_epi16(v2, k128);
            let v4 = _mm_mulhi_epu16(v3, k_mult);
            store_u8x8(row, i, _mm_packus_epi16(v4, zero));
            i += 8;
        }
    }
    portable::mult_row(&mut row[i..], &alpha[i..], inverse);
}
