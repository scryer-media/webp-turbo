// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_sse41.c.
//
// Copyright 2021 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; only the kernels the decoder
// calls are here; `look_up_rgb` and `look_up_rgba` are new.

//! The kernels SSE4.1 improves on over SSE2.

use crate::dsp::sse::*;

use super::sse2::cst;
use super::{Colors, MAX_COLORS_X86, Multipliers, portable};

/// # Safety
///
/// As for [`super::TransformColorInverse`].
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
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
/// As for [`super::Convert`], with three bytes per pixel: red first, or else
/// blue.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
unsafe fn convert_bgra_to_24b<const RGB: bool>(src: *const u32, num_pixels: usize, dst: *mut u8) {
    let perm0 = if RGB {
        _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1)
    } else {
        _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1)
    };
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
        if RGB {
            portable::convert_bgra_to_rgb(src.add(i), num_pixels - i, dst.add(3 * i));
        } else {
            portable::convert_bgra_to_bgr(src.add(i), num_pixels - i, dst.add(3 * i));
        }
    }
}

/// # Safety
///
/// As for [`super::Convert`], with three bytes per pixel.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
pub(super) unsafe fn convert_bgra_to_rgb(src: *const u32, num_pixels: usize, dst: *mut u8) {
    // SAFETY: the caller's promise is the same.
    unsafe { convert_bgra_to_24b::<true>(src, num_pixels, dst) }
}

/// # Safety
///
/// As for [`super::Convert`], with three bytes per pixel.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
pub(super) unsafe fn convert_bgra_to_bgr(src: *const u32, num_pixels: usize, dst: *mut u8) {
    // SAFETY: the caller's promise is the same.
    unsafe { convert_bgra_to_24b::<false>(src, num_pixels, dst) }
}

/// # Safety
///
/// As for [`super::LookUp`], with three bytes per pixel.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
pub(super) unsafe fn look_up_rgb(colors: &Colors, src: *const u8, num_pixels: usize, dst: *mut u8) {
    // SAFETY: what the caller vouches for is the same, and the number of tables
    // is right for the number of colours.
    unsafe {
        match colors.len {
            0..=32 => look_up::<2, 3>(colors, src, num_pixels, dst),
            33..=MAX_COLORS_X86 => look_up::<4, 3>(colors, src, num_pixels, dst),
            // More tables take longer than one colour at a time.
            _ => portable::look_up_rgb(colors, src, num_pixels, dst),
        }
    }
}

/// # Safety
///
/// As for [`super::LookUp`], with four bytes per pixel.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
pub(super) unsafe fn look_up_rgba(
    colors: &Colors,
    src: *const u8,
    num_pixels: usize,
    dst: *mut u8,
) {
    // SAFETY: what the caller vouches for is the same, and the number of tables
    // is right for the number of colours.
    unsafe {
        match colors.len {
            0..=32 => look_up::<2, 4>(colors, src, num_pixels, dst),
            33..=MAX_COLORS_X86 => look_up::<4, 4>(colors, src, num_pixels, dst),
            // More tables take longer than one colour at a time.
            _ => portable::look_up_rgba(colors, src, num_pixels, dst),
        }
    }
}

/// Pixels of `BYTES` bytes, 3 or 4, from `N` tables of 16 colours, at most 4,
/// that hold all that are not 0.
///
/// # Safety
///
/// As for [`super::LookUp`].
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
unsafe fn look_up<const N: usize, const BYTES: usize>(
    colors: &Colors,
    src: *const u8,
    num_pixels: usize,
    dst: *mut u8,
) {
    const { assert!(N <= 4 && (BYTES == 3 || BYTES == 4)) }
    let zero = _mm_setzero_si128();
    let mut i = 0;
    // SAFETY: a table is 16 of a channel's 256 bytes, from `16 * k` on with
    // `k < N <= 4`. A block is pixels `i..i + 16` with `i + 16 <= num_pixels`: 16
    // bytes of `src` and `16 * BYTES` of `dst`, inside both ranges. The portable
    // version gets what is left.
    unsafe {
        let tables: [[__m128i; N]; BYTES] = std::array::from_fn(|channel| {
            std::array::from_fn(|k| {
                _mm_loadu_si128(colors.channels[channel].as_ptr().add(16 * k).cast())
            })
        });
        while i + 16 <= num_pixels {
            let index = _mm_loadu_si128(src.add(i).cast());
            let mut v = [zero; 4];
            for k in 0..N {
                // Below 16 only for the indices of this table. The others give 0:
                // in WebAssembly as they are, in SSSE3 from 128 on.
                let index = _mm_sub_epi8(index, _mm_set1_epi8(16 * k as i8));
                #[cfg(not(target_arch = "wasm32"))]
                let index = _mm_adds_epu8(index, _mm_set1_epi8(0x70));
                for (value, tables) in v.iter_mut().zip(&tables) {
                    *value = _mm_or_si128(*value, _mm_shuffle_epi8(tables[k], index));
                }
            }
            let [r, g, b, a] = v;
            let (rg0, rg1) = (_mm_unpacklo_epi8(r, g), _mm_unpackhi_epi8(r, g));
            let (ba0, ba1) = (_mm_unpacklo_epi8(b, a), _mm_unpackhi_epi8(b, a));
            let pixels = [
                _mm_unpacklo_epi16(rg0, ba0),
                _mm_unpackhi_epi16(rg0, ba0),
                _mm_unpacklo_epi16(rg1, ba1),
                _mm_unpackhi_epi16(rg1, ba1),
            ];
            let out = dst.add(BYTES * i).cast::<__m128i>();
            if BYTES == 3 {
                // 12 bytes of each, without a gap.
                let pack = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
                let [p0, p1, p2, p3] = pixels.map(|pixels| _mm_shuffle_epi8(pixels, pack));
                let packed = [
                    _mm_or_si128(p0, _mm_slli_si128::<12>(p1)),
                    _mm_or_si128(_mm_srli_si128::<4>(p1), _mm_slli_si128::<8>(p2)),
                    _mm_or_si128(_mm_srli_si128::<8>(p2), _mm_slli_si128::<4>(p3)),
                ];
                for (j, packed) in packed.into_iter().enumerate() {
                    _mm_storeu_si128(out.add(j), packed);
                }
            } else {
                for (j, pixels) in pixels.into_iter().enumerate() {
                    _mm_storeu_si128(out.add(j), pixels);
                }
            }
            i += 16;
        }
        let (src, dst) = (src.add(i), dst.add(BYTES * i));
        if BYTES == 3 {
            portable::look_up_rgb(colors, src, num_pixels - i, dst);
        } else {
            portable::look_up_rgba(colors, src, num_pixels - i, dst);
        }
    }
}
