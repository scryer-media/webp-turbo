// Ported from libwebp 1.6.0 (4fa2191): src/dsp/yuv_sse41.c,
// src/dsp/common_sse41.h
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the RGB to YUV half only,
// with row widths taken from the slices. The arithmetic, the same in both
// versions, is shared with the SSE2 kernels.

use crate::dsp::sse::*;

use super::{
    YuvKernels, portable,
    sse2::{convert_rgb_to_uv, convert_rgb_to_y, planes_to_uv, planes_to_y},
};
use crate::dsp::picture::x86::*;

/// Only for CPUs with SSE4.1: `select` hands this out after checking.
pub(super) static KERNELS: YuvKernels = YuvKernels {
    // SAFETY: (all seven) this table is private to `yuv` and only returned when
    // the CPU has SSE4.1, the one feature these functions need.
    rgb24_to_y: |rgb, y| unsafe { rgb24_to_y::<false>(rgb, y) },
    // SAFETY: as above.
    bgr24_to_y: |bgr, y| unsafe { rgb24_to_y::<true>(bgr, y) },
    // SAFETY: as above.
    argb_to_y: |argb, y| unsafe { argb_to_y(argb, y) },
    // SAFETY: as above.
    argb_to_uv: |argb, u, v, do_store| unsafe { argb_to_uv(argb, u, v, do_store) },
    // SAFETY: as above.
    rgba32_to_uv: |rgba, u, v| unsafe { rgba32_to_uv(rgba, u, v) },
    // SAFETY: as above.
    accumulate_rgba: |rows, channels, gamma, sums| unsafe {
        super::alpha_x86::accumulate_rgba_sse41(rows, channels, gamma, sums)
    },
    // SAFETY: as above.
    convert_rows: |rows, bytes, gamma, y, u, v| unsafe {
        super::rows_sse41::convert_rows(rows, bytes, gamma, y, u, v)
    },
};

/// Gathers one channel of 32 packed pixels into two registers.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn gather(a: [__m128i; 6], shuff: [__m128i; 3]) -> [__m128i; 2] {
    let tmp0 = _mm_shuffle_epi8(a[0], shuff[0]);
    let tmp1 = _mm_shuffle_epi8(a[1], shuff[1]);
    let tmp2 = _mm_shuffle_epi8(a[2], shuff[2]);
    let tmp3 = _mm_shuffle_epi8(a[3], shuff[0]);
    let tmp4 = _mm_shuffle_epi8(a[4], shuff[1]);
    let tmp5 = _mm_shuffle_epi8(a[5], shuff[2]);
    [
        _mm_or_si128(_mm_or_si128(tmp0, tmp1), tmp2),
        _mm_or_si128(_mm_or_si128(tmp3, tmp4), tmp5),
    ]
}

/// Unpacks 32 pixels `rgbrgbrgb...` to two registers of each channel in turn.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
pub(super) fn rgb24_packed_to_planar(rgb: &[u8], at: usize) -> [__m128i; 6] {
    let a = [
        load_u8x16(rgb, at),
        load_u8x16(rgb, at + 16),
        load_u8x16(rgb, at + 32),
        load_u8x16(rgb, at + 48),
        load_u8x16(rgb, at + 64),
        load_u8x16(rgb, at + 80),
    ];
    let [r0, r1] = gather(
        a,
        [
            _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 15, 12, 9, 6, 3, 0),
            _mm_set_epi8(-1, -1, -1, -1, -1, 14, 11, 8, 5, 2, -1, -1, -1, -1, -1, -1),
            _mm_set_epi8(13, 10, 7, 4, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
        ],
    );
    let [g0, g1] = gather(
        a,
        [
            _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 13, 10, 7, 4, 1),
            _mm_set_epi8(-1, -1, -1, -1, -1, 15, 12, 9, 6, 3, 0, -1, -1, -1, -1, -1),
            _mm_set_epi8(14, 11, 8, 5, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
        ],
    );
    let [b0, b1] = gather(
        a,
        [
            _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14, 11, 8, 5, 2),
            _mm_set_epi8(-1, -1, -1, -1, -1, -1, 13, 10, 7, 4, 1, -1, -1, -1, -1, -1),
            _mm_set_epi8(15, 12, 9, 6, 3, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
        ],
    );
    [r0, r1, g0, g1, b0, b1]
}

/// Unpacks 16 ARGB pixels to 16-bit values, two registers of each of R, G, B.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn rgb32_packed_to_planar(argb: &[u32], at: usize) -> [__m128i; 6] {
    let zero = _mm_setzero_si128();
    // Groups the bytes of each register by channel: aaaarrrrggggbbbb.
    let shuff = _mm_set_epi8(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);
    let a0 = _mm_shuffle_epi8(load_u32x4(argb, at), shuff);
    let a1 = _mm_shuffle_epi8(load_u32x4(argb, at + 4), shuff);
    let a2 = _mm_shuffle_epi8(load_u32x4(argb, at + 8), shuff);
    let a3 = _mm_shuffle_epi8(load_u32x4(argb, at + 12), shuff);
    let b0 = _mm_unpacklo_epi32(a0, a1);
    let b1 = _mm_unpackhi_epi32(a0, a1);
    let b2 = _mm_unpacklo_epi32(a2, a3);
    let b3 = _mm_unpackhi_epi32(a2, a3);
    let b = _mm_unpacklo_epi64(b0, b2);
    let g = _mm_unpackhi_epi64(b0, b2);
    let r = _mm_unpacklo_epi64(b1, b3);
    [
        _mm_unpacklo_epi8(r, zero),
        _mm_unpackhi_epi8(r, zero),
        _mm_unpacklo_epi8(g, zero),
        _mm_unpackhi_epi8(g, zero),
        _mm_unpacklo_epi8(b, zero),
        _mm_unpackhi_epi8(b, zero),
    ]
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn rgb24_to_y<const BGR: bool>(rgb: &[u8], y: &mut [u8]) {
    let width = y.len();
    let rgb = &rgb[..3 * width];
    let mut i = 0;
    while i + 32 <= width {
        let [y0, y1] = planes_to_y::<BGR>(rgb24_packed_to_planar(rgb, 3 * i));
        store_u8x16(y, i, y0);
        store_u8x16(y, i + 16, y1);
        i += 32;
    }
    if BGR {
        portable::bgr24_to_y(&rgb[3 * i..], &mut y[i..]);
    } else {
        portable::rgb24_to_y(&rgb[3 * i..], &mut y[i..]);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn argb_to_y(argb: &[u32], y: &mut [u8]) {
    let width = y.len();
    let argb = &argb[..width];
    let mut i = 0;
    while i + 16 <= width {
        let rgb = rgb32_packed_to_planar(argb, i);
        let y0 = convert_rgb_to_y(rgb[0], rgb[2], rgb[4]);
        let y1 = convert_rgb_to_y(rgb[1], rgb[3], rgb[5]);
        store_u8x16(y, i, _mm_packus_epi16(y0, y1));
        i += 16;
    }
    portable::argb_to_y(&argb[i..], &mut y[i..]);
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn argb_to_uv(argb: &[u32], u: &mut [u8], v: &mut [u8], do_store: bool) {
    let src_width = argb.len();
    let mut i = 0;
    while i + 32 <= src_width {
        let (u0, v0) = planes_to_uv(rgb32_packed_to_planar(argb, i));
        let (u1, v1) = planes_to_uv(rgb32_packed_to_planar(argb, i + 16));
        let mut new_u = _mm_packus_epi16(u0, u1);
        let mut new_v = _mm_packus_epi16(v0, v1);
        if !do_store {
            new_u = _mm_avg_epu8(new_u, load_u8x16(u, i / 2));
            new_v = _mm_avg_epu8(new_v, load_u8x16(v, i / 2));
        }
        store_u8x16(u, i / 2, new_u);
        store_u8x16(v, i / 2, new_v);
        i += 32;
    }
    portable::argb_to_uv(&argb[i..], &mut u[i / 2..], &mut v[i / 2..], do_store);
}

/// Unpacks 8 pixels of four 16-bit values to R, G and B.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn rgba32_packed_to_planar_16b(rgbx: &[u16], at: usize) -> [__m128i; 3] {
    let in0 = load_u16x8(rgbx, at); // r0 | g0 | b0 | x | r1 | g1 | b1 | x
    let in1 = load_u16x8(rgbx, at + 8); // r2 | g2 | b2 | x | r3 | g3 | b3 | x
    let in2 = load_u16x8(rgbx, at + 16); // r4 | ...
    let in3 = load_u16x8(rgbx, at + 24); // r6 | ...
    // aarrggbb as 16-bit.
    let shuff0 = _mm_set_epi8(-1, -1, -1, -1, 13, 12, 5, 4, 11, 10, 3, 2, 9, 8, 1, 0);
    let shuff1 = _mm_set_epi8(13, 12, 5, 4, -1, -1, -1, -1, 11, 10, 3, 2, 9, 8, 1, 0);
    let a0 = _mm_shuffle_epi8(in0, shuff0);
    let a1 = _mm_shuffle_epi8(in1, shuff1);
    let a2 = _mm_shuffle_epi8(in2, shuff0);
    let a3 = _mm_shuffle_epi8(in3, shuff1);
    let b0 = _mm_unpacklo_epi32(a0, a1);
    let b1 = _mm_or_si128(a0, a1);
    let b2 = _mm_unpacklo_epi32(a2, a3);
    let b3 = _mm_or_si128(a2, a3);
    // Gather the channels.
    [
        _mm_unpacklo_epi64(b0, b2),
        _mm_unpackhi_epi64(b0, b2),
        _mm_unpackhi_epi64(b1, b3),
    ]
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn rgba32_to_uv(rgba: &[u16], u: &mut [u8], v: &mut [u8]) {
    let width = u.len();
    let rgba = &rgba[..4 * width];
    let v = &mut v[..width];
    let mut i = 0;
    while i + 16 <= width {
        let [r, g, b] = rgba32_packed_to_planar_16b(rgba, 4 * i);
        let (u0, v0) = convert_rgb_to_uv(r, g, b);
        let [r, g, b] = rgba32_packed_to_planar_16b(rgba, 4 * i + 32);
        let (u1, v1) = convert_rgb_to_uv(r, g, b);
        store_u8x16(u, i, _mm_packus_epi16(u0, u1));
        store_u8x16(v, i, _mm_packus_epi16(v0, v1));
        i += 16;
    }
    portable::rgba32_to_uv(&rgba[4 * i..], &mut u[i..], &mut v[i..]);
}
