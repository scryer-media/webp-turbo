// Ported from libwebp 1.6.0 (4fa2191): src/dsp/yuv_sse2.c,
// src/dsp/common_sse2.h
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the RGB to YUV half only,
// with row widths taken from the slices.

use crate::dsp::sse::*;

use super::{YUV_FIX, YUV_HALF, YuvKernels, portable};
use crate::dsp::picture::x86::*;

/// Only for CPUs with SSE2: `select` hands this out after checking.
pub(super) static KERNELS: YuvKernels = YuvKernels {
    // SAFETY: (all seven) this table is private to `yuv` and only returned when
    // the CPU has SSE2, the one feature these functions need.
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
        super::alpha_x86::accumulate_rgba_sse2(rows, channels, gamma, sums)
    },
    // SAFETY: as above.
    convert_rows: |rows, bytes, gamma, y, u, v| unsafe {
        super::rows_sse2::convert_rows(rows, bytes, gamma, y, u, v)
    },
};

/// Inserts a value of the second half of `t` between every two of the first.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn rgb24_packed_to_planar_helper(t: [__m128i; 6]) -> [__m128i; 6] {
    [
        _mm_unpacklo_epi8(t[0], t[3]),
        _mm_unpackhi_epi8(t[0], t[3]),
        _mm_unpacklo_epi8(t[1], t[4]),
        _mm_unpackhi_epi8(t[1], t[4]),
        _mm_unpacklo_epi8(t[2], t[5]),
        _mm_unpackhi_epi8(t[2], t[5]),
    ]
}

/// Unpacks 32 pixels `rgbrgbrgb...` to two registers of each channel in turn.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn rgb24_packed_to_planar(rgb: &[u8], at: usize) -> [__m128i; 6] {
    let mut t = [
        load_u8x16(rgb, at),
        load_u8x16(rgb, at + 16),
        load_u8x16(rgb, at + 32),
        load_u8x16(rgb, at + 48),
        load_u8x16(rgb, at + 64),
        load_u8x16(rgb, at + 80),
    ];
    t = rgb24_packed_to_planar_helper(t);
    t = rgb24_packed_to_planar_helper(t);
    t = rgb24_packed_to_planar_helper(t);
    t = rgb24_packed_to_planar_helper(t);
    rgb24_packed_to_planar_helper(t)
}

/// Splits four registers of packed B, G, R, A pixels into the channels, most
/// significant first: A, R, G, B.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn packed_32b_to_planar(t: [__m128i; 4]) -> [__m128i; 4] {
    // Column-wise transpose.
    let a0 = _mm_unpacklo_epi8(t[0], t[1]);
    let a1 = _mm_unpackhi_epi8(t[0], t[1]);
    let a2 = _mm_unpacklo_epi8(t[2], t[3]);
    let a3 = _mm_unpackhi_epi8(t[2], t[3]);
    let b0 = _mm_unpacklo_epi8(a0, a1);
    let b1 = _mm_unpackhi_epi8(a0, a1);
    let b2 = _mm_unpacklo_epi8(a2, a3);
    let b3 = _mm_unpackhi_epi8(a2, a3);
    // c0 = g7 g6 ... g1 g0 | b7 b6 ... b1 b0
    // c1 = a7 a6 ... a1 a0 | r7 r6 ... r1 r0
    let c0 = _mm_unpacklo_epi8(b0, b1);
    let c1 = _mm_unpackhi_epi8(b0, b1);
    let c2 = _mm_unpacklo_epi8(b2, b3);
    let c3 = _mm_unpackhi_epi8(b2, b3);
    // Gather the channels.
    [
        _mm_unpackhi_epi64(c1, c3),
        _mm_unpacklo_epi64(c1, c3),
        _mm_unpackhi_epi64(c0, c2),
        _mm_unpacklo_epi64(c0, c2),
    ]
}

/// Unpacks 16 ARGB pixels to 16-bit values, two registers of each of R, G, B.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn rgb32_packed_to_planar(argb: &[u32], at: usize) -> [__m128i; 6] {
    let zero = _mm_setzero_si128();
    let [_, r, g, b] = packed_32b_to_planar([
        load_u32x4(argb, at),
        load_u32x4(argb, at + 4),
        load_u32x4(argb, at + 8),
        load_u32x4(argb, at + 12),
    ]);
    [
        _mm_unpacklo_epi8(r, zero),
        _mm_unpackhi_epi8(r, zero),
        _mm_unpacklo_epi8(g, zero),
        _mm_unpackhi_epi8(g, zero),
        _mm_unpacklo_epi8(b, zero),
        _mm_unpackhi_epi8(b, zero),
    ]
}

/// The channels of 8 pixels, interleaved as R with G and G with B.
type Interleaved = [__m128i; 4];

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn interleave(r: __m128i, g: __m128i, b: __m128i) -> Interleaved {
    [
        _mm_unpacklo_epi16(r, g),
        _mm_unpackhi_epi16(r, g),
        _mm_unpacklo_epi16(g, b),
        _mm_unpackhi_epi16(g, b),
    ]
}

/// `(RG * mult_rg + GB * mult_gb + rounder) >> DESCALE_FIX`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn transform<const DESCALE_FIX: i32>(
    [rg_lo, rg_hi, gb_lo, gb_hi]: Interleaved,
    mult_rg: __m128i,
    mult_gb: __m128i,
    rounder: __m128i,
) -> __m128i {
    let v0_lo = _mm_madd_epi16(rg_lo, mult_rg);
    let v0_hi = _mm_madd_epi16(rg_hi, mult_rg);
    let v1_lo = _mm_madd_epi16(gb_lo, mult_gb);
    let v1_hi = _mm_madd_epi16(gb_hi, mult_gb);
    let v2_lo = _mm_add_epi32(v0_lo, v1_lo);
    let v2_hi = _mm_add_epi32(v0_hi, v1_hi);
    let v3_lo = _mm_add_epi32(v2_lo, rounder);
    let v3_hi = _mm_add_epi32(v2_hi, rounder);
    let v5_lo = _mm_srai_epi32::<DESCALE_FIX>(v3_lo);
    let v5_hi = _mm_srai_epi32::<DESCALE_FIX>(v3_hi);
    _mm_packs_epi32(v5_lo, v5_hi)
}

/// Alternating 16-bit constants, `a` first.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn constants_16(a: i16, b: i16) -> __m128i {
    _mm_set_epi16(b, a, b, a, b, a, b, a)
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn convert_rgb_to_y(r: __m128i, g: __m128i, b: __m128i) -> __m128i {
    // The factor of G is over 32767, so it is split over both products.
    let rg_y = constants_16(16839, (33059 - 16384) as i16);
    let gb_y = constants_16(16384, 6420);
    let half_y = _mm_set1_epi32((16 << YUV_FIX) + YUV_HALF);
    transform::<16>(interleave(r, g, b), rg_y, gb_y, half_y)
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn convert_rgb_to_uv(r: __m128i, g: __m128i, b: __m128i) -> (__m128i, __m128i) {
    let rg_u = constants_16(-9719, -19081);
    let gb_u = constants_16(0, 28800);
    let rg_v = constants_16(28800, 0);
    let gb_v = constants_16(-24116, -4684);
    let half_uv = _mm_set1_epi32(((128 << YUV_FIX) + YUV_HALF) << 2);
    let rgb = interleave(r, g, b);
    (
        transform::<18>(rgb, rg_u, gb_u, half_uv),
        transform::<18>(rgb, rg_v, gb_v, half_uv),
    )
}

/// The luma of 32 pixels held as two registers of bytes for each channel.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn planes_to_y<const BGR: bool>(planes: [__m128i; 6]) -> [__m128i; 2] {
    let zero = _mm_setzero_si128();
    let (red, blue) = if BGR { (4, 0) } else { (0, 4) };
    let mut out = [zero; 2];
    for (j, out) in out.iter_mut().enumerate() {
        let (r, g, b) = (planes[red + j], planes[2 + j], planes[blue + j]);
        let y0 = convert_rgb_to_y(
            _mm_unpacklo_epi8(r, zero),
            _mm_unpacklo_epi8(g, zero),
            _mm_unpacklo_epi8(b, zero),
        );
        let y1 = convert_rgb_to_y(
            _mm_unpackhi_epi8(r, zero),
            _mm_unpackhi_epi8(g, zero),
            _mm_unpackhi_epi8(b, zero),
        );
        *out = _mm_packus_epi16(y0, y1);
    }
    out
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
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

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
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

/// Adds neighbouring 16-bit values and doubles the sums:
/// `A | B | C | D | ...` to `2 * (A + B) | 2 * (C + D) | ...`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn horizontal_add_pack(a: __m128i, b: __m128i) -> __m128i {
    let two = _mm_set1_epi16(2);
    _mm_packs_epi32(_mm_madd_epi16(a, two), _mm_madd_epi16(b, two))
}

/// The chroma of 16 pixels, from the output of `rgb32_packed_to_planar`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn planes_to_uv(rgb: [__m128i; 6]) -> (__m128i, __m128i) {
    convert_rgb_to_uv(
        horizontal_add_pack(rgb[0], rgb[1]),
        horizontal_add_pack(rgb[2], rgb[3]),
        horizontal_add_pack(rgb[4], rgb[5]),
    )
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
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
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn rgba32_packed_to_planar_16b(rgbx: &[u16], at: usize) -> [__m128i; 3] {
    let in0 = load_u16x8(rgbx, at); // r0 | g0 | b0 | x | r1 | g1 | b1 | x
    let in1 = load_u16x8(rgbx, at + 8); // r2 | g2 | b2 | x | r3 | g3 | b3 | x
    let in2 = load_u16x8(rgbx, at + 16); // r4 | ...
    let in3 = load_u16x8(rgbx, at + 24); // r6 | ...
    // Column-wise transpose.
    let a0 = _mm_unpacklo_epi16(in0, in1);
    let a1 = _mm_unpackhi_epi16(in0, in1);
    let a2 = _mm_unpacklo_epi16(in2, in3);
    let a3 = _mm_unpackhi_epi16(in2, in3);
    let b0 = _mm_unpacklo_epi16(a0, a1); // r0 r1 r2 r3 | g0 g1 ..
    let b1 = _mm_unpackhi_epi16(a0, a1); // b0 b1 b2 b3 | x x x x
    let b2 = _mm_unpacklo_epi16(a2, a3); // r4 r5 r6 r7 | g4 g5 ..
    let b3 = _mm_unpackhi_epi16(a2, a3); // b4 b5 b6 b7 | x x x x
    [
        _mm_unpacklo_epi64(b0, b2),
        _mm_unpackhi_epi64(b0, b2),
        _mm_unpacklo_epi64(b1, b3),
    ]
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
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
