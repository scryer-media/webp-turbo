// Ported from libwebp 1.6.0 (4fa2191): src/dsp/yuv_neon.c
//
// Copyright 2017 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the RGB to YUV half only,
// with row widths taken from the slices.

use std::arch::aarch64::*;

use super::{YuvKernels, portable};
use crate::dsp::picture::neon::*;

/// Only for CPUs with NEON: `select` hands this out after checking.
pub(super) static KERNELS: YuvKernels = YuvKernels {
    // SAFETY: (all five) this table is private to `yuv` and only returned when
    // the CPU has NEON, the one feature these functions need.
    rgb24_to_y: |rgb, y| unsafe { rgb24_to_y::<false>(rgb, y) },
    // SAFETY: as above.
    bgr24_to_y: |bgr, y| unsafe { rgb24_to_y::<true>(bgr, y) },
    // SAFETY: as above.
    argb_to_y: |argb, y| unsafe { argb_to_y(argb, y) },
    // SAFETY: as above.
    argb_to_uv: |argb, u, v, do_store| unsafe { argb_to_uv(argb, u, v, do_store) },
    // SAFETY: as above.
    rgba32_to_uv: |rgba, u, v| unsafe { rgba32_to_uv(rgba, u, v) },
};

#[inline]
#[target_feature(enable = "neon")]
fn convert_rgb_to_y(r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) -> uint8x8_t {
    let r = vmovl_u8(r);
    let g = vmovl_u8(g);
    let b = vmovl_u8(b);
    let lo = vmull_n_u16(vget_low_u16(r), 16839);
    let hi = vmull_n_u16(vget_high_u16(r), 16839);
    let lo = vmlal_n_u16(lo, vget_low_u16(g), 33059);
    let hi = vmlal_n_u16(hi, vget_high_u16(g), 33059);
    let lo = vmlal_n_u16(lo, vget_low_u16(b), 6420);
    let hi = vmlal_n_u16(hi, vget_high_u16(b), 6420);
    let y = vcombine_u16(vrshrn_n_u32::<16>(lo), vrshrn_n_u32::<16>(hi));
    vqmovn_u16(vaddq_u16(y, vdupq_n_u16(16)))
}

#[target_feature(enable = "neon")]
fn rgb24_to_y<const BGR: bool>(rgb: &[u8], y: &mut [u8]) {
    let width = y.len();
    let rgb = &rgb[..3 * width];
    let mut i = 0;
    while i + 8 <= width {
        let p = load_u8x8x3(rgb, 3 * i);
        let luma = if BGR {
            convert_rgb_to_y(p.2, p.1, p.0)
        } else {
            convert_rgb_to_y(p.0, p.1, p.2)
        };
        store_u8x8(y, i, luma);
        i += 8;
    }
    if BGR {
        portable::bgr24_to_y(&rgb[3 * i..], &mut y[i..]);
    } else {
        portable::rgb24_to_y(&rgb[3 * i..], &mut y[i..]);
    }
}

#[target_feature(enable = "neon")]
fn argb_to_y(argb: &[u32], y: &mut [u8]) {
    let width = y.len();
    let argb = &argb[..width];
    let mut i = 0;
    while i + 8 <= width {
        let p = load_argb_x8(argb, i);
        store_u8x8(y, i, convert_rgb_to_y(p.2, p.1, p.0));
        i += 8;
    }
    portable::argb_to_y(&argb[i..], &mut y[i..]);
}

/// Computes `((c0 * r + c1 * g + c2 * b) >> 16) + offset`.
#[inline]
#[target_feature(enable = "neon")]
fn multiply_16b(rgb: [int16x8_t; 3], c: [i16; 3], offset: i16) -> int16x8_t {
    let [r, g, b] = rgb;
    let lo = vmull_n_s16(vget_low_s16(r), c[0]);
    let hi = vmull_n_s16(vget_high_s16(r), c[0]);
    let lo = vmlal_n_s16(lo, vget_low_s16(g), c[1]);
    let hi = vmlal_n_s16(hi, vget_high_s16(g), c[1]);
    let lo = vmlal_n_s16(lo, vget_low_s16(b), c[2]);
    let hi = vmlal_n_s16(hi, vget_high_s16(b), c[2]);
    let sum = vcombine_s16(vshrn_n_s32::<16>(lo), vshrn_n_s32::<16>(hi));
    vaddq_s16(sum, vdupq_n_s16(offset))
}

/// The chroma of sums of `1 << SHIFT` pixels.
#[inline]
#[target_feature(enable = "neon")]
fn convert_rgb_to_uv<const SHIFT: i32>(
    r: uint16x8_t,
    g: uint16x8_t,
    b: uint16x8_t,
) -> (uint8x8_t, uint8x8_t) {
    let rgb = [
        vreinterpretq_s16_u16(r),
        vreinterpretq_s16_u16(g),
        vreinterpretq_s16_u16(b),
    ];
    let u = multiply_16b(rgb, [-9719, -19081, 28800], 128 << SHIFT);
    let v = multiply_16b(rgb, [28800, -24116, -4684], 128 << SHIFT);
    (vqrshrun_n_s16::<SHIFT>(u), vqrshrun_n_s16::<SHIFT>(v))
}

#[target_feature(enable = "neon")]
fn rgba32_to_uv(rgba: &[u16], u: &mut [u8], v: &mut [u8]) {
    let width = u.len();
    let rgba = &rgba[..4 * width];
    let v = &mut v[..width];
    let mut i = 0;
    while i + 8 <= width {
        let p = load_u16x8x4(rgba, 4 * i);
        let (new_u, new_v) = convert_rgb_to_uv::<2>(p.0, p.1, p.2);
        store_u8x8(u, i, new_u);
        store_u8x8(v, i, new_v);
        i += 8;
    }
    portable::rgba32_to_uv(&rgba[4 * i..], &mut u[i..], &mut v[i..]);
}

#[target_feature(enable = "neon")]
fn argb_to_uv(argb: &[u32], u: &mut [u8], v: &mut [u8], do_store: bool) {
    let src_width = argb.len();
    let mut i = 0;
    while i + 16 <= src_width {
        let p = load_argb_x16(argb, i);
        // Add pairs of neighbours.
        let r = vpaddlq_u8(p.2);
        let g = vpaddlq_u8(p.1);
        let b = vpaddlq_u8(p.0);
        let (mut new_u, mut new_v) = convert_rgb_to_uv::<1>(r, g, b);
        if !do_store {
            new_u = vrhadd_u8(new_u, load_u8x8(u, i / 2));
            new_v = vrhadd_u8(new_v, load_u8x8(v, i / 2));
        }
        store_u8x8(u, i / 2, new_u);
        store_u8x8(v, i / 2, new_v);
        i += 16;
    }
    portable::argb_to_uv(&argb[i..], &mut u[i / 2..], &mut v[i / 2..], do_store);
}
