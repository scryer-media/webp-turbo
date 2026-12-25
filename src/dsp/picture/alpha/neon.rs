// Ported from libwebp 1.6.0 (4fa2191): src/dsp/alpha_processing_neon.c
//
// Copyright 2017 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices; `dispatch_alpha`
// goes 16 pixels at a time.

use std::arch::aarch64::*;

use super::{AlphaKernels, portable};
use crate::dsp::picture::neon::*;

/// Only for CPUs with NEON: `select` hands this out after checking.
pub(super) static KERNELS: AlphaKernels = AlphaKernels {
    // SAFETY: (all nine) this table is private to `alpha` and only returned
    // when the CPU has NEON, the one feature these functions need.
    apply_alpha_multiply: |rgba, alpha_first, width, height, stride| unsafe {
        apply_alpha_multiply(rgba, alpha_first, width, height, stride)
    },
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
    ..portable::KERNELS
};

/// `x * alpha / 255`, rounded down.
#[inline]
#[target_feature(enable = "neon")]
fn premultiply(x: uint8x8_t, alpha: uint8x8_t) -> uint8x8_t {
    // v / 255 = (v + 1 + (v >> 8)) >> 8
    let v = vmull_u8(x, alpha);
    let v = vsraq_n_u16::<8>(v, v);
    vshrn_n_u16::<8>(vaddq_u16(v, vdupq_n_u16(1)))
}

#[target_feature(enable = "neon")]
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
        while i + 8 <= width {
            let p = load_u8x8x4(row, 4 * i);
            let out = if alpha_first {
                uint8x8x4_t(
                    p.0,
                    premultiply(p.1, p.0),
                    premultiply(p.2, p.0),
                    premultiply(p.3, p.0),
                )
            } else {
                uint8x8x4_t(
                    premultiply(p.0, p.3),
                    premultiply(p.1, p.3),
                    premultiply(p.2, p.3),
                    p.3,
                )
            };
            store_u8x8x4(row, 4 * i, out);
            i += 8;
        }
        portable::apply_alpha_multiply_row(&mut row[4 * i..], alpha_first);
    }
}

/// Whether every bit is set.
#[inline]
#[target_feature(enable = "neon")]
fn all_ones(mask: uint8x8_t) -> bool {
    vget_lane_u64::<0>(vreinterpret_u64_u8(mask)) == u64::MAX
}

/// Which of 16 alpha values goes to each byte of 16 pixels. The others are past
/// the end, which leaves the byte as it is.
static ALPHA_PLACES: [u8; 64] = {
    let mut places = [0xFF; 64];
    let mut i = 0;
    while i < 16 {
        places[4 * i] = i as u8;
        i += 1;
    }
    places
};

#[target_feature(enable = "neon")]
fn dispatch_alpha(
    alpha: &[u8],
    alpha_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u8],
    dst_stride: usize,
) -> bool {
    let mut mask = 0xFF;
    let mut mask8 = vdup_n_u8(0xFF);
    let mut mask16 = vdupq_n_u8(0xFF);
    let places = [0, 16, 32, 48].map(|at| load_u8x16(&ALPHA_PLACES, at));
    let rows = alpha.chunks(alpha_stride).zip(dst.chunks_mut(dst_stride));
    for (alpha, dst) in rows.take(height) {
        let alpha = &alpha[..width];
        let mut i = 0;
        // The three bytes after the last alpha value may be past the end of
        // `dst`, hence `<` rather than `<=`.
        while i + 16 < width {
            let alphas = load_u8x16(alpha, i);
            let pixels = &mut dst[4 * i..][..64];
            for (j, &places) in places.iter().enumerate() {
                let p = load_u8x16(pixels, 16 * j);
                store_u8x16(pixels, 16 * j, vqtbx1q_u8(p, alphas, places));
            }
            mask16 = vandq_u8(mask16, alphas);
            i += 16;
        }
        while i + 8 < width {
            let mut p = load_u8x8x4(dst, 4 * i);
            p.0 = load_u8x8(alpha, i);
            store_u8x8x4(dst, 4 * i, p);
            mask8 = vand_u8(mask8, p.0);
            i += 8;
        }
        if i < width {
            mask &= portable::dispatch_alpha_row(&alpha[i..], &mut dst[4 * i..]);
        }
    }
    mask != 0xFF || !all_ones(mask8) || vminvq_u8(mask16) != 0xFF
}

#[target_feature(enable = "neon")]
fn dispatch_alpha_to_green(
    alpha: &[u8],
    alpha_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u32],
    dst_stride: usize,
) {
    let zero = vdup_n_u8(0);
    let rows = alpha.chunks(alpha_stride).zip(dst.chunks_mut(dst_stride));
    for (alpha, dst) in rows.take(height) {
        let (alpha, dst) = (&alpha[..width], &mut dst[..width]);
        let mut i = 0;
        while i + 8 <= width {
            store_argb_x8(dst, i, uint8x8x4_t(zero, load_u8x8(alpha, i), zero, zero));
            i += 8;
        }
        portable::dispatch_alpha_to_green_row(&alpha[i..], &mut dst[i..]);
    }
}

#[target_feature(enable = "neon")]
fn extract_alpha(
    argb: &[u8],
    argb_stride: usize,
    width: usize,
    height: usize,
    alpha: &mut [u8],
    alpha_stride: usize,
) -> bool {
    let mut mask = 0xFF;
    let mut mask8 = vdup_n_u8(0xFF);
    let rows = argb.chunks(argb_stride).zip(alpha.chunks_mut(alpha_stride));
    for (argb, alpha) in rows.take(height) {
        let alpha = &mut alpha[..width];
        let mut i = 0;
        // As in `dispatch_alpha`, the last pixel may be cut short.
        while i + 8 < width {
            let alphas = load_u8x8x4(argb, 4 * i).0;
            store_u8x8(alpha, i, alphas);
            mask8 = vand_u8(mask8, alphas);
            i += 8;
        }
        if i < width {
            mask &= portable::extract_alpha_row(&argb[4 * i..], &mut alpha[i..]);
        }
    }
    mask == 0xFF && all_ones(mask8)
}

#[target_feature(enable = "neon")]
fn extract_green(argb: &[u32], alpha: &mut [u8]) {
    let size = alpha.len();
    let argb = &argb[..size];
    let mut i = 0;
    while i + 16 <= size {
        store_u8x16(alpha, i, load_argb_x16(argb, i).1);
        i += 16;
    }
    portable::extract_green(&argb[i..], &mut alpha[i..]);
}

/// The bits that are set in all of the 64 bytes at `at`.
#[inline]
#[target_feature(enable = "neon")]
fn common_bits(src: &[u8], at: usize) -> uint8x16_t {
    let a = vandq_u8(load_u8x16(src, at), load_u8x16(src, at + 16));
    let b = vandq_u8(load_u8x16(src, at + 32), load_u8x16(src, at + 48));
    vandq_u8(a, b)
}

#[target_feature(enable = "neon")]
fn has_alpha_8b(src: &[u8]) -> bool {
    let mut i = 0;
    while i + 64 <= src.len() {
        if vminvq_u8(common_bits(src, i)) != 0xFF {
            return true;
        }
        i += 64;
    }
    portable::has_alpha_8b(&src[i..])
}

#[target_feature(enable = "neon")]
fn has_alpha_32b(src: &[u8], length: usize) -> bool {
    // Everything but the first byte of each pixel counts as opaque.
    let others = vdupq_n_u32(0xFFFF_FF00);
    let mut i = 0;
    while i + 16 <= length && 4 * i + 64 <= src.len() {
        let bits = vreinterpretq_u32_u8(common_bits(src, 4 * i));
        if vminvq_u32(vorrq_u32(bits, others)) != u32::MAX {
            return true;
        }
        i += 16;
    }
    portable::has_alpha_32b(&src[4 * i..], length - i)
}

#[target_feature(enable = "neon")]
fn alpha_replace(row: &mut [u32], color: u32) {
    let color_x4 = vdupq_n_u32(color);
    let mut i = 0;
    while i + 4 <= row.len() {
        let argb = load_u32x4(row, i);
        let transparent = vcltq_u32(argb, vdupq_n_u32(1 << 24));
        store_u32x4(row, i, vbslq_u32(transparent, color_x4, argb));
        i += 4;
    }
    portable::alpha_replace(&mut row[i..], color);
}

#[target_feature(enable = "neon")]
fn pack_rgb24(rgb: &[u8], out: &mut [u32]) {
    let width = out.len();
    let rgb = &rgb[..3 * width];
    let mut i = 0;
    while i + 16 <= width {
        let p = load_u8x16x3(rgb, 3 * i);
        let bgra = uint8x16x4_t(p.2, p.1, p.0, vdupq_n_u8(0xFF));
        store_argb_x16(out, i, bgra);
        i += 16;
    }
    portable::pack_rgb24(&rgb[3 * i..], &mut out[i..]);
}
