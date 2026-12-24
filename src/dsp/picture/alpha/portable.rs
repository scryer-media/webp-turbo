// Ported from libwebp 1.6.0 (4fa2191): src/dsp/alpha_processing.c
//
// Copyright 2013 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices.

use super::AlphaKernels;

pub(super) static KERNELS: AlphaKernels = AlphaKernels {
    mult_argb_row,
    mult_row,
    apply_alpha_multiply,
    apply_alpha_multiply_4444,
    dispatch_alpha,
    dispatch_alpha_to_green,
    extract_alpha,
    extract_green,
    has_alpha_8b,
    has_alpha_32b,
    alpha_replace,
    pack_rgb24,
};

/// Fixed-point precision of the premultiplication.
const MFIX: u32 = 24;
const HALF: u32 = (1 << MFIX) >> 1;
const KINV_255: u32 = (1 << MFIX) / 255;

#[inline]
fn mult(x: u8, scale: u32) -> u32 {
    // Wraps when undoing a premultiplication that was never done: a colour
    // above its alpha. The original's arithmetic is modulo 2^32 too.
    u32::from(x).wrapping_mul(scale).wrapping_add(HALF) >> MFIX
}

#[inline]
fn scale(alpha: u32, inverse: bool) -> u32 {
    if inverse {
        (255 << MFIX) / alpha
    } else {
        alpha * KINV_255
    }
}

pub(super) fn mult_argb_row(row: &mut [u32], inverse: bool) {
    for argb in row {
        let alpha = *argb >> 24;
        if alpha == 0 {
            *argb = 0;
        } else if alpha != 255 {
            let scale = scale(alpha, inverse);
            let [b, g, r, _] = argb.to_le_bytes();
            let mut out = *argb & 0xFF00_0000;
            out |= mult(b, scale);
            out |= mult(g, scale) << 8;
            out |= mult(r, scale) << 16;
            *argb = out;
        }
    }
}

pub(super) fn mult_row(row: &mut [u8], alpha: &[u8], inverse: bool) {
    let alpha = &alpha[..row.len()];
    for (x, &alpha) in row.iter_mut().zip(alpha) {
        if alpha == 0 {
            *x = 0;
        } else if alpha != 255 {
            *x = mult(*x, scale(alpha.into(), inverse)) as u8;
        }
    }
}

/// `(x * a * 32897) >> 23` is `x * a / 255` rounded down for all bytes.
#[inline]
pub(super) fn premultiply(x: u8, alpha: u8) -> u8 {
    ((u32::from(x) * u32::from(alpha) * 32897) >> 23) as u8
}

/// Premultiplies one row of 4-byte pixels.
#[inline]
pub(super) fn apply_alpha_multiply_row(row: &mut [u8], alpha_first: bool) {
    let (rgb, alpha) = if alpha_first { (1, 0) } else { (0, 3) };
    for pixel in row.chunks_exact_mut(4) {
        let alpha = pixel[alpha];
        if alpha != 0xFF {
            for x in &mut pixel[rgb..rgb + 3] {
                *x = premultiply(*x, alpha);
            }
        }
    }
}

fn apply_alpha_multiply(
    rgba: &mut [u8],
    alpha_first: bool,
    width: usize,
    height: usize,
    stride: usize,
) {
    for row in rgba.chunks_mut(stride).take(height) {
        apply_alpha_multiply_row(&mut row[..4 * width], alpha_first);
    }
}

#[inline]
fn dither_hi(x: u8) -> u8 {
    (x & 0xF0) | (x >> 4)
}

#[inline]
fn dither_lo(x: u8) -> u8 {
    (x & 0x0F) | (x << 4)
}

pub(super) fn apply_alpha_multiply_4444(
    rgba4444: &mut [u8],
    width: usize,
    height: usize,
    stride: usize,
) {
    for row in rgba4444.chunks_mut(stride).take(height) {
        for pixel in row[..2 * width].chunks_exact_mut(2) {
            let (rg, ba) = (pixel[0], pixel[1]);
            let alpha = ba & 0x0F;
            let mult = u32::from(alpha) * 0x1111; // About (1 << 16) / 15.
            let multiply = |x: u8| ((u32::from(x) * mult) >> 16) as u8;
            let r = multiply(dither_hi(rg));
            let g = multiply(dither_lo(rg));
            let b = multiply(dither_hi(ba));
            pixel[0] = (r & 0xF0) | (g >> 4);
            pixel[1] = (b & 0xF0) | alpha;
        }
    }
}

/// Stores one row of alpha and returns the AND of its values.
#[inline]
pub(super) fn dispatch_alpha_row(alpha: &[u8], dst: &mut [u8]) -> u8 {
    let mut mask = 0xFF;
    for (&alpha, pixel) in alpha.iter().zip(dst.chunks_mut(4)) {
        pixel[0] = alpha;
        mask &= alpha;
    }
    mask
}

fn dispatch_alpha(
    alpha: &[u8],
    alpha_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u8],
    dst_stride: usize,
) -> bool {
    let mut mask = 0xFF;
    let rows = alpha.chunks(alpha_stride).zip(dst.chunks_mut(dst_stride));
    for (alpha, dst) in rows.take(height) {
        mask &= dispatch_alpha_row(&alpha[..width], dst);
    }
    mask != 0xFF
}

#[inline]
pub(super) fn dispatch_alpha_to_green_row(alpha: &[u8], dst: &mut [u32]) {
    for (&alpha, dst) in alpha.iter().zip(dst) {
        *dst = u32::from(alpha) << 8;
    }
}

fn dispatch_alpha_to_green(
    alpha: &[u8],
    alpha_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u32],
    dst_stride: usize,
) {
    let rows = alpha.chunks(alpha_stride).zip(dst.chunks_mut(dst_stride));
    for (alpha, dst) in rows.take(height) {
        dispatch_alpha_to_green_row(&alpha[..width], &mut dst[..width]);
    }
}

/// Copies one row of alpha and returns the AND of its values.
#[inline]
pub(super) fn extract_alpha_row(argb: &[u8], alpha: &mut [u8]) -> u8 {
    let mut mask = 0xFF;
    for (pixel, alpha) in argb.chunks(4).zip(alpha) {
        *alpha = pixel[0];
        mask &= pixel[0];
    }
    mask
}

fn extract_alpha(
    argb: &[u8],
    argb_stride: usize,
    width: usize,
    height: usize,
    alpha: &mut [u8],
    alpha_stride: usize,
) -> bool {
    let mut mask = 0xFF;
    let rows = argb.chunks(argb_stride).zip(alpha.chunks_mut(alpha_stride));
    for (argb, alpha) in rows.take(height) {
        mask &= extract_alpha_row(argb, &mut alpha[..width]);
    }
    mask == 0xFF
}

pub(super) fn extract_green(argb: &[u32], alpha: &mut [u8]) {
    let argb = &argb[..alpha.len()];
    for (&argb, alpha) in argb.iter().zip(alpha) {
        *alpha = (argb >> 8) as u8;
    }
}

pub(super) fn has_alpha_8b(src: &[u8]) -> bool {
    src.iter().any(|&alpha| alpha != 0xFF)
}

pub(super) fn has_alpha_32b(src: &[u8], length: usize) -> bool {
    src.chunks(4).take(length).any(|pixel| pixel[0] != 0xFF)
}

pub(super) fn pack_rgb24(rgb: &[u8], out: &mut [u32]) {
    let rgb = &rgb[..3 * out.len()];
    for (p, out) in rgb.chunks_exact(3).zip(out) {
        *out = u32::from_be_bytes([0xFF, p[0], p[1], p[2]]);
    }
}

pub(super) fn alpha_replace(row: &mut [u32], color: u32) {
    for argb in row {
        if *argb >> 24 == 0 {
            *argb = color;
        }
    }
}
