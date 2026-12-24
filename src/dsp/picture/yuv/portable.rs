// Ported from libwebp 1.6.0 (4fa2191): src/dsp/yuv.c, src/dsp/yuv.h
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the RGB to YUV half only,
// with row widths taken from the slices; `accumulate_rgba` is
// `AccumulateRGBA` of src/enc/picture_csp_enc.c, and `convert_rows` makes luma
// and chroma of opaque pixels without sums in between.

use super::{GammaTables, PixelBytes, YUV_FIX, YUV_HALF, YuvKernels};

pub(super) static KERNELS: YuvKernels = YuvKernels {
    rgb24_to_y,
    bgr24_to_y,
    argb_to_y,
    argb_to_uv,
    rgba32_to_uv,
    accumulate_rgba,
    convert_rows,
};

#[inline]
fn clip_uv(uv: i32, rounding: i32) -> u8 {
    let uv = (uv + rounding + (128 << (YUV_FIX + 2))) >> (YUV_FIX + 2);
    uv.clamp(0, 255) as u8
}

/// The luma of one 8-bit RGB pixel.
#[inline]
pub(crate) fn rgb_to_y(r: i32, g: i32, b: i32, rounding: i32) -> u8 {
    let luma = 16839 * r + 33059 * g + 6420 * b;
    // No need to clip: the result is in 16..=235.
    ((luma + rounding + (16 << YUV_FIX)) >> YUV_FIX) as u8
}

/// The U sample of the sum of four RGB pixels.
#[inline]
pub(crate) fn rgb_to_u(r: i32, g: i32, b: i32, rounding: i32) -> u8 {
    clip_uv(-9719 * r - 19081 * g + 28800 * b, rounding)
}

/// The V sample of the sum of four RGB pixels.
#[inline]
pub(crate) fn rgb_to_v(r: i32, g: i32, b: i32, rounding: i32) -> u8 {
    clip_uv(28800 * r - 24116 * g - 4684 * b, rounding)
}

pub(super) fn rgb24_to_y(rgb: &[u8], y: &mut [u8]) {
    let rgb = &rgb[..3 * y.len()];
    for (p, y) in rgb.chunks_exact(3).zip(y) {
        *y = rgb_to_y(p[0].into(), p[1].into(), p[2].into(), YUV_HALF);
    }
}

pub(super) fn bgr24_to_y(bgr: &[u8], y: &mut [u8]) {
    let bgr = &bgr[..3 * y.len()];
    for (p, y) in bgr.chunks_exact(3).zip(y) {
        *y = rgb_to_y(p[2].into(), p[1].into(), p[0].into(), YUV_HALF);
    }
}

pub(super) fn argb_to_y(argb: &[u32], y: &mut [u8]) {
    let argb = &argb[..y.len()];
    for (&p, y) in argb.iter().zip(y) {
        let [b, g, r, _] = p.to_le_bytes();
        *y = rgb_to_y(r.into(), g.into(), b.into(), YUV_HALF);
    }
}

pub(super) fn argb_to_uv(argb: &[u32], u: &mut [u8], v: &mut [u8], do_store: bool) {
    let uv_width = argb.len().div_ceil(2);
    let (u, v) = (&mut u[..uv_width], &mut v[..uv_width]);
    for ((pair, u), v) in argb.chunks(2).zip(u).zip(v) {
        // The conversion takes the sum of four pixels. There are two here, or
        // one at the end of an odd row, so the missing ones are made up by
        // counting these more than once.
        let [b0, g0, r0, _] = pair[0].to_le_bytes().map(i32::from);
        let [b1, g1, r1, _] = pair[pair.len() - 1].to_le_bytes().map(i32::from);
        let (r, g, b) = (2 * (r0 + r1), 2 * (g0 + g1), 2 * (b0 + b1));
        let tmp_u = rgb_to_u(r, g, b, YUV_HALF << 2);
        let tmp_v = rgb_to_v(r, g, b, YUV_HALF << 2);
        if do_store {
            *u = tmp_u;
            *v = tmp_v;
        } else {
            // An approximate average of four. The difference is acceptable.
            *u = average(*u, tmp_u);
            *v = average(*v, tmp_v);
        }
    }
}

#[inline]
fn average(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b) + 1) >> 1) as u8
}

pub(super) fn rgba32_to_uv(rgba: &[u16], u: &mut [u8], v: &mut [u8]) {
    let rgba = &rgba[..4 * u.len()];
    let v = &mut v[..u.len()];
    for ((p, u), v) in rgba.chunks_exact(4).zip(u).zip(v) {
        let (r, g, b) = (i32::from(p[0]), i32::from(p[1]), i32::from(p[2]));
        *u = rgb_to_u(r, g, b, YUV_HALF << 2);
        *v = rgb_to_v(r, g, b, YUV_HALF << 2);
    }
}

fn convert_rows(
    rows: [&[u8]; 2],
    bytes: PixelBytes,
    gamma: &GammaTables,
    y: [&mut [u8]; 2],
    u: &mut [u8],
    v: &mut [u8],
) -> usize {
    match bytes {
        PixelBytes::Rgb => convert_pixels::<3, 0, 2>(rows, gamma, y, u, v),
        PixelBytes::Bgr => convert_pixels::<3, 2, 0>(rows, gamma, y, u, v),
        PixelBytes::Rgbx => convert_pixels::<4, 0, 2>(rows, gamma, y, u, v),
        PixelBytes::Bgrx => convert_pixels::<4, 2, 0>(rows, gamma, y, u, v),
    }
}

/// `convert_rows` for pixels of `STEP` bytes with red at `R` and blue at `B`.
fn convert_pixels<const STEP: usize, const R: usize, const B: usize>(
    rows: [&[u8]; 2],
    gamma: &GammaTables,
    y: [&mut [u8]; 2],
    u: &mut [u8],
    v: &mut [u8],
) -> usize {
    let width = y[0].len() / 16 * 16;
    let [row0, row1] = rows.map(|row| &row[..width * STEP]);
    for (row, y) in [row0, row1].into_iter().zip(y) {
        for (p, y) in row.as_chunks::<STEP>().0.iter().zip(&mut y[..width]) {
            *y = rgb_to_y(p[R].into(), p[1].into(), p[B].into(), YUV_HALF);
        }
    }
    let pairs = |row| <[u8]>::as_chunks::<STEP>(row).0.as_chunks::<2>().0;
    let blocks = pairs(row0).iter().zip(pairs(row1));
    let chroma = u[..width / 2].iter_mut().zip(&mut v[..width / 2]);
    for (([a, b], [c, d]), (u, v)) in blocks.zip(chroma) {
        let sum = |at: usize| i32::from(gamma.sum_4([a[at], b[at], c[at], d[at]]));
        let (r, g, b) = (sum(R), sum(1), sum(B));
        *u = rgb_to_u(r, g, b, YUV_HALF << 2);
        *v = rgb_to_v(r, g, b, YUV_HALF << 2);
    }
    width
}

pub(super) fn accumulate_rgba(
    [row0, row1]: [&[u8]; 2],
    [r, g, b, a]: [usize; 4],
    gamma: &GammaTables,
    sums: &mut [u16],
) {
    let blocks = row0.as_chunks::<8>().0.iter().zip(row1.as_chunks::<8>().0);
    for ((row0, row1), sums) in blocks.zip(sums.as_chunks_mut::<4>().0) {
        let channel = |c: usize| [row0[c], row0[4 + c], row1[c], row1[4 + c]];
        let alpha = channel(a);
        let total: u32 = alpha.iter().map(|&a| u32::from(a)).sum();
        let [r, g, b] = if total == 4 * 0xFF || total == 0 {
            [r, g, b].map(|c| gamma.sum_4(channel(c)))
        } else {
            [r, g, b].map(|c| gamma.sum_4_weighted(channel(c), alpha, total))
        };
        *sums = [r, g, b, total as u16];
    }
}
