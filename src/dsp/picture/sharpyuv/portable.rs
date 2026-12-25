// Ported from libwebp 1.6.0 (4fa2191): sharpyuv/sharpyuv_dsp.c,
// sharpyuv/sharpyuv.c
//
// Copyright 2022 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices.

use super::SharpYuvKernels;

pub(super) static KERNELS: SharpYuvKernels = SharpYuvKernels {
    update_y,
    update_rgb,
    filter_row,
    gray,
    average,
    subtract_gray,
    interpolate,
    import_bytes,
    luma_bytes,
    chroma_bytes,
};

pub(super) fn update_y(reference: &[u16], src: &[u16], dst: &mut [u16], bit_depth: u32) -> u64 {
    let max_y = (1 << bit_depth) - 1;
    let mut diff = 0;
    for ((&reference, &src), dst) in reference.iter().zip(src).zip(dst) {
        let diff_y = i32::from(reference) - i32::from(src);
        let new_y = i32::from(*dst) + diff_y;
        *dst = new_y.clamp(0, max_y) as u16;
        diff += u64::from(diff_y.unsigned_abs());
    }
    diff
}

pub(super) fn update_rgb(reference: &[i16], src: &[i16], dst: &mut [i16]) {
    for ((&reference, &src), dst) in reference.iter().zip(src).zip(dst) {
        *dst = dst.wrapping_add(reference.wrapping_sub(src));
    }
}

pub(super) fn filter_row(a: &[i16], b: &[i16], best_y: &[u16], out: &mut [u16], bit_depth: u32) {
    let max_y = (1 << bit_depth) - 1;
    let neighbours = a.windows(2).zip(b.windows(2));
    let pairs = best_y.chunks_exact(2).zip(out.chunks_exact_mut(2));
    for ((a, b), (best_y, out)) in neighbours.zip(pairs) {
        let (a0, a1) = (i32::from(a[0]), i32::from(a[1]));
        let (b0, b1) = (i32::from(b[0]), i32::from(b[1]));
        let v0 = (a0 * 9 + a1 * 3 + b0 * 3 + b1 + 8) >> 4;
        let v1 = (a1 * 9 + a0 * 3 + b1 * 3 + b0 + 8) >> 4;
        out[0] = (i32::from(best_y[0]) + v0).clamp(0, max_y) as u16;
        out[1] = (i32::from(best_y[1]) + v1).clamp(0, max_y) as u16;
    }
}

//------------------------------------------------------------------------------
// The loops of `sharpyuv/sharpyuv.c`. They are inlined into functions of other
// instruction sets, which the compiler then vectorizes them for.

/// The luma of one pixel. 32 bits are enough for 16-bit values: the
/// coefficients add up to `1 << 16`.
#[inline(always)]
fn gray_1(r: u16, g: u16, b: u16) -> u16 {
    let luma = 13933 * u32::from(r) + 46871 * u32::from(g) + 4732 * u32::from(b);
    ((luma + (1 << 15)) >> 16) as u16
}

pub(super) fn gray(rgb: &[u16], y: &mut [u16]) {
    gray_from(rgb, y, 0);
}

/// The luma of the pixels from `start` on.
#[inline(always)]
pub(super) fn gray_from(rgb: &[u16], y: &mut [u16], start: usize) {
    let w = y.len();
    let [r, g, b] = [0, 1, 2].map(|c| &rgb[c * w..][start..w]);
    for (((y, &r), &g), &b) in y[start..].iter_mut().zip(r).zip(g).zip(b) {
        *y = gray_1(r, g, b);
    }
}

pub(super) fn subtract_gray(rgb: &[u16], dst: &mut [i16]) {
    subtract_gray_from(rgb, dst, 0);
}

/// The differences of the pixels from `start` on.
#[inline(always)]
pub(super) fn subtract_gray_from(rgb: &[u16], dst: &mut [i16], start: usize) {
    let w = dst.len() / 3;
    let [r, g, b] = [0, 1, 2].map(|c| &rgb[c * w..][start..w]);
    let (dst_r, dst_gb) = dst.split_at_mut(w);
    let (dst_g, dst_b) = dst_gb.split_at_mut(w);
    let src = r.iter().zip(g).zip(b);
    let dst = dst_r[start..]
        .iter_mut()
        .zip(&mut dst_g[start..])
        .zip(&mut dst_b[start..]);
    for (((&r, &g), &b), ((dst_r, dst_g), dst_b)) in src.zip(dst) {
        let gray = gray_1(r, g, b);
        *dst_r = r.wrapping_sub(gray) as i16;
        *dst_g = g.wrapping_sub(gray) as i16;
        *dst_b = b.wrapping_sub(gray) as i16;
    }
}

#[inline(always)]
pub(super) fn average([row0, row1]: [&[u16]; 2], out: &mut [u16]) {
    let pairs = row0.chunks_exact(2).zip(row1.chunks_exact(2));
    for (out, (a, b)) in out.iter_mut().zip(pairs) {
        let sum = u32::from(a[0]) + u32::from(a[1]) + u32::from(b[0]) + u32::from(b[1]);
        *out = ((sum + 2) >> 2) as u16;
    }
}

pub(super) fn interpolate(table: &[u32; 512], values: &mut [u16]) {
    for v in values {
        let entry = table[usize::from(*v >> 7)];
        let x = u32::from(*v) % (1 << 7);
        *v = (((entry >> 8) + (entry & 0xFF) * x) >> 7) as u16;
    }
}

/// Applies `import` to samples that are `step` apart. The last one ends `src`.
#[inline(always)]
pub(crate) fn import_row<S: Copy>(
    src: &[S],
    step: usize,
    dst: &mut [u16],
    import: impl Fn(S) -> u16,
) {
    match step {
        3 => import_steps::<S, 3>(src, dst, import),
        4 => import_steps::<S, 4>(src, dst, import),
        _ => {
            for (dst, &src) in dst.iter_mut().zip(src.iter().step_by(step)) {
                *dst = import(src);
            }
        }
    }
}

/// A constant step is what lets the compiler vectorize this.
#[inline(always)]
fn import_steps<S: Copy, const STEP: usize>(src: &[S], dst: &mut [u16], import: impl Fn(S) -> u16) {
    let last = dst.len() - 1;
    for (dst, src) in dst.iter_mut().zip(src.chunks_exact(STEP)) {
        *dst = import(src[0]);
    }
    dst[last] = import(src[last * STEP]);
}

#[inline(always)]
pub(super) fn import_bytes(src: &[u8], step: usize, dst: &mut [u16], shift: u32) {
    import_row(src, step, dst, |v| u16::from(v) << shift);
}

/// One component of YUV: the dot product with `coeffs`, the last of which is
/// an offset, shifted down by `descale` with rounding.
#[inline(always)]
fn component([r, g, b]: [i32; 3], coeffs: &[i32; 4], descale: u32) -> i16 {
    let rounder = 1 << (descale - 1);
    let sum = coeffs[0] * r + coeffs[1] * g + coeffs[2] * b + coeffs[3] + rounder;
    (sum >> descale) as i16
}

/// See `SharpYuvKernels::luma_bytes`. `clip` makes a sample of the result.
#[inline(always)]
pub(crate) fn luma_row<D>(
    luma: &[u16],
    chroma: [&[i16]; 3],
    coeffs: &[i32; 4],
    descale: u32,
    dst: &mut [D],
    clip: impl Fn(i16) -> D,
) {
    let convert = |luma: u16, rgb: [i16; 3]| {
        let rgb = rgb.map(|v| i32::from(v) + i32::from(luma));
        clip(component(rgb, coeffs, descale))
    };
    // Two samples of luma for each of chroma, and maybe one at the end.
    let pairs = dst.len() / 2;
    let [r, g, b] = chroma;
    let (dst, rest) = dst.split_at_mut(2 * pairs);
    let src = luma.chunks_exact(2).zip(r.iter().zip(g).zip(b));
    for (dst, (luma, ((&r, &g), &b))) in dst.chunks_exact_mut(2).zip(src) {
        dst[0] = convert(luma[0], [r, g, b]);
        dst[1] = convert(luma[1], [r, g, b]);
    }
    if let [dst] = rest {
        *dst = convert(luma[2 * pairs], [r[pairs], g[pairs], b[pairs]]);
    }
}

#[inline(always)]
pub(super) fn luma_bytes(
    luma: &[u16],
    chroma: [&[i16]; 3],
    coeffs: &[i32; 4],
    descale: u32,
    dst: &mut [u8],
) {
    luma_row(luma, chroma, coeffs, descale, dst, clip_byte);
}

/// See `SharpYuvKernels::chroma_bytes`. `clip` makes a sample of the result.
#[inline(always)]
pub(crate) fn chroma_row<D>(
    [r, g, b]: [&[i16]; 3],
    [u_coeffs, v_coeffs]: [&[i32; 4]; 2],
    descale: u32,
    [dst_u, dst_v]: [&mut [D]; 2],
    clip: impl Fn(i16) -> D,
) {
    let dst = dst_u.iter_mut().zip(dst_v);
    for ((dst_u, dst_v), ((&r, &g), &b)) in dst.zip(r.iter().zip(g).zip(b)) {
        let rgb = [r, g, b].map(i32::from);
        *dst_u = clip(component(rgb, u_coeffs, descale));
        *dst_v = clip(component(rgb, v_coeffs, descale));
    }
}

#[inline(always)]
pub(super) fn chroma_bytes(
    chroma: [&[i16]; 3],
    coeffs: [&[i32; 4]; 2],
    descale: u32,
    dst: [&mut [u8]; 2],
) {
    chroma_row(chroma, coeffs, descale, dst, clip_byte);
}

#[inline(always)]
fn clip_byte(v: i16) -> u8 {
    v.clamp(0, 255) as u8
}
