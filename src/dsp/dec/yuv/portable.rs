// Ported from libwebp 1.6.0 (4fa2191): src/dsp/yuv.h, src/dsp/yuv.c,
// src/dsp/upsampling.c
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the output format is a type
// parameter instead of a macro argument, and is never of 16 bits; pairs of
// pixels are upsampled sixteen at a time, in numbers of 16 bits.

//! The upsampler and the sampler in plain Rust.

use super::{ChromaRows, RowPair, YUV_FIX2};

/// `_mm_mulhi_epu16` on `v << 8`.
#[inline(always)]
const fn mult_hi(v: u8, coeff: u16) -> u16 {
    ((v as u32 * coeff as u32) >> 8) as u16
}

/// Drops the fraction and clips to 255. What is below zero is already zero.
#[inline(always)]
const fn clip8(v: u16) -> u8 {
    let v = v >> YUV_FIX2;
    if v < 256 { v as u8 } else { 255 }
}

/// All of it fits in sixteen bits without a sign if what is subtracted comes
/// last, so that a vector of the compiler's holds more pixels.
#[inline(always)]
const fn yuv_to_rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let y = mult_hi(y, 19077);
    [
        clip8((y + mult_hi(v, 26149)).saturating_sub(14234)),
        clip8((y + 8708).saturating_sub(mult_hi(u, 6419) + mult_hi(v, 13320))),
        clip8((y + mult_hi(u, 33050)).saturating_sub(17685)),
    ]
}

/// An output pixel layout.
pub(super) trait Format {
    /// Bytes per pixel.
    const STEP: usize;

    /// Writes one pixel. `dst` is [`Self::STEP`] bytes long.
    fn put(y: u8, u: u8, v: u8, dst: &mut [u8]);
}

pub(super) struct Rgb;
pub(super) struct Rgba;
pub(super) struct Bgr;
pub(super) struct Bgra;
pub(super) struct Argb;

impl Format for Rgb {
    const STEP: usize = 3;

    #[inline(always)]
    fn put(y: u8, u: u8, v: u8, dst: &mut [u8]) {
        dst[..3].copy_from_slice(&yuv_to_rgb(y, u, v));
    }
}

impl Format for Rgba {
    const STEP: usize = 4;

    #[inline(always)]
    fn put(y: u8, u: u8, v: u8, dst: &mut [u8]) {
        let [r, g, b] = yuv_to_rgb(y, u, v);
        dst[..4].copy_from_slice(&[r, g, b, 255]);
    }
}

impl Format for Bgr {
    const STEP: usize = 3;

    #[inline(always)]
    fn put(y: u8, u: u8, v: u8, dst: &mut [u8]) {
        let [r, g, b] = yuv_to_rgb(y, u, v);
        dst[..3].copy_from_slice(&[b, g, r]);
    }
}

impl Format for Bgra {
    const STEP: usize = 4;

    #[inline(always)]
    fn put(y: u8, u: u8, v: u8, dst: &mut [u8]) {
        let [r, g, b] = yuv_to_rgb(y, u, v);
        dst[..4].copy_from_slice(&[b, g, r, 255]);
    }
}

impl Format for Argb {
    const STEP: usize = 4;

    #[inline(always)]
    fn put(y: u8, u: u8, v: u8, dst: &mut [u8]) {
        let [r, g, b] = yuv_to_rgb(y, u, v);
        dst[..4].copy_from_slice(&[255, r, g, b]);
    }
}

/// Converts a row of pixels, each with its own chroma.
#[inline(always)]
fn convert<F: Format>(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8]) {
    for (((&y, &u), &v), dst) in y.iter().zip(u).zip(v).zip(dst.chunks_exact_mut(F::STEP)) {
        F::put(y, u, v, dst);
    }
}

/// Given samples laid out in a square as
///
/// ```text
///  [a b]
///  [c d]
/// ```
///
/// interpolates U and V as
///
/// ```text
///  ([9*a + 3*b + 3*c +   d    3*a + 9*b + 3*c +   d] + [8 8]) / 16
///  ([3*a +   b + 9*c + 3*d      a + 3*b + 3*c + 9*d]   [8 8]) / 16
/// ```
pub(super) fn upsample_line_pair<F: Format>(
    top: RowPair<'_>,
    bottom: Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
    len: usize,
) {
    if len == 0 {
        return;
    }
    let half = len.div_ceil(2);
    let top_uv = [&uv.top_u[..half], &uv.top_v[..half]];
    let cur_uv = [&uv.cur_u[..half], &uv.cur_v[..half]];
    upsample_line::<F>(top, top_uv, cur_uv, len);
    if let Some(bottom) = bottom {
        upsample_line::<F>(bottom, cur_uv, top_uv, len);
    }
}

/// So many pairs of pixels are made at a time.
const PAIRS: usize = 16;

/// Makes one row of pixels from the U and V of the chroma row `near` it and of
/// the one on its `far` side. libwebp's loop makes both rows of a pair at once;
/// the formulas are symmetric, so each row can be made alone.
#[inline(always)]
fn upsample_line<F: Format>(row: RowPair<'_>, near: [&[u8]; 2], far: [&[u8]; 2], len: usize) {
    let edge = |x: usize| {
        let sample = |i: usize| (3 * u16::from(near[i][x]) + u16::from(far[i][x]) + 2) >> 2;
        [sample(0) as u8, sample(1) as u8]
    };
    let (first_y, y) = row.y[..len].split_at(1);
    let (first_dst, dst) = row.dst[..len * F::STEP].split_at_mut(F::STEP);
    let [u, v] = edge(0);
    F::put(first_y[0], u, v, first_dst);

    // Between two samples each.
    let pairs = (len - 1) / 2;
    let (y, last_y) = y.split_at(2 * pairs);
    let (dst, last_dst) = dst.split_at_mut(2 * pairs * F::STEP);
    let mut parts = y.chunks_exact(2 * PAIRS);
    let mut dst_parts = dst.chunks_exact_mut(2 * PAIRS * F::STEP);
    let mut x = 0;
    for (y, dst) in (&mut parts).zip(&mut dst_parts) {
        // The compiler takes advantage of the length, which it knows here.
        upsample_pairs::<F>(y, near, far, x, PAIRS, dst);
        x += PAIRS;
    }
    let dst = dst_parts.into_remainder();
    upsample_pairs::<F>(parts.remainder(), near, far, x, pairs - x, dst);

    if let &[last_y] = last_y {
        let [u, v] = edge(pairs);
        F::put(last_y, u, v, last_dst);
    }
}

/// Makes up to [`PAIRS`] pairs of pixels, the first between the samples `x` and
/// `x + 1`.
#[inline(always)]
fn upsample_pairs<F: Format>(
    y: &[u8],
    near: [&[u8]; 2],
    far: [&[u8]; 2],
    x: usize,
    pairs: usize,
    dst: &mut [u8],
) {
    let mut uv = [[0; 2 * PAIRS]; 2];
    for ((uv, near), far) in uv.iter_mut().zip(near).zip(far) {
        let (near, far) = (&near[x..][..pairs + 1], &far[x..][..pairs + 1]);
        let near = near[..pairs].iter().zip(&near[1..]);
        let far = far[..pairs].iter().zip(&far[1..]);
        for ((out, near), far) in uv.as_chunks_mut::<2>().0.iter_mut().zip(near).zip(far) {
            let (n0, n1) = (u16::from(*near.0), u16::from(*near.1));
            let (f0, f1) = (u16::from(*far.0), u16::from(*far.1));
            // What the two diagonals have in common.
            let sum = n0 + n1 + f0 + f1 + 8;
            let diag_12 = (sum + 2 * (n1 + f0)) >> 3;
            let diag_03 = (sum + 2 * (n0 + f1)) >> 3;
            *out = [((diag_12 + n0) >> 1) as u8, ((diag_03 + n1) >> 1) as u8];
        }
    }
    let [u, v] = &uv;
    convert::<F>(y, u, v, dst);
}

/// Converts a row, repeating each chroma sample twice.
pub(super) fn sample_row<F: Format>(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], len: usize) {
    let y = y[..len].chunks(2);
    let dst = dst[..len * F::STEP].chunks_mut(2 * F::STEP);
    for ((y, dst), (&u, &v)) in y.zip(dst).zip(u.iter().zip(v)) {
        for (&y, dst) in y.iter().zip(dst.chunks_exact_mut(F::STEP)) {
            F::put(y, u, v, dst);
        }
    }
}

/// Makes the first pixel of each row, which has no chroma to its left.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(super) fn first_pixels<F: Format>(
    top: &mut RowPair<'_>,
    bottom: &mut Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
) {
    let diag = |a: u8, b: u8| ((u32::from(a) + u32::from(b)) >> 1) + 1;
    let near = |a: u8, diag: u32| ((u32::from(a) + diag) >> 1) as u8;
    let u_diag = diag(uv.top_u[0], uv.cur_u[0]);
    let v_diag = diag(uv.top_v[0], uv.cur_v[0]);
    let (u0, v0) = (near(uv.top_u[0], u_diag), near(uv.top_v[0], v_diag));
    F::put(top.y[0], u0, v0, top.dst);
    if let Some(bottom) = bottom {
        let (u0, v0) = (near(uv.cur_u[0], u_diag), near(uv.cur_v[0], v_diag));
        F::put(bottom.y[0], u0, v0, bottom.dst);
    }
}

/// The last block's samples, with the last one repeated up to seventeen.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline]
pub(super) fn last_block(samples: &[u8]) -> [u8; 17] {
    let last = samples.last().copied().unwrap_or(0);
    let mut block = [last; 17];
    for (out, &sample) in block.iter_mut().zip(samples) {
        *out = sample;
    }
    block
}
