// Ported from libwebp 1.6.0 (4fa2191): src/dsp/yuv.h, src/dsp/yuv.c,
// src/dsp/upsampling.c
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the output format is a type
// parameter instead of a macro argument, and is RGB, RGBA or BGRA only.

//! The upsampler and the sampler in plain Rust.

use super::{ChromaRows, RowPair, YUV_FIX2};

const YUV_MASK2: i32 = (256 << YUV_FIX2) - 1;

/// `_mm_mulhi_epu16` on `v << 8`.
#[inline(always)]
const fn mult_hi(v: u8, coeff: i32) -> i32 {
    (v as i32 * coeff) >> 8
}

#[inline(always)]
const fn clip8(v: i32) -> u8 {
    if v & !YUV_MASK2 == 0 {
        (v >> YUV_FIX2) as u8
    } else if v < 0 {
        0
    } else {
        255
    }
}

#[inline(always)]
const fn yuv_to_rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let y = mult_hi(y, 19077);
    [
        clip8(y + mult_hi(v, 26149) - 14234),
        clip8(y - mult_hi(u, 6419) - mult_hi(v, 13320) + 8708),
        clip8(y + mult_hi(u, 33050) - 17685),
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
pub(super) struct Bgra;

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

impl Format for Bgra {
    const STEP: usize = 4;

    #[inline(always)]
    fn put(y: u8, u: u8, v: u8, dst: &mut [u8]) {
        let [r, g, b] = yuv_to_rgb(y, u, v);
        dst[..4].copy_from_slice(&[b, g, r, 255]);
    }
}

/// U and V stashed into 32 bits, 16 bits each.
#[inline(always)]
fn load_uv(u: u8, v: u8) -> u32 {
    u32::from(u) | (u32::from(v) << 16)
}

#[inline(always)]
fn put_uv<F: Format>(y: u8, uv: u32, dst: &mut [u8]) {
    F::put(y, uv as u8, (uv >> 16) as u8, dst);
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
    let top_uv = uv.top_u.iter().zip(uv.top_v);
    let cur_uv = uv.cur_u.iter().zip(uv.cur_v);
    match bottom {
        Some(bottom) => {
            upsample_line::<F>(top, top_uv.clone(), cur_uv.clone(), len);
            upsample_line::<F>(bottom, cur_uv, top_uv, len);
        }
        None => upsample_line::<F>(top, top_uv, cur_uv, len),
    }
}

/// Makes one row of pixels from the chroma row `near` it and the one on its
/// `far` side. libwebp's loop makes both rows of a pair at once; the formulas
/// are symmetric, so each row can be made alone.
#[inline(always)]
fn upsample_line<'a, F: Format>(
    row: RowPair<'_>,
    near: impl Iterator<Item = (&'a u8, &'a u8)>,
    far: impl Iterator<Item = (&'a u8, &'a u8)>,
    len: usize,
) {
    let mut chroma = near
        .zip(far)
        .map(|((&nu, &nv), (&fu, &fv))| (load_uv(nu, nv), load_uv(fu, fv)));
    let Some((mut left_near, mut left_far)) = chroma.next() else {
        return;
    };
    let Some((&first_y, y)) = row.y[..len].split_first() else {
        return;
    };
    let (first_dst, dst) = row.dst[..len * F::STEP].split_at_mut(F::STEP);
    put_uv::<F>(
        first_y,
        (3 * left_near + left_far + 0x0002_0002) >> 2,
        first_dst,
    );

    let mut y = y.chunks_exact(2);
    let mut dst = dst.chunks_exact_mut(2 * F::STEP);
    for ((y, dst), (near, far)) in (&mut y).zip(&mut dst).zip(chroma) {
        // Invariant values of the first and second diagonals.
        let avg = left_near + near + left_far + far + 0x0008_0008;
        let diag_12 = (avg + 2 * (near + left_far)) >> 3;
        let diag_03 = (avg + 2 * (left_near + far)) >> 3;
        let (dst0, dst1) = dst.split_at_mut(F::STEP);
        put_uv::<F>(y[0], (diag_12 + left_near) >> 1, dst0);
        put_uv::<F>(y[1], (diag_03 + near) >> 1, dst1);
        left_near = near;
        left_far = far;
    }

    if let &[last_y] = y.remainder() {
        put_uv::<F>(
            last_y,
            (3 * left_near + left_far + 0x0002_0002) >> 2,
            dst.into_remainder(),
        );
    }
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
