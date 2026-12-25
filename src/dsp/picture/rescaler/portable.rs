// Ported from libwebp 1.6.0 (4fa2191): src/dsp/rescaler.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices; the channels of a
// pixel are imported together instead of one after the other, and one channel
// that shrinks to half or less by runs of a fixed length.

use super::{ONE, RFIX, ROUNDER, Rescaler, RescalerKernels, frac};

pub(super) static KERNELS: RescalerKernels = RescalerKernels {
    import_row_expand,
    import_row_shrink,
    export_row_expand,
    export_row_shrink,
};

#[inline]
fn mult_fix(x: u32, y: u32) -> u32 {
    ((u64::from(x) * u64::from(y) + ROUNDER) >> RFIX) as u32
}

#[inline]
fn mult_fix_floor(x: u32, y: u32) -> u32 {
    ((u64::from(x) * u64::from(y)) >> RFIX) as u32
}

#[inline]
fn clip(v: u32) -> u8 {
    v.min(255) as u8
}

pub(super) fn import_row_expand(wrk: &mut Rescaler, src: &[u8]) {
    match wrk.num_channels {
        4 => expand_pixels::<4>(wrk, src),
        _ => expand_pixels::<1>(wrk, src),
    }
}

/// [`import_row_expand`] for `N` channels, all of a pixel's at once.
#[inline(always)]
fn expand_pixels<const N: usize>(wrk: &mut Rescaler, src: &[u8]) {
    let mut pixels = src.as_chunks::<N>().0.iter().map(|p| p.map(u32::from));
    let out = &mut wrk.frow.as_chunks_mut::<N>().0[..wrk.dst_width];
    let x_add = wrk.x_add as u32;
    // Simple bilinear interpolation.
    let mut accum = wrk.x_add;
    let mut left = pixels.next().unwrap_or([0; N]);
    let mut right = pixels.next().unwrap_or(left);
    for (x, out) in out.iter_mut().enumerate() {
        if x > 0 {
            accum -= wrk.x_sub;
            if accum < 0 {
                left = right;
                right = pixels.next().unwrap_or(left);
                accum += wrk.x_add;
            }
        }
        for ((out, left), right) in out.iter_mut().zip(left).zip(right) {
            *out = right
                .wrapping_mul(x_add)
                .wrapping_add(left.wrapping_sub(right).wrapping_mul(accum as u32));
        }
    }
}

pub(super) fn import_row_shrink(wrk: &mut Rescaler, src: &[u8]) {
    match wrk.num_channels {
        4 => shrink_pixels::<4>(wrk, src),
        _ if wrk.x_add / 2 >= wrk.x_sub => shrink_samples(wrk, src),
        _ => shrink_pixels::<1>(wrk, src),
    }
}

/// [`import_row_shrink`] for `N` channels, all of a pixel's at once.
#[inline(always)]
fn shrink_pixels<const N: usize>(wrk: &mut Rescaler, src: &[u8]) {
    let mut pixels = src.as_chunks::<N>().0.iter();
    let out = &mut wrk.frow.as_chunks_mut::<N>().0[..wrk.dst_width];
    let (x_add, x_sub, fx_scale) = (wrk.x_add, wrk.x_sub, wrk.fx_scale);
    let mut sum = [0_u32; N];
    let mut accum = 0;
    for out in out {
        let mut base = [0; N];
        accum += x_add;
        while accum > 0 {
            accum -= x_sub;
            base = pixels.next().map_or([0; N], |p| p.map(u32::from));
            for (sum, base) in sum.iter_mut().zip(base) {
                *sum = sum.wrapping_add(base);
            }
        }
        // Emit the next horizontal pixel.
        for ((out, sum), base) in out.iter_mut().zip(&mut sum).zip(base) {
            let frac = base.wrapping_mul(accum.unsigned_abs());
            *out = sum.wrapping_mul(x_sub as u32).wrapping_sub(frac);
            // The fractional start of the next pixel.
            *sum = mult_fix(frac, fx_scale);
        }
    }
}

/// [`import_row_shrink`] for one channel. Every sample of output takes the
/// same number of input or one more, which a loop over that number uses to have
/// a length that branch prediction can learn.
fn shrink_samples(wrk: &mut Rescaler, src: &[u8]) {
    let (x_sub, fx_scale) = (wrk.x_sub, wrk.fx_scale);
    let count = (wrk.x_add / x_sub) as usize;
    let rest = wrk.x_add % x_sub;
    let mut samples = src;
    let mut sum = 0_u32;
    let mut accum = 0;
    for out in &mut wrk.frow {
        let (whole, after) = samples.split_at(count);
        let mut base = 0;
        for &sample in whole {
            base = u32::from(sample);
            sum = sum.wrapping_add(base);
        }
        samples = after;
        accum += rest;
        if accum > 0
            && let Some((&sample, after)) = samples.split_first()
        {
            accum -= x_sub;
            base = u32::from(sample);
            sum = sum.wrapping_add(base);
            samples = after;
        }
        // As above.
        let frac = base.wrapping_mul(accum.unsigned_abs());
        *out = sum.wrapping_mul(x_sub as u32).wrapping_sub(frac);
        sum = mult_fix(frac, fx_scale);
    }
}

/// The weights of `frow` and `irow` in an interpolated row.
pub(super) fn vertical_weights(wrk: &Rescaler) -> (u32, u32) {
    let b = frac(u64::from(wrk.y_accum.unsigned_abs()), wrk.y_sub as u64);
    ((ONE - u64::from(b)) as u32, b)
}

pub(super) fn export_row_expand(wrk: &mut Rescaler, dst: &mut [u8]) {
    export_row_expand_from(wrk, dst, 0);
}

/// Produces the samples from `start` on.
pub(super) fn export_row_expand_from(wrk: &Rescaler, dst: &mut [u8], start: usize) {
    let frow = &wrk.frow[start..];
    let dst = &mut dst[start..];
    if wrk.y_accum == 0 {
        for (dst, &frow) in dst.iter_mut().zip(frow) {
            *dst = clip(mult_fix(frow, wrk.fy_scale));
        }
    } else {
        let (a, b) = vertical_weights(wrk);
        for ((dst, &frow), &irow) in dst.iter_mut().zip(frow).zip(&wrk.irow[start..]) {
            let i = u64::from(a) * u64::from(frow) + u64::from(b) * u64::from(irow);
            let j = ((i + ROUNDER) >> RFIX) as u32;
            *dst = clip(mult_fix(j, wrk.fy_scale));
        }
    }
}

/// How much of the last row belongs to the next row of output.
pub(super) fn vertical_remainder(wrk: &Rescaler) -> u32 {
    wrk.fy_scale.wrapping_mul(wrk.y_accum.unsigned_abs())
}

pub(super) fn export_row_shrink(wrk: &mut Rescaler, dst: &mut [u8]) {
    export_row_shrink_from(wrk, dst, 0);
}

/// Produces the samples from `start` on.
pub(super) fn export_row_shrink_from(wrk: &mut Rescaler, dst: &mut [u8], start: usize) {
    let fxy_scale = wrk.fxy_scale;
    let yscale = vertical_remainder(wrk);
    let irow = &mut wrk.irow[start..];
    let dst = &mut dst[start..];
    if yscale != 0 {
        for ((dst, irow), &frow) in dst.iter_mut().zip(irow).zip(&wrk.frow[start..]) {
            let frac = mult_fix_floor(frow, yscale);
            *dst = clip(mult_fix(irow.wrapping_sub(frac), fxy_scale));
            *irow = frac; // The new fractional start.
        }
    } else {
        for (dst, irow) in dst.iter_mut().zip(irow) {
            *dst = clip(mult_fix(*irow, fxy_scale));
            *irow = 0;
        }
    }
}
