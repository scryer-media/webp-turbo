// Ported from libwebp 1.6.0 (4fa2191): src/dsp/rescaler.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices.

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
    let x_stride = wrk.num_channels;
    let x_out_max = wrk.dst_width * x_stride;
    let x_add = wrk.x_add as u32;
    for channel in 0..x_stride {
        let mut x_in = channel;
        let mut x_out = channel;
        // Simple bilinear interpolation.
        let mut accum = wrk.x_add;
        let mut left = u32::from(src[x_in]);
        let mut right = if wrk.src_width > 1 {
            u32::from(src[x_in + x_stride])
        } else {
            left
        };
        x_in += x_stride;
        loop {
            wrk.frow[x_out] = right
                .wrapping_mul(x_add)
                .wrapping_add(left.wrapping_sub(right).wrapping_mul(accum as u32));
            x_out += x_stride;
            if x_out >= x_out_max {
                break;
            }
            accum -= wrk.x_sub;
            if accum < 0 {
                left = right;
                x_in += x_stride;
                right = src[x_in].into();
                accum += wrk.x_add;
            }
        }
    }
}

pub(super) fn import_row_shrink(wrk: &mut Rescaler, src: &[u8]) {
    let x_stride = wrk.num_channels;
    let x_out_max = wrk.dst_width * x_stride;
    let x_sub = wrk.x_sub as u32;
    for channel in 0..x_stride {
        let mut x_in = channel;
        let mut x_out = channel;
        let mut sum = 0_u32;
        let mut accum = 0;
        while x_out < x_out_max {
            let mut base = 0;
            accum += wrk.x_add;
            while accum > 0 {
                accum -= wrk.x_sub;
                base = u32::from(src[x_in]);
                sum = sum.wrapping_add(base);
                x_in += x_stride;
            }
            // Emit the next horizontal pixel.
            let frac = base.wrapping_mul(accum.unsigned_abs());
            wrk.frow[x_out] = sum.wrapping_mul(x_sub).wrapping_sub(frac);
            // The fractional start of the next pixel.
            sum = mult_fix(frac, wrk.fx_scale);
            x_out += x_stride;
        }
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
