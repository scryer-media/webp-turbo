// Ported from libwebp 1.6.0 (4fa2191): src/dsp/rescaler_neon.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices. The products are
// full 64-bit ones, where the original halves the scale to use a doubling
// multiplication and so loses its lowest bit; this makes the output the same
// as the portable version's.

use std::arch::aarch64::*;

use super::{Rescaler, RescalerKernels, portable};
use crate::dsp::picture::neon::*;

/// Only for CPUs with NEON: `select` hands this out after checking.
pub(super) static KERNELS: RescalerKernels = RescalerKernels {
    import_row_expand: portable::import_row_expand,
    import_row_shrink: portable::import_row_shrink,
    // SAFETY: (both) this table is private to `rescaler` and only returned
    // when the CPU has NEON, the one feature these functions need.
    export_row_expand: |wrk, dst| unsafe { export_row_expand(wrk, dst) },
    // SAFETY: as above.
    export_row_shrink: |wrk, dst| unsafe { export_row_shrink(wrk, dst) },
};

/// `(a * scale + 0.5) >> 32`.
#[inline]
#[target_feature(enable = "neon")]
fn mult_fix(a: uint32x4_t, scale: uint32x2_t) -> uint32x4_t {
    let lo = vmull_u32(vget_low_u32(a), scale);
    let hi = vmull_u32(vget_high_u32(a), scale);
    vcombine_u32(vrshrn_n_u64::<32>(lo), vrshrn_n_u64::<32>(hi))
}

/// `(a * scale) >> 32`.
#[inline]
#[target_feature(enable = "neon")]
fn mult_fix_floor(a: uint32x4_t, scale: uint32x2_t) -> uint32x4_t {
    let lo = vmull_u32(vget_low_u32(a), scale);
    let hi = vmull_u32(vget_high_u32(a), scale);
    vcombine_u32(vshrn_n_u64::<32>(lo), vshrn_n_u64::<32>(hi))
}

/// `(a * frow + b * irow + 0.5) >> 32`.
#[inline]
#[target_feature(enable = "neon")]
fn interpolate(frow: uint32x4_t, irow: uint32x4_t, a: uint32x2_t, b: uint32x2_t) -> uint32x4_t {
    let lo = vmull_u32(vget_low_u32(frow), a);
    let hi = vmull_u32(vget_high_u32(frow), a);
    let lo = vmlal_u32(lo, vget_low_u32(irow), b);
    let hi = vmlal_u32(hi, vget_high_u32(irow), b);
    vcombine_u32(vrshrn_n_u64::<32>(lo), vrshrn_n_u64::<32>(hi))
}

#[inline]
#[target_feature(enable = "neon")]
fn narrow(lo: uint32x4_t, hi: uint32x4_t) -> uint8x8_t {
    vqmovn_u16(vcombine_u16(vqmovn_u32(lo), vqmovn_u32(hi)))
}

#[target_feature(enable = "neon")]
fn export_row_expand(wrk: &mut Rescaler, dst: &mut [u8]) {
    let fy_scale = vdup_n_u32(wrk.fy_scale);
    let mut x = 0;
    if wrk.y_accum == 0 {
        while x + 8 <= dst.len() {
            let b0 = mult_fix(load_u32x4(&wrk.frow, x), fy_scale);
            let b1 = mult_fix(load_u32x4(&wrk.frow, x + 4), fy_scale);
            store_u8x8(dst, x, narrow(b0, b1));
            x += 8;
        }
    } else {
        let (a, b) = portable::vertical_weights(wrk);
        let (a, b) = (vdup_n_u32(a), vdup_n_u32(b));
        while x + 8 <= dst.len() {
            let c0 = interpolate(load_u32x4(&wrk.frow, x), load_u32x4(&wrk.irow, x), a, b);
            let c1 = interpolate(
                load_u32x4(&wrk.frow, x + 4),
                load_u32x4(&wrk.irow, x + 4),
                a,
                b,
            );
            let d0 = mult_fix(c0, fy_scale);
            let d1 = mult_fix(c1, fy_scale);
            store_u8x8(dst, x, narrow(d0, d1));
            x += 8;
        }
    }
    portable::export_row_expand_from(wrk, dst, x);
}

#[target_feature(enable = "neon")]
fn export_row_shrink(wrk: &mut Rescaler, dst: &mut [u8]) {
    let yscale = portable::vertical_remainder(wrk);
    let fxy_scale = vdup_n_u32(wrk.fxy_scale);
    let mut x = 0;
    if yscale != 0 {
        let yscale = vdup_n_u32(yscale);
        while x + 8 <= dst.len() {
            let a0 = mult_fix_floor(load_u32x4(&wrk.frow, x), yscale);
            let a1 = mult_fix_floor(load_u32x4(&wrk.frow, x + 4), yscale);
            let b0 = vsubq_u32(load_u32x4(&wrk.irow, x), a0);
            let b1 = vsubq_u32(load_u32x4(&wrk.irow, x + 4), a1);
            let c0 = mult_fix(b0, fxy_scale);
            let c1 = mult_fix(b1, fxy_scale);
            store_u8x8(dst, x, narrow(c0, c1));
            store_u32x4(&mut wrk.irow, x, a0);
            store_u32x4(&mut wrk.irow, x + 4, a1);
            x += 8;
        }
    } else {
        let zero = vdupq_n_u32(0);
        while x + 8 <= dst.len() {
            let a0 = mult_fix(load_u32x4(&wrk.irow, x), fxy_scale);
            let a1 = mult_fix(load_u32x4(&wrk.irow, x + 4), fxy_scale);
            store_u8x8(dst, x, narrow(a0, a1));
            store_u32x4(&mut wrk.irow, x, zero);
            store_u32x4(&mut wrk.irow, x + 4, zero);
            x += 8;
        }
    }
    portable::export_row_shrink_from(wrk, dst, x);
}
