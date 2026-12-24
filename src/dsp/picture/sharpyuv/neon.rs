// Ported from libwebp 1.6.0 (4fa2191): sharpyuv/sharpyuv_neon.c
//
// Copyright 2022 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices.

use std::arch::aarch64::*;

use super::{SharpYuvKernels, portable};
use crate::dsp::picture::neon::*;

/// Only for CPUs with NEON: `select` hands this out after checking.
pub(super) static KERNELS: SharpYuvKernels = SharpYuvKernels {
    // SAFETY: (all three) this table is private to `sharpyuv` and only
    // returned when the CPU has NEON, the one feature these functions need.
    update_y: |reference, src, dst, bit_depth| unsafe { update_y(reference, src, dst, bit_depth) },
    // SAFETY: as above.
    update_rgb: |reference, src, dst| unsafe { update_rgb(reference, src, dst) },
    // SAFETY: as above.
    filter_row: |a, b, best_y, out, bit_depth| unsafe {
        if bit_depth <= 10 {
            filter_row_16(a, b, best_y, out, bit_depth);
        } else {
            filter_row_32(a, b, best_y, out, bit_depth);
        }
    },
    gray: portable::gray,
    average: portable::average,
    subtract_gray: portable::subtract_gray,
    interpolate: portable::interpolate,
    import_bytes: portable::import_bytes,
    luma_bytes: portable::luma_bytes,
    chroma_bytes: portable::chroma_bytes,
};

#[target_feature(enable = "neon")]
fn update_y(reference: &[u16], src: &[u16], dst: &mut [u16], bit_depth: u32) -> u64 {
    let len = dst.len();
    let zero = vdupq_n_s16(0);
    let max = vdupq_n_s16(((1 << bit_depth) - 1) as i16);
    let mut sum = vdupq_n_u64(0);
    let mut i = 0;
    while i + 8 <= len {
        let a = load_u16x8_as_s16(reference, i);
        let b = load_u16x8_as_s16(src, i);
        let c = load_u16x8_as_s16(dst, i);
        let d = vsubq_s16(a, b); // The difference.
        let f = vaddq_s16(c, d); // The new value.
        let h = vmaxq_s16(vminq_s16(f, max), zero);
        store_u16x8(dst, i, vreinterpretq_u16_s16(h));
        let abs = vreinterpretq_u16_s16(vabsq_s16(d));
        sum = vpadalq_u32(sum, vpaddlq_u16(abs));
        i += 8;
    }
    let diff = vgetq_lane_u64::<0>(sum) + vgetq_lane_u64::<1>(sum);
    diff + portable::update_y(&reference[i..], &src[i..], &mut dst[i..], bit_depth)
}

#[target_feature(enable = "neon")]
fn update_rgb(reference: &[i16], src: &[i16], dst: &mut [i16]) {
    let len = dst.len();
    let mut i = 0;
    while i + 8 <= len {
        let d = vsubq_s16(load_s16x8(reference, i), load_s16x8(src, i));
        let e = vaddq_s16(load_s16x8(dst, i), d);
        store_s16x8(dst, i, e);
        i += 8;
    }
    portable::update_rgb(&reference[i..], &src[i..], &mut dst[i..]);
}

#[target_feature(enable = "neon")]
fn filter_row_16(a: &[i16], b: &[i16], best_y: &[u16], out: &mut [u16], bit_depth: u32) {
    let len = out.len() / 2;
    let max = vdupq_n_s16(((1 << bit_depth) - 1) as i16);
    let zero = vdupq_n_s16(0);
    let mut i = 0;
    while i + 8 <= len {
        let a0 = load_s16x8(a, i);
        let a1 = load_s16x8(a, i + 1);
        let b0 = load_s16x8(b, i);
        let b1 = load_s16x8(b, i + 1);
        let a0b1 = vaddq_s16(a0, b1);
        let a1b0 = vaddq_s16(a1, b0);
        let a0a1b0b1 = vaddq_s16(a0b1, a1b0);
        let a0b1_2 = vaddq_s16(a0b1, a0b1);
        let a1b0_2 = vaddq_s16(a1b0, a1b0);
        let c0 = vshrq_n_s16::<3>(vaddq_s16(a0b1_2, a0a1b0b1));
        let c1 = vshrq_n_s16::<3>(vaddq_s16(a1b0_2, a0a1b0b1));
        let e0 = vrhaddq_s16(c1, a0);
        let e1 = vrhaddq_s16(c0, a1);
        let f = vzipq_s16(e0, e1);
        let h0 = vaddq_s16(load_u16x8_as_s16(best_y, 2 * i), f.0);
        let h1 = vaddq_s16(load_u16x8_as_s16(best_y, 2 * i + 8), f.1);
        let i0 = vmaxq_s16(vminq_s16(h0, max), zero);
        let i1 = vmaxq_s16(vminq_s16(h1, max), zero);
        store_u16x8(out, 2 * i, vreinterpretq_u16_s16(i0));
        store_u16x8(out, 2 * i + 8, vreinterpretq_u16_s16(i1));
        i += 8;
    }
    portable::filter_row(
        &a[i..],
        &b[i..],
        &best_y[2 * i..],
        &mut out[2 * i..],
        bit_depth,
    );
}

#[target_feature(enable = "neon")]
fn filter_row_32(a: &[i16], b: &[i16], best_y: &[u16], out: &mut [u16], bit_depth: u32) {
    let len = out.len() / 2;
    let max = vdupq_n_u16(((1 << bit_depth) - 1) as u16);
    let mut i = 0;
    while i + 4 <= len {
        let a0 = load_s16x4(a, i);
        let a1 = load_s16x4(a, i + 1);
        let b0 = load_s16x4(b, i);
        let b1 = load_s16x4(b, i + 1);
        let a0b1 = vaddl_s16(a0, b1);
        let a1b0 = vaddl_s16(a1, b0);
        let a0a1b0b1 = vaddq_s32(a0b1, a1b0);
        let a0b1_2 = vaddq_s32(a0b1, a0b1);
        let a1b0_2 = vaddq_s32(a1b0, a1b0);
        let c0 = vshrq_n_s32::<3>(vaddq_s32(a0b1_2, a0a1b0b1));
        let c1 = vshrq_n_s32::<3>(vaddq_s32(a1b0_2, a0a1b0b1));
        let e0 = vrhaddq_s32(c1, vmovl_s16(a0));
        let e1 = vrhaddq_s32(c0, vmovl_s16(a1));
        let f = vzipq_s32(e0, e1);

        let g = load_u16x8_as_s16(best_y, 2 * i);
        let h0 = vaddw_s16(f.0, vget_low_s16(g));
        let h1 = vaddw_s16(f.1, vget_high_s16(g));
        let i_16 = vcombine_u16(vqmovun_s32(h0), vqmovun_s32(h1));
        store_u16x8(out, 2 * i, vminq_u16(i_16, max));
        i += 4;
    }
    portable::filter_row(
        &a[i..],
        &b[i..],
        &best_y[2 * i..],
        &mut out[2 * i..],
        bit_depth,
    );
}
