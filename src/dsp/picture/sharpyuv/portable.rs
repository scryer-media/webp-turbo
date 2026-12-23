// Ported from libwebp 1.6.0 (4fa2191): sharpyuv/sharpyuv_dsp.c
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
