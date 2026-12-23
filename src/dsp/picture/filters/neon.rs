// Ported from libwebp 1.6.0 (4fa2191): src/dsp/filters_neon.c
//
// Copyright 2017 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices; rows are restored
// in place. The gradient's inverse stays scalar, as in the original, where the
// vector version is slower.

use std::arch::aarch64::*;

use super::{
    FilterKernels,
    portable::{self, filter_plane, gradient_predictor},
};
use crate::dsp::picture::neon::*;

/// Only for CPUs with NEON: `select` hands this out after checking.
pub(super) static KERNELS: FilterKernels = FilterKernels {
    // SAFETY: (all three) this table is private to `filters` and only returned
    // when the CPU has NEON, the one feature these functions need.
    horizontal: |data, width, height, stride, out| {
        filter_plane(
            data,
            width,
            height,
            stride,
            out,
            |src, pred, dst| unsafe { predict_line(src, pred, dst) },
            // SAFETY: as above.
            |row, _, out| unsafe { predict_line(&row[1..], &row[..row.len() - 1], &mut out[1..]) },
        );
    },
    // SAFETY: as above.
    vertical: |data, width, height, stride, out| {
        filter_plane(
            data,
            width,
            height,
            stride,
            out,
            |src, pred, dst| unsafe { predict_line(src, pred, dst) },
            // SAFETY: as above.
            |row, prev, out| unsafe { predict_line(row, prev, out) },
        );
    },
    // SAFETY: as above.
    gradient: |data, width, height, stride, out| {
        filter_plane(
            data,
            width,
            height,
            stride,
            out,
            |src, pred, dst| unsafe { predict_line(src, pred, dst) },
            // SAFETY: as above.
            |row, prev, out| unsafe { gradient_predict_direct(row, prev, out) },
        );
    },
    // SAFETY: as above.
    horizontal_unfilter: |prev, row| unsafe { horizontal_unfilter(prev, row) },
    // SAFETY: as above.
    vertical_unfilter: |prev, row| unsafe { vertical_unfilter(prev, row) },
    gradient_unfilter: portable::gradient_unfilter,
};

#[target_feature(enable = "neon")]
fn predict_line(src: &[u8], pred: &[u8], dst: &mut [u8]) {
    let length = dst.len();
    let mut i = 0;
    while i + 16 <= length {
        let a = load_u8x16(src, i);
        let b = load_u8x16(pred, i);
        store_u8x16(dst, i, vsubq_u8(a, b));
        i += 16;
    }
    portable::predict_line(&src[i..], &pred[i..], &mut dst[i..]);
}

#[target_feature(enable = "neon")]
fn gradient_predict_direct(row: &[u8], top: &[u8], out: &mut [u8]) {
    let width = out.len();
    let mut i = 1;
    while i + 8 <= width {
        let a = load_u8x8(row, i - 1);
        let b = load_u8x8(top, i);
        let c = vreinterpretq_s16_u16(vaddl_u8(a, b));
        let d = vreinterpretq_s16_u16(vmovl_u8(load_u8x8(top, i - 1)));
        let e = vqmovun_s16(vsubq_s16(c, d));
        store_u8x8(out, i, vsub_u8(load_u8x8(row, i), e));
        i += 8;
    }
    while i < width {
        let pred = gradient_predictor(row[i - 1], top[i], top[i - 1]);
        out[i] = row[i].wrapping_sub(pred);
        i += 1;
    }
}

#[target_feature(enable = "neon")]
fn horizontal_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let zero = vdupq_n_u8(0);
    row[0] = row[0].wrapping_add(prev.map_or(0, |prev| prev[0]));
    let mut last = vsetq_lane_u8::<0>(row[0], zero);
    let mut i = 1;
    while i + 16 <= row.len() {
        // The running sum of the bytes, by adding ever longer shifts.
        let a = vaddq_u8(load_u8x16(row, i), last);
        let a = vaddq_u8(a, vextq_u8::<15>(zero, a));
        let a = vaddq_u8(a, vextq_u8::<14>(zero, a));
        let a = vaddq_u8(a, vextq_u8::<12>(zero, a));
        let a = vaddq_u8(a, vextq_u8::<8>(zero, a));
        store_u8x16(row, i, a);
        last = vextq_u8::<15>(a, zero);
        i += 16;
    }
    while i < row.len() {
        row[i] = row[i].wrapping_add(row[i - 1]);
        i += 1;
    }
}

#[target_feature(enable = "neon")]
fn vertical_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let Some(prev) = prev else {
        return horizontal_unfilter(None, row);
    };
    let mut i = 0;
    while i + 16 <= row.len() {
        let sum = vaddq_u8(load_u8x16(row, i), load_u8x16(prev, i));
        store_u8x16(row, i, sum);
        i += 16;
    }
    portable::vertical_unfilter(Some(&prev[i..]), &mut row[i..]);
}
