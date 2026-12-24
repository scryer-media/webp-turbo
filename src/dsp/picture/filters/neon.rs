// Ported from libwebp 1.6.0 (4fa2191): src/dsp/filters_neon.c
//
// Copyright 2017 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices; rows are restored
// in place. The gradient's inverse is written new: the original goes through the
// samples one after the other.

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
    // SAFETY: as above.
    gradient_unfilter: |prev, row| unsafe { gradient_unfilter(prev, row) },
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

/// Each byte plus all those before it.
#[inline]
#[target_feature(enable = "neon")]
fn running_sum(a: uint8x16_t) -> uint8x16_t {
    let zero = vdupq_n_u8(0);
    // By adding ever longer shifts.
    let a = vaddq_u8(a, vextq_u8::<15>(zero, a));
    let a = vaddq_u8(a, vextq_u8::<14>(zero, a));
    let a = vaddq_u8(a, vextq_u8::<12>(zero, a));
    vaddq_u8(a, vextq_u8::<8>(zero, a))
}

#[target_feature(enable = "neon")]
fn horizontal_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let zero = vdupq_n_u8(0);
    row[0] = row[0].wrapping_add(prev.map_or(0, |prev| prev[0]));
    let mut last = vsetq_lane_u8::<0>(row[0], zero);
    let mut i = 1;
    while i + 16 <= row.len() {
        let a = running_sum(vaddq_u8(load_u8x16(row, i), last));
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

/// Without clipping, a sample is the one above plus a term that grows by the
/// error of each sample, and is a running sum. Sixteen samples are restored
/// that way, and then the predictions that follow from them are looked at. If
/// none is out of range, there was nothing to clip. Otherwise the first one
/// that is follows from samples that are right, so that it always shows.
#[target_feature(enable = "neon")]
fn gradient_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let Some(prev) = prev else {
        return horizontal_unfilter(None, row);
    };
    row[0] = row[0].wrapping_add(prev[0]);
    // The last sample restored minus the one above it.
    let mut diff = vdupq_n_u8(row[0].wrapping_sub(prev[0]));
    // The last samples restored.
    let mut last = vdupq_n_u8(row[0]);
    let mut i = 1;
    while i + 16 <= row.len() {
        let top = load_u8x16(prev, i);
        let top_left = load_u8x16(prev, i - 1);
        let sum = running_sum(load_u8x16(row, i));
        let a = vaddq_u8(top, vaddq_u8(diff, sum));
        let left = vextq_u8::<15>(last, a);
        let low = vsubl_u8(vget_low_u8(top), vget_low_u8(top_left));
        let low = vaddw_u8(low, vget_low_u8(left));
        let high = vsubl_high_u8(top, top_left);
        let high = vaddw_high_u8(high, left);
        if vmaxvq_u16(vorrq_u16(low, high)) <= 0xff {
            store_u8x16(row, i, a);
            diff = vaddq_u8(diff, vdupq_laneq_u8::<15>(sum));
            last = a;
        } else {
            portable::gradient_unfilter_from(prev, row, i..i + 16);
            diff = vdupq_n_u8(row[i + 15].wrapping_sub(prev[i + 15]));
            last = vdupq_n_u8(row[i + 15]);
        }
        i += 16;
    }
    portable::gradient_unfilter_from(prev, row, i..row.len());
}
