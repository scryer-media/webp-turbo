// Ported from libwebp 1.6.0 (4fa2191): src/dsp/filters_sse2.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices; rows are restored
// in place.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{
    FilterKernels,
    portable::{self, filter_plane, gradient_predictor},
};
use crate::dsp::picture::x86::*;

/// Only for CPUs with SSE2: `select` hands this out after checking.
pub(super) static KERNELS: FilterKernels = FilterKernels {
    // SAFETY: (all six) this table is private to `filters` and only returned
    // when the CPU has SSE2, the one feature these functions need.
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

#[target_feature(enable = "sse2")]
fn predict_line(src: &[u8], pred: &[u8], dst: &mut [u8]) {
    let length = dst.len();
    let mut i = 0;
    while i + 32 <= length {
        let c0 = _mm_sub_epi8(load_u8x16(src, i), load_u8x16(pred, i));
        let c1 = _mm_sub_epi8(load_u8x16(src, i + 16), load_u8x16(pred, i + 16));
        store_u8x16(dst, i, c0);
        store_u8x16(dst, i + 16, c1);
        i += 32;
    }
    portable::predict_line(&src[i..], &pred[i..], &mut dst[i..]);
}

#[target_feature(enable = "sse2")]
fn gradient_predict_direct(row: &[u8], top: &[u8], out: &mut [u8]) {
    let width = out.len();
    let zero = _mm_setzero_si128();
    let mut i = 1;
    while i + 8 <= width {
        let a1 = _mm_unpacklo_epi8(load_u8x8(row, i - 1), zero);
        let b1 = _mm_unpacklo_epi8(load_u8x8(top, i), zero);
        let c1 = _mm_unpacklo_epi8(load_u8x8(top, i - 1), zero);
        let d = load_u8x8(row, i);
        let f = _mm_sub_epi16(_mm_add_epi16(a1, b1), c1);
        let g = _mm_packus_epi16(f, zero);
        store_u8x8(out, i, _mm_sub_epi8(d, g));
        i += 8;
    }
    while i < width {
        let pred = gradient_predictor(row[i - 1], top[i], top[i - 1]);
        out[i] = row[i].wrapping_sub(pred);
        i += 1;
    }
}

#[target_feature(enable = "sse2")]
fn horizontal_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    row[0] = row[0].wrapping_add(prev.map_or(0, |prev| prev[0]));
    let mut last = _mm_cvtsi32_si128(row[0].into());
    let mut i = 1;
    while i + 8 <= row.len() {
        // The running sum of the bytes, by adding ever longer shifts.
        let a = _mm_add_epi8(load_u8x8(row, i), last);
        let a = _mm_add_epi8(a, _mm_slli_si128::<1>(a));
        let a = _mm_add_epi8(a, _mm_slli_si128::<2>(a));
        let a = _mm_add_epi8(a, _mm_slli_si128::<4>(a));
        store_u8x8(row, i, a);
        last = _mm_srli_epi64::<56>(a);
        i += 8;
    }
    while i < row.len() {
        row[i] = row[i].wrapping_add(row[i - 1]);
        i += 1;
    }
}

#[target_feature(enable = "sse2")]
fn vertical_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let Some(prev) = prev else {
        return horizontal_unfilter(None, row);
    };
    let mut i = 0;
    while i + 32 <= row.len() {
        let c0 = _mm_add_epi8(load_u8x16(row, i), load_u8x16(prev, i));
        let c1 = _mm_add_epi8(load_u8x16(row, i + 16), load_u8x16(prev, i + 16));
        store_u8x16(row, i, c0);
        store_u8x16(row, i + 16, c1);
        i += 32;
    }
    portable::vertical_unfilter(Some(&prev[i..]), &mut row[i..]);
}

#[target_feature(enable = "sse2")]
fn gradient_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let Some(prev) = prev else {
        return horizontal_unfilter(None, row);
    };
    row[0] = row[0].wrapping_add(prev[0]); // Predicted from above.
    let zero = _mm_setzero_si128();
    let mut a = _mm_cvtsi32_si128(row[0].into()); // The left sample.
    let mut i = 1;
    while i + 8 <= row.len() {
        let b = _mm_unpacklo_epi8(load_u8x8(prev, i), zero);
        let c = _mm_unpacklo_epi8(load_u8x8(prev, i - 1), zero);
        let d = load_u8x8(row, i); // The errors.
        let e = _mm_sub_epi16(b, c); // The gradient without its left part.
        let mut out = zero;
        let mut mask_hi = _mm_cvtsi32_si128(0xFF);
        for k in 0..8 {
            if k > 0 {
                a = _mm_slli_si128::<1>(a); // Move the left sample along.
                mask_hi = _mm_slli_si128::<1>(mask_hi);
                a = _mm_unpacklo_epi8(a, zero); // Widen it to 16 bits.
            }
            let tmp3 = _mm_add_epi16(a, e); // The prediction a + b - c,
            let tmp4 = _mm_packus_epi16(tmp3, zero); // clipped,
            let tmp5 = _mm_add_epi8(tmp4, d); // plus the error.
            a = _mm_and_si128(tmp5, mask_hi);
            out = _mm_or_si128(out, a);
        }
        a = _mm_srli_si128::<7>(a); // The left sample of the next eight.
        store_u8x8(row, i, out);
        i += 8;
    }
    while i < row.len() {
        let pred = gradient_predictor(row[i - 1], prev[i], prev[i - 1]);
        row[i] = row[i].wrapping_add(pred);
        i += 1;
    }
}
