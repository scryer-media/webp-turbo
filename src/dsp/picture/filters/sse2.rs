// Ported from libwebp 1.6.0 (4fa2191): src/dsp/filters_sse2.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices; rows are restored
// in place. The gradient's inverse is written new: the original goes through the
// samples one after the other.

use crate::dsp::sse::*;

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

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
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

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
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

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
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

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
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

/// Each byte plus all those before it.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn running_sum(a: __m128i) -> __m128i {
    // By adding ever longer shifts.
    let a = _mm_add_epi8(a, _mm_slli_si128::<1>(a));
    let a = _mm_add_epi8(a, _mm_slli_si128::<2>(a));
    let a = _mm_add_epi8(a, _mm_slli_si128::<4>(a));
    _mm_add_epi8(a, _mm_slli_si128::<8>(a))
}

/// The last byte, in every byte.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn broadcast_last(a: __m128i) -> __m128i {
    let last = _mm_unpackhi_epi8(a, a); // Twice, in the last word.
    let last = _mm_shufflehi_epi16::<0xff>(last);
    _mm_unpackhi_epi64(last, last)
}

/// Restores the samples `i` to `i + 15` under the gradient, if no prediction of
/// theirs is clipped. `diff` has in every byte the sample before them minus the
/// one above it, and the last byte of `last` is that sample. Gives the same two
/// for the samples that follow, or nothing, with `row` untouched, if a
/// prediction is clipped.
///
/// Without clipping, a sample is the one above plus a term that grows by the
/// error of each sample, and is a running sum. The samples are restored that
/// way, and then the predictions that follow from them are looked at. If none
/// is out of range, there was nothing to clip. Otherwise the first one that is
/// follows from samples that are right, so that it always shows.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn try_gradient_16(
    prev: &[u8],
    row: &mut [u8],
    i: usize,
    diff: __m128i,
    last: __m128i,
) -> Option<(__m128i, __m128i)> {
    let zero = _mm_setzero_si128();
    let top = load_u8x16(prev, i);
    let top_left = load_u8x16(prev, i - 1);
    let sum = _mm_add_epi8(diff, running_sum(load_u8x16(row, i)));
    let a = _mm_add_epi8(top, sum);
    let left = _mm_or_si128(_mm_slli_si128::<1>(a), _mm_srli_si128::<15>(last));
    let low = _mm_sub_epi16(
        _mm_add_epi16(_mm_unpacklo_epi8(left, zero), _mm_unpacklo_epi8(top, zero)),
        _mm_unpacklo_epi8(top_left, zero),
    );
    let high = _mm_sub_epi16(
        _mm_add_epi16(_mm_unpackhi_epi8(left, zero), _mm_unpackhi_epi8(top, zero)),
        _mm_unpackhi_epi8(top_left, zero),
    );
    // A prediction below 0 or above 255 has a bit set in its high byte.
    let high_bytes = _mm_srli_epi16::<8>(_mm_or_si128(low, high));
    if _mm_movemask_epi8(_mm_cmpeq_epi8(high_bytes, zero)) != 0xffff {
        return None;
    }
    store_u8x16(row, i, a);
    Some((broadcast_last(sum), a))
}

/// Restores the samples `i` to `i + 15` under the gradient. `i` is not zero.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn restore_gradient_16(prev: &[u8], row: &mut [u8], i: usize) {
    let sample = row[i - 1];
    let diff = _mm_set1_epi8(sample.wrapping_sub(prev[i - 1]) as i8);
    let last = _mm_set1_epi8(sample as i8);
    if try_gradient_16(prev, row, i, diff, last).is_none() {
        portable::gradient_unfilter_from(prev, row, i..i + 16);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn gradient_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let Some(prev) = prev else {
        return horizontal_unfilter(None, row);
    };
    row[0] = row[0].wrapping_add(prev[0]); // Predicted from above.
    // What `try_gradient_16` takes.
    let mut diff = _mm_set1_epi8(row[0].wrapping_sub(prev[0]) as i8);
    let mut last = _mm_set1_epi8(row[0] as i8);
    let mut i = 1;
    while i + 16 <= row.len() {
        if let Some(next) = try_gradient_16(prev, row, i, diff, last) {
            (diff, last) = next;
        } else {
            portable::gradient_unfilter_from(prev, row, i..i + 16);
            let sample = row[i + 15];
            diff = _mm_set1_epi8(sample.wrapping_sub(prev[i + 15]) as i8);
            last = _mm_set1_epi8(sample as i8);
        }
        i += 16;
    }
    portable::gradient_unfilter_from(prev, row, i..row.len());
}
