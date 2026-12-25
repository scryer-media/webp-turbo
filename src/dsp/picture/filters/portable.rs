// Ported from libwebp 1.6.0 (4fa2191): src/dsp/filters.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices; rows are restored
// in place.

use std::ops::Range;

use super::FilterKernels;

pub(super) static KERNELS: FilterKernels = FilterKernels {
    horizontal,
    vertical,
    gradient,
    horizontal_unfilter,
    vertical_unfilter,
    gradient_unfilter,
};

/// `src - pred` for each byte of `dst`.
#[inline]
pub(super) fn predict_line(src: &[u8], pred: &[u8], dst: &mut [u8]) {
    for ((&src, &pred), dst) in src.iter().zip(pred).zip(dst) {
        *dst = src.wrapping_sub(pred);
    }
}

/// Predicts `left + top - top_left`, clipped to a byte.
#[inline]
pub(crate) fn gradient_predictor(left: u8, top: u8, top_left: u8) -> u8 {
    let gradient = i32::from(left) + i32::from(top) - i32::from(top_left);
    gradient.clamp(0, 255) as u8
}

/// The errors of a row from its second sample on, against the gradient.
#[inline]
pub(super) fn gradient_predict_direct(row: &[u8], top: &[u8], out: &mut [u8]) {
    let samples = row.windows(2).zip(top.windows(2)).zip(&mut out[1..]);
    for ((row, top), out) in samples {
        *out = row[1].wrapping_sub(gradient_predictor(row[0], top[1], top[0]));
    }
}

/// Filters a plane, with `predict_line` for the rows and samples the filters
/// share and `inner` for the rest of each row after the first, given the row
/// and the one above. The first sample is stored as it is, and the rest of
/// the first row is predicted from the left.
#[inline]
pub(super) fn filter_plane(
    data: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    out: &mut [u8],
    predict_line: impl Fn(&[u8], &[u8], &mut [u8]),
    inner: impl Fn(&[u8], &[u8], &mut [u8]),
) {
    let mut prev: Option<&[u8]> = None;
    for (row, out) in data.chunks(stride).zip(out.chunks_mut(stride)).take(height) {
        let (row, out) = (&row[..width], &mut out[..width]);
        match prev {
            None => {
                out[0] = row[0];
                predict_line(&row[1..], &row[..width - 1], &mut out[1..]);
            }
            Some(prev) => {
                out[0] = row[0].wrapping_sub(prev[0]);
                inner(row, prev, out);
            }
        }
        prev = Some(row);
    }
}

fn horizontal(data: &[u8], width: usize, height: usize, stride: usize, out: &mut [u8]) {
    filter_plane(
        data,
        width,
        height,
        stride,
        out,
        predict_line,
        |row, _, out| predict_line(&row[1..], row, &mut out[1..]),
    );
}

fn vertical(data: &[u8], width: usize, height: usize, stride: usize, out: &mut [u8]) {
    filter_plane(data, width, height, stride, out, predict_line, predict_line);
}

fn gradient(data: &[u8], width: usize, height: usize, stride: usize, out: &mut [u8]) {
    filter_plane(
        data,
        width,
        height,
        stride,
        out,
        predict_line,
        gradient_predict_direct,
    );
}

pub(super) fn horizontal_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let mut pred = prev.map_or(0, |prev| prev[0]);
    for x in row {
        *x = x.wrapping_add(pred);
        pred = *x;
    }
}

pub(super) fn vertical_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let Some(prev) = prev else {
        return horizontal_unfilter(None, row);
    };
    for (x, &prev) in row.iter_mut().zip(prev) {
        *x = x.wrapping_add(prev);
    }
}

pub(super) fn gradient_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let Some(prev) = prev else {
        return horizontal_unfilter(None, row);
    };
    row[0] = row[0].wrapping_add(prev[0]);
    gradient_unfilter_from(prev, row, 1..row.len());
}

/// Restores the samples in `range`, which does not start with the first one,
/// after those before it.
#[inline]
pub(super) fn gradient_unfilter_from(prev: &[u8], row: &mut [u8], range: Range<usize>) {
    let mut left = row[range.start - 1];
    let mut top_left = prev[range.start - 1];
    for (x, &top) in row[range.clone()].iter_mut().zip(&prev[range]) {
        *x = x.wrapping_add(gradient_predictor(left, top, top_left));
        left = *x;
        top_left = top;
    }
}
