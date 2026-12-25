// Ported from libwebp 1.6.0 (4fa2191): src/dsp/enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the clipping table is
// computed instead of looked up; pointers became slices; the quantisation of
// two blocks counts their levels; coefficients are quantised in the order of the
// block, without a threshold and without branches; the bounds of the scores of the
// 4x4 modes (`bound_modes`) come from src/enc/vp8/quant.rs.

//! The portable kernels of the lossy encoder.

use std::{array, hint::select_unpredictable};

use super::*;

pub(super) mod lanes;

#[inline(always)]
fn clip_8b(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Counts the coefficients of the transformed difference of two blocks in their bins.
#[inline(always)]
fn count_bins(reference: &[u8], pred: &[u8], distribution: &mut [i32; MAX_COEFF_THRESH + 1]) {
    let mut out = [0i16; 16];
    ftransform(reference, pred, &mut out);
    // Convert coefficients to bin.
    for &c in &out {
        let v = (i32::from(c).abs() >> 3) as usize;
        distribution[v.min(MAX_COEFF_THRESH)] += 1;
    }
}

/// Histogram of the transformed difference of two sets of blocks.
pub(super) fn collect_histogram(
    reference: &[u8],
    pred: &[u8],
    start_block: usize,
    end_block: usize,
) -> Vp8Histogram {
    let mut distribution = [0i32; MAX_COEFF_THRESH + 1];
    for &scan in &DSP_SCAN[start_block..end_block] {
        count_bins(&reference[scan..], &pred[scan..], &mut distribution);
    }
    set_histogram_data(&distribution)
}

/// The bytes from the first sample to the last of a block of `width` by `height`.
///
/// The kernels cut their slices to this length, which is a constant to the compiler.
/// It then has no positions to check in the loops over the block.
const fn block_len(width: usize, height: usize) -> usize {
    (height - 1) * BPS + width
}

//------------------------------------------------------------------------------
// Transforms (Paragraph 14.4)

#[inline(always)]
fn mul1(a: i32) -> i32 {
    ((a * 20091) >> 16) + a
}

#[inline(always)]
fn mul2(a: i32) -> i32 {
    (a * 35468) >> 16
}

#[inline(always)]
fn itransform_one(reference: &[u8], input: &[i16], dst: &mut [u8]) {
    let input: &[i16; 16] = input[..16].try_into().unwrap_or(&[0; 16]);
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        // vertical pass
        let (in0, in4) = (i32::from(input[i]), i32::from(input[4 + i]));
        let (in8, in12) = (i32::from(input[8 + i]), i32::from(input[12 + i]));
        let a = in0 + in8;
        let b = in0 - in8;
        let c = mul2(in4) - mul1(in12);
        let d = mul1(in4) + mul2(in12);
        tmp[i * 4] = a + d;
        tmp[1 + i * 4] = b + c;
        tmp[2 + i * 4] = b - c;
        tmp[3 + i * 4] = a - d;
    }
    for i in 0..4 {
        // horizontal pass
        let dc = tmp[i] + 4;
        let a = dc + tmp[8 + i];
        let b = dc - tmp[8 + i];
        let c = mul2(tmp[4 + i]) - mul1(tmp[12 + i]);
        let d = mul1(tmp[4 + i]) + mul2(tmp[12 + i]);
        let r = &reference[i * BPS..][..4];
        let o = &mut dst[i * BPS..][..4];
        o[0] = clip_8b(i32::from(r[0]) + ((a + d) >> 3));
        o[1] = clip_8b(i32::from(r[1]) + ((b + c) >> 3));
        o[2] = clip_8b(i32::from(r[2]) + ((b - c) >> 3));
        o[3] = clip_8b(i32::from(r[3]) + ((a - d) >> 3));
    }
}

pub(super) fn itransform(reference: &[u8], input: &[i16], dst: &mut [u8], do_two: bool) {
    itransform_one(reference, input, dst);
    if do_two {
        itransform_one(&reference[4..], &input[16..], &mut dst[4..]);
    }
}

pub(super) fn ftransform(src: &[u8], reference: &[u8], out: &mut [i16]) {
    let src = &src[..block_len(4, 4)];
    let reference = &reference[..block_len(4, 4)];
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let s = &src[i * BPS..][..4];
        let r = &reference[i * BPS..][..4];
        let d0 = i32::from(s[0]) - i32::from(r[0]); // 9bit dynamic range ([-255,255])
        let d1 = i32::from(s[1]) - i32::from(r[1]);
        let d2 = i32::from(s[2]) - i32::from(r[2]);
        let d3 = i32::from(s[3]) - i32::from(r[3]);
        let a0 = d0 + d3; // 10b                      [-510,510]
        let a1 = d1 + d2;
        let a2 = d1 - d2;
        let a3 = d0 - d3;
        tmp[i * 4] = (a0 + a1) * 8; // 14b                      [-8160,8160]
        tmp[1 + i * 4] = (a2 * 2217 + a3 * 5352 + 1812) >> 9; // [-7536,7542]
        tmp[2 + i * 4] = (a0 - a1) * 8;
        tmp[3 + i * 4] = (a3 * 2217 - a2 * 5352 + 937) >> 9;
    }
    let out = &mut out[..16];
    for i in 0..4 {
        let a0 = tmp[i] + tmp[12 + i]; // 15b
        let a1 = tmp[4 + i] + tmp[8 + i];
        let a2 = tmp[4 + i] - tmp[8 + i];
        let a3 = tmp[i] - tmp[12 + i];
        out[i] = ((a0 + a1 + 7) >> 4) as i16; // 12b
        out[4 + i] = (((a2 * 2217 + a3 * 5352 + 12000) >> 16) + i32::from(a3 != 0)) as i16;
        out[8 + i] = ((a0 - a1 + 7) >> 4) as i16;
        out[12 + i] = ((a3 * 2217 - a2 * 5352 + 51000) >> 16) as i16;
    }
}

pub(super) fn ftransform2(src: &[u8], reference: &[u8], out: &mut [i16]) {
    ftransform(src, reference, out);
    ftransform(&src[4..], &reference[4..], &mut out[16..]);
}

pub(super) fn ftransform_wht(input: &[i16; 256], out: &mut [i16; 16]) {
    // input is 12b signed
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let at = |k: usize| i32::from(input[i * 64 + k * 16]);
        let a0 = at(0) + at(2); // 13b
        let a1 = at(1) + at(3);
        let a2 = at(1) - at(3);
        let a3 = at(0) - at(2);
        tmp[i * 4] = a0 + a1; // 14b
        tmp[1 + i * 4] = a3 + a2;
        tmp[2 + i * 4] = a3 - a2;
        tmp[3 + i * 4] = a0 - a1;
    }
    for i in 0..4 {
        let a0 = tmp[i] + tmp[8 + i]; // 15b
        let a1 = tmp[4 + i] + tmp[12 + i];
        let a2 = tmp[4 + i] - tmp[12 + i];
        let a3 = tmp[i] - tmp[8 + i];
        out[i] = ((a0 + a1) >> 1) as i16; // 15b
        out[4 + i] = ((a3 + a2) >> 1) as i16;
        out[8 + i] = ((a3 - a2) >> 1) as i16;
        out[12 + i] = ((a0 - a1) >> 1) as i16;
    }
}

//------------------------------------------------------------------------------
// Intra predictions

#[inline(always)]
fn fill(dst: &mut [u8], value: u8, size: usize) {
    let dst = &mut dst[..block_len(size, size)];
    for j in 0..size {
        dst[j * BPS..][..size].fill(value);
    }
}

#[inline(always)]
fn vertical_pred(dst: &mut [u8], top: Option<&[u8]>, size: usize) {
    match top {
        Some(top) => {
            let top = &top[..size];
            let dst = &mut dst[..block_len(size, size)];
            for j in 0..size {
                dst[j * BPS..][..size].copy_from_slice(top);
            }
        }
        None => fill(dst, 127, size),
    }
}

#[inline(always)]
fn horizontal_pred(dst: &mut [u8], left: Option<&[u8]>, size: usize) {
    match left {
        Some(left) => {
            let left = &left[..1 + size];
            let dst = &mut dst[..block_len(size, size)];
            for j in 0..size {
                dst[j * BPS..][..size].fill(left[1 + j]);
            }
        }
        None => fill(dst, 129, size),
    }
}

#[inline(always)]
fn true_motion(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>, size: usize) {
    match (left, top) {
        (Some(left), Some(top)) => {
            let top = &top[..size];
            let left = &left[..1 + size];
            let dst = &mut dst[..block_len(size, size)];
            for y in 0..size {
                let base = i32::from(left[1 + y]) - i32::from(left[0]);
                for (d, &t) in dst[y * BPS..][..size].iter_mut().zip(top) {
                    *d = clip_8b(base + i32::from(t));
                }
            }
        }
        (Some(_), None) => horizontal_pred(dst, left, size),
        // true motion without left samples (hence: with default 129 value)
        // is equivalent to VE prediction where you just copy the top samples.
        // Note that if top samples are not available, the default value is
        // then 129, and not 127 as in the VerticalPred case.
        (None, Some(_)) => vertical_pred(dst, top, size),
        (None, None) => fill(dst, 129, size),
    }
}

#[inline(always)]
fn dc_mode(
    dst: &mut [u8],
    left: Option<&[u8]>,
    top: Option<&[u8]>,
    size: usize,
    round: u32,
    shift: u32,
) {
    let sum = |samples: &[u8]| samples.iter().map(|&v| u32::from(v)).sum::<u32>();
    let left = left.map(|left| sum(&left[1..1 + size]));
    let top = top.map(|top| sum(&top[..size]));
    let dc = match (top, left) {
        (Some(top), Some(left)) => (top + left + round) >> shift,
        (Some(one), None) | (None, Some(one)) => (one + one + round) >> shift,
        (None, None) => 0x80,
    };
    fill(dst, dc as u8, size);
}

pub(super) fn intra_chroma_preds(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>) {
    for plane in 0..2 {
        let dst = &mut dst[8 * plane..];
        let top = top.map(|top| &top[8 * plane..]);
        let left = left.map(|left| &left[16 * plane..]);
        dc_mode(&mut dst[C8DC8..], left, top, 8, 8, 4);
        vertical_pred(&mut dst[C8VE8..], top, 8);
        horizontal_pred(&mut dst[C8HE8..], left, 8);
        true_motion(&mut dst[C8TM8..], left, top, 8);
    }
}

pub(super) fn intra16_preds(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>) {
    dc_mode(&mut dst[I16DC16..], left, top, 16, 16, 5);
    vertical_pred(&mut dst[I16VE16..], top, 16);
    horizontal_pred(&mut dst[I16HE16..], left, 16);
    true_motion(&mut dst[I16TM16..], left, top, 16);
}

//------------------------------------------------------------------------------
// luma 4x4 prediction. `edge[5 + i]` is the original's `top[i]`: the left
// samples are `edge[0..4]` from the bottom up, the top-left one `edge[4]`, the
// top ones `edge[5..9]` and the top-right ones `edge[9..13]`.

const EDGE_LEN: usize = 13;

#[inline(always)]
pub(super) fn avg3(a: i32, b: i32, c: i32) -> u8 {
    ((a + 2 * b + c + 2) >> 2) as u8
}

#[inline(always)]
fn avg2(a: i32, b: i32) -> u8 {
    ((a + b + 1) >> 1) as u8
}

#[inline(always)]
fn put(dst: &mut [u8], at: &[(usize, usize)], value: u8) {
    for &(x, y) in at {
        dst[x + y * BPS] = value;
    }
}

// vertical
fn ve4(dst: &mut [u8], edge: &[u8]) {
    let dst = &mut dst[..block_len(4, 4)];
    let edge = &edge[..EDGE_LEN];
    let mut vals = [0u8; 4];
    for (i, v) in vals.iter_mut().enumerate() {
        *v = avg3(
            i32::from(edge[4 + i]),
            i32::from(edge[5 + i]),
            i32::from(edge[6 + i]),
        );
    }
    for i in 0..4 {
        dst[i * BPS..][..4].copy_from_slice(&vals);
    }
}

// horizontal
pub(super) fn he4(dst: &mut [u8], edge: &[u8]) {
    let dst = &mut dst[..block_len(4, 4)];
    let edge = &edge[..EDGE_LEN];
    let [l, k, j, i, x] = [0, 1, 2, 3, 4].map(|at| i32::from(edge[at]));
    dst[0..][..4].fill(avg3(x, i, j));
    dst[BPS..][..4].fill(avg3(i, j, k));
    dst[2 * BPS..][..4].fill(avg3(j, k, l));
    dst[3 * BPS..][..4].fill(avg3(k, l, l));
}

pub(super) fn dc4(dst: &mut [u8], edge: &[u8]) {
    let dst = &mut dst[..block_len(4, 4)];
    let edge = &edge[..EDGE_LEN];
    let mut dc = 4u32;
    for i in 0..4 {
        dc += u32::from(edge[5 + i]) + u32::from(edge[i]);
    }
    fill(dst, (dc >> 3) as u8, 4);
}

fn tm4(dst: &mut [u8], edge: &[u8]) {
    let dst = &mut dst[..block_len(4, 4)];
    let edge = &edge[..EDGE_LEN];
    for y in 0..4 {
        let base = i32::from(edge[3 - y]) - i32::from(edge[4]);
        for x in 0..4 {
            dst[x + y * BPS] = clip_8b(base + i32::from(edge[5 + x]));
        }
    }
}

fn rd4(dst: &mut [u8], edge: &[u8]) {
    let dst = &mut dst[..block_len(4, 4)];
    let edge = &edge[..EDGE_LEN];
    let x = i32::from(edge[4]);
    let i = i32::from(edge[3]);
    let j = i32::from(edge[2]);
    let k = i32::from(edge[1]);
    let l = i32::from(edge[0]);
    let a = i32::from(edge[5]);
    let b = i32::from(edge[6]);
    let c = i32::from(edge[7]);
    let d = i32::from(edge[8]);
    put(dst, &[(0, 3)], avg3(j, k, l));
    put(dst, &[(0, 2), (1, 3)], avg3(i, j, k));
    put(dst, &[(0, 1), (1, 2), (2, 3)], avg3(x, i, j));
    put(dst, &[(0, 0), (1, 1), (2, 2), (3, 3)], avg3(a, x, i));
    put(dst, &[(1, 0), (2, 1), (3, 2)], avg3(b, a, x));
    put(dst, &[(2, 0), (3, 1)], avg3(c, b, a));
    put(dst, &[(3, 0)], avg3(d, c, b));
}

fn ld4(dst: &mut [u8], edge: &[u8]) {
    let dst = &mut dst[..block_len(4, 4)];
    let edge = &edge[..EDGE_LEN];
    let a = i32::from(edge[5]);
    let b = i32::from(edge[6]);
    let c = i32::from(edge[7]);
    let d = i32::from(edge[8]);
    let e = i32::from(edge[9]);
    let f = i32::from(edge[10]);
    let g = i32::from(edge[11]);
    let h = i32::from(edge[12]);
    put(dst, &[(0, 0)], avg3(a, b, c));
    put(dst, &[(1, 0), (0, 1)], avg3(b, c, d));
    put(dst, &[(2, 0), (1, 1), (0, 2)], avg3(c, d, e));
    put(dst, &[(3, 0), (2, 1), (1, 2), (0, 3)], avg3(d, e, f));
    put(dst, &[(3, 1), (2, 2), (1, 3)], avg3(e, f, g));
    put(dst, &[(3, 2), (2, 3)], avg3(f, g, h));
    put(dst, &[(3, 3)], avg3(g, h, h));
}

fn vr4(dst: &mut [u8], edge: &[u8]) {
    let dst = &mut dst[..block_len(4, 4)];
    let edge = &edge[..EDGE_LEN];
    let x = i32::from(edge[4]);
    let i = i32::from(edge[3]);
    let j = i32::from(edge[2]);
    let k = i32::from(edge[1]);
    let a = i32::from(edge[5]);
    let b = i32::from(edge[6]);
    let c = i32::from(edge[7]);
    let d = i32::from(edge[8]);
    put(dst, &[(0, 0), (1, 2)], avg2(x, a));
    put(dst, &[(1, 0), (2, 2)], avg2(a, b));
    put(dst, &[(2, 0), (3, 2)], avg2(b, c));
    put(dst, &[(3, 0)], avg2(c, d));
    put(dst, &[(0, 3)], avg3(k, j, i));
    put(dst, &[(0, 2)], avg3(j, i, x));
    put(dst, &[(0, 1), (1, 3)], avg3(i, x, a));
    put(dst, &[(1, 1), (2, 3)], avg3(x, a, b));
    put(dst, &[(2, 1), (3, 3)], avg3(a, b, c));
    put(dst, &[(3, 1)], avg3(b, c, d));
}

fn vl4(dst: &mut [u8], edge: &[u8]) {
    let dst = &mut dst[..block_len(4, 4)];
    let edge = &edge[..EDGE_LEN];
    let a = i32::from(edge[5]);
    let b = i32::from(edge[6]);
    let c = i32::from(edge[7]);
    let d = i32::from(edge[8]);
    let e = i32::from(edge[9]);
    let f = i32::from(edge[10]);
    let g = i32::from(edge[11]);
    let h = i32::from(edge[12]);
    put(dst, &[(0, 0)], avg2(a, b));
    put(dst, &[(1, 0), (0, 2)], avg2(b, c));
    put(dst, &[(2, 0), (1, 2)], avg2(c, d));
    put(dst, &[(3, 0), (2, 2)], avg2(d, e));
    put(dst, &[(0, 1)], avg3(a, b, c));
    put(dst, &[(1, 1), (0, 3)], avg3(b, c, d));
    put(dst, &[(2, 1), (1, 3)], avg3(c, d, e));
    put(dst, &[(3, 1), (2, 3)], avg3(d, e, f));
    put(dst, &[(3, 2)], avg3(e, f, g));
    put(dst, &[(3, 3)], avg3(f, g, h));
}

pub(super) fn hu4(dst: &mut [u8], edge: &[u8]) {
    let dst = &mut dst[..block_len(4, 4)];
    let edge = &edge[..EDGE_LEN];
    let i = i32::from(edge[3]);
    let j = i32::from(edge[2]);
    let k = i32::from(edge[1]);
    let l = i32::from(edge[0]);
    put(dst, &[(0, 0)], avg2(i, j));
    put(dst, &[(2, 0), (0, 1)], avg2(j, k));
    put(dst, &[(2, 1), (0, 2)], avg2(k, l));
    put(dst, &[(1, 0)], avg3(i, j, k));
    put(dst, &[(3, 0), (1, 1)], avg3(j, k, l));
    put(dst, &[(3, 1), (1, 2)], avg3(k, l, l));
    put(
        dst,
        &[(3, 2), (2, 2), (0, 3), (1, 3), (2, 3), (3, 3)],
        l as u8,
    );
}

pub(super) fn hd4(dst: &mut [u8], edge: &[u8]) {
    let dst = &mut dst[..block_len(4, 4)];
    let edge = &edge[..EDGE_LEN];
    let x = i32::from(edge[4]);
    let i = i32::from(edge[3]);
    let j = i32::from(edge[2]);
    let k = i32::from(edge[1]);
    let l = i32::from(edge[0]);
    let a = i32::from(edge[5]);
    let b = i32::from(edge[6]);
    let c = i32::from(edge[7]);
    put(dst, &[(0, 0), (2, 1)], avg2(i, x));
    put(dst, &[(0, 1), (2, 2)], avg2(j, i));
    put(dst, &[(0, 2), (2, 3)], avg2(k, j));
    put(dst, &[(0, 3)], avg2(l, k));
    put(dst, &[(3, 0)], avg3(a, b, c));
    put(dst, &[(2, 0)], avg3(x, a, b));
    put(dst, &[(1, 0), (3, 1)], avg3(i, x, a));
    put(dst, &[(1, 1), (3, 2)], avg3(j, i, x));
    put(dst, &[(1, 2), (3, 3)], avg3(k, j, i));
    put(dst, &[(1, 3)], avg3(l, k, j));
}

pub(super) fn intra4_preds(dst: &mut [u8], edge: &[u8]) {
    dc4(&mut dst[I4DC4..], edge);
    tm4(&mut dst[I4TM4..], edge);
    ve4(&mut dst[I4VE4..], edge);
    he4(&mut dst[I4HE4..], edge);
    rd4(&mut dst[I4RD4..], edge);
    vr4(&mut dst[I4VR4..], edge);
    ld4(&mut dst[I4LD4..], edge);
    vl4(&mut dst[I4VL4..], edge);
    hd4(&mut dst[I4HD4..], edge);
    hu4(&mut dst[I4HU4..], edge);
}

//------------------------------------------------------------------------------
// Metric

#[inline(always)]
fn get_sse(a: &[u8], b: &[u8], w: usize, h: usize) -> i32 {
    let (a, b) = (&a[..block_len(w, h)], &b[..block_len(w, h)]);
    let mut count = 0;
    for y in 0..h {
        for (&a, &b) in a[y * BPS..][..w].iter().zip(&b[y * BPS..][..w]) {
            let diff = i32::from(a) - i32::from(b);
            count += diff * diff;
        }
    }
    count
}

pub(super) fn sse16x16(a: &[u8], b: &[u8]) -> i32 {
    get_sse(a, b, 16, 16)
}

pub(super) fn sse16x8(a: &[u8], b: &[u8]) -> i32 {
    get_sse(a, b, 16, 8)
}

pub(super) fn sse8x8(a: &[u8], b: &[u8]) -> i32 {
    get_sse(a, b, 8, 8)
}

pub(super) fn sse4x4(a: &[u8], b: &[u8]) -> i32 {
    // The rows are too short to work on one by one.
    let block = |samples: &[u8]| -> [u8; 16] {
        let samples: &[u8; block_len(4, 4)] = samples[..block_len(4, 4)].try_into().unwrap();
        array::from_fn(|n| samples[n / 4 * BPS + n % 4])
    };
    let (a, b) = (block(a), block(b));
    let mut count = 0;
    for n in 0..16 {
        let diff = i32::from(a[n]) - i32::from(b[n]);
        count += diff * diff;
    }
    count
}

pub(super) fn mean16x4(reference: &[u8], dc: &mut [u32; 4]) {
    let reference = &reference[..block_len(16, 4)];
    for (k, dc) in dc.iter_mut().enumerate() {
        let mut avg = 0;
        for y in 0..4 {
            for x in 0..4 {
                avg += u32::from(reference[k * 4 + x + y * BPS]);
            }
        }
        *dc = avg;
    }
}

//------------------------------------------------------------------------------
// Texture distortion
//
// We try to match the spectral content (weighted) between source and
// reconstructed samples.

// Hadamard transform
// Returns the weighted sum of the absolute value of transformed coefficients.
// w[] contains a row-major 4 by 4 symmetric matrix.
#[inline(always)]
fn ttransform(input: &[u8], w: &[u16; 16]) -> i32 {
    let mut sum = 0;
    let mut tmp = [0i32; 16];
    // horizontal pass
    for i in 0..4 {
        let s = &input[i * BPS..][..4];
        let [s0, s1, s2, s3] = [s[0], s[1], s[2], s[3]].map(i32::from);
        let a0 = s0 + s2;
        let a1 = s1 + s3;
        let a2 = s1 - s3;
        let a3 = s0 - s2;
        tmp[i * 4] = a0 + a1;
        tmp[1 + i * 4] = a3 + a2;
        tmp[2 + i * 4] = a3 - a2;
        tmp[3 + i * 4] = a0 - a1;
    }
    // vertical pass
    for i in 0..4 {
        let a0 = tmp[i] + tmp[8 + i];
        let a1 = tmp[4 + i] + tmp[12 + i];
        let a2 = tmp[4 + i] - tmp[12 + i];
        let a3 = tmp[i] - tmp[8 + i];
        sum += i32::from(w[i]) * (a0 + a1).abs();
        sum += i32::from(w[4 + i]) * (a3 + a2).abs();
        sum += i32::from(w[8 + i]) * (a3 - a2).abs();
        sum += i32::from(w[12 + i]) * (a0 - a1).abs();
    }
    sum
}

pub(super) fn disto4x4(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    let sum1 = ttransform(a, w);
    let sum2 = ttransform(b, w);
    (sum2 - sum1).abs() >> 5
}

pub(super) fn disto16x16(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    let mut d = 0;
    for y in (0..16 * BPS).step_by(4 * BPS) {
        for x in (0..16).step_by(4) {
            d += disto4x4(&a[x + y..], &b[x + y..], w);
        }
    }
    d
}

//------------------------------------------------------------------------------
// Quantization

/// Quantises a block and returns the number of levels that are not zero.
///
/// Has no branch on a coefficient: the compiler can then work on several at once, and
/// without vectors a CPU has nothing to guess wrong.
///
/// The original looks at `zthresh` first. That is the largest value whose level is 0, so
/// the result is the same without it.
#[inline(always)]
fn quantize(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> u8 {
    let mut levels = [0i16; 16];
    for j in 0..16 {
        let sign = input[j] >> 15;
        let coeff = u32::from(input[j].unsigned_abs()) + u32::from(mtx.sharpen[j]);
        let level = quantdiv(coeff, mtx.iq[j].into(), mtx.bias[j]).min(MAX_LEVEL) as i16;
        levels[j] = (level ^ sign) - sign;
        input[j] = levels[j].wrapping_mul(mtx.q[j] as i16);
    }
    for (out, j) in out.iter_mut().zip(ZIGZAG) {
        *out = levels[usize::from(j) % 16];
    }
    levels.iter().map(|&level| u8::from(level != 0)).sum()
}

pub(super) fn quantize_block(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    quantize(input, out, mtx) != 0
}

pub(super) fn quantize2_blocks(
    input: &mut [i16; 32],
    out: &mut [i16; 32],
    mtx: &Vp8Matrix,
) -> [u8; 2] {
    let mut counts = [0; 2];
    let blocks = input.as_chunks_mut().0.iter_mut();
    for (count, (input, out)) in counts.iter_mut().zip(blocks.zip(out.as_chunks_mut().0)) {
        *count = quantize(input, out, mtx);
    }
    counts
}

//------------------------------------------------------------------------------
// All predictions of a 4x4 block

pub(super) fn transform_modes(src: &[u8], preds: &[u8], out: &mut I4Coeffs) {
    // The source next to itself, as two predictions are next to each other.
    let mut twice = [0; 3 * BPS + 8];
    for (src, twice) in src.chunks(BPS).zip(twice.chunks_mut(BPS)) {
        twice[..4].copy_from_slice(&src[..4]);
        twice[4..8].copy_from_slice(&src[..4]);
    }
    for (out, pair) in out.as_chunks_mut::<2>().0.iter_mut().zip(I4_PAIRS) {
        ftransform2(&twice, &preds[pair..], out.as_flattened_mut());
    }
}

pub(super) fn quantize_modes(
    coeffs: &mut I4Coeffs,
    levels: &mut I4Coeffs,
    mtx: &Vp8Matrix,
) -> [u8; NUM_BMODES] {
    let mut counts = [0; NUM_BMODES];
    for ((coeffs, levels), count) in coeffs.iter_mut().zip(levels).zip(&mut counts) {
        *count = quantize(coeffs, levels, mtx);
    }
    counts
}

pub(super) fn score_modes(
    src: &[u8],
    preds: &[u8],
    coeffs: &I4Coeffs,
    weights: Option<&[u16; 16]>,
    out: &mut I4Scores,
) {
    for (n, coeffs) in coeffs.as_chunks::<2>().0.iter().enumerate() {
        let mut dst = [0; 3 * BPS + 8];
        itransform(&preds[I4_PAIRS[n]..], coeffs.as_flattened(), &mut dst, true);
        for (mode, dst) in [(2 * n, &dst[..]), (2 * n + 1, &dst[4..])] {
            out.sse[mode] = sse4x4(src, dst);
            out.disto[mode] = weights.map_or(0, |w| disto4x4(src, dst, w));
            for (row, dst) in out.samples[mode].iter_mut().zip(dst.chunks(BPS)) {
                row.copy_from_slice(&dst[..4]);
            }
        }
    }
}

/// Has no branch on a mode, so that the compiler can work on several at once. It is
/// inlined into the versions for the instruction sets where that takes more than the
/// ones that every CPU has.
#[inline(always)]
pub(super) fn bound_modes(
    nonzero: &[u8; NUM_BMODES],
    levels: &I4Coeffs,
    scores: &I4Scores,
    prices: &I4Prices,
    out: &mut I4Bounds,
) -> usize {
    // The scores fit: the errors are at most 16 * 255^2, the spectral ones a
    // fraction of that, and lambda is below 600.
    let (lambda, tlambda, modes) = (prices.lambda, prices.tlambda, prices.modes);
    let has_dc: [i32; NUM_BMODES] = array::from_fn(|m| (levels[m][0] != 0).into());
    for (rate, &nonzero) in out.min_rates.iter_mut().zip(nonzero) {
        *rate = match prices.min_costs.get(usize::from(nonzero)) {
            Some(&cost) => cost.into(),
            None => 0,
        };
    }
    let nonzero = nonzero.map(i32::from);
    let mut guesses = [0; NUM_BMODES];
    for mode in 0..NUM_BMODES {
        // Add flatness penalty, to avoid flat area to be mispredicted
        // by a complex mode.
        let is_flat = nonzero[mode] - has_dc[mode] <= FLATNESS_LIMIT_I4 as i32;
        let is_complex = i32::from(mode > 0);
        out.penalties[mode] = i32::from(is_flat) * is_complex * FLATNESS_PENALTY as i32;
        let rate = i32::from(prices.mode_costs[mode]) + out.penalties[mode] + out.min_rates[mode];
        out.spectral[mode] = (tlambda * scores.disto[mode] + 128) >> 8;
        let distortion = scores.sse[mode] + out.spectral[mode];
        out.least[mode] = rate * lambda + distortion * RD_DISTO_MULT as i32;
        let guess = out.least[mode] + I4_LEVEL_GUESS * nonzero[mode] * lambda;
        let is_out = modes & (1 << mode) == 0;
        guesses[mode] = select_unpredictable(is_out, i32::MAX, guess);
    }
    // Which mode is ahead cannot be predicted, so there is no branch on it.
    let mut first = 0;
    let mut lowest = guesses[0];
    for (mode, &guess) in guesses.iter().enumerate().skip(1) {
        let lower = guess < lowest;
        first = select_unpredictable(lower, mode, first);
        lowest = select_unpredictable(lower, guess, lowest);
    }
    first
}

pub(super) fn sse_modes(src: &[u8], preds: &[u8]) -> [i32; NUM_BMODES] {
    let mut sse = [0; NUM_BMODES];
    for (sse, pair) in sse.as_chunks_mut::<2>().0.iter_mut().zip(I4_PAIRS) {
        *sse = [sse4x4(src, &preds[pair..]), sse4x4(src, &preds[pair + 4..])];
    }
    sse
}
