// Ported from libwebp 1.6.0 (4fa2191): src/dsp/dec.c, src/dsp/dec_clip_tables.c
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the clipping tables are
// computed instead of looked up; pointers became slices with an offset.

//! The decoder kernels that the encoder needs to rebuild what it coded: the
//! inverse Walsh-Hadamard transform and the filters of the inner edges.

// LANE-SEAM: duplicates src/dsp/dec/

use super::BPS;

#[inline(always)]
fn sclip1(v: i32) -> i32 {
    v.clamp(-128, 127)
}

#[inline(always)]
fn sclip2(v: i32) -> i32 {
    v.clamp(-16, 15)
}

#[inline(always)]
fn clip1(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Inverse transform of the DC values, written to every sixteenth coefficient.
pub(crate) fn transform_wht(input: &[i16; 16], out: &mut [i16; 256]) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let at = |k: usize| i32::from(input[k + i]);
        let a0 = at(0) + at(12);
        let a1 = at(4) + at(8);
        let a2 = at(4) - at(8);
        let a3 = at(0) - at(12);
        tmp[i] = a0 + a1;
        tmp[8 + i] = a0 - a1;
        tmp[4 + i] = a3 + a2;
        tmp[12 + i] = a3 - a2;
    }
    for i in 0..4 {
        let dc = tmp[i * 4] + 3; // w/ rounder
        let a0 = dc + tmp[3 + i * 4];
        let a1 = tmp[1 + i * 4] + tmp[2 + i * 4];
        let a2 = tmp[1 + i * 4] - tmp[2 + i * 4];
        let a3 = dc - tmp[3 + i * 4];
        let out = &mut out[i * 64..];
        out[0] = ((a0 + a1) >> 3) as i16;
        out[16] = ((a3 + a2) >> 3) as i16;
        out[32] = ((a0 - a1) >> 3) as i16;
        out[48] = ((a3 - a2) >> 3) as i16;
    }
}

// 4 pixels in, 2 pixels out
#[inline(always)]
fn do_filter2(p: &mut [u8], at: usize, step: usize) {
    let [p1, p0, q0, q1] = [at - 2 * step, at - step, at, at + step].map(|i| i32::from(p[i]));
    let a = 3 * (q0 - p0) + sclip1(p1 - q1); // in [-893,892]
    let a1 = sclip2((a + 4) >> 3); // in [-16,15]
    let a2 = sclip2((a + 3) >> 3);
    p[at - step] = clip1(p0 + a2);
    p[at] = clip1(q0 - a1);
}

// 4 pixels in, 4 pixels out
#[inline(always)]
fn do_filter4(p: &mut [u8], at: usize, step: usize) {
    let [p1, p0, q0, q1] = [at - 2 * step, at - step, at, at + step].map(|i| i32::from(p[i]));
    let a = 3 * (q0 - p0);
    let a1 = sclip2((a + 4) >> 3);
    let a2 = sclip2((a + 3) >> 3);
    let a3 = (a1 + 1) >> 1;
    p[at - 2 * step] = clip1(p1 + a3);
    p[at - step] = clip1(p0 + a2);
    p[at] = clip1(q0 - a1);
    p[at + step] = clip1(q1 - a3);
}

#[inline(always)]
fn hev(p: &[u8], at: usize, step: usize, thresh: i32) -> bool {
    let d = |a: usize, b: usize| i32::from(p[a].abs_diff(p[b]));
    d(at - 2 * step, at - step) > thresh || d(at + step, at) > thresh
}

#[inline(always)]
fn needs_filter(p: &[u8], at: usize, step: usize, t: i32) -> bool {
    let d = |a: usize, b: usize| i32::from(p[a].abs_diff(p[b]));
    4 * d(at - step, at) + d(at - 2 * step, at + step) <= t
}

#[inline(always)]
fn needs_filter2(p: &[u8], at: usize, step: usize, t: i32, it: i32) -> bool {
    let d = |a: usize, b: usize| i32::from(p[a].abs_diff(p[b]));
    needs_filter(p, at, step, t)
        && d(at - 4 * step, at - 3 * step) <= it
        && d(at - 3 * step, at - 2 * step) <= it
        && d(at - 2 * step, at - step) <= it
        && d(at + 3 * step, at + 2 * step) <= it
        && d(at + 2 * step, at + step) <= it
        && d(at + step, at) <= it
}

#[inline(always)]
fn simple_filter16(p: &mut [u8], start: usize, hstride: usize, vstride: usize, thresh: i32) {
    let thresh2 = 2 * thresh + 1;
    for i in 0..16 {
        let at = start + i * vstride;
        if needs_filter(p, at, hstride, thresh2) {
            do_filter2(p, at, hstride);
        }
    }
}

/// Simple filter over the three inner horizontal edges of a luma block.
pub(crate) fn simple_vfilter16i(p: &mut [u8], thresh: i32) {
    for k in 1..=3 {
        simple_filter16(p, 4 * k * BPS, BPS, 1, thresh);
    }
}

/// Simple filter over the three inner vertical edges of a luma block.
pub(crate) fn simple_hfilter16i(p: &mut [u8], thresh: i32) {
    for k in 1..=3 {
        simple_filter16(p, 4 * k, 1, BPS, thresh);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn filter_loop24(
    p: &mut [u8],
    start: usize,
    hstride: usize,
    vstride: usize,
    size: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let thresh2 = 2 * thresh + 1;
    for i in 0..size {
        let at = start + i * vstride;
        if needs_filter2(p, at, hstride, thresh2, ithresh) {
            if hev(p, at, hstride, hev_thresh) {
                do_filter2(p, at, hstride);
            } else {
                do_filter4(p, at, hstride);
            }
        }
    }
}

/// Strong filter over the three inner horizontal edges of a luma block.
pub(crate) fn vfilter16i(p: &mut [u8], thresh: i32, ithresh: i32, hev_thresh: i32) {
    for k in 1..=3 {
        filter_loop24(p, 4 * k * BPS, BPS, 1, 16, thresh, ithresh, hev_thresh);
    }
}

/// Strong filter over the three inner vertical edges of a luma block.
pub(crate) fn hfilter16i(p: &mut [u8], thresh: i32, ithresh: i32, hev_thresh: i32) {
    for k in 1..=3 {
        filter_loop24(p, 4 * k, 1, BPS, 16, thresh, ithresh, hev_thresh);
    }
}

/// Strong filter over the inner horizontal edge of one chroma block.
pub(crate) fn vfilter8i(p: &mut [u8], thresh: i32, ithresh: i32, hev_thresh: i32) {
    filter_loop24(p, 4 * BPS, BPS, 1, 8, thresh, ithresh, hev_thresh);
}

/// Strong filter over the inner vertical edge of one chroma block.
pub(crate) fn hfilter8i(p: &mut [u8], thresh: i32, ithresh: i32, hev_thresh: i32) {
    filter_loop24(p, 4, 1, BPS, 8, thresh, ithresh, hev_thresh);
}
