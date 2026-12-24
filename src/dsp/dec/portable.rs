// Ported from libwebp 1.6.0 (4fa2191): src/dsp/dec.c, src/dsp/dec_clip_tables.c
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the clipping tables are
// replaced by clamps; pixels are reached through bounds-checked slices; the
// dithering kernel is left out; there is a second form of the loop filters.

//! The lossy decoder's kernels in plain Rust.
//!
//! Every function takes the buffer it works in and the offset of its first
//! pixel. Predictors and transforms work in the macroblock work area, whose
//! rows are [`BPS`] bytes apart; loop filters are given their stride.

use super::BPS;

pub(super) mod filters;

/// From the pixel above and to the left of a block to the block's first pixel.
const CORNER: usize = BPS + 1;

/// The bytes from a block's top-left neighbour to its last pixel.
const fn span(size: usize) -> usize {
    CORNER + (size - 1) * BPS + size
}

const SPAN4: usize = span(4);
const SPAN8: usize = span(8);
const SPAN16: usize = span(16);

/// Index of the pixel at `x`, `y` of a block inside the array [`block`] gives.
const fn at(x: usize, y: usize) -> usize {
    CORNER + x + y * BPS
}

/// Index of the pixel at `x` in the row above the block.
const fn top(x: usize) -> usize {
    1 + x
}

/// Index of the pixel at `y` in the column left of the block.
const fn left(y: usize) -> usize {
    BPS + y * BPS
}

/// The block at `off` with the row above it and the column to its left.
#[inline(always)]
fn block<const N: usize>(buf: &mut [u8], off: usize) -> &mut [u8; N] {
    buf[off - CORNER..]
        .first_chunk_mut::<N>()
        .expect("the work area holds the whole block")
}

#[inline(always)]
fn clip_8b(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

//------------------------------------------------------------------------------
// Transforms (Paragraph 14.4)

/// `a * (cos(pi / 8) * sqrt(2))`, in 16-bit fixed point.
///
/// A valid stream keeps `a` within 16 bits. Damaged ones do not, and the
/// product then wraps.
#[inline(always)]
pub(super) const fn transform_ac3_mul1(a: i32) -> i32 {
    (a.wrapping_mul(20091) >> 16) + a
}

/// `a * (sin(pi / 8) * sqrt(2))`, in 16-bit fixed point. Wraps as
/// [`transform_ac3_mul1`] does.
#[inline(always)]
pub(super) const fn transform_ac3_mul2(a: i32) -> i32 {
    a.wrapping_mul(35468) >> 16
}

/// The four rows of the 4x4 block at `off`.
#[inline(always)]
fn rows4(dst: &mut [u8], off: usize) -> impl Iterator<Item = &mut [u8; 4]> {
    dst[off..off + 3 * BPS + 4]
        .chunks_mut(BPS)
        .filter_map(|row| row.first_chunk_mut::<4>())
}

#[inline(always)]
fn store(p: &mut u8, v: i32) {
    *p = clip_8b(i32::from(*p) + (v >> 3));
}

pub(super) fn transform_one(coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
    let input = coeffs.map(i32::from);
    let mut c = [0i32; 16];
    for (i, tmp) in c.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        // vertical pass
        let a = input[i] + input[8 + i];
        let b = input[i] - input[8 + i];
        let c = transform_ac3_mul2(input[4 + i]) - transform_ac3_mul1(input[12 + i]);
        let d = transform_ac3_mul1(input[4 + i]) + transform_ac3_mul2(input[12 + i]);
        tmp[0] = a + d;
        tmp[1] = b + c;
        tmp[2] = b - c;
        tmp[3] = a - d;
    }
    // Each pass expands the dynamic range by about 3.85. After the second one
    // the values are within [-60713, 60968] for coefficients in [-2048, 2047].
    for (i, row) in rows4(dst, off).enumerate() {
        // horizontal pass
        let dc = c[i] + 4;
        let a = dc + c[8 + i];
        let b = dc - c[8 + i];
        let d = transform_ac3_mul1(c[4 + i]) + transform_ac3_mul2(c[12 + i]);
        let c = transform_ac3_mul2(c[4 + i]) - transform_ac3_mul1(c[12 + i]);
        store(&mut row[0], a + d);
        store(&mut row[1], b + c);
        store(&mut row[2], b - c);
        store(&mut row[3], a - d);
    }
}

/// The transform when only coefficients 0, 1 and 4 are non-zero.
pub(super) fn transform_ac3(coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
    let a = i32::from(coeffs[0]) + 4;
    let c4 = transform_ac3_mul2(i32::from(coeffs[4]));
    let d4 = transform_ac3_mul1(i32::from(coeffs[4]));
    let c1 = transform_ac3_mul2(i32::from(coeffs[1]));
    let d1 = transform_ac3_mul1(i32::from(coeffs[1]));
    for (row, dc) in rows4(dst, off).zip([a + d4, a + c4, a - c4, a - d4]) {
        store(&mut row[0], dc + d1);
        store(&mut row[1], dc + c1);
        store(&mut row[2], dc - c1);
        store(&mut row[3], dc - d1);
    }
}

pub(super) fn transform_two(coeffs: &[i16; 32], dst: &mut [u8], off: usize) {
    let (blocks, _) = coeffs.as_chunks::<16>();
    transform_one(&blocks[0], dst, off);
    transform_one(&blocks[1], dst, off + 4);
}

/// The transform when only the first coefficient is non-zero.
pub(super) fn transform_dc(coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
    let dc = i32::from(coeffs[0]) + 4;
    for row in rows4(dst, off) {
        for p in row {
            store(p, dc);
        }
    }
}

//------------------------------------------------------------------------------
// Paragraph 14.3

/// Spreads the second-order luma block over the first coefficient of the
/// sixteen luma blocks.
pub(super) fn transform_wht(input: &[i16; 16], out: &mut [i16; 256]) {
    let input = input.map(i32::from);
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let a0 = input[i] + input[12 + i];
        let a1 = input[4 + i] + input[8 + i];
        let a2 = input[4 + i] - input[8 + i];
        let a3 = input[i] - input[12 + i];
        tmp[i] = a0 + a1;
        tmp[8 + i] = a0 - a1;
        tmp[4 + i] = a3 + a2;
        tmp[12 + i] = a3 - a2;
    }
    for (tmp, out) in tmp
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<64>().0)
    {
        let dc = tmp[0] + 3; // w/ rounder
        let a0 = dc + tmp[3];
        let a1 = tmp[1] + tmp[2];
        let a2 = tmp[1] - tmp[2];
        let a3 = dc - tmp[3];
        out[0] = ((a0 + a1) >> 3) as i16;
        out[16] = ((a3 + a2) >> 3) as i16;
        out[32] = ((a0 - a1) >> 3) as i16;
        out[48] = ((a3 - a2) >> 3) as i16;
    }
}

//------------------------------------------------------------------------------
// Intra predictions

#[inline(always)]
fn true_motion<const N: usize, const SIZE: usize>(buf: &mut [u8], off: usize) {
    let b = block::<N>(buf, off);
    let mut above = [0u8; SIZE];
    above.copy_from_slice(&b[1..=SIZE]);
    let corner = i32::from(b[0]);
    for y in 0..SIZE {
        let delta = i32::from(b[left(y)]) - corner;
        for x in 0..SIZE {
            b[at(x, y)] = clip_8b(i32::from(above[x]) + delta);
        }
    }
}

#[inline(always)]
fn vertical<const N: usize, const SIZE: usize>(buf: &mut [u8], off: usize) {
    let b = block::<N>(buf, off);
    for y in 0..SIZE {
        b.copy_within(1..=SIZE, at(0, y));
    }
}

#[inline(always)]
fn horizontal<const N: usize, const SIZE: usize>(buf: &mut [u8], off: usize) {
    let b = block::<N>(buf, off);
    for y in 0..SIZE {
        let v = b[left(y)];
        b[at(0, y)..at(SIZE, y)].fill(v);
    }
}

#[inline(always)]
fn put<const N: usize, const SIZE: usize>(b: &mut [u8; N], v: u32) {
    for y in 0..SIZE {
        b[at(0, y)..at(SIZE, y)].fill(v as u8);
    }
}

#[inline(always)]
fn sum_top<const SIZE: usize>(b: &[u8]) -> u32 {
    b[1..=SIZE].iter().map(|&v| u32::from(v)).sum()
}

#[inline(always)]
fn sum_left<const SIZE: usize>(b: &[u8]) -> u32 {
    (0..SIZE).map(|y| u32::from(b[left(y)])).sum()
}

//------------------------------------------------------------------------------
// 16x16

pub(super) fn tm16(buf: &mut [u8], off: usize) {
    true_motion::<SPAN16, 16>(buf, off);
}

pub(super) fn ve16(buf: &mut [u8], off: usize) {
    vertical::<SPAN16, 16>(buf, off);
}

pub(super) fn he16(buf: &mut [u8], off: usize) {
    horizontal::<SPAN16, 16>(buf, off);
}

pub(super) fn dc16(buf: &mut [u8], off: usize) {
    let b = block::<SPAN16>(buf, off);
    let dc = 16 + sum_top::<16>(b) + sum_left::<16>(b);
    put::<SPAN16, 16>(b, dc >> 5);
}

/// DC with the top samples not available.
pub(super) fn dc16_no_top(buf: &mut [u8], off: usize) {
    let b = block::<SPAN16>(buf, off);
    let dc = 8 + sum_left::<16>(b);
    put::<SPAN16, 16>(b, dc >> 4);
}

/// DC with the left samples not available.
pub(super) fn dc16_no_left(buf: &mut [u8], off: usize) {
    let b = block::<SPAN16>(buf, off);
    let dc = 8 + sum_top::<16>(b);
    put::<SPAN16, 16>(b, dc >> 4);
}

/// DC with no top and left samples.
pub(super) fn dc16_no_top_left(buf: &mut [u8], off: usize) {
    put::<SPAN16, 16>(block(buf, off), 0x80);
}

//------------------------------------------------------------------------------
// 4x4

#[inline(always)]
fn avg3(a: u8, b: u8, c: u8) -> u8 {
    ((u32::from(a) + 2 * u32::from(b) + u32::from(c) + 2) >> 2) as u8
}

#[inline(always)]
fn avg2(a: u8, b: u8) -> u8 {
    ((u32::from(a) + u32::from(b) + 1) >> 1) as u8
}

pub(super) fn tm4(buf: &mut [u8], off: usize) {
    true_motion::<SPAN4, 4>(buf, off);
}

pub(super) fn ve4(buf: &mut [u8], off: usize) {
    let b = block::<SPAN4>(buf, off);
    let vals = [
        avg3(b[0], b[1], b[2]),
        avg3(b[1], b[2], b[3]),
        avg3(b[2], b[3], b[4]),
        avg3(b[3], b[4], b[5]),
    ];
    for y in 0..4 {
        b[at(0, y)..at(4, y)].copy_from_slice(&vals);
    }
}

pub(super) fn he4(buf: &mut [u8], off: usize) {
    let p = block::<SPAN4>(buf, off);
    let (a, b, c, d, e) = (p[0], p[left(0)], p[left(1)], p[left(2)], p[left(3)]);
    p[at(0, 0)..at(4, 0)].fill(avg3(a, b, c));
    p[at(0, 1)..at(4, 1)].fill(avg3(b, c, d));
    p[at(0, 2)..at(4, 2)].fill(avg3(c, d, e));
    p[at(0, 3)..at(4, 3)].fill(avg3(d, e, e));
}

pub(super) fn dc4(buf: &mut [u8], off: usize) {
    let b = block::<SPAN4>(buf, off);
    let dc = 4 + sum_top::<4>(b) + sum_left::<4>(b);
    put::<SPAN4, 4>(b, dc >> 3);
}

/// Down-right.
pub(super) fn rd4(buf: &mut [u8], off: usize) {
    let p = block::<SPAN4>(buf, off);
    let (i, j, k, l) = (p[left(0)], p[left(1)], p[left(2)], p[left(3)]);
    let (x, a, b, c, d) = (p[0], p[top(0)], p[top(1)], p[top(2)], p[top(3)]);
    let diagonals = [
        avg3(j, k, l),
        avg3(i, j, k),
        avg3(x, i, j),
        avg3(a, x, i),
        avg3(b, a, x),
        avg3(c, b, a),
        avg3(d, c, b),
    ];
    for y in 0..4 {
        p[at(0, y)..at(4, y)].copy_from_slice(&diagonals[3 - y..7 - y]);
    }
}

/// Down-left.
pub(super) fn ld4(buf: &mut [u8], off: usize) {
    let p = block::<SPAN4>(buf, off);
    let (a, b, c, d) = (p[top(0)], p[top(1)], p[top(2)], p[top(3)]);
    let (e, f, g, h) = (p[top(4)], p[top(5)], p[top(6)], p[top(7)]);
    let diagonals = [
        avg3(a, b, c),
        avg3(b, c, d),
        avg3(c, d, e),
        avg3(d, e, f),
        avg3(e, f, g),
        avg3(f, g, h),
        avg3(g, h, h),
    ];
    for y in 0..4 {
        p[at(0, y)..at(4, y)].copy_from_slice(&diagonals[y..y + 4]);
    }
}

/// Vertical-right.
pub(super) fn vr4(buf: &mut [u8], off: usize) {
    let p = block::<SPAN4>(buf, off);
    let (i, j, k) = (p[left(0)], p[left(1)], p[left(2)]);
    let (x, a, b, c, d) = (p[0], p[top(0)], p[top(1)], p[top(2)], p[top(3)]);
    let rows = [
        [avg2(x, a), avg2(a, b), avg2(b, c), avg2(c, d)],
        [avg3(i, x, a), avg3(x, a, b), avg3(a, b, c), avg3(b, c, d)],
        [avg3(j, i, x), avg2(x, a), avg2(a, b), avg2(b, c)],
        [avg3(k, j, i), avg3(i, x, a), avg3(x, a, b), avg3(a, b, c)],
    ];
    put_rows(p, &rows);
}

/// Vertical-left.
pub(super) fn vl4(buf: &mut [u8], off: usize) {
    let p = block::<SPAN4>(buf, off);
    let (a, b, c, d) = (p[top(0)], p[top(1)], p[top(2)], p[top(3)]);
    let (e, f, g, h) = (p[top(4)], p[top(5)], p[top(6)], p[top(7)]);
    let rows = [
        [avg2(a, b), avg2(b, c), avg2(c, d), avg2(d, e)],
        [avg3(a, b, c), avg3(b, c, d), avg3(c, d, e), avg3(d, e, f)],
        [avg2(b, c), avg2(c, d), avg2(d, e), avg3(e, f, g)],
        [avg3(b, c, d), avg3(c, d, e), avg3(d, e, f), avg3(f, g, h)],
    ];
    put_rows(p, &rows);
}

/// Horizontal-up.
pub(super) fn hu4(buf: &mut [u8], off: usize) {
    let p = block::<SPAN4>(buf, off);
    let (i, j, k, l) = (p[left(0)], p[left(1)], p[left(2)], p[left(3)]);
    let rows = [
        [avg2(i, j), avg3(i, j, k), avg2(j, k), avg3(j, k, l)],
        [avg2(j, k), avg3(j, k, l), avg2(k, l), avg3(k, l, l)],
        [avg2(k, l), avg3(k, l, l), l, l],
        [l, l, l, l],
    ];
    put_rows(p, &rows);
}

/// Horizontal-down.
pub(super) fn hd4(buf: &mut [u8], off: usize) {
    let p = block::<SPAN4>(buf, off);
    let (i, j, k, l) = (p[left(0)], p[left(1)], p[left(2)], p[left(3)]);
    let (x, a, b, c) = (p[0], p[top(0)], p[top(1)], p[top(2)]);
    let rows = [
        [avg2(i, x), avg3(i, x, a), avg3(x, a, b), avg3(a, b, c)],
        [avg2(j, i), avg3(j, i, x), avg2(i, x), avg3(i, x, a)],
        [avg2(k, j), avg3(k, j, i), avg2(j, i), avg3(j, i, x)],
        [avg2(l, k), avg3(l, k, j), avg2(k, j), avg3(k, j, i)],
    ];
    put_rows(p, &rows);
}

#[inline(always)]
fn put_rows(p: &mut [u8; SPAN4], rows: &[[u8; 4]; 4]) {
    for (y, row) in rows.iter().enumerate() {
        p[at(0, y)..at(4, y)].copy_from_slice(row);
    }
}

//------------------------------------------------------------------------------
// Chroma

pub(super) fn tm8uv(buf: &mut [u8], off: usize) {
    true_motion::<SPAN8, 8>(buf, off);
}

pub(super) fn ve8uv(buf: &mut [u8], off: usize) {
    vertical::<SPAN8, 8>(buf, off);
}

pub(super) fn he8uv(buf: &mut [u8], off: usize) {
    horizontal::<SPAN8, 8>(buf, off);
}

pub(super) fn dc8uv(buf: &mut [u8], off: usize) {
    let b = block::<SPAN8>(buf, off);
    let dc = 8 + sum_top::<8>(b) + sum_left::<8>(b);
    put::<SPAN8, 8>(b, dc >> 4);
}

/// DC with no left samples.
pub(super) fn dc8uv_no_left(buf: &mut [u8], off: usize) {
    let b = block::<SPAN8>(buf, off);
    let dc = 4 + sum_top::<8>(b);
    put::<SPAN8, 8>(b, dc >> 3);
}

/// DC with no top samples.
pub(super) fn dc8uv_no_top(buf: &mut [u8], off: usize) {
    let b = block::<SPAN8>(buf, off);
    let dc = 4 + sum_left::<8>(b);
    put::<SPAN8, 8>(b, dc >> 3);
}

/// DC with nothing.
pub(super) fn dc8uv_no_top_left(buf: &mut [u8], off: usize) {
    put::<SPAN8, 8>(block(buf, off), 0x80);
}

//------------------------------------------------------------------------------
// Edge filtering functions, for targets without vectors. The others have those
// in `filters`.

/// Clips to [-128, 127].
#[inline(always)]
fn sclip1(v: i32) -> i32 {
    v.clamp(-128, 127)
}

/// Clips to [-16, 15].
#[inline(always)]
fn sclip2(v: i32) -> i32 {
    v.clamp(-16, 15)
}

/// The pixel `n` steps after (or, negative, before) the edge at `p`.
#[inline(always)]
fn px(buf: &[u8], p: usize, step: usize, n: isize) -> i32 {
    i32::from(buf[p.wrapping_add_signed(n * step as isize)])
}

#[inline(always)]
fn set(buf: &mut [u8], p: usize, step: usize, n: isize, v: i32) {
    buf[p.wrapping_add_signed(n * step as isize)] = clip_8b(v);
}

/// 4 pixels in, 2 pixels out.
#[inline(always)]
fn do_filter2(buf: &mut [u8], p: usize, step: usize) {
    let (p1, p0) = (px(buf, p, step, -2), px(buf, p, step, -1));
    let (q0, q1) = (px(buf, p, step, 0), px(buf, p, step, 1));
    let a = 3 * (q0 - p0) + sclip1(p1 - q1);
    let a1 = sclip2((a + 4) >> 3);
    let a2 = sclip2((a + 3) >> 3);
    set(buf, p, step, -1, p0 + a2);
    set(buf, p, step, 0, q0 - a1);
}

/// 4 pixels in, 4 pixels out.
#[inline(always)]
fn do_filter4(buf: &mut [u8], p: usize, step: usize) {
    let (p1, p0) = (px(buf, p, step, -2), px(buf, p, step, -1));
    let (q0, q1) = (px(buf, p, step, 0), px(buf, p, step, 1));
    let a = 3 * (q0 - p0);
    let a1 = sclip2((a + 4) >> 3);
    let a2 = sclip2((a + 3) >> 3);
    let a3 = (a1 + 1) >> 1;
    set(buf, p, step, -2, p1 + a3);
    set(buf, p, step, -1, p0 + a2);
    set(buf, p, step, 0, q0 - a1);
    set(buf, p, step, 1, q1 - a3);
}

/// 6 pixels in, 6 pixels out.
#[inline(always)]
fn do_filter6(buf: &mut [u8], p: usize, step: usize) {
    let (p2, p1, p0) = (
        px(buf, p, step, -3),
        px(buf, p, step, -2),
        px(buf, p, step, -1),
    );
    let (q0, q1, q2) = (
        px(buf, p, step, 0),
        px(buf, p, step, 1),
        px(buf, p, step, 2),
    );
    let a = sclip1(3 * (q0 - p0) + sclip1(p1 - q1));
    // a is in [-128,127], a1 in [-27,27], a2 in [-18,18] and a3 in [-9,9]
    let a1 = (27 * a + 63) >> 7;
    let a2 = (18 * a + 63) >> 7;
    let a3 = (9 * a + 63) >> 7;
    set(buf, p, step, -3, p2 + a3);
    set(buf, p, step, -2, p1 + a2);
    set(buf, p, step, -1, p0 + a1);
    set(buf, p, step, 0, q0 - a1);
    set(buf, p, step, 1, q1 - a2);
    set(buf, p, step, 2, q2 - a3);
}

/// High edge variance.
#[inline(always)]
fn hev(buf: &[u8], p: usize, step: usize, thresh: i32) -> bool {
    let (p1, p0) = (px(buf, p, step, -2), px(buf, p, step, -1));
    let (q0, q1) = (px(buf, p, step, 0), px(buf, p, step, 1));
    (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh
}

#[inline(always)]
fn needs_filter(buf: &[u8], p: usize, step: usize, t: i32) -> bool {
    let (p1, p0) = (px(buf, p, step, -2), px(buf, p, step, -1));
    let (q0, q1) = (px(buf, p, step, 0), px(buf, p, step, 1));
    4 * (p0 - q0).abs() + (p1 - q1).abs() <= t
}

#[inline(always)]
fn needs_filter2(buf: &[u8], p: usize, step: usize, t: i32, it: i32) -> bool {
    if !needs_filter(buf, p, step, t) {
        return false;
    }
    let (p3, p2) = (px(buf, p, step, -4), px(buf, p, step, -3));
    let (p1, p0) = (px(buf, p, step, -2), px(buf, p, step, -1));
    let (q0, q1) = (px(buf, p, step, 0), px(buf, p, step, 1));
    let (q2, q3) = (px(buf, p, step, 2), px(buf, p, step, 3));
    (p3 - p2).abs() <= it
        && (p2 - p1).abs() <= it
        && (p1 - p0).abs() <= it
        && (q3 - q2).abs() <= it
        && (q2 - q1).abs() <= it
        && (q1 - q0).abs() <= it
}

//------------------------------------------------------------------------------
// Simple In-loop filtering (Paragraph 15.2)

pub(super) fn simple_v_filter16(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    let thresh2 = 2 * thresh + 1;
    for p in off..off + 16 {
        if needs_filter(buf, p, stride, thresh2) {
            do_filter2(buf, p, stride);
        }
    }
}

pub(super) fn simple_h_filter16(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    let thresh2 = 2 * thresh + 1;
    for i in 0..16 {
        let p = off + i * stride;
        if needs_filter(buf, p, 1, thresh2) {
            do_filter2(buf, p, 1);
        }
    }
}

pub(super) fn simple_v_filter16i(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    for k in 1..4 {
        simple_v_filter16(buf, off + 4 * k * stride, stride, thresh);
    }
}

pub(super) fn simple_h_filter16i(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    for k in 1..4 {
        simple_h_filter16(buf, off + 4 * k, stride, thresh);
    }
}

//------------------------------------------------------------------------------
// Complex In-loop filtering (Paragraph 15.3)

/// The three limits of the complex filter.
#[derive(Clone, Copy)]
struct Limits {
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
}

#[inline(always)]
fn filter_loop<const SIZE: usize, const INNER: bool>(
    buf: &mut [u8],
    off: usize,
    hstride: usize,
    vstride: usize,
    limits: Limits,
) {
    let thresh2 = 2 * limits.thresh + 1;
    for i in 0..SIZE {
        let p = off + i * vstride;
        if needs_filter2(buf, p, hstride, thresh2, limits.ithresh) {
            if hev(buf, p, hstride, limits.hev_thresh) {
                do_filter2(buf, p, hstride);
            } else if INNER {
                do_filter4(buf, p, hstride);
            } else {
                do_filter6(buf, p, hstride);
            }
        }
    }
}

macro_rules! luma_filter {
    ($name:ident, $inner:literal, |$p:ident, $stride:ident| $hstride:expr, $vstride:expr, $edges:expr) => {
        pub(super) fn $name(
            buf: &mut [u8],
            $p: usize,
            $stride: usize,
            thresh: i32,
            ithresh: i32,
            hev_thresh: i32,
        ) {
            let limits = Limits {
                thresh,
                ithresh,
                hev_thresh,
            };
            for edge in $edges {
                filter_loop::<16, $inner>(buf, edge, $hstride, $vstride, limits);
            }
        }
    };
}

// on macroblock edges
luma_filter!(v_filter16, false, |off, stride| stride, 1, [off]);
luma_filter!(h_filter16, false, |off, stride| 1, stride, [off]);

// on three inner edges
luma_filter!(
    v_filter16i,
    true,
    |off, stride| stride,
    1,
    [off + 4 * stride, off + 8 * stride, off + 12 * stride]
);
luma_filter!(
    h_filter16i,
    true,
    |off, stride| 1,
    stride,
    [off + 4, off + 8, off + 12]
);

macro_rules! chroma_filter {
    ($name:ident, $inner:literal, |$stride:ident| $hstride:expr, $vstride:expr, $edge:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn $name(
            u: &mut [u8],
            v: &mut [u8],
            off: usize,
            $stride: usize,
            thresh: i32,
            ithresh: i32,
            hev_thresh: i32,
        ) {
            let limits = Limits {
                thresh,
                ithresh,
                hev_thresh,
            };
            filter_loop::<8, $inner>(u, off + $edge, $hstride, $vstride, limits);
            filter_loop::<8, $inner>(v, off + $edge, $hstride, $vstride, limits);
        }
    };
}

// 8-pixels wide variant, for chroma filtering
chroma_filter!(v_filter8, false, |stride| stride, 1, 0);
chroma_filter!(h_filter8, false, |stride| 1, stride, 0);
chroma_filter!(v_filter8i, true, |stride| stride, 1, 4 * stride);
chroma_filter!(h_filter8i, true, |stride| 1, stride, 4);
