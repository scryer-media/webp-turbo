// Ported from libwebp 1.6.0 (4fa2191): src/dsp/dec.c
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; sixteen places along an edge
// are loaded first and filtered without branches.

//! The loop filters in plain Rust, for the compiler to make vector code of.
//!
//! The filters look at eight pixels across an edge. Those of sixteen places
//! along it are loaded as eight rows, and what is done for a place does not
//! depend on its pixels. Without vectors that is more work than the filters of
//! [`super`] do, which take one place after the other and leave it as soon as
//! they can.

use super::super::DecDsp;

/// Puts these filters in the table.
pub(in crate::dsp::dec) fn init(dsp: &mut DecDsp) {
    dsp.v_filter16 = v_filter16;
    dsp.h_filter16 = h_filter16;
    dsp.v_filter16i = v_filter16i;
    dsp.h_filter16i = h_filter16i;
    dsp.v_filter8 = v_filter8;
    dsp.h_filter8 = h_filter8;
    dsp.v_filter8i = v_filter8i;
    dsp.h_filter8i = h_filter8i;
    dsp.simple_v_filter16 = simple_v_filter16;
    dsp.simple_h_filter16 = simple_h_filter16;
    dsp.simple_v_filter16i = simple_v_filter16i;
    dsp.simple_h_filter16i = simple_h_filter16i;
}

/// The limits of the filters.
#[derive(Clone, Copy)]
struct Limits {
    /// Of the step at the edge.
    edge: i16,
    /// Of the steps between the pixels on each side of it.
    interior: i16,
    /// Above it the variance is high.
    hev: i16,
}

impl Limits {
    /// None of the three is above 255.
    #[inline(always)]
    fn new(thresh: i32, ithresh: i32, hev_thresh: i32) -> Limits {
        Limits {
            edge: (2 * thresh + 1) as i16,
            interior: ithresh as i16,
            hev: hev_thresh as i16,
        }
    }
}

// The filters, by how many pixels change where the variance is not high. Where
// it is, two do.

/// Two. What is inside the blocks does not count.
const SIMPLE: u8 = 0;
/// Four.
const INNER: u8 = 1;
/// Six.
const MACROBLOCK: u8 = 2;

/// Clips to [-128, 127].
#[inline(always)]
fn sclip1(v: i16) -> i16 {
    v.clamp(-128, 127)
}

/// Clips to [-16, 15].
#[inline(always)]
fn sclip2(v: i16) -> i16 {
    v.clamp(-16, 15)
}

#[inline(always)]
fn step(a: i16, b: i16) -> i16 {
    (a - b).abs()
}

/// Whether the pixels p3 to p0 and q0 to q3 are to be filtered.
#[inline(always)]
fn needs_filter<const KIND: u8>(pixels: [i16; 8], limits: Limits) -> bool {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = pixels;
    let edge = 4 * step(p0, q0) + step(p1, q1) <= limits.edge;
    let steps = [(p1, p0), (q1, q0), (p2, p1), (q2, q1), (p3, p2), (q3, q2)];
    let largest = steps.iter().fold(0, |max, &(a, b)| step(a, b).max(max));
    edge & (KIND == SIMPLE || largest <= limits.interior)
}

/// The new p2, p1, p0, q0, q1 and q2 of pixels that are to be filtered.
#[inline(always)]
fn filtered<const KIND: u8>(pixels: [i16; 8], limits: Limits) -> [i16; 6] {
    let [_, p2, p1, p0, q0, q1, q2, _] = pixels;
    let high = KIND == SIMPLE || step(p1, p0).max(step(q1, q0)) > limits.hev;
    let (inner, outer) = (3 * (q0 - p0), sclip1(p1 - q1));
    if KIND == MACROBLOCK && !high {
        let a = sclip1(inner + outer);
        // a is in [-128,127], a1 in [-27,27], a2 in [-18,18] and a3 in [-9,9]
        let a1 = (27 * a + 63) >> 7;
        let a2 = (18 * a + 63) >> 7;
        let a3 = (9 * a + 63) >> 7;
        [p2 + a3, p1 + a2, p0 + a1, q0 - a1, q1 - a2, q2 - a3]
    } else {
        let a = inner + if high { outer } else { 0 };
        let a1 = sclip2((a + 4) >> 3);
        let a2 = sclip2((a + 3) >> 3);
        let a3 = if high { 0 } else { (a1 + 1) >> 1 };
        [p2, p1 + a3, p0 + a2, q0 - a1, q1 - a3, q2]
    }
}

/// Filters all the places of eight rows.
#[inline(always)]
fn filter_rows<const KIND: u8>(rows: &mut [[u8; 16]; 8], limits: Limits) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = rows;
    for i in 0..16 {
        let pixels = [p3[i], p2[i], p1[i], p0[i], q0[i], q1[i], q2[i], q3[i]].map(i16::from);
        let needed = needs_filter::<KIND>(pixels, limits);
        let new = filtered::<KIND>(pixels, limits);
        // Three before the edge and three after it.
        let new = |at: usize| {
            let v = if needed { new[at] } else { pixels[1 + at] };
            v.clamp(0, 255) as u8
        };
        if KIND == MACROBLOCK {
            (p2[i], q2[i]) = (new(0), new(5));
        }
        if KIND != SIMPLE {
            (p1[i], q1[i]) = (new(1), new(4));
        }
        (p0[i], q0[i]) = (new(2), new(3));
    }
}

/// Sixteen pixels of two times eight.
#[inline(always)]
fn join(a: [u8; 8], b: [u8; 8]) -> [u8; 16] {
    let mut both = [0; 16];
    both[..8].copy_from_slice(&a);
    both[8..].copy_from_slice(&b);
    both
}

/// The opposite of [`join`].
#[inline(always)]
fn split(both: &[u8; 16]) -> [[u8; 8]; 2] {
    let (halves, _) = both.as_chunks::<8>();
    [halves[0], halves[1]]
}

/// The first `N` pixels of eight rows, the first of which is at `off`.
#[inline(always)]
fn load<const N: usize>(buf: &[u8], off: usize, stride: usize) -> [[u8; N]; 8] {
    let mut rows = [[0; N]; 8];
    for (row, pixels) in rows
        .iter_mut()
        .zip(buf[off..][..7 * stride + N].chunks(stride))
    {
        row.copy_from_slice(&pixels[..N]);
    }
    rows
}

/// The opposite of [`load`].
#[inline(always)]
fn store<const N: usize>(rows: &[[u8; N]; 8], buf: &mut [u8], off: usize, stride: usize) {
    for (row, pixels) in rows
        .iter()
        .zip(buf[off..][..7 * stride + N].chunks_mut(stride))
    {
        pixels[..N].copy_from_slice(row);
    }
}

/// Swaps rows and columns of two blocks of 8x8 pixels, each row of which is a
/// number.
///
/// Swapped are the upper right and the lower left quarter, then those of every
/// quarter, and then those of its quarters.
#[inline(always)]
fn turn(rows: &mut [[u64; 2]; 8]) {
    #[inline(always)]
    fn swap(rows: &mut [[u64; 2]; 8], distance: usize, mask: u64) {
        let shift = 8 * distance as u32;
        for y in (0..8).filter(|y| y & distance == 0) {
            let (upper, lower) = (rows[y], rows[y + distance]);
            let changed = [0, 1].map(|block| ((upper[block] >> shift) ^ lower[block]) & mask);
            rows[y] = [0, 1].map(|block| upper[block] ^ (changed[block] << shift));
            rows[y + distance] = [0, 1].map(|block| lower[block] ^ changed[block]);
        }
    }
    swap(rows, 4, 0x0000_0000_FFFF_FFFF);
    swap(rows, 2, 0x0000_FFFF_0000_FFFF);
    swap(rows, 1, 0x00FF_00FF_00FF_00FF);
}

/// Filters a horizontal edge above the row at `off`.
#[inline(always)]
fn filter_v<const KIND: u8>(buf: &mut [u8], off: usize, stride: usize, limits: Limits) {
    let off = off - 4 * stride;
    let mut rows = load(buf, off, stride);
    filter_rows::<KIND>(&mut rows, limits);
    store(&rows, buf, off, stride);
}

/// Filters two times eight rows of the four pixels before a vertical edge and
/// the four after it.
#[inline(always)]
fn filter_blocks<const KIND: u8>(blocks: &mut [[[u8; 8]; 8]; 2], limits: Limits) {
    let mut numbers = [[0; 2]; 8];
    for y in 0..8 {
        numbers[y] = [blocks[0][y], blocks[1][y]].map(u64::from_le_bytes);
    }
    turn(&mut numbers);
    let mut columns = [[0; 16]; 8];
    for (column, number) in columns.iter_mut().zip(numbers) {
        *column = join(number[0].to_le_bytes(), number[1].to_le_bytes());
    }
    filter_rows::<KIND>(&mut columns, limits);
    for (number, column) in numbers.iter_mut().zip(&columns) {
        *number = split(column).map(u64::from_le_bytes);
    }
    turn(&mut numbers);
    for y in 0..8 {
        [blocks[0][y], blocks[1][y]] = numbers[y].map(u64::to_le_bytes);
    }
}

/// Filters a vertical edge before the column at `off`.
#[inline(always)]
fn filter_h<const KIND: u8>(buf: &mut [u8], off: usize, stride: usize, limits: Limits) {
    let (upper, lower) = (off - 4, off - 4 + 8 * stride);
    let mut blocks = [load(buf, upper, stride), load(buf, lower, stride)];
    filter_blocks::<KIND>(&mut blocks, limits);
    store(&blocks[0], buf, upper, stride);
    store(&blocks[1], buf, lower, stride);
}

/// Filters a horizontal edge of U and of V.
#[inline(always)]
fn filter_v_chroma<const KIND: u8>(
    [u, v]: [&mut [u8]; 2],
    off: usize,
    stride: usize,
    limits: Limits,
) {
    let off = off - 4 * stride;
    let (mut rows_u, mut rows_v) = (load(u, off, stride), load(v, off, stride));
    let mut both = [[0; 16]; 8];
    for ((both, u), v) in both.iter_mut().zip(&rows_u).zip(&rows_v) {
        *both = join(*u, *v);
    }
    filter_rows::<KIND>(&mut both, limits);
    for ((both, u), v) in both.iter().zip(&mut rows_u).zip(&mut rows_v) {
        [*u, *v] = split(both);
    }
    store(&rows_u, u, off, stride);
    store(&rows_v, v, off, stride);
}

/// Filters a vertical edge of U and of V.
#[inline(always)]
fn filter_h_chroma<const KIND: u8>(
    [u, v]: [&mut [u8]; 2],
    off: usize,
    stride: usize,
    limits: Limits,
) {
    let off = off - 4;
    let mut blocks = [load(u, off, stride), load(v, off, stride)];
    filter_blocks::<KIND>(&mut blocks, limits);
    store(&blocks[0], u, off, stride);
    store(&blocks[1], v, off, stride);
}

//------------------------------------------------------------------------------
// Simple In-loop filtering (Paragraph 15.2)

fn simple_v_filter16(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    // Only two pixels on each side are looked at, but there are always four.
    filter_v::<SIMPLE>(buf, off, stride, Limits::new(thresh, 0, 0));
}

fn simple_h_filter16(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    filter_h::<SIMPLE>(buf, off, stride, Limits::new(thresh, 0, 0));
}

fn simple_v_filter16i(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    for k in 1..4 {
        simple_v_filter16(buf, off + 4 * k * stride, stride, thresh);
    }
}

fn simple_h_filter16i(buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    for k in 1..4 {
        simple_h_filter16(buf, off + 4 * k, stride, thresh);
    }
}

//------------------------------------------------------------------------------
// Complex In-loop filtering (Paragraph 15.3)

macro_rules! luma_filter {
    ($name:ident, $filter:ident::<$kind:ident>, |$off:ident, $stride:ident| $edges:expr) => {
        fn $name(
            buf: &mut [u8],
            $off: usize,
            $stride: usize,
            thresh: i32,
            ithresh: i32,
            hev_thresh: i32,
        ) {
            let limits = Limits::new(thresh, ithresh, hev_thresh);
            for edge in $edges {
                $filter::<$kind>(buf, edge, $stride, limits);
            }
        }
    };
}

// on macroblock edges
luma_filter!(v_filter16, filter_v::<MACROBLOCK>, |off, stride| [off]);
luma_filter!(h_filter16, filter_h::<MACROBLOCK>, |off, stride| [off]);

// on three inner edges
luma_filter!(v_filter16i, filter_v::<INNER>, |off, stride| {
    [off + 4 * stride, off + 8 * stride, off + 12 * stride]
});
luma_filter!(h_filter16i, filter_h::<INNER>, |off, stride| {
    [off + 4, off + 8, off + 12]
});

macro_rules! chroma_filter {
    ($name:ident, $filter:ident::<$kind:ident>, |$stride:ident| $edge:expr) => {
        #[allow(clippy::too_many_arguments)]
        fn $name(
            u: &mut [u8],
            v: &mut [u8],
            off: usize,
            $stride: usize,
            thresh: i32,
            ithresh: i32,
            hev_thresh: i32,
        ) {
            let limits = Limits::new(thresh, ithresh, hev_thresh);
            $filter::<$kind>([u, v], off + $edge, $stride, limits);
        }
    };
}

// 8-pixels wide variant, for chroma filtering
chroma_filter!(v_filter8, filter_v_chroma::<MACROBLOCK>, |stride| 0);
chroma_filter!(h_filter8, filter_h_chroma::<MACROBLOCK>, |stride| 0);
chroma_filter!(v_filter8i, filter_v_chroma::<INNER>, |stride| 4 * stride);
chroma_filter!(h_filter8i, filter_h_chroma::<INNER>, |stride| 4);
