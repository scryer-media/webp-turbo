// Ported from libwebp 1.6.0 (4fa2191): src/dsp/dec_sse2.c, src/dsp/dec_neon.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust and to the instructions of
// WebAssembly; pixels move through functions by value instead of through macros and
// pointers; the differences between neighbours serve both masks; the filters of all
// vertical edges in one are new.

//! The loop filters for WebAssembly's `simd128`. The other kernels of the lossy
//! decoder come from the SSE ones, by way of `sse_on_wasm.rs`.

use std::arch::wasm32::*;

use super::DecDsp;

/// Puts every kernel of this file into `dsp`.
pub(super) fn init(dsp: &mut DecDsp) {
    dsp.v_filter16 = v_filter16;
    dsp.h_filter16 = h_filter16;
    dsp.v_filter8 = v_filter8;
    dsp.h_filter8 = h_filter8;
    dsp.v_filter16i = v_filter16i;
    dsp.h_filter16i = h_filter16i;
    dsp.v_filter8i = v_filter8i;
    dsp.h_filter8i = h_filter8i;
    dsp.h_filters16 = Some(h_filters16);
    dsp.h_filters8 = Some(h_filters8);
}

//------------------------------------------------------------------------------
// The filters, on sixteen pixels of each row

/// The thresholds of an edge.
#[derive(Clone, Copy)]
struct Thresholds {
    edge: v128,
    interior: v128,
    hev: v128,
}

impl Thresholds {
    #[inline(always)]
    fn new(thresh: i32, ithresh: i32, hev_thresh: i32) -> Self {
        Self {
            edge: u8x16_splat(thresh as u8),
            interior: u8x16_splat(ithresh as u8),
            hev: u8x16_splat(hev_thresh as u8),
        }
    }
}

/// Which pixels to filter, and which of those do not vary much.
#[derive(Clone, Copy)]
struct Masks {
    filter: v128,
    not_hev: v128,
}

#[inline(always)]
fn abs_diff(p: v128, q: v128) -> v128 {
    v128_or(u8x16_sub_sat(p, q), u8x16_sub_sat(q, p))
}

/// Unsigned to signed bytes, or back.
#[inline(always)]
fn flip_sign(v: v128) -> v128 {
    v128_xor(v, u8x16_splat(0x80))
}

#[inline(always)]
fn masks(p: [v128; 4], q: [v128; 4], thresholds: Thresholds) -> Masks {
    let [p3, p2, p1, p0] = p;
    let [q0, q1, q2, q3] = q;
    let next_to_edge = u8x16_max(abs_diff(p1, p0), abs_diff(q1, q0));
    let further = u8x16_max(
        u8x16_max(abs_diff(p3, p2), abs_diff(p2, p1)),
        u8x16_max(abs_diff(q3, q2), abs_diff(q2, q1)),
    );
    let is_even = u8x16_le(u8x16_max(next_to_edge, further), thresholds.interior);
    // abs(p0 - q0) * 2 + abs(p1 - q1) / 2 <= thresh
    let across = abs_diff(p0, q0);
    let across = u8x16_add_sat(
        u8x16_add_sat(across, across),
        u8x16_shr(abs_diff(p1, q1), 1),
    );
    Masks {
        filter: v128_and(is_even, u8x16_le(across, thresholds.edge)),
        not_hev: u8x16_le(next_to_edge, thresholds.hev),
    }
}

/// `base + 3 * (q0 - p0)`, on signed pixels.
#[inline(always)]
fn add_three_steps(base: v128, p0: v128, q0: v128) -> v128 {
    // beware of addition order, for saturation!
    let step = i8x16_sub_sat(q0, p0);
    i8x16_add_sat(step, i8x16_add_sat(step, i8x16_add_sat(base, step)))
}

/// `(a + 3) >> 3` and `(a + 4) >> 3`.
#[inline(always)]
fn eighths(a: v128) -> (v128, v128) {
    (
        i8x16_shr(i8x16_add_sat(a, i8x16_splat(3)), 3),
        i8x16_shr(i8x16_add_sat(a, i8x16_splat(4)), 3),
    )
}

/// Applies filter on 4 pixels (p1, p0, q0 and q1).
#[inline(always)]
fn do_filter4(pixels: [v128; 4], masks: Masks) -> [v128; 4] {
    let [p1, p0, q0, q1] = pixels.map(flip_sign);
    let Masks { filter, not_hev } = masks;

    // 3 * (q0 - p0) + hev(p1 - q1)
    let hev = v128_andnot(i8x16_sub_sat(p1, q1), not_hev);
    let a = v128_and(add_three_steps(hev, p0, q0), filter);
    let (a3, a4) = eighths(a);
    let p0 = i8x16_add_sat(p0, a3);
    let q0 = i8x16_sub_sat(q0, a4);

    // It is in -16..=15, so nothing is lost.
    let half = i8x16_shr(i8x16_add(a4, i8x16_splat(1)), 1);
    let half = v128_and(not_hev, half); // if !hev
    let q1 = i8x16_sub_sat(q1, half);
    let p1 = i8x16_add_sat(p1, half);
    [p1, p0, q0, q1].map(flip_sign)
}

/// Applies filter on 6 pixels (p2, p1, p0, q0, q1 and q2).
#[inline(always)]
fn do_filter6(pixels: [v128; 6], masks: Masks) -> [v128; 6] {
    let [p2, p1, p0, q0, q1, q2] = pixels.map(flip_sign);
    let a = add_three_steps(i8x16_sub_sat(p1, q1), p0, q0);
    let a = v128_and(a, masks.filter);

    // do simple filter on pixels with hev
    let (a3, a4) = eighths(v128_andnot(a, masks.not_hev));
    let p0 = i8x16_add_sat(p0, a3);
    let q0 = i8x16_sub_sat(q0, a4);

    // do strong filter on pixels with not hev
    let f = v128_and(a, masks.not_hev);
    let k9 = i8x16_splat(9);
    let f9_lo = i16x8_extmul_low_i8x16(f, k9);
    let f9_hi = i16x8_extmul_high_i8x16(f, k9);
    let k63 = i16x8_splat(63);
    // Filter * 9 + 63, * 18 + 63 and * 27 + 63
    let (a2_lo, a2_hi) = (i16x8_add(f9_lo, k63), i16x8_add(f9_hi, k63));
    let (a1_lo, a1_hi) = (i16x8_add(a2_lo, f9_lo), i16x8_add(a2_hi, f9_hi));
    let (a0_lo, a0_hi) = (i16x8_add(a1_lo, f9_lo), i16x8_add(a1_hi, f9_hi));
    let delta = |lo, hi| i8x16_narrow_i16x8(i16x8_shr(lo, 7), i16x8_shr(hi, 7));
    let (d2, d1, d0) = (
        delta(a2_lo, a2_hi),
        delta(a1_lo, a1_hi),
        delta(a0_lo, a0_hi),
    );
    [
        i8x16_add_sat(p2, d2),
        i8x16_add_sat(p1, d1),
        i8x16_add_sat(p0, d0),
        i8x16_sub_sat(q0, d0),
        i8x16_sub_sat(q1, d1),
        i8x16_sub_sat(q2, d2),
    ]
    .map(flip_sign)
}

//------------------------------------------------------------------------------
// Rows and columns

/// Loads four rows of sixteen pixels.
///
/// # Safety
///
/// Sixteen bytes are readable in each of the four rows from `p`.
#[inline(always)]
unsafe fn load_rows(p: *const u8, stride: isize) -> [v128; 4] {
    // SAFETY: the caller guarantees rows 0 to 3.
    unsafe {
        [
            v128_load(p.cast()),
            v128_load(p.offset(stride).cast()),
            v128_load(p.offset(2 * stride).cast()),
            v128_load(p.offset(3 * stride).cast()),
        ]
    }
}

/// Stores rows of sixteen pixels from `p` on.
///
/// # Safety
///
/// Sixteen bytes are writable in each of the `N` rows from `p`.
#[inline(always)]
unsafe fn store_rows<const N: usize>(rows: [v128; N], p: *mut u8, stride: isize) {
    for (y, row) in rows.into_iter().enumerate() {
        // SAFETY: the caller guarantees rows 0 to `N - 1`.
        unsafe { v128_store(p.offset(y as isize * stride).cast(), row) }
    }
}

/// Loads four rows of eight pixels of each chroma plane, U in the low half.
///
/// # Safety
///
/// Eight bytes are readable in each of the four rows from `u` and from `v`.
#[inline(always)]
unsafe fn load_uv_rows(u: *const u8, v: *const u8, stride: isize) -> [v128; 4] {
    [0, 1, 2, 3].map(|y| {
        // SAFETY: the caller guarantees rows 0 to 3 of both planes.
        unsafe {
            let row = v128_load64_zero(u.offset(y * stride).cast());
            v128_load64_lane::<1>(row, v.offset(y * stride).cast())
        }
    })
}

/// Stores rows as [`load_uv_rows`] loads them.
///
/// # Safety
///
/// Eight bytes are writable in each of the `N` rows from `u` and from `v`.
#[inline(always)]
unsafe fn store_uv_rows<const N: usize>(rows: [v128; N], u: *mut u8, v: *mut u8, stride: isize) {
    for (y, row) in rows.into_iter().enumerate() {
        let delta = y as isize * stride;
        // SAFETY: the caller guarantees rows 0 to `N - 1` of both planes.
        unsafe {
            v128_store64_lane::<0>(row, u.offset(delta).cast());
            v128_store64_lane::<1>(row, v.offset(delta).cast());
        }
    }
}

/// Swaps the odd bytes of `a` with the even ones of `b`.
#[inline(always)]
fn swap_bytes(a: v128, b: v128) -> (v128, v128) {
    (
        i8x16_shuffle::<0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30>(a, b),
        i8x16_shuffle::<1, 17, 3, 19, 5, 21, 7, 23, 9, 25, 11, 27, 13, 29, 15, 31>(a, b),
    )
}

/// As [`swap_bytes`], with pairs of bytes.
#[inline(always)]
fn swap_pairs(a: v128, b: v128) -> (v128, v128) {
    (
        i16x8_shuffle::<0, 8, 2, 10, 4, 12, 6, 14>(a, b),
        i16x8_shuffle::<1, 9, 3, 11, 5, 13, 7, 15>(a, b),
    )
}

/// Transposes the 4x4 pixels in each quarter. That is its own inverse.
#[inline(always)]
fn transpose_4x4x4(rows: [v128; 4]) -> [v128; 4] {
    let [r0, r1, r2, r3] = rows;
    let (a0, a1) = swap_bytes(r0, r1);
    let (a2, a3) = swap_bytes(r2, r3);
    let (c0, c2) = swap_pairs(a0, a2);
    let (c1, c3) = swap_pairs(a1, a3);
    [c0, c1, c2, c3]
}

/// Four columns of sixteen pixels: eight rows from `r0`, then eight from `r8`.
///
/// # Safety
///
/// Four bytes are readable in each of the eight rows from `r0` and from `r8`.
#[inline(always)]
unsafe fn load_16x4(r0: *const u8, r8: *const u8, stride: isize) -> [v128; 4] {
    // Every fourth row.
    let rows = [0, 1, 2, 3].map(|y| {
        // SAFETY: the caller guarantees rows 0 to 7 from both.
        unsafe {
            let row = v128_load32_zero(r0.offset(y * stride).cast());
            let row = v128_load32_lane::<1>(row, r0.offset((y + 4) * stride).cast());
            let row = v128_load32_lane::<2>(row, r8.offset(y * stride).cast());
            v128_load32_lane::<3>(row, r8.offset((y + 4) * stride).cast())
        }
    });
    transpose_4x4x4(rows)
}

/// Transposes four columns back and stores them.
///
/// # Safety
///
/// Four bytes are writable in each of the eight rows from `r0` and from `r8`.
#[inline(always)]
unsafe fn store_16x4(columns: [v128; 4], r0: *mut u8, r8: *mut u8, stride: isize) {
    for (y, row) in (0..).zip(transpose_4x4x4(columns)) {
        // SAFETY: the caller guarantees rows 0 to 7 from both.
        unsafe {
            v128_store32_lane::<0>(row, r0.offset(y * stride).cast());
            v128_store32_lane::<1>(row, r0.offset((y + 4) * stride).cast());
            v128_store32_lane::<2>(row, r8.offset(y * stride).cast());
            v128_store32_lane::<3>(row, r8.offset((y + 4) * stride).cast());
        }
    }
}

/// Interleaves four registers byte by byte.
#[inline(always)]
fn interleave_4(a: v128, b: v128, c: v128, d: v128) -> [v128; 4] {
    let zip = |a, b| {
        (
            i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b),
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(a, b),
        )
    };
    let ((ac_lo, ac_hi), (bd_lo, bd_hi)) = (zip(a, c), zip(b, d));
    let ((r0, r1), (r2, r3)) = (zip(ac_lo, bd_lo), zip(ac_hi, bd_hi));
    [r0, r1, r2, r3]
}

/// Transposes 16x16 pixels.
#[inline(always)]
fn transpose_16x16(rows: [v128; 16]) -> [v128; 16] {
    // The numbers of a pixel's row and column are four bits each. This moves the first
    // two bits of the eight to the end, so that twice swaps the numbers.
    let pass = |r: [v128; 16]| {
        let [
            r0,
            r1,
            r2,
            r3,
            r4,
            r5,
            r6,
            r7,
            r8,
            r9,
            r10,
            r11,
            r12,
            r13,
            r14,
            r15,
        ] = r;
        let [a0, a1, a2, a3] = interleave_4(r0, r4, r8, r12);
        let [b0, b1, b2, b3] = interleave_4(r1, r5, r9, r13);
        let [c0, c1, c2, c3] = interleave_4(r2, r6, r10, r14);
        let [d0, d1, d2, d3] = interleave_4(r3, r7, r11, r15);
        [
            a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3,
        ]
    };
    pass(pass(rows))
}

/// Transposes the 8x8 pixels in each half. That is its own inverse.
#[inline(always)]
fn transpose_8x8x2(rows: [v128; 8]) -> [v128; 8] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let [a0, a1, a2, a3] = transpose_4x4x4([r0, r1, r2, r3]);
    let [b0, b1, b2, b3] = transpose_4x4x4([r4, r5, r6, r7]);
    let low = |a, b| i32x4_shuffle::<0, 4, 2, 6>(a, b);
    let high = |a, b| i32x4_shuffle::<1, 5, 3, 7>(a, b);
    [
        low(a0, b0),
        low(a1, b1),
        low(a2, b2),
        low(a3, b3),
        high(a0, b0),
        high(a1, b1),
        high(a2, b2),
        high(a3, b3),
    ]
}

//------------------------------------------------------------------------------
// Complex In-loop filtering (Paragraph 15.3)

// on macroblock edges

unsafe fn v_filter16(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    let thresholds = Thresholds::new(thresh, ithresh, hev_thresh);
    // SAFETY: `LumaFilterFn` promises four rows of sixteen bytes on each side of
    // `off`. Rows -4 to 3 are read, -3 to 2 written.
    unsafe {
        let p = buf.as_mut_ptr().add(off);
        let before = load_rows(p.offset(-4 * stride), stride);
        let after = load_rows(p, stride);
        let ([_, p2, p1, p0], [q0, q1, q2, _]) = (before, after);
        let rows = do_filter6([p2, p1, p0, q0, q1, q2], masks(before, after, thresholds));
        store_rows(rows, p.offset(-3 * stride), stride);
    }
}

/// # Safety
///
/// For the eight rows from `r0` and the eight from `r8`, the four bytes before and the
/// four from there are readable and writable.
#[inline(always)]
unsafe fn h_edge(r0: *mut u8, r8: *mut u8, stride: isize, thresholds: Thresholds) {
    // SAFETY: columns -4 to 3 are read and written, which the caller guarantees.
    unsafe {
        let (b0, b8) = (r0.sub(4), r8.sub(4));
        let before = load_16x4(b0, b8, stride);
        let after = load_16x4(r0, r8, stride);
        let ([p3, p2, p1, p0], [q0, q1, q2, q3]) = (before, after);
        let [p2, p1, p0, q0, q1, q2] =
            do_filter6([p2, p1, p0, q0, q1, q2], masks(before, after, thresholds));
        store_16x4([p3, p2, p1, p0], b0, b8, stride);
        store_16x4([q0, q1, q2, q3], r0, r8, stride);
    }
}

unsafe fn h_filter16(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    let thresholds = Thresholds::new(thresh, ithresh, hev_thresh);
    // SAFETY: `LumaFilterFn` promises four bytes before `off` and sixteen rows of
    // sixteen bytes from it, so four bytes on each side of every row.
    unsafe {
        let p = buf.as_mut_ptr().add(off);
        h_edge(p, p.offset(8 * stride), stride, thresholds);
    }
}

// on three inner edges

unsafe fn v_filter16i(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    let thresholds = Thresholds::new(thresh, ithresh, hev_thresh);
    // SAFETY: `LumaFilterFn` promises sixteen rows of sixteen bytes from `off`. Rows 0
    // to 15 are read, 2 to 13 written.
    unsafe {
        let mut p = buf.as_mut_ptr().add(off);
        let mut before = load_rows(p, stride);
        for _ in 0..3 {
            p = p.offset(4 * stride);
            let after = load_rows(p, stride);
            let ([_, _, p1, p0], [q0, q1, q2, q3]) = (before, after);
            let [p1, p0, q0, q1] = do_filter4([p1, p0, q0, q1], masks(before, after, thresholds));
            store_rows([p1, p0, q0, q1], p.offset(-2 * stride), stride);
            // What was just filtered lies before the next edge.
            before = [q0, q1, q2, q3];
        }
    }
}

unsafe fn h_filter16i(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    let thresholds = Thresholds::new(thresh, ithresh, hev_thresh);
    // SAFETY: `LumaFilterFn` promises sixteen rows of sixteen bytes from `off`, which
    // are read and written, columns 0, 1, 14 and 15 as they were.
    unsafe {
        let p = buf.as_mut_ptr().add(off);
        store_rows(
            transpose_16x16(inner_edges(load_columns(p, stride), thresholds)),
            p,
            stride,
        );
    }
}

/// The columns of sixteen rows of sixteen pixels.
///
/// # Safety
///
/// Sixteen bytes are readable in each of the sixteen rows from `p`.
#[inline(always)]
unsafe fn load_columns(p: *const u8, stride: isize) -> [v128; 16] {
    // SAFETY: the caller guarantees rows 0 to 15.
    let [
        [r0, r1, r2, r3],
        [r4, r5, r6, r7],
        [r8, r9, r10, r11],
        [r12, r13, r14, r15],
    ] = unsafe {
        [
            load_rows(p, stride),
            load_rows(p.offset(4 * stride), stride),
            load_rows(p.offset(8 * stride), stride),
            load_rows(p.offset(12 * stride), stride),
        ]
    };
    transpose_16x16([
        r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
    ])
}

/// Filters the three edges inside sixteen columns.
#[inline(always)]
fn inner_edges(columns: [v128; 16], thresholds: Thresholds) -> [v128; 16] {
    let [
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        c9,
        c10,
        c11,
        c12,
        c13,
        c14,
        c15,
    ] = columns;
    let edge = |p3, p2, p1, p0, q0, q1, q2, q3| {
        let masks = masks([p3, p2, p1, p0], [q0, q1, q2, q3], thresholds);
        do_filter4([p1, p0, q0, q1], masks)
    };
    // What was just filtered lies before the next edge.
    let [c2, c3, c4, c5] = edge(c0, c1, c2, c3, c4, c5, c6, c7);
    let [c6, c7, c8, c9] = edge(c4, c5, c6, c7, c8, c9, c10, c11);
    let [c10, c11, c12, c13] = edge(c8, c9, c10, c11, c12, c13, c14, c15);
    [
        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15,
    ]
}

// on the macroblock edge and the three inner ones
//
// The macroblock is transposed as a whole and written in whole rows, which is how the
// filters of the horizontal edges read it next. A load of sixteen bytes that were just
// stored in parts would have to wait for them.

unsafe fn h_filters16(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    let outer = Thresholds::new(thresh + 4, ithresh, hev_thresh);
    let inner = Thresholds::new(thresh, ithresh, hev_thresh);
    // SAFETY: `LumaFilterFn` promises four bytes before `off` and sixteen rows of
    // sixteen bytes from it. These are read and written, columns -4, 14 and 15 as they
    // were.
    unsafe {
        let p = buf.as_mut_ptr().add(off);
        let (b0, b8) = (p.sub(4), p.sub(4).offset(8 * stride));
        let before = load_16x4(b0, b8, stride);
        let mut columns = load_columns(p, stride);

        let [c0, c1, c2, c3, ..] = columns;
        let [p3, p2, p1, p0] = before;
        let [p2, p1, p0, c0, c1, c2] = do_filter6(
            [p2, p1, p0, c0, c1, c2],
            masks(before, [c0, c1, c2, c3], outer),
        );
        store_16x4([p3, p2, p1, p0], b0, b8, stride);
        [columns[0], columns[1], columns[2]] = [c0, c1, c2];
        store_rows(transpose_16x16(inner_edges(columns, inner)), p, stride);
    }
}

unsafe fn h_filters8(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    let outer = Thresholds::new(thresh + 4, ithresh, hev_thresh);
    let inner = Thresholds::new(thresh, ithresh, hev_thresh);
    // SAFETY: `ChromaFilterFn` promises, in each plane, four bytes before `off` and
    // eight rows of eight bytes from it. These are read and written, columns -4, 6 and
    // 7 as they were.
    unsafe {
        let u = u.as_mut_ptr().add(off);
        let v = v.as_mut_ptr().add(off);
        let before = load_16x4(u.sub(4), v.sub(4), stride);
        let [r0, r1, r2, r3] = load_uv_rows(u, v, stride);
        let [r4, r5, r6, r7] = load_uv_rows(u.offset(4 * stride), v.offset(4 * stride), stride);
        let [c0, c1, c2, c3, c4, c5, c6, c7] = transpose_8x8x2([r0, r1, r2, r3, r4, r5, r6, r7]);

        let [p3, p2, p1, p0] = before;
        let [p2, p1, p0, c0, c1, c2] = do_filter6(
            [p2, p1, p0, c0, c1, c2],
            masks(before, [c0, c1, c2, c3], outer),
        );
        let [c2, c3, c4, c5] = do_filter4(
            [c2, c3, c4, c5],
            masks([c0, c1, c2, c3], [c4, c5, c6, c7], inner),
        );

        store_16x4([p3, p2, p1, p0], u.sub(4), v.sub(4), stride);
        let rows = transpose_8x8x2([c0, c1, c2, c3, c4, c5, c6, c7]);
        store_uv_rows(rows, u, v, stride);
    }
}

// 8-pixels wide variant, for chroma filtering

unsafe fn v_filter8(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    let thresholds = Thresholds::new(thresh, ithresh, hev_thresh);
    // SAFETY: `ChromaFilterFn` promises, in each plane, four rows before `off` and
    // eight rows of eight bytes from it. Rows -4 to 3 are read, -3 to 2 written.
    unsafe {
        let u = u.as_mut_ptr().add(off);
        let v = v.as_mut_ptr().add(off);
        let before = load_uv_rows(u.offset(-4 * stride), v.offset(-4 * stride), stride);
        let after = load_uv_rows(u, v, stride);
        let ([_, p2, p1, p0], [q0, q1, q2, _]) = (before, after);
        let rows = do_filter6([p2, p1, p0, q0, q1, q2], masks(before, after, thresholds));
        store_uv_rows(rows, u.offset(-3 * stride), v.offset(-3 * stride), stride);
    }
}

unsafe fn h_filter8(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let thresholds = Thresholds::new(thresh, ithresh, hev_thresh);
    // SAFETY: `ChromaFilterFn` promises, in each plane, four bytes before `off` and
    // eight rows of eight bytes from it, so four bytes on each side of every row.
    unsafe {
        h_edge(
            u.as_mut_ptr().add(off),
            v.as_mut_ptr().add(off),
            stride as isize,
            thresholds,
        );
    }
}

unsafe fn v_filter8i(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    let thresholds = Thresholds::new(thresh, ithresh, hev_thresh);
    // SAFETY: `ChromaFilterFn` promises eight rows of eight bytes from `off` in each
    // plane. Rows 0 to 7 are read, 2 to 5 written.
    unsafe {
        let u = u.as_mut_ptr().add(off);
        let v = v.as_mut_ptr().add(off);
        let before = load_uv_rows(u, v, stride);
        let after = load_uv_rows(u.offset(4 * stride), v.offset(4 * stride), stride);
        let ([_, _, p1, p0], [q0, q1, _, _]) = (before, after);
        let rows = do_filter4([p1, p0, q0, q1], masks(before, after, thresholds));
        store_uv_rows(rows, u.offset(2 * stride), v.offset(2 * stride), stride);
    }
}

unsafe fn h_filter8i(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let stride = stride as isize;
    let thresholds = Thresholds::new(thresh, ithresh, hev_thresh);
    // SAFETY: `ChromaFilterFn` promises eight rows of eight bytes from `off` in each
    // plane. Columns 0 to 7 are read, 2 to 5 written.
    unsafe {
        let u = u.as_mut_ptr().add(off);
        let v = v.as_mut_ptr().add(off);
        let before = load_16x4(u, v, stride);
        let after = load_16x4(u.add(4), v.add(4), stride);
        let ([_, _, p1, p0], [q0, q1, _, _]) = (before, after);
        let columns = do_filter4([p1, p0, q0, q1], masks(before, after, thresholds));
        store_16x4(columns, u.add(2), v.add(2), stride);
    }
}
