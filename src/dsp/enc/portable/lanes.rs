// Ported from libwebp 1.6.0 (4fa2191): src/dsp/enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; every step is done for all
// blocks before the next one; the clipping table is a clamp.

//! Kernels in plain Rust that do many 4x4 blocks at once, for the compiler to
//! make vector code of.
//!
//! The blocks are next to each other in four long rows. Without vectors the
//! kernels of [`super`], which do one block after the other, are faster.

use super::super::*;
use super::{mul1, mul2};

/// Four rows of `N` numbers, which are `N / 4` blocks.
type Rows<T, const N: usize> = [[T; N]; 4];

/// The length of a row that has a block for each prediction of a 4x4 block.
const MODES: usize = 4 * NUM_BMODES;

/// Swaps rows and columns of every block.
#[inline(always)]
fn turn<T: Copy + Default, const N: usize>(rows: &Rows<T, N>) -> Rows<T, N> {
    let mut out = [[T::default(); N]; 4];
    let [r0, r1, r2, r3] = rows.each_ref().map(|row| row.as_chunks::<4>().0);
    let [o0, o1, o2, o3] = out.each_mut().map(|row| row.as_chunks_mut::<4>().0);
    for i in 0..N / 4 {
        o0[i] = [r0[i][0], r1[i][0], r2[i][0], r3[i][0]];
        o1[i] = [r0[i][1], r1[i][1], r2[i][1], r3[i][1]];
        o2[i] = [r0[i][2], r1[i][2], r2[i][2], r3[i][2]];
        o3[i] = [r0[i][3], r1[i][3], r2[i][3], r3[i][3]];
    }
    out
}

/// The same block for each prediction.
#[inline(always)]
fn repeated(src: &[u8]) -> Rows<u8, MODES> {
    let mut out = [[0; MODES]; 4];
    let src = &src[..3 * BPS + 4];
    for (out, row) in out.iter_mut().zip(src.chunks(BPS)) {
        for out in out.as_chunks_mut::<4>().0 {
            out.copy_from_slice(&row[..4]);
        }
    }
    out
}

/// The predictions, in the order of the modes.
#[inline(always)]
fn predictions(preds: &[u8]) -> Rows<u8, MODES> {
    let mut out = [[0; MODES]; 4];
    for (n, pair) in I4_PAIRS.into_iter().enumerate() {
        let pair = &preds[pair..][..3 * BPS + 8];
        for (out, row) in out.iter_mut().zip(pair.chunks(BPS)) {
            out[8 * n..][..8].copy_from_slice(&row[..8]);
        }
    }
    out
}

//------------------------------------------------------------------------------
// Transforms (Paragraph 14.4)

/// Transforms differences of two pixels. The sums fit in 16 bits, the products
/// do not.
#[inline(always)]
fn ftransform<const N: usize>(diff: &Rows<i16, N>) -> Rows<i16, N> {
    let d = turn(diff);
    let mut tmp = [[0; N]; 4];
    for i in 0..N {
        let [d0, d1, d2, d3] = [d[0][i], d[1][i], d[2][i], d[3][i]];
        let (a0, a1) = (d0 + d3, d1 + d2); // [-510,510]
        let (a2, a3) = (i32::from(d1 - d2), i32::from(d0 - d3));
        tmp[0][i] = (a0 + a1) * 8; // [-8160,8160]
        tmp[1][i] = ((a2 * 2217 + a3 * 5352 + 1812) >> 9) as i16; // [-7536,7542]
        tmp[2][i] = (a0 - a1) * 8;
        tmp[3][i] = ((a3 * 2217 - a2 * 5352 + 937) >> 9) as i16;
    }
    let tmp = turn(&tmp);
    let mut out = [[0; N]; 4];
    for i in 0..N {
        let [t0, t1, t2, t3] = [tmp[0][i], tmp[1][i], tmp[2][i], tmp[3][i]];
        let [a0, a1, a2, a3] = [t0 + t3, t1 + t2, t1 - t2, t0 - t3].map(i32::from);
        out[0][i] = ((a0 + a1 + 7) >> 4) as i16;
        out[1][i] = (((a2 * 2217 + a3 * 5352 + 12000) >> 16) + i32::from(a3 != 0)) as i16;
        out[2][i] = ((a0 - a1 + 7) >> 4) as i16;
        out[3][i] = ((a3 * 2217 - a2 * 5352 + 51000) >> 16) as i16;
    }
    out
}

/// Histogram of the transformed difference of two sets of blocks.
pub(in crate::dsp::enc) fn collect_histogram(
    reference: &[u8],
    pred: &[u8],
    start_block: usize,
    end_block: usize,
) -> Vp8Histogram {
    /// Half of a luma block, or both chroma blocks.
    const BLOCKS: usize = 8;
    const LANES: usize = 4 * BLOCKS;
    let mut distribution = [0; MAX_COEFF_THRESH + 1];
    let (groups, rest) = DSP_SCAN[start_block..end_block].as_chunks::<BLOCKS>();
    for group in groups {
        let mut diff = [[0; LANES]; 4];
        for (n, &scan) in group.iter().enumerate() {
            let (a, b) = (
                &reference[scan..][..3 * BPS + 4],
                &pred[scan..][..3 * BPS + 4],
            );
            for (y, row) in diff.iter_mut().enumerate() {
                for x in 0..4 {
                    row[4 * n + x] = i16::from(a[y * BPS + x]) - i16::from(b[y * BPS + x]);
                }
            }
        }
        // Convert coefficients to bin.
        for row in &ftransform(&diff) {
            let bins = row.map(|c| (c.unsigned_abs() >> 3).min(MAX_COEFF_THRESH as u16));
            for bin in bins {
                distribution[usize::from(bin) % (MAX_COEFF_THRESH + 1)] += 1;
            }
        }
    }
    for &scan in rest {
        super::count_bins(&reference[scan..], &pred[scan..], &mut distribution);
    }
    set_histogram_data(&distribution)
}

/// One pass of the inverse transform.
#[inline(always)]
fn inverse_pass<const N: usize>(rows: &Rows<i32, N>, round: i32, shift: u32) -> Rows<i32, N> {
    let mut out = [[0; N]; 4];
    for i in 0..N {
        let dc = rows[0][i] + round;
        let a = dc + rows[2][i];
        let b = dc - rows[2][i];
        let c = mul2(rows[1][i]) - mul1(rows[3][i]);
        let d = mul1(rows[1][i]) + mul2(rows[3][i]);
        out[0][i] = (a + d) >> shift;
        out[1][i] = (b + c) >> shift;
        out[2][i] = (b - c) >> shift;
        out[3][i] = (a - d) >> shift;
    }
    out
}

/// What the coefficients add to the predictions.
#[inline(always)]
fn itransform(coeffs: &I4Coeffs) -> Rows<i32, MODES> {
    let mut rows = [[0; MODES]; 4];
    for (y, row) in rows.iter_mut().enumerate() {
        for (out, block) in row.as_chunks_mut::<4>().0.iter_mut().zip(coeffs) {
            *out = block.as_chunks::<4>().0[y].map(i32::from);
        }
    }
    let columns = turn(&inverse_pass(&rows, 0, 0));
    turn(&inverse_pass(&columns, 4, 3))
}

//------------------------------------------------------------------------------
// Texture distortion

/// One pass of the Hadamard transform.
#[inline(always)]
fn hadamard<const N: usize>(rows: &Rows<i16, N>) -> Rows<i16, N> {
    let mut out = [[0; N]; 4];
    for i in 0..N {
        let a0 = rows[0][i] + rows[2][i];
        let a1 = rows[1][i] + rows[3][i];
        let a2 = rows[1][i] - rows[3][i];
        let a3 = rows[0][i] - rows[2][i];
        out[0][i] = a0 + a1;
        out[1][i] = a3 + a2;
        out[2][i] = a3 - a2;
        out[3][i] = a0 - a1;
    }
    out
}

/// The absolute values of the transformed pixels, with rows and columns swapped.
#[inline(always)]
fn spectrum<const N: usize>(pixels: &Rows<u8, N>) -> Rows<i16, N> {
    let mut rows = [[0; N]; 4];
    for (row, pixels) in rows.iter_mut().zip(pixels) {
        for i in 0..N {
            row[i] = i16::from(pixels[i]);
        }
    }
    // Within 16 times 255.
    let mut out = hadamard(&turn(&hadamard(&rows)));
    for value in out.as_flattened_mut() {
        *value = value.abs();
    }
    out
}

/// The spectral distortion of every block. `w` is symmetric, so that it does not
/// matter that rows and columns are swapped, and its values are below 1 << 15.
#[inline(always)]
fn distortions<const N: usize>(
    a: &Rows<u8, N>,
    b: &Rows<u8, N>,
    w: &[u16; 16],
) -> impl Iterator<Item = i32> + use<N> {
    let mut sums = [0; N];
    let (a, b) = (spectrum(a), spectrum(b));
    for ((a, b), w) in a.iter().zip(&b).zip(w.as_chunks::<4>().0) {
        let mut weights = [0; N];
        weights.as_chunks_mut().0.fill(w.map(|w| w as i16));
        for i in 0..N {
            sums[i] += i32::from(b[i] - a[i]) * i32::from(weights[i]);
        }
    }
    (0..N / 4).map(move |n| sums[4 * n..][..4].iter().sum::<i32>().abs() >> 5)
}

pub(in crate::dsp::enc) fn disto16x16(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    // The sixteen blocks in one row.
    let blocks = |pixels: &[u8]| {
        let mut rows = [[0; 64]; 4];
        for (y, pixels) in pixels[..15 * BPS + 16].chunks(BPS).enumerate() {
            rows[y % 4][y / 4 * 16..][..16].copy_from_slice(&pixels[..16]);
        }
        rows
    };
    distortions(&blocks(a), &blocks(b), w).sum()
}

//------------------------------------------------------------------------------
// All predictions of a 4x4 block

pub(in crate::dsp::enc) fn transform_modes(src: &[u8], preds: &[u8], out: &mut I4Coeffs) {
    let (src, preds) = (repeated(src), predictions(preds));
    let mut diff = [[0; MODES]; 4];
    for (diff, (src, preds)) in diff.iter_mut().zip(src.iter().zip(&preds)) {
        for i in 0..MODES {
            diff[i] = i16::from(src[i]) - i16::from(preds[i]);
        }
    }
    let coeffs = ftransform(&diff);
    for (y, row) in coeffs.iter().enumerate() {
        for (out, coeffs) in out.iter_mut().zip(row.as_chunks::<4>().0) {
            out.as_chunks_mut().0[y] = *coeffs;
        }
    }
}

pub(in crate::dsp::enc) fn score_modes(
    src: &[u8],
    preds: &[u8],
    coeffs: &I4Coeffs,
    weights: Option<&[u16; 16]>,
    out: &mut I4Scores,
) {
    let (src, mut blocks) = (repeated(src), predictions(preds));
    let mut errors = [0; MODES];
    for ((row, residual), src) in blocks.iter_mut().zip(&itransform(coeffs)).zip(&src) {
        for i in 0..MODES {
            row[i] = (i32::from(row[i]) + residual[i]).clamp(0, 255) as u8;
        }
        for i in 0..MODES {
            let diff = i32::from(i16::from(src[i]) - i16::from(row[i]));
            errors[i] += diff * diff;
        }
    }
    for (sse, errors) in out.sse.iter_mut().zip(errors.as_chunks::<4>().0) {
        *sse = errors.iter().sum();
    }
    for (y, row) in blocks.iter().enumerate() {
        for (samples, row) in out.samples.iter_mut().zip(row.as_chunks().0) {
            samples[y] = *row;
        }
    }
    out.disto = [0; NUM_BMODES];
    if let Some(weights) = weights {
        for (disto, value) in out
            .disto
            .iter_mut()
            .zip(distortions(&src, &blocks, weights))
        {
            *disto = value;
        }
    }
}
