// Ported from libwebp 1.6.0 (4fa2191): src/dsp/cost.c, src/enc/cost_enc.h
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the costs are indexed by band
// instead of through a table of pointers indexed by coefficient.

//! The cost of coding levels and blocks.

use super::*;

/// The cost of coding `bit` with a probability of `proba / 256` for zero.
#[inline(always)]
pub(crate) fn bit_cost(bit: bool, proba: u8) -> i32 {
    i32::from(ENTROPY_COST[usize::from(if bit { 255 - proba } else { proba })])
}

/// The cost of coding `level`, which must not be negative.
#[inline(always)]
pub(crate) fn level_cost(table: &[u16; MAX_VARIABLE_LEVEL + 1], level: usize) -> i32 {
    i32::from(LEVEL_FIXED_COSTS[level]) + i32::from(table[level.min(MAX_VARIABLE_LEVEL)])
}

pub(super) fn get_residual_cost(ctx0: usize, res: &Vp8Residual) -> i32 {
    let mut n = res.first;
    // should be prob[ENC_BANDS[n]], but it's equivalent for n=0 or 1
    let p0 = res.prob[n][ctx0][0];
    if res.last < 0 {
        return bit_cost(false, p0);
    }
    let last = res.last as usize;
    let mut t = &res.costs[usize::from(ENC_BANDS[n])][ctx0];
    // bit_cost(1, p0) is already incorporated in t[] tables, but only if ctx != 0
    // (as required by the syntax). For ctx0 == 0, we need to add it here or it'll
    // be missing during the loop.
    let mut cost = if ctx0 == 0 { bit_cost(true, p0) } else { 0 };
    while n < last {
        let v = usize::from(res.coeffs[n].unsigned_abs());
        cost += level_cost(t, v);
        t = &res.costs[usize::from(ENC_BANDS[n + 1])][v.min(2)];
        n += 1;
    }
    // Last coefficient is always non-zero
    let v = usize::from(res.coeffs[n].unsigned_abs());
    debug_assert!(v != 0);
    cost += level_cost(t, v);
    if n < 15 {
        let b = usize::from(ENC_BANDS[n + 1]);
        let ctx = if v == 1 { 1 } else { 2 };
        cost += bit_cost(false, res.prob[b][ctx][0]);
    }
    cost
}

/// The second half of the vector versions of [`get_residual_cost`], from the
/// contexts (0, 1, 2), the clamped and the full levels.
#[allow(dead_code)]
#[inline(always)]
pub(super) fn residual_cost_from_levels(
    ctx0: usize,
    res: &Vp8Residual,
    ctxs: &[u8; 16],
    levels: &[u8; 16],
    abs_levels: &[i16; 16],
) -> i32 {
    let mut n = res.first;
    // should be prob[ENC_BANDS[n]], but it's equivalent for n=0 or 1
    let p0 = res.prob[n][ctx0][0];
    if res.last < 0 {
        return bit_cost(false, p0);
    }
    let last = res.last as usize;
    let cost_of = |t: &[u16; MAX_VARIABLE_LEVEL + 1], n: usize| {
        // simplified level_cost()
        i32::from(LEVEL_FIXED_COSTS[abs_levels[n] as usize]) + i32::from(t[usize::from(levels[n])])
    };
    let mut t = &res.costs[usize::from(ENC_BANDS[n])][ctx0];
    // bit_cost(1, p0) is already incorporated in t[] tables, but only if ctx != 0
    // (as required by the syntax). For ctx0 == 0, we need to add it here or it'll
    // be missing during the loop.
    let mut cost = if ctx0 == 0 { bit_cost(true, p0) } else { 0 };
    while n < last {
        cost += cost_of(t, n);
        t = &res.costs[usize::from(ENC_BANDS[n + 1])][usize::from(ctxs[n])];
        n += 1;
    }
    // Last coefficient is always non-zero
    cost += cost_of(t, n);
    if n < 15 {
        let b = usize::from(ENC_BANDS[n + 1]);
        cost += bit_cost(false, res.prob[b][usize::from(ctxs[n])][0]);
    }
    cost
}

pub(super) fn last_non_zero(coeffs: &[i16; 16]) -> i32 {
    coeffs
        .iter()
        .rposition(|&c| c != 0)
        .map_or(-1, |n| n as i32)
}
