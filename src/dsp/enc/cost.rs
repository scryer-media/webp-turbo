// Ported from libwebp 1.6.0 (4fa2191): src/dsp/cost.c, src/enc/cost_enc.h
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the costs are indexed by band
// instead of through a table of pointers indexed by coefficient, and include the
// fixed cost of the levels that have an entry of their own.

//! The cost of coding levels and blocks.

use std::hint::select_unpredictable;

use super::*;

/// The cost of coding `bit` with a probability of `proba / 256` for zero.
#[inline(always)]
pub(crate) fn bit_cost(bit: bool, proba: u8) -> i32 {
    i32::from(ENTROPY_COST[usize::from(if bit { 255 - proba } else { proba })])
}

/// The part of the cost of `level` that is not in a `CostArray`: for the levels
/// that share an entry, what does not depend on the probabilities.
#[inline(always)]
pub(crate) fn unshared_cost(level: usize) -> i32 {
    if level < MAX_VARIABLE_LEVEL {
        0
    } else {
        i32::from(LEVEL_FIXED_COSTS[level % LEVEL_FIXED_COSTS.len()])
    }
}

/// The cost of coding `level`, which must not be negative.
#[inline(always)]
pub(crate) fn level_cost(table: &[u16; MAX_VARIABLE_LEVEL + 1], level: usize) -> i32 {
    unshared_cost(level) + i32::from(table[level.min(MAX_VARIABLE_LEVEL)])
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

const TABLE_SIZE: usize = MAX_VARIABLE_LEVEL + 1;
const NUM_COSTS: usize = NUM_BANDS * NUM_CTX * TABLE_SIZE;

/// The place of a cost in a `CostArray` seen as one row is the start for its
/// position, its context times this, and the level or `MAX_VARIABLE_LEVEL`.
#[allow(dead_code)]
pub(super) const CTX_STRIDE: u16 = TABLE_SIZE as u16;

/// Where the costs of the band of each coefficient start.
#[allow(dead_code)]
pub(super) const BAND_START: [u16; 16] = {
    let mut start = [0; 16];
    let mut n = 0;
    while n < 16 {
        start[n] = ENC_BANDS[n] as u16 * (NUM_CTX * TABLE_SIZE) as u16;
        n += 1;
    }
    start
};

/// The second half of the vector versions of [`get_residual_cost`].
///
/// `places` has the place of the cost of each coefficient after the first, and 0
/// for the coefficients that are not coded. `has_shared` is whether a level is
/// `MAX_VARIABLE_LEVEL` or more.
///
/// The number of levels is as good as random, and a branch on it costs more than
/// adding up too many. The costs that do not count are all the one at place 0,
/// which is taken off again.
///
/// # Safety
///
/// Every place must be less than the number of costs.
#[allow(dead_code)]
#[inline(always)]
pub(super) unsafe fn residual_cost_at(
    ctx0: usize,
    res: &Vp8Residual,
    places: &mut [u16; 16],
    has_shared: bool,
) -> i32 {
    let (first, ctx0) = (res.first % 2, ctx0 % NUM_CTX);
    let level = |n: usize| usize::from(res.coeffs[n].unsigned_abs());
    let coded = res.last >= 0;
    // The end of the levels, and the context there.
    let end = (res.last + 1) as usize % 17;

    // The context of the first coefficient is not in the block.
    let place =
        usize::from(BAND_START[first]) + ctx0 * TABLE_SIZE + level(first).min(MAX_VARIABLE_LEVEL);
    places[first] = select_unpredictable(coded, place, 0) as u16;

    let costs: &[u16] = res.costs.as_flattened().as_flattened();
    let costs: &[u16; NUM_COSTS] = costs.first_chunk().unwrap_or_else(|| unreachable!());
    let sum = |places: &[u16; 8]| {
        places.iter().fold(0, |sum, &place| {
            debug_assert!(usize::from(place) < NUM_COSTS);
            // SAFETY: the caller promises that the places are within bounds. The
            // first one is by the remainders above, and as a level is limited to
            // the last of a table.
            sum + i32::from(unsafe { *costs.get_unchecked(usize::from(place)) })
        })
    };
    let halves = places.as_chunks::<8>().0;
    let mut cost = sum(&halves[0]);
    let mut others = 8 + first as i32 - end as i32;
    if end > 8 {
        cost += sum(&halves[1]);
        others += 8;
    }
    let others = select_unpredictable(coded, others, 8);
    cost -= others * i32::from(costs[0]);
    if has_shared {
        cost += (first..end).map(|n| unshared_cost(level(n))).sum::<i32>();
    }

    // bit_cost(1, p0) is already incorporated in the tables, but only if ctx != 0
    // (as required by the syntax). For ctx0 == 0, we need to add it here or it'll
    // be missing.
    let p0 = res.prob[first][ctx0][0];
    cost += select_unpredictable(coded & (ctx0 == 0), bit_cost(true, p0), 0);
    let ctx = level(end.saturating_sub(1)).min(2);
    let p_end = res.prob[usize::from(ENC_BANDS[end]) % NUM_BANDS][ctx][0];
    let p_end = select_unpredictable(coded, p_end, p0);
    cost + select_unpredictable(end < 16, bit_cost(false, p_end), 0)
}

pub(super) fn last_non_zero(coeffs: &[i16; 16]) -> i32 {
    let mut last = -1;
    for (n, four) in coeffs.as_chunks::<4>().0.iter().enumerate() {
        // In one number, the last coefficient on top.
        let [a, b, c, d] = four.map(|c| u64::from(c as u16));
        let four = a | b << 16 | c << 32 | d << 48;
        if four != 0 {
            last = 4 * n as i32 + 3 - (four.leading_zeros() / 16) as i32;
        }
    }
    last
}
