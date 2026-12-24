// Ported from libwebp 1.6.0 (4fa2191): src/enc/quant_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; coefficients that can only
// become zero are passed over at once, with the sums of what their zeros cost;
// the levels of a path are a bit each instead of a chain of nodes.

//! Trellis-optimized quantization.

use std::hint::select_unpredictable;

use super::cost::bit_cost;
use super::*;

/// The scale of the distortion against the rate.
const RD_DISTO_MULT: i32 = 256;

const WEIGHT_TRELLIS: [u8; 16] = [30, 27, 19, 11, 27, 24, 17, 10, 19, 17, 12, 8, 11, 10, 8, 6];

/// The score of a dead node.
const MAX_COST: i64 = 0x7f_ffff_ffff_ffff;

/// The most a value of `TrellisCoeffs::levels` can be, for `MAX_LEVEL` and
/// nothing above it.
pub(super) const MAX_TWICE_LEVEL: u16 = 2 * MAX_LEVEL as u16;

/// What it costs to stop coding, or to code zeros, for one type of blocks.
#[derive(Clone, Copy)]
pub(crate) struct TrellisCosts {
    /// What saying that there are levels adds without a non-zero neighbour. It
    /// is part of the level costs otherwise.
    start: i32,
    positions: [Position; 16],
    /// By position and context, of which there are only three.
    after: [[AfterLevel; 4]; 17],
}

/// What depends on the position alone.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Position {
    /// The cost of all zeros before this one, if they follow another zero.
    zeros: i32,
    /// The weight of the squared error.
    weight: i32,
    /// Where the level costs of the band start in a flattened `CostArray`.
    /// At most `MAX_BAND_START`.
    band_start: u32,
}

#[derive(Clone, Copy)]
struct AfterLevel {
    /// The cost of ending the block before this position.
    end: i32,
    /// The cost of a zero here, less the `zeros` of the next position.
    zero: i32,
}

/// The number of variable costs for one band and context.
const TABLE_SIZE: usize = MAX_VARIABLE_LEVEL + 1;
const MAX_BAND_START: usize = (NUM_BANDS - 1) * NUM_CTX * TABLE_SIZE;

impl TrellisCosts {
    /// Without any costs.
    pub(crate) const EMPTY: Self = {
        let mut positions = [Position {
            zeros: 0,
            weight: 0,
            band_start: 0,
        }; 16];
        let mut n = 0;
        while n < 16 {
            let band = ENC_BANDS[n] as usize;
            positions[n].weight = RD_DISTO_MULT * WEIGHT_TRELLIS[ZIGZAG[n] as usize] as i32;
            positions[n].band_start = (band * NUM_CTX * TABLE_SIZE) as u32;
            assert!(band * NUM_CTX * TABLE_SIZE <= MAX_BAND_START);
            n += 1;
        }
        TrellisCosts {
            start: 0,
            positions,
            after: [[AfterLevel { end: 0, zero: 0 }; 4]; 17],
        }
    };

    /// For blocks that start with the coefficient `first`.
    pub(crate) fn new(first: usize, probas: &ProbaArray, costs: &CostArray) -> Self {
        let band = |n: usize| usize::from(ENC_BANDS[n]);
        let mut res = Self::EMPTY;
        res.start = bit_cost(true, probas[band(first)][0][0]);
        let mut zeros = 0;
        for n in 0..16 {
            res.positions[n].zeros = zeros;
            zeros += i32::from(costs[band(n)][0][0]);
            for ctx in 0..NUM_CTX {
                res.after[n][ctx] = AfterLevel {
                    end: bit_cost(false, probas[band(n)][ctx][0]),
                    zero: i32::from(costs[band(n)][ctx][0]) - zeros,
                };
            }
        }
        res
    }
}

/// How to quantize a block.
#[derive(Clone, Copy)]
pub(crate) struct Trellis<'a> {
    /// The first coefficient of the block, 0 or 1.
    pub(crate) first: usize,
    /// The number of neighbours with coefficients, at most 2.
    pub(crate) ctx0: usize,
    /// The variable costs of the levels.
    pub(crate) level_costs: &'a CostArray,
    pub(crate) costs: &'a TrellisCosts,
    pub(crate) mtx: &'a Vp8Matrix,
    pub(crate) lambda: i32,
}

/// The coefficients of a block in zigzag order.
pub(super) struct TrellisCoeffs {
    /// Absolute values, sharpened.
    pub(super) coeffs: [u16; 16],
    /// Twice the level that is rounded down, plus one if the next level is
    /// closer to the coefficient. At most `MAX_TWICE_LEVEL`.
    pub(super) levels: [u16; 16],
}

/// The positions, a bit each, where a path can have a level: those where it can
/// be other than zero and that are not too far behind the last interesting
/// coefficient.
#[inline(always)]
pub(super) fn positions(first: usize, nonzero: u32, interesting: u32) -> u32 {
    // we don't need to go inspect up to n = 16 coeffs. We can just go up
    // to last + 1 (inclusive) without losing much.
    let end = (32 - interesting.leading_zeros()).max(first as u32);
    nonzero & ((2 << end) - 1) & (0xffff << first)
}

/// Finds the best path. Returns the positions whose level is one above the one
/// that is rounded down, and in the high 16 bits only the last position of the
/// path; the levels behind that one are zero. If the best is to have no levels,
/// returns 0.
#[inline(always)]
pub(super) fn search(params: &Trellis, block: &TrellisCoeffs, positions: u32) -> u32 {
    let costs = params.costs;
    let q = &params.mtx.q;
    let level_costs = params.level_costs.as_flattened().as_flattened();
    let lambda = i64::from(params.lambda);
    let ctx0 = params.ctx0.min(2);
    let first = params.first.min(1);

    // If a coefficient was quantized to a value Q (using a neutral bias),
    // we test Q and Q + 1.
    // A node is a partial RD score, the context of the next level and the
    // positions with a level of Q + 1. The second source node is dead.
    let start = if ctx0 == 0 { costs.start } else { 0 };
    let mut scores = [i64::from(start) * lambda, MAX_COST];
    let mut ctxs = [ctx0; 2];
    let mut paths = [0, 0];
    // The position after these nodes, and what can come there.
    let mut next = first;
    let mut after = [costs.after[first][ctx0]; 2];

    // compute 'skip' score. This is the max score one can do.
    let mut best_score = i64::from(after[0].end) * lambda;
    let mut best_path = 0;

    // traverse trellis. There is no branch on the levels or the scores, which
    // could not be predicted.
    let mut positions = positions & 0xffff;
    while positions != 0 {
        let n = positions.trailing_zeros() as usize % 16;
        let bit = positions & positions.wrapping_neg();
        positions ^= bit;
        let position = &costs.positions[n];

        // Pass over the zeros before this position: they cost something, and
        // after them the context is 0.
        let adjacent = next == n;
        let zeros_lambda = select_unpredictable(adjacent, 0, lambda);
        let ctx_stride = select_unpredictable(adjacent, TABLE_SIZE, 0);
        next = n + 1;
        scores[0] += i64::from(after[0].zero + position.zeros) * zeros_lambda;
        scores[1] += i64::from(after[1].zero + position.zeros) * zeros_lambda;
        let row = &costs.after[next];

        let coeff = i32::from(block.coeffs[n]);
        let twice_level = usize::from(block.levels[n]);
        let level0 = twice_level / 2;

        // What the level costs after each node. Retain only the best one.
        // Dead nodes are automatically eliminated since their score can't be
        // better than the other one.
        let visit = |level: usize, value: i32| {
            // How much coding this level subtracts from the distortion of
            // coding zero: (coeff - level * q)^2 - coeff^2
            let delta_error = value.wrapping_mul(value.wrapping_sub(2 * coeff));
            let variable = level.min(MAX_VARIABLE_LEVEL);
            let cost = |ctx: usize| {
                level_costs[position.band_start as usize + ctx * ctx_stride + variable]
            };
            let score0 = scores[0] + i64::from(cost(ctxs[0])) * lambda;
            let score1 = scores[1] + i64::from(cost(ctxs[1])) * lambda;
            let second = score1 < score0;
            let base = i64::from(delta_error) * i64::from(position.weight)
                + i64::from(LEVEL_FIXED_COSTS[level % LEVEL_FIXED_COSTS.len()]) * lambda;
            let score = select_unpredictable(second, score1, score0) + base;
            let path = select_unpredictable(second, paths[1], paths[0]);
            (score, path)
        };
        let value0 = (level0 as i32).wrapping_mul(q[n].into());
        let (score0, path0) = visit(level0, value0);
        let (score1, path1) = visit(level0 + 1, value0 + i32::from(q[n]));
        // Unless the next level is closer, its node is dead.
        let score1 = select_unpredictable(twice_level % 2 != 0, score1, MAX_COST);

        scores = [score0, score1];
        paths = [path0, path1 | bit];
        ctxs = [level0.min(2), (level0 + 1).min(2)];
        after = [row[ctxs[0]], row[ctxs[1]]];

        // Now, record best terminal node (and thus best entry in the graph).
        let end = scores[0] + i64::from(after[0].end) * lambda;
        let better = (level0 != 0) & (end < best_score);
        best_score = select_unpredictable(better, end, best_score);
        best_path = select_unpredictable(better, paths[0] | bit << 16, best_path);
        let end = scores[1] + i64::from(after[1].end) * lambda;
        let better = end < best_score;
        best_score = select_unpredictable(better, end, best_score);
        best_path = select_unpredictable(better, paths[1] | bit << 16, best_path);
    }
    best_path
}

/// Replaces the coefficients of a block, at most 8192 each, by those that its
/// levels stand for, and writes the levels in zigzag order. The coefficient
/// before the first one, if any, becomes zero. All steps of the matrix but the
/// first have to be the same. Returns the number of levels that are not zero.
pub(super) fn trellis_quantize_block(
    input: &mut [i16; 16],
    out: &mut [i16; 16],
    params: &Trellis,
) -> u32 {
    let mtx = params.mtx;
    let mut block = TrellisCoeffs {
        coeffs: [0; 16],
        levels: [0; 16],
    };
    let thresh = mtx.q[1] / 2;
    let (mut nonzero, mut interesting) = (0, 0);
    let original = std::mem::replace(input, [0; 16]);
    for (n, &j) in ZIGZAG.iter().enumerate() {
        let j = usize::from(j);
        let v = original[j].unsigned_abs();
        let coeff = v.wrapping_add(mtx.sharpen[j]);
        // quantdiv() with a neutral bias and with one of a half differ by the
        // last bit of the product.
        let level = (u32::from(coeff) * u32::from(mtx.iq[j])) >> (QFIX - 1);
        let level = level.min(MAX_TWICE_LEVEL.into()) as u16;
        block.coeffs[n] = coeff;
        block.levels[n] = level;
        nonzero |= u32::from(level != 0) << n;
        interesting |= u32::from(v > thresh) << n;
    }

    let path = search(
        params,
        &block,
        positions(params.first, nonzero, interesting),
    );
    *out = [0; 16];
    if path == 0 {
        return 0; // skip!
    }
    let mut count = 0;
    for n in params.first..(path >> 16).ilog2() as usize + 1 {
        let j = usize::from(ZIGZAG[n]);
        let level = (block.levels[n] / 2) as i16 + (path >> n & 1) as i16;
        let level = if original[j] < 0 { -level } else { level };
        out[n] = level;
        input[j] = level.wrapping_mul(mtx.q[j] as i16);
        count += u32::from(level != 0);
    }
    count
}
