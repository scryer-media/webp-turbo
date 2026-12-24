// Ported from libwebp 1.6.0 (4fa2191): src/enc/quant_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; coefficients that can only
// become zero are passed over at once, with the sums of what their zeros cost;
// the levels of a path are a bit each instead of a chain of nodes; what can
// follow a level is looked up for both levels of a position at once.

//! Trellis-optimized quantization.

use std::hint::select_unpredictable;

use super::cost::{bit_cost, level_cost};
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
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct TrellisCosts {
    /// What saying that there are levels adds without a non-zero neighbour. It
    /// is part of the level costs otherwise.
    start: i32,
    /// What stopping at once costs, by context.
    skip: [i32; NUM_CTX],
    /// What can come first, by context, twice.
    first: [[AfterLevel; 2]; NUM_CTX],
    positions: [Position; 16],
}

/// What depends on the position alone. The size is a power of two.
#[derive(Clone, Copy, PartialEq)]
#[repr(C, align(64))]
struct Position {
    /// The cost of all zeros before this one, if they follow another zero.
    zeros: i32,
    /// The weight of the squared error.
    weight: i32,
    /// The costs of a level after a zero, in a flattened `CostArray`.
    table: u32,
    /// What a level and the next one add to a path: the positions up to this
    /// one, a bit each in the high half, and this one in the low half.
    marks: [u32; 2],
    /// What can come after a level and after the next one, by the lower level.
    /// There are only three: all above are the same.
    after: [[AfterLevel; 2]; 3],
}

#[derive(Clone, Copy, PartialEq)]
#[repr(C, align(16))]
struct AfterLevel {
    /// The cost of ending the block before this position. A block does not end
    /// with a zero: that costs `NEVER`.
    end: i64,
    /// The cost of a zero here, less the `zeros` of the next position.
    zero: i32,
    /// The costs of a level here, in a flattened `CostArray`.
    table: u32,
}

/// The costs of the levels in one band and context.
type LevelCosts = [u16; MAX_VARIABLE_LEVEL + 1];

/// The place of the costs for a position and context in a flattened `CostArray`.
const fn table_at(n: usize, ctx: usize) -> u32 {
    (ENC_BANDS[n] as usize * NUM_CTX + ctx) as u32
}

/// The costs of a level and of the next one, by either table.
#[cold]
#[inline(never)]
fn high_costs(tables: [&LevelCosts; 2], level: usize) -> [[i32; 2]; 2] {
    tables.map(|table| [level_cost(table, level), level_cost(table, level + 1)])
}

/// More than any score, also after a multiplication with 1, and small enough for one
/// with any `Trellis::lambda`.
const NEVER: i64 = 1 << 45;

impl AfterLevel {
    const EMPTY: Self = AfterLevel {
        end: 0,
        zero: 0,
        table: 0,
    };

    /// For the position `n`, where the costs of all zeros up to this one add up to
    /// `zeros`.
    fn new(n: usize, ctx: usize, zeros: i32, probas: &ProbaArray, costs: &CostArray) -> Self {
        let band = usize::from(ENC_BANDS[n]);
        AfterLevel {
            end: match ctx {
                0 => NEVER,
                // Nothing says that a full block ends.
                _ if n == 16 => 0,
                _ => bit_cost(false, probas[band][ctx][0]).into(),
            },
            zero: i32::from(costs[band][ctx][0]) - zeros,
            table: table_at(n, ctx),
        }
    }
}

impl TrellisCosts {
    /// Without any costs.
    pub(crate) const EMPTY: Self = {
        let mut positions = [Position {
            zeros: 0,
            weight: 0,
            table: 0,
            marks: [0; 2],
            after: [[AfterLevel::EMPTY; 2]; 3],
        }; 16];
        let mut n = 0;
        while n < 16 {
            positions[n].weight = RD_DISTO_MULT * WEIGHT_TRELLIS[ZIGZAG[n] as usize] as i32;
            positions[n].table = table_at(n, 0);
            let coded = ((2 << n) - 1) << 16;
            positions[n].marks = [coded, coded | 1 << n];
            n += 1;
        }
        TrellisCosts {
            start: 0,
            skip: [0; NUM_CTX],
            first: [[AfterLevel::EMPTY; 2]; NUM_CTX],
            positions,
        }
    };

    /// For blocks that start with the coefficient `first`.
    pub(crate) fn new(first: usize, probas: &ProbaArray, costs: &CostArray) -> Self {
        let band = |n: usize| usize::from(ENC_BANDS[n]);
        let mut res = Self::EMPTY;
        res.start = bit_cost(true, probas[band(first)][0][0]);
        let mut zeros = 0;
        for n in 0..=16 {
            let before = zeros;
            zeros += i32::from(costs[band(n)][0][0]);
            let after: [_; NUM_CTX] =
                std::array::from_fn(|ctx| AfterLevel::new(n, ctx, zeros, probas, costs));
            if n == first {
                res.first = after.map(|after| [after; 2]);
                res.skip = probas[band(n)].map(|probas| bit_cost(false, probas[0]));
            }
            if n > 0 {
                let [zero, one, more] = after;
                res.positions[n - 1].after = [[zero, one], [one, more], [more; 2]];
            }
            if n < 16 {
                res.positions[n].zeros = before;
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
    /// The costs of the levels.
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
/// coefficient. The first one is 0 or 1.
#[inline(always)]
pub(super) fn positions(first: usize, nonzero: u32, interesting: u32) -> u32 {
    // we don't need to go inspect up to n = 16 coeffs. We can just go up
    // to last + 1 (inclusive) without losing much.
    let end = 32 - (interesting | first as u32).leading_zeros();
    nonzero & ((2 << end) - 1) & (0xffff << first)
}

/// Finds the best path. Returns the positions whose level is one above the one
/// that is rounded down, and in the high 16 bits the last position of the
/// path and those before it; the levels behind that one are zero. If the best is to
/// have no levels, returns 0.
#[inline(always)]
pub(super) fn search(params: &Trellis, block: &TrellisCoeffs, positions: u32) -> u32 {
    let costs = params.costs;
    let q = &params.mtx.q;
    let level_costs = params.level_costs.as_flattened();
    let lambda = i64::from(params.lambda);
    let ctx0 = params.ctx0.min(2);

    // If a coefficient was quantized to a value Q (using a neutral bias),
    // we test Q and Q + 1.
    // A node is a partial RD score and the positions with a level of Q + 1. The
    // second source node is dead.
    let start = if ctx0 == 0 { costs.start } else { 0 };
    let mut scores = [i64::from(start) * lambda, MAX_COST];
    let mut paths = [0, 0];
    // The position after these nodes, and what can come there.
    let mut next = params.first;
    let mut after = &costs.first[ctx0];

    // compute 'skip' score. This is the max score one can do.
    let mut best_score = i64::from(costs.skip[ctx0]) * lambda;
    let mut best_path = 0;

    // traverse trellis. There is no branch on the scores or on small levels,
    // which could not be predicted.
    let mut positions = positions & 0xffff;
    while positions != 0 {
        let n = positions.trailing_zeros() as usize % 16;
        positions &= positions - 1;
        let position = &costs.positions[n];

        // Pass over the zeros before this position: they cost something, and
        // after them the context is 0.
        let adjacent = next == n;
        next = n + 1;
        let zeros = after
            .each_ref()
            .map(|a| select_unpredictable(adjacent, 0, a.zero + position.zeros));
        let tables = after.each_ref().map(|a| {
            &level_costs[select_unpredictable(adjacent, a.table, position.table) as usize]
        });

        let twice_level = usize::from(block.levels[n]);
        let level0 = twice_level / 2;
        // What the two levels cost after each node.
        let level_costs = if level0 < 64 {
            tables.map(|table| [table[level0].into(), table[level0 + 1].into()])
        } else {
            high_costs(tables, level0)
        };

        // How much coding each level subtracts from the distortion of
        // coding zero: (coeff - level * q)^2 - coeff^2
        let twice_coeff = 2 * i32::from(block.coeffs[n]);
        let value0 = (level0 as i32).wrapping_mul(q[n].into());
        let value1 = value0 + i32::from(q[n]);
        let errors = [value0, value1].map(|value| {
            let delta_error = value.wrapping_mul(value.wrapping_sub(twice_coeff));
            i64::from(delta_error) * i64::from(position.weight)
        });
        // Unless the next level is closer, its node is dead.
        let errors = [
            errors[0],
            select_unpredictable(twice_level % 2 != 0, errors[1], MAX_COST),
        ];

        // Retain only the best node before a level. Dead nodes are
        // automatically eliminated since their score can't be better than the
        // other one.
        let visit = |m: usize| {
            let after0 = i64::from(level_costs[0][m] + zeros[0]) * lambda + errors[m];
            let after1 = i64::from(level_costs[1][m] + zeros[1]) * lambda + errors[m];
            let (score0, score1) = (scores[0] + after0, scores[1] + after1);
            let second = score1 < score0;
            (
                select_unpredictable(second, score1, score0),
                select_unpredictable(second, paths[1], paths[0]),
            )
        };
        let ((score0, path0), (score1, path1)) = (visit(0), visit(1));
        scores = [score0, score1];
        paths = [path0 | position.marks[0], path1 | position.marks[1]];
        after = &position.after[level0.min(2)];

        // Now, record best terminal node (and thus best entry in the graph).
        for m in 0..2 {
            let end = scores[m] + after[m].end * lambda;
            let better = end < best_score;
            best_score = select_unpredictable(better, end, best_score);
            best_path = select_unpredictable(better, paths[m], best_path);
        }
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
    let original = std::mem::take(input);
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
