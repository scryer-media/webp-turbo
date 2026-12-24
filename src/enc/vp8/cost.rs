// Ported from libwebp 1.6.0 (4fa2191): src/enc/cost_enc.c, src/enc/cost_enc.h
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the tables are in tables.rs; the
// statistics are not part of the residual; the level costs include the fixed cost of
// the levels that have an entry of their own, and are computed for all levels of one
// code at once, and only where a probability is another one; the least that a block
// costs is computed with them; the cost of a macroblock is only added up as far as
// it matters; the statistics of a level are added at once where no count is near its
// limit, and there is a function that collects those of the token buffer without it.

//! Costs of levels, blocks and modes, and the recording of token statistics.

use super::iterator::Iterator;
use super::tables::LEVEL_CODES;
use super::types::{Encoder, MinCosts, ModeScore, Proba, Score, StatsArray};
use crate::dsp::enc::cost::bit_cost;
use crate::dsp::enc::{
    CostArray, ENC_BANDS, EncDsp, LEVEL_FIXED_COSTS, MAX_VARIABLE_LEVEL, NUM_BANDS, NUM_CTX,
    NUM_PROBAS, NUM_TYPES, ProbaArray, TrellisCosts, Vp8Residual,
};

/// The coefficients of one block.
#[derive(Clone, Copy)]
pub(super) struct Levels<'a> {
    pub(super) first: usize,
    /// The index of the last non-zero coefficient, or -1.
    pub(super) last: i32,
    pub(super) coeffs: &'a [i16; 16],
    pub(super) coeff_type: usize,
}

impl<'a> Levels<'a> {
    pub(super) fn new(
        dsp: &EncDsp,
        first: usize,
        coeff_type: usize,
        coeffs: &'a [i16; 16],
    ) -> Self {
        debug_assert!(first == 0 || coeffs[0] == 0);
        Levels {
            first,
            last: (dsp.last_non_zero)(coeffs),
            coeffs,
            coeff_type,
        }
    }

    fn cost(&self, enc: &Encoder, ctx: u32) -> i32 {
        if self.last < 0 {
            let p0 = enc.proba.coeffs[self.coeff_type][self.first % NUM_BANDS]
                [ctx as usize % NUM_CTX][0];
            return bit_cost(false, p0);
        }
        let residual = Vp8Residual {
            first: self.first,
            last: self.last,
            coeffs: self.coeffs,
            coeff_type: self.coeff_type,
            prob: &enc.proba.coeffs[self.coeff_type],
            costs: &enc.proba.level_cost[self.coeff_type],
        };
        (enc.dsp.get_residual_cost)(ctx as usize, &residual)
    }
}

/// Counts one event with outcome `bit`.
#[inline(always)]
pub(super) fn record_stats(bit: bool, stats: &mut u32) -> bool {
    let mut p = *stats;
    // An overflow is inbound. Note we handle this at 0xfffe0000 instead of
    // 0xffff0000 to make sure p + 1 does not overflow.
    if p >= STATS_LIMIT {
        p = ((p + 1) >> 1) & 0x7fff_7fff; // -> divide the stats by 2.
    }
    // record bit count (lower 16 bits) and increment total count (upper 16 bits).
    *stats = p + 0x0001_0000 + u32::from(bit);
    bit
}

/// From here on the counts of an event are halved.
const STATS_LIMIT: u32 = 0xfffe_0000;
/// More than how often a macroblock can count an event: once for each level.
const MAX_MB_EVENTS: u32 = 25 * 16;

impl Proba {
    /// Returns whether the events of another macroblock can be counted without a
    /// look at the limit. To be called once for each.
    pub(super) fn has_stats_room(&mut self) -> bool {
        if self.stats_room == 0 {
            let stats = self.stats.as_flattened().as_flattened().as_flattened();
            let most = stats.iter().fold(0, |most, &count| count.max(most));
            self.stats_room = STATS_LIMIT.saturating_sub(most) / (MAX_MB_EVENTS << 16);
        }
        let has_room = self.stats_room > 0;
        self.stats_room = self.stats_room.saturating_sub(1);
        has_room
    }
}

/// The largest level whose events are all in `LEVEL_STATS`.
const MAX_STATS_LEVEL: usize = 10;

/// By level, what one other than zero adds to the first counts of its context.
type LevelStats = [[u32; 8]; MAX_STATS_LEVEL + 1];

/// In the first half for a level that follows another such one or none, so that the
/// block could have ended before it, and in the second half for one after a zero.
static LEVEL_STATS: [LevelStats; 2] = {
    let mut stats = [[[0; 8]; MAX_STATS_LEVEL + 1]; 2];
    let mut level = 1;
    while level <= MAX_STATS_LEVEL {
        let [pattern, bits] = LEVEL_CODES[level - 1];
        let mut counts = [0; 8];
        counts[0] = 0x1_0001;
        counts[1] = 0x1_0001;
        let mut i = 0;
        while i < 6 {
            if pattern >> i & 1 != 0 {
                counts[2 + i] = 0x1_0000 + (bits >> i & 1) as u32;
            }
            i += 1;
        }
        stats[0][level] = counts;
        counts[0] = 0;
        stats[1][level] = counts;
        level += 1;
    }
    stats
};

/// Counts the events of the level `v`, which is in the table.
#[inline(always)]
fn add_level_stats(s: &mut [u32; NUM_PROBAS], level_stats: &LevelStats, v: usize) {
    if let Some(counts) = s.first_chunk_mut::<8>() {
        let (old, add) = (*counts, &level_stats[v]);
        *counts = std::array::from_fn(|i| old[i] + add[i]);
    }
}

/// The levels below `MAX_VARIABLE_LEVEL` where another code starts.
const SAME_CODE_LEVELS: [usize; 10] = [1, 2, 3, 4, 5, 7, 11, 19, 35, MAX_VARIABLE_LEVEL];

const _: () = {
    let mut i = 0;
    while i + 1 < SAME_CODE_LEVELS.len() {
        let first = LEVEL_CODES[SAME_CODE_LEVELS[i] - 1];
        let mut level = SAME_CODE_LEVELS[i];
        while level < SAME_CODE_LEVELS[i + 1] {
            let code = LEVEL_CODES[level - 1];
            assert!(code[0] == first[0] && code[1] == first[1]);
            level += 1;
        }
        i += 1;
    }
};

fn variable_level_cost(level: usize, probas: &[u8; NUM_PROBAS]) -> i32 {
    let [mut pattern, mut bits] = LEVEL_CODES[level - 1];
    let mut cost = 0;
    let mut i = 2;
    while pattern != 0 {
        if pattern & 1 != 0 {
            cost += bit_cost(bits & 1 != 0, probas[i]);
        }
        bits >>= 1;
        pattern >>= 1;
        i += 1;
    }
    cost
}

/// The least that a block costs that starts with the coefficient `first`, by its
/// context and the number of levels that are not zero. The last row is for when the
/// context is not known.
fn min_costs(first: usize, probas: &ProbaArray, costs: &CostArray) -> MinCosts {
    // More than any block costs, and still far from an overflow.
    const NEVER: i32 = 1 << 24;
    // The least it takes to code so many levels from the current position on, by
    // context. The context is only 0 there after a zero, or for the first one.
    let mut rest = [[NEVER; 17]; NUM_CTX];
    for rest in &mut rest {
        rest[0] = 0;
    }
    let above_one = costs.map(|costs| {
        costs.map(|table| table[2..].iter().fold(u16::MAX, |min, &cost| min.min(cost)))
    });
    for n in (first..16).rev() {
        let band = usize::from(ENC_BANDS[n]);
        let after = rest;
        for ctx in 0..NUM_CTX {
            let table = &costs[band][ctx];
            let zero = i32::from(table[0]);
            let one = i32::from(table[1]);
            let more = i32::from(above_one[band][ctx]);
            rest[ctx][0] = bit_cost(false, probas[band][ctx][0]);
            for count in 1..=16 {
                rest[ctx][count] = (zero + after[0][count])
                    .min(one + after[1][count - 1])
                    .min(more + after[2][count - 1]);
            }
        }
    }
    let mut res = [[0; 17]; NUM_CTX + 1];
    // Saying that there are levels is only part of their costs with a context.
    let start = bit_cost(true, probas[usize::from(ENC_BANDS[first])][0][0]);
    for count in 0..17 {
        let mut lowest = MAX_MIN_COST;
        for ctx in 0..NUM_CTX {
            let extra = if ctx == 0 && count > 0 { start } else { 0 };
            let cost = (rest[ctx][count] + extra).min(MAX_MIN_COST);
            res[ctx][count] = cost as u16;
            lowest = lowest.min(cost);
        }
        res[NUM_CTX][count] = lowest as u16;
    }
    res
}

/// The most that `min_costs` says, so that sums of it stay small.
const MAX_MIN_COST: i32 = 1 << 15;

/// Computes the costs of the levels in one band and context.
fn level_costs(ctx: usize, p: &[u8; NUM_PROBAS], table: &mut [u16; MAX_VARIABLE_LEVEL + 1]) {
    let cost0 = if ctx > 0 { bit_cost(true, p[0]) } else { 0 };
    let cost_base = bit_cost(true, p[1]) + cost0;
    table[0] = (bit_cost(false, p[1]) + cost0) as u16;
    for levels in SAME_CODE_LEVELS.windows(2) {
        let (first, end) = (levels[0], levels[1]);
        let cost = (cost_base + variable_level_cost(first, p)) as u16;
        let fixed_costs = &LEVEL_FIXED_COSTS[first..end];
        for (entry, fixed_cost) in table[first..end].iter_mut().zip(fixed_costs) {
            *entry = cost + fixed_cost;
        }
    }
    // Starting at level 67 and up, the variable part of the cost is actually
    // constant.
    let cost = cost_base + variable_level_cost(MAX_VARIABLE_LEVEL, p);
    debug_assert!(cost <= u16::MAX.into());
    table[MAX_VARIABLE_LEVEL] = cost as u16;
}

/// Computes the level costs if the probabilities have changed.
pub(super) fn calculate_level_costs(proba: &mut Proba) {
    if !proba.dirty {
        return; // nothing to do.
    }
    let has_costs = proba.has_costs;
    for coeff_type in 0..NUM_TYPES {
        let probas = &proba.coeffs[coeff_type];
        let known_probas = &mut proba.costs_probas[coeff_type];
        if has_costs && known_probas == probas {
            continue;
        }
        let costs = &mut proba.level_cost[coeff_type];
        for ((probas, known), costs) in probas.iter().zip(known_probas).zip(&mut *costs) {
            for (ctx, table) in costs.iter_mut().enumerate() {
                if !has_costs || known[ctx] != probas[ctx] {
                    level_costs(ctx, &probas[ctx], table);
                    known[ctx] = probas[ctx];
                }
            }
        }
        // Intra16 blocks have their DC elsewhere.
        let first = usize::from(coeff_type == 0);
        proba.trellis_costs[coeff_type] = TrellisCosts::new(first, probas, costs);
        proba.min_costs[coeff_type] = min_costs(first, probas, costs);
    }
    proba.has_costs = true;
    proba.dirty = false;
}

//------------------------------------------------------------------------------
// Mode costs

/// The cost of the current 4x4 luma block.
pub(super) fn get_cost_luma4(it: &Iterator, enc: &Encoder, levels: &[i16; 16]) -> i32 {
    let (x, y) = (it.i4 & 3, it.i4 >> 2);
    let ctx = it.top_nz[x] + it.left_nz[y];
    Levels::new(enc.dsp, 0, 3, levels).cost(enc, ctx)
}

/// The cost of the luma of a macroblock with 16x16 prediction, or a part of it that
/// is at least `limit`.
pub(super) fn get_cost_luma16(
    it: &mut Iterator,
    enc: &Encoder,
    rd: &ModeScore,
    min_rates: &[i32; 5],
    limit: Score,
) -> i32 {
    it.nz_to_bytes(enc); // re-import the non-zero context
    let mut left: i32 = min_rates[1..].iter().sum();

    // DC
    let mut r = Levels::new(enc.dsp, 0, 1, &rd.y_dc_levels).cost(enc, it.top_nz[8] + it.left_nz[8]);

    // AC
    for y in 0..4 {
        if Score::from(r + left) >= limit {
            return r + left;
        }
        left -= min_rates[1 + y];
        for x in 0..4 {
            let ctx = it.top_nz[x] + it.left_nz[y];
            let res = Levels::new(enc.dsp, 1, 0, &rd.y_ac_levels[x + y * 4]);
            r += res.cost(enc, ctx);
            let nz = u32::from(res.last >= 0);
            it.top_nz[x] = nz;
            it.left_nz[y] = nz;
        }
    }
    r
}

/// The cost of the chroma of a macroblock, or a part of it that is at least `limit`.
pub(super) fn get_cost_uv(it: &mut Iterator, enc: &Encoder, rd: &ModeScore, limit: Score) -> i32 {
    it.nz_to_bytes(enc); // re-import the non-zero context

    let mut r = 0;
    for ch in [0, 2] {
        if Score::from(r) >= limit {
            break;
        }
        for y in 0..2 {
            for x in 0..2 {
                let ctx = it.top_nz[4 + ch + x] + it.left_nz[4 + ch + y];
                let res = Levels::new(enc.dsp, 0, 2, &rd.uv_levels[ch * 2 + x + y * 2]);
                r += res.cost(enc, ctx);
                let nz = u32::from(res.last >= 0);
                it.top_nz[4 + ch + x] = nz;
                it.left_nz[4 + ch + y] = nz;
            }
        }
    }
    r
}

//------------------------------------------------------------------------------
// Recording of token probabilities.

/// The same as [`record_coeffs`] where no count can become too large. With `TOKENS`,
/// counts like the token buffer, which has another place for one event of the levels
/// of the two highest categories.
pub(super) fn record_coeffs_fast<const TOKENS: bool>(
    ctx: u32,
    res: &Levels,
    stats: &mut StatsArray,
) -> bool {
    // The remainder only shows that the index is within bounds.
    let band = |n: usize| usize::from(ENC_BANDS[n]) % NUM_BANDS;
    let mut s = &mut stats[band(res.first)][ctx as usize % NUM_CTX];
    if res.last < 0 {
        s[0] += 0x1_0000;
        return false;
    }
    // What says that the block does not end here: nothing after a zero.
    let (mut goes_on, mut level_stats) = (0x1_0001, &LEVEL_STATS[0]);
    let mut n = res.first;
    while n <= res.last as usize % 16 {
        let v = usize::from(res.coeffs[n].unsigned_abs());
        n += 1;
        if v == 0 {
            s[0] += goes_on;
            s[1] += 0x1_0000;
            (goes_on, level_stats) = (0, &LEVEL_STATS[1]);
            s = &mut stats[band(n)][0];
            continue;
        }
        if v <= MAX_STATS_LEVEL {
            add_level_stats(s, level_stats, v);
        } else {
            s[0] += goes_on;
            s[1] += 0x1_0001;
            let [pattern, bits] = LEVEL_CODES[v.min(MAX_VARIABLE_LEVEL) - 1];
            for i in 0..NUM_PROBAS - 2 {
                if pattern >> i & 1 != 0 {
                    let place = if TOKENS { (2 + i).min(9) } else { 2 + i };
                    s[place] += 0x1_0000 + u32::from(bits >> i & 1);
                }
            }
        }
        (goes_on, level_stats) = (0x1_0001, &LEVEL_STATS[0]);
        s = &mut stats[band(n)][v.min(2)];
    }
    if n < 16 {
        s[0] += 0x1_0000;
    }
    true
}

/// Simulates block coding, but only records statistics.
/// Note: no need to record the fixed probas.
#[cold]
pub(super) fn record_coeffs(ctx: u32, res: &Levels, stats: &mut StatsArray) -> bool {
    // The remainder only shows that the index is within bounds.
    let band = |n: usize| usize::from(ENC_BANDS[n]) % NUM_BANDS;
    let mut n = res.first;
    let mut s = &mut stats[band(n)][ctx as usize % NUM_CTX];
    if res.last < 0 {
        record_stats(false, &mut s[0]);
        return false;
    }
    let last = res.last as usize;
    while n <= last {
        record_stats(true, &mut s[0]); // order of record doesn't matter
        let mut v = res.coeffs[n];
        n += 1;
        while v == 0 {
            record_stats(false, &mut s[1]);
            s = &mut stats[band(n)][0];
            v = res.coeffs[n];
            n += 1;
        }
        record_stats(true, &mut s[1]);
        let v = usize::from(v.unsigned_abs());
        if !record_stats(v > 1, &mut s[2]) {
            // v = -1 or 1
            s = &mut stats[band(n)][1];
        } else {
            let [pattern, bits] = LEVEL_CODES[v.min(MAX_VARIABLE_LEVEL) - 1];
            let mut pattern = pattern >> 1;
            let mut i = 0;
            while pattern != 0 {
                let mask = 2 << i;
                if pattern & 1 != 0 {
                    record_stats(bits & mask != 0, &mut s[3 + i]);
                }
                pattern >>= 1;
                i += 1;
            }
            s = &mut stats[band(n)][2];
        }
    }
    if n < 16 {
        record_stats(false, &mut s[0]);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::token::TokenBuffer;
    use super::*;
    use crate::dsp::enc::PORTABLE;

    #[test]
    fn statistics_are_the_same_with_and_without_room() {
        let mut state = 1u32;
        let mut below = |limit: u32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state % limit
        };
        // From the start, and across the limit, where the counts are halved.
        for start in [0, STATS_LIMIT - ((3 * MAX_MB_EVENTS + 7) << 16)] {
            let mut proba = Proba::new();
            for count in proba.stats.as_flattened_mut().as_flattened_mut() {
                *count = [start; NUM_PROBAS];
            }
            let mut expected = proba.stats;
            let mut with_room = 0;
            for round in 0..200 {
                let has_room = proba.has_stats_room();
                with_room += u32::from(has_room);
                // Many levels of one macroblock have the same place.
                for _ in 0..25 {
                    let coeff_type = below(2) as usize;
                    let first = usize::from(coeff_type == 0);
                    let (density, size) = (1 + round % 8, [3, 9, 30, 4096][round as usize / 8 % 4]);
                    let mut levels = [0i16; 16];
                    for level in &mut levels[first..] {
                        if below(8) < density {
                            *level = below(size) as i16 - (size / 2) as i16;
                        }
                    }
                    let block = Levels::new(&PORTABLE, first, coeff_type, &levels);
                    let ctx = below(NUM_CTX as u32);
                    let record = if has_room {
                        record_coeffs_fast::<false>
                    } else {
                        record_coeffs
                    };
                    let coded = record(ctx, &block, &mut proba.stats[coeff_type]);
                    assert_eq!(coded, record_coeffs(ctx, &block, &mut expected[coeff_type]));
                }
                assert!(proba.stats == expected, "round {round}");
            }
            assert!(with_room >= 3);
            assert_eq!(with_room < 200, start != 0);
        }
    }

    #[test]
    fn statistics_are_the_same_with_and_without_tokens() {
        let mut tokens = TokenBuffer::default();
        let mut proba = Proba::new();
        for count in proba.stats.as_flattened_mut().as_flattened_mut() {
            *count = [0; NUM_PROBAS];
        }
        let mut expected = proba.stats;
        // Every level, with both signs.
        for level in 0..=2047i16 {
            for (first, coeff_type) in [(1, 0), (0, 1), (0, 2), (0, 3)] {
                let mut levels = [0i16; 16];
                levels[first + level as usize % 15] = level;
                levels[15 - level as usize % 7] = -level;
                let block = Levels::new(&PORTABLE, first, coeff_type, &levels);
                let ctx = u32::from(level as u16) % NUM_CTX as u32;
                let coded = record_coeffs_fast::<true>(ctx, &block, &mut proba.stats[coeff_type]);
                let with_tokens =
                    tokens.record_coeffs::<false>(ctx, &block, &mut expected[coeff_type]);
                assert_eq!(coded, with_tokens);
            }
            assert!(proba.stats == expected, "level {level}");
        }
    }

    #[test]
    fn no_block_costs_less_than_the_least() {
        let mut state = 1u32;
        let mut below = |limit: u32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state % limit
        };
        for _ in 0..if cfg!(miri) { 1 } else { 20 } {
            let mut proba = Proba::new();
            let probas = proba.coeffs.as_flattened_mut().as_flattened_mut();
            for p in probas.as_flattened_mut() {
                *p = below(256) as u8;
            }
            calculate_level_costs(&mut proba);
            // Only a few of them change.
            for _ in 0..3 {
                let (coeff_type, band) = (below(4) as usize, below(8) as usize);
                proba.coeffs[coeff_type][band][below(3) as usize][below(11) as usize] ^= 77;
            }
            proba.dirty = true;
            calculate_level_costs(&mut proba);
            let mut expected = Proba::new();
            expected.coeffs = proba.coeffs;
            calculate_level_costs(&mut expected);
            assert!(proba.level_cost == expected.level_cost);
            assert!(proba.min_costs == expected.min_costs);
            assert!(proba.trellis_costs == expected.trellis_costs);
            for round in 0..500 {
                let coeff_type = below(NUM_TYPES as u32) as usize;
                let first = usize::from(coeff_type == 0);
                let (density, size) = (1 + round % 8, [2, 4, 12, 2048][round as usize / 8 % 4]);
                let mut levels = [0i16; 16];
                for level in &mut levels[first..] {
                    if below(8) < density {
                        *level = below(size) as i16 - (size / 2) as i16;
                    }
                }
                let count = levels.iter().filter(|&&level| level != 0).count();
                let block = Levels::new(&PORTABLE, first, coeff_type, &levels);
                for ctx in 0..NUM_CTX {
                    let residual = Vp8Residual {
                        first,
                        last: block.last,
                        coeffs: &levels,
                        coeff_type,
                        prob: &proba.coeffs[coeff_type],
                        costs: &proba.level_cost[coeff_type],
                    };
                    let cost = (PORTABLE.get_residual_cost)(ctx, &residual);
                    let least = &proba.min_costs[coeff_type];
                    assert!(i32::from(least[ctx][count]) <= cost, "{levels:?} {ctx}");
                    assert!(least[NUM_CTX][count] <= least[ctx][count]);
                    if count == 0 {
                        assert_eq!(i32::from(least[ctx][0]), cost);
                    }
                }
            }
        }
    }
}
