// Ported from libwebp 1.6.0 (4fa2191): src/enc/histogram_enc.c, src/enc/histogram_enc.h
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the histograms of the clusters
// use the counts of the tiles until they have some of their own, where the
// original started with a copy of all tiles; pairs of histograms whose sum costs
// too much are recognised by lower bounds of its cost, before its entropy is
// computed, and that starts with the populations of the fewest symbols; the
// symbols of a tile are counted in pieces of a row; the pixels are colours or
// bytes that stand for them.

//! Histograms of the symbols of a tile, and their clustering.

use std::{borrow::Cow, ops::Range};

use super::{
    backward_refs::{BackwardRefs, Piece, PixOrCopy},
    pixels::{Pixel, Pixels},
    try_vec,
};
use crate::{
    dsp::lossless_enc::{
        BitEntropy, HAS_FAST_STREAKS, LOG_2_PRECISION_BITS, NON_TRIVIAL_SYM, Streaks,
        approximate_slog2, bits_entropy_unrefined, combined_streaks, div_round, dsp,
        prefix_encode_bits, sub_sample_size,
    },
    enc::EncodeError,
};

pub(super) const NUM_LITERAL_CODES: usize = 256;
pub(super) const NUM_LENGTH_CODES: usize = 24;
pub(super) const NUM_DISTANCE_CODES: usize = 40;
pub(super) const CODE_LENGTH_CODES: usize = 19;

/// Number of partitions for the three dominant (literal, red and blue) symbol
/// costs.
const NUM_PARTITIONS: usize = 4;
/// The size of the bin-hash corresponding to the three dominant costs.
const BIN_SIZE: usize = NUM_PARTITIONS * NUM_PARTITIONS * NUM_PARTITIONS;
/// Maximum number of histograms allowed in greedy combining algorithm.
const MAX_HISTO_GREEDY: i64 = 100;

// The five populations of a histogram.
pub(super) const LITERAL: usize = 0;
pub(super) const RED: usize = 1;
pub(super) const BLUE: usize = 2;
pub(super) const ALPHA: usize = 3;
pub(super) const DISTANCE: usize = 4;

// Where the populations are in the counts. The literals are last because their
// number varies.
const RED_START: usize = 0;
const BLUE_START: usize = RED_START + NUM_LITERAL_CODES;
const ALPHA_START: usize = BLUE_START + NUM_LITERAL_CODES;
const DISTANCE_START: usize = ALPHA_START + NUM_LITERAL_CODES;
const LITERAL_START: usize = DISTANCE_START + NUM_DISTANCE_CODES;

/// The number of green, length and colour cache symbols.
pub(super) fn histogram_num_codes(cache_bits: u32) -> usize {
    NUM_LITERAL_CODES + NUM_LENGTH_CODES + if cache_bits > 0 { 1 << cache_bits } else { 0 }
}

/// The number of counts of a histogram.
fn num_counts(cache_bits: u32) -> usize {
    LITERAL_START + histogram_num_codes(cache_bits)
}

/// What the symbols of a population cost.
#[derive(Clone, Copy, Debug, Default)]
struct PopulationCost {
    bits: u64,
    /// Less than the entropy alone, by more than what the approximation of the
    /// logarithms can make up in a [lower bound](min_combined_entropy).
    min_entropy: i64,
}

/// Where the groups of the values of a colour start. The values are mostly
/// small differences, of either sign.
const COLOR_GROUPS: [usize; 16] = [
    0, 1, 2, 3, 5, 9, 17, 33, 128, 224, 240, 248, 252, 254, 255, 256,
];
/// The groups of a colour, those of red and blue first. The literals have more:
/// one for the lengths, and those for the parts of the colour cache.
const NUM_COLOR_GROUPS: usize = COLOR_GROUPS.len() - 1;
const NUM_CACHE_GROUPS: usize = 8;
const NUM_GROUPS: usize = 3 * NUM_COLOR_GROUPS + 1 + NUM_CACHE_GROUPS;

/// A simple container for histograms of data.
#[derive(Clone, Debug)]
pub(super) struct Histogram<'a> {
    counts: Cow<'a, [u32]>,
    /// Index of the unique value of a population if any, `NON_TRIVIAL_SYM`
    /// otherwise.
    trivial_symbol: [u32; 5],
    /// Cached value of total bit cost.
    bit_cost: u64,
    /// Cached values of entropy costs.
    costs: [PopulationCost; 5],
    is_used: [bool; 5],
    /// The sums of groups of counts.
    groups: [u32; NUM_GROUPS],
    /// The sum of those of the green channel, which every symbol has a part in.
    num_symbols: u32,
    /// The part of the least entropy of each population that is within its
    /// groups.
    entropy_in_groups: [i64; 5],
    /// Entropy bin index.
    bin_id: u16,
}

/// Counts a symbol, after a change to its distance if it has one. The counts are
/// those of a [`Histogram`].
#[inline]
fn add_symbol(counts: &mut [u32], v: PixOrCopy, distance_modifier: impl Fn(u32) -> u32) {
    match v {
        PixOrCopy::Literal(argb) => {
            counts[ALPHA_START + (argb >> 24) as usize] += 1;
            counts[RED_START + ((argb >> 16) & 0xFF) as usize] += 1;
            counts[LITERAL_START + ((argb >> 8) & 0xFF) as usize] += 1;
            counts[BLUE_START + (argb & 0xFF) as usize] += 1;
        }
        PixOrCopy::CacheIdx(idx) => {
            let code = NUM_LITERAL_CODES + NUM_LENGTH_CODES + usize::from(idx);
            counts[LITERAL_START + code] += 1;
        }
        PixOrCopy::Copy { distance, len } => {
            let (code, _) = prefix_encode_bits(u32::from(len));
            counts[LITERAL_START + NUM_LITERAL_CODES + code as usize] += 1;
            let (code, _) = prefix_encode_bits(distance_modifier(distance));
            counts[DISTANCE_START + code as usize] += 1;
        }
    }
}

/// Counts pixels as literals, which is less work if only their green differs, as
/// with a palette.
#[inline]
fn add_literals(counts: &mut [u32], pixels: impl ExactSizeIterator<Item = u32> + Clone) {
    let (counts, literal) = counts.split_at_mut(LITERAL_START);
    let literal = &mut literal[..NUM_LITERAL_CODES];
    let Some(first) = pixels.clone().next() else {
        return;
    };
    let different = pixels.clone().fold(0, |bits, pixel| bits | pixel ^ first);
    if different & 0xFFFF_00FF == 0 {
        let number = pixels.len() as u32;
        counts[ALPHA_START + (first >> 24) as usize] += number;
        counts[RED_START + ((first >> 16) & 0xFF) as usize] += number;
        counts[BLUE_START + (first & 0xFF) as usize] += number;
        for pixel in pixels {
            literal[((pixel >> 8) & 0xFF) as usize] += 1;
        }
    } else {
        for pixel in pixels {
            counts[ALPHA_START + (pixel >> 24) as usize] += 1;
            counts[RED_START + ((pixel >> 16) & 0xFF) as usize] += 1;
            literal[((pixel >> 8) & 0xFF) as usize] += 1;
            counts[BLUE_START + (pixel & 0xFF) as usize] += 1;
        }
    }
}

/// Counts the symbols of a piece, after a change to their distances.
#[inline]
fn add_piece<P: Pixel>(
    counts: &mut [u32],
    argb: Pixels<'_, P>,
    refs: &BackwardRefs,
    piece: Piece<'_, P>,
    distance_modifier: impl Fn(u32) -> u32,
) {
    match piece {
        Piece::Singles { pixels, .. } if refs.has_no_cache() => {
            add_literals(counts, pixels.iter().map(|&pixel| argb.color(pixel)));
        }
        Piece::Singles { pos, pixels } => {
            for (i, &pixel) in (pos..).zip(pixels) {
                add_symbol(
                    counts,
                    refs.single(i, argb.color(pixel)),
                    &distance_modifier,
                );
            }
        }
        Piece::Copy { distance, len } => {
            let len = len as u16;
            add_symbol(counts, PixOrCopy::Copy { distance, len }, distance_modifier);
        }
    }
}

impl Histogram<'static> {
    /// An empty histogram.
    pub(super) fn new(cache_bits: u32) -> Result<Histogram<'static>, EncodeError> {
        let counts = try_vec(num_counts(cache_bits), 0)?;
        Ok(Histogram::from_counts(Cow::Owned(counts)))
    }

    /// The histogram of the symbols of an image, after a change to their
    /// distances.
    pub(super) fn create<P: Pixel>(
        argb: Pixels<'_, P>,
        refs: &BackwardRefs,
        cache_bits: u32,
        distance_modifier: impl Fn(u32) -> u32,
    ) -> Result<Histogram<'static>, EncodeError> {
        let mut counts = try_vec(num_counts(cache_bits), 0)?;
        refs.for_each_piece(argb, 1, 0, |_, piece| {
            add_piece(&mut counts, argb, refs, piece, &distance_modifier);
        });
        Ok(Histogram::from_counts(Cow::Owned(counts)))
    }
}

impl<'a> Histogram<'a> {
    fn from_counts(counts: Cow<'a, [u32]>) -> Histogram<'a> {
        Histogram {
            counts,
            trivial_symbol: [NON_TRIVIAL_SYM; 5],
            bit_cost: 0,
            costs: [PopulationCost::default(); 5],
            // By default, the histogram is assumed to be used.
            is_used: [true; 5],
            groups: [0; NUM_GROUPS],
            num_symbols: 0,
            entropy_in_groups: [0; 5],
            bin_id: 0,
        }
    }

    fn range(&self, index: usize) -> Range<usize> {
        match index {
            RED => RED_START..BLUE_START,
            BLUE => BLUE_START..ALPHA_START,
            ALPHA => ALPHA_START..DISTANCE_START,
            DISTANCE => DISTANCE_START..LITERAL_START,
            _ => LITERAL_START..self.counts.len(),
        }
    }

    /// One of the five populations.
    pub(super) fn population(&self, index: usize) -> &[u32] {
        &self.counts[self.range(index)]
    }

    /// One of the five populations.
    pub(super) fn population_mut(&mut self, index: usize) -> &mut [u32] {
        let range = self.range(index);
        &mut self.counts.to_mut()[range]
    }

    /// Whether nothing was counted. Known once the costs are.
    fn is_empty(&self) -> bool {
        self.is_used == [false; 5]
    }

    /// Makes the counts, which are about to be replaced, its own.
    fn own_counts(&mut self) -> Result<(), EncodeError> {
        if let Cow::Borrowed(counts) = self.counts {
            self.counts = Cow::Owned(try_vec(counts.len(), 0)?);
        }
        Ok(())
    }

    /// Adds another histogram, whose counts may be reused.
    fn merge(&mut self, mut other: Histogram<'a>) -> Result<(), EncodeError> {
        match (&self.counts, &other.counts) {
            (Cow::Owned(_), _) => histogram_add_eq(&other, self),
            (Cow::Borrowed(_), Cow::Owned(_)) => {
                histogram_add_eq(self, &mut other);
                *self = other;
            }
            (Cow::Borrowed(_), Cow::Borrowed(_)) => {
                let mut sum = other.clone();
                sum.own_counts()?;
                histogram_add(&other, self, &mut sum);
                *self = sum;
            }
        }
        Ok(())
    }

    fn compute_cost(&mut self) {
        // No need to add the extra cost for length and distance as it is a
        // constant that does not influence the histograms.
        for i in 0..5 {
            (self.costs[i], self.trivial_symbol[i], self.is_used[i]) =
                population_cost(self.population(i));
        }
        self.bit_cost = self.costs.iter().map(|cost| cost.bits).sum();
        self.update_groups();
    }

    /// Sums the counts of each group, once the costs are known.
    fn update_groups(&mut self) {
        let sum = |counts: &[u32]| counts.iter().fold(0u32, |sum, &n| sum.wrapping_add(n));
        let mut groups = [0; NUM_GROUPS];
        for index in [RED, BLUE, LITERAL] {
            let counts = self.population(index);
            let groups = &mut groups[group_range(index)];
            for (group, range) in groups.iter_mut().zip(COLOR_GROUPS.windows(2)) {
                *group = sum(&counts[range[0]..range[1]]);
            }
        }
        let (lengths, cache) =
            self.population(LITERAL)[NUM_LITERAL_CODES..].split_at(NUM_LENGTH_CODES);
        let others = &mut groups[group_range(LITERAL)][NUM_COLOR_GROUPS..];
        others[0] = sum(lengths);
        let cache = cache.chunks(cache.len().div_ceil(NUM_CACHE_GROUPS).max(1));
        for (group, counts) in others[1..].iter_mut().zip(cache) {
            *group = sum(counts);
        }
        self.groups = groups;
        self.num_symbols = sum(&groups[group_range(LITERAL)]);
        for index in 0..5 {
            self.entropy_in_groups[index] = self.costs[index].min_entropy
                - entropy_of_groups(self.groups[group_range(index)].iter().copied());
        }
    }

    fn update_cost(&mut self, bit_cost: u64, costs: [PopulationCost; 5]) {
        self.bit_cost = bit_cost;
        self.costs = costs;
        self.update_groups();
    }

    /// Estimates the Entropy + Huffman + other block overhead size cost.
    pub(super) fn estimate_bits(&self) -> u64 {
        let mut cost = 0;
        for i in 0..5 {
            cost += population_cost(self.population(i)).0.bits;
        }
        let lengths = &self.population(LITERAL)[NUM_LITERAL_CODES..][..NUM_LENGTH_CODES];
        let extra_cost = dsp().extra_cost;
        let extra = extra_cost(lengths).wrapping_add(extra_cost(self.population(DISTANCE)));
        cost + (u64::from(extra) << LOG_2_PRECISION_BITS)
    }
}

// -----------------------------------------------------------------------------
// Entropy-related functions.

/// The groups of a population. Those with few symbols have none.
#[inline]
fn group_range(index: usize) -> Range<usize> {
    match index {
        RED => 0..NUM_COLOR_GROUPS,
        BLUE => NUM_COLOR_GROUPS..2 * NUM_COLOR_GROUPS,
        LITERAL => 2 * NUM_COLOR_GROUPS..NUM_GROUPS,
        _ => 0..0,
    }
}

/// Two histograms of a palette with fewer symbols than this are evaluated at once.
const MIN_SYMBOLS_FOR_STREAKS: u32 = 2000;

/// The entropy of which group each symbol is in.
#[inline]
fn entropy_of_groups(groups: impl Iterator<Item = u32>) -> i64 {
    let mut sum = 0u32;
    let mut entropy = 0i64;
    for count in groups {
        sum = sum.wrapping_add(count);
        entropy = entropy.wrapping_sub(approximate_slog2(count) as i64);
    }
    entropy.wrapping_add(approximate_slog2(sum) as i64)
}

/// The sum of a population of two histograms has at least this entropy.
///
/// Mixing two sets of symbols adds no less entropy to them than mixing the sets
/// of the groups the symbols are in adds to those.
#[inline]
fn min_combined_entropy(h1: &Histogram<'_>, h2: &Histogram<'_>, index: usize) -> i64 {
    let groups = group_range(index);
    let groups = h1.groups[groups.clone()].iter().zip(&h2.groups[groups]);
    h1.entropy_in_groups[index]
        + h2.entropy_in_groups[index]
        + entropy_of_groups(groups.map(|(&n1, &n2)| n1.wrapping_add(n2)))
}

fn bits_entropy_refine(entropy: &BitEntropy) -> u64 {
    let mix = match entropy.nonzeros {
        ..=1 => return 0,
        // Two symbols, they will be 0 and 1 in a Huffman code.
        // Let's mix in a bit of entropy to favor good clustering when
        // distributions of these are combined.
        2 => {
            let sum = u64::from(entropy.sum) << LOG_2_PRECISION_BITS;
            return div_round(
                99u64.wrapping_mul(sum).wrapping_add(entropy.entropy) as i64,
                100,
            ) as u64;
        }
        // No matter what the entropy says, we cannot be better than min_limit
        // with Huffman coding. I am mixing a bit of entropy into the
        // min_limit since it produces much better (~0.5 %) compression results
        // perhaps because of better entropy clustering.
        3 => 950u64,
        4 => 700,
        _ => 627,
    };
    let min_limit = 2u32.wrapping_mul(entropy.sum).wrapping_sub(entropy.max_val);
    let min_limit = u64::from(min_limit) << LOG_2_PRECISION_BITS;
    let mixed = mix
        .wrapping_mul(min_limit)
        .wrapping_add((1000 - mix).wrapping_mul(entropy.entropy));
    let min_limit = div_round(mixed as i64, 1000) as u64;
    entropy.entropy.max(min_limit)
}

/// An estimate of the bits the symbols of a population take.
pub(super) fn bits_entropy(array: &[u32]) -> u64 {
    bits_entropy_refine(&bits_entropy_unrefined(array))
}

fn initial_huffman_cost() -> u64 {
    // Small bias because Huffman code length is typically not stored in full
    // length.
    const HUFFMAN_CODE_OF_HUFFMAN_CODE_SIZE: u64 = CODE_LENGTH_CODES as u64 * 3;
    // Subtract a bias of 9.1.
    (HUFFMAN_CODE_OF_HUFFMAN_CODE_SIZE << LOG_2_PRECISION_BITS)
        - div_round(91 << LOG_2_PRECISION_BITS, 10) as u64
}

/// Finalize the Huffman cost based on streak numbers and length type (<3 or
/// >=3).
fn final_huffman_cost(stats: &Streaks) -> u64 {
    // The constants in this function are empirical and got rounded from
    // their original values in 1/8 when switched to 1/1024.
    // Second coefficient: Many zeros in the histogram are covered efficiently
    // by a run-length encode. Originally 2/8.
    let mut retval_extra = stats.counts[0] * 1600 + 240 * stats.streaks[0][1];
    // Second coefficient: Constant values are encoded less efficiently, but
    // still RLE'ed. Originally 6/8.
    retval_extra += stats.counts[1] * 2640 + 720 * stats.streaks[1][1];
    // 0s are usually encoded more efficiently than non-0s.
    // Originally 15/8.
    retval_extra += 1840 * stats.streaks[0][0];
    // Originally 26/8.
    retval_extra += 3360 * stats.streaks[1][0];
    initial_huffman_cost() + (u64::from(retval_extra as u32) << (LOG_2_PRECISION_BITS - 10))
}

impl PopulationCost {
    fn new(entropy: &BitEntropy, stats: &Streaks) -> PopulationCost {
        // An approximate logarithm times its argument is off by less than the
        // argument / 2^14, so an entropy by less than the sum / 2^14. A bound
        // consists of two for each population and is compared with a third.
        let error = u64::from(entropy.sum) << (LOG_2_PRECISION_BITS - 12);
        PopulationCost {
            bits: bits_entropy_refine(entropy) + final_huffman_cost(stats),
            min_entropy: entropy.entropy.wrapping_sub(error) as i64,
        }
    }
}

/// The entropy of a population, its only symbol if there is just one, and
/// whether it has any.
fn population_cost(population: &[u32]) -> (PopulationCost, u32, bool) {
    let mut bit_entropy = BitEntropy::default();
    let mut stats = Streaks::default();
    (dsp().get_entropy_unrefined)(population, &mut bit_entropy, &mut stats);
    let trivial_symbol = if bit_entropy.nonzeros == 1 {
        bit_entropy.nonzero_code
    } else {
        NON_TRIVIAL_SYM
    };
    // The histogram is used if there is at least one non-zero streak.
    let is_used = stats.streaks[1] != [0, 0];
    (
        PopulationCost::new(&bit_entropy, &stats),
        trivial_symbol,
        is_used,
    )
}

/// The cost of the sum of a population of two histograms if it is that of one of
/// them.
#[inline]
fn known_combined_cost(
    h1: &Histogram<'_>,
    h2: &Histogram<'_>,
    index: usize,
) -> Option<PopulationCost> {
    // Both populations have only one element that is non-zero: both the zero-th
    // one, or both the last one.
    let is_trivial = h1.trivial_symbol[index] != NON_TRIVIAL_SYM
        && h1.trivial_symbol[index] == h2.trivial_symbol[index];
    if !h1.is_used[index] {
        Some(h2.costs[index])
    } else if is_trivial {
        // The entropy is zero for any count of the symbol, but what it is
        // lowered by goes with the count.
        let (cost1, cost2) = (h1.costs[index], h2.costs[index]);
        Some(PopulationCost {
            bits: cost1.bits,
            min_entropy: cost1.min_entropy + cost2.min_entropy,
        })
    } else if !h2.is_used[index] {
        Some(h1.costs[index])
    } else {
        None
    }
}

/// The cost of the sum of a population of two histograms.
#[inline]
fn get_combined_entropy(h1: &Histogram<'_>, h2: &Histogram<'_>, index: usize) -> PopulationCost {
    let mut bit_entropy = BitEntropy::default();
    let mut stats = Streaks::default();
    (dsp().get_combined_entropy_unrefined)(
        h1.population(index),
        h2.population(index),
        &mut bit_entropy,
        &mut stats,
    );
    PopulationCost::new(&bit_entropy, &stats)
}

// -----------------------------------------------------------------------------
// Various histogram combine/cost-eval functions

/// a + b, saturating at `i64::MAX`.
#[inline]
fn saturate_add(a: i64, b: i64) -> i64 {
    if b < 0 || a <= i64::MAX - b {
        a.wrapping_add(b)
    } else {
        i64::MAX
    }
}

/// The cost of the combined histogram if it is less than the threshold.
#[inline]
fn get_combined_histogram_entropy(
    a: &Histogram<'_>,
    b: &Histogram<'_>,
    cost_threshold: i64,
) -> Option<(u64, [PopulationCost; 5])> {
    if cost_threshold <= 0 {
        return None;
    }
    let mut costs = [PopulationCost::default(); 5];
    // The least each population can cost, which becomes what it does cost one
    // after another. Most pairs are above the threshold early on.
    let mut cost = 0u64;
    let mut min_costs = [None; 5];
    // No need to add the extra cost for length and distance as it is a constant
    // that does not influence the histograms.
    for (i, population_cost) in costs.iter_mut().enumerate() {
        if let Some(known) = known_combined_cost(a, b, i) {
            *population_cost = known;
            cost += known.bits;
        } else {
            let min_entropy = min_combined_entropy(a, b, i).max(0) as u64;
            let min_cost = min_entropy + initial_huffman_cost();
            min_costs[i] = Some(min_cost);
            cost += min_cost;
        }
        if cost >= cost_threshold as u64 {
            return None;
        }
    }
    // With a palette only the green channel is left, and the logarithms of a few
    // symbols take no longer than to look for this.
    let is_worth_it = min_costs[RED].is_some()
        || min_costs[BLUE].is_some()
        || a.num_symbols.saturating_add(b.num_symbols) >= MIN_SYMBOLS_FOR_STREAKS;
    if HAS_FAST_STREAKS && is_worth_it {
        // What the code lengths take, without the logarithms of the counts.
        for i in [LITERAL, RED, BLUE] {
            if let Some(min_cost) = &mut min_costs[i] {
                let streaks = combined_streaks(a.population(i), b.population(i));
                let more = final_huffman_cost(&streaks) - initial_huffman_cost();
                *min_cost += more;
                cost += more;
                if cost >= cost_threshold as u64 {
                    return None;
                }
            }
        }
    }
    // Those with the fewest symbols first: they may tell without the others.
    for i in [DISTANCE, ALPHA, RED, BLUE, LITERAL] {
        if let Some(min_cost) = min_costs[i] {
            costs[i] = get_combined_entropy(a, b, i);
            cost = cost - min_cost + costs[i].bits;
            if cost >= cost_threshold as u64 {
                return None;
            }
        }
    }
    Some((cost, costs))
}

fn combine_flags(h1: &Histogram<'_>, out: &mut Histogram<'_>) {
    for i in 0..5 {
        if h1.trivial_symbol[i] != out.trivial_symbol[i] {
            out.trivial_symbol[i] = NON_TRIVIAL_SYM;
        }
        out.is_used[i] |= h1.is_used[i];
    }
}

/// Adds a histogram to another.
fn histogram_add_eq(h1: &Histogram<'_>, hout: &mut Histogram<'_>) {
    for i in 0..5 {
        if h1.is_used[i] {
            let is_used = hout.is_used[i];
            let p1 = h1.population(i);
            let pout = hout.population_mut(i);
            if is_used {
                (dsp().add_vector_eq)(p1, pout);
            } else {
                pout.copy_from_slice(p1);
            }
        }
    }
    combine_flags(h1, hout);
}

/// The sum of two histograms.
fn histogram_add(h1: &Histogram<'_>, h2: &Histogram<'_>, hout: &mut Histogram<'_>) {
    for i in 0..5 {
        let p1 = h1.population(i);
        let p2 = h2.population(i);
        let pout = hout.population_mut(i);
        match (h1.is_used[i], h2.is_used[i]) {
            (true, true) => (dsp().add_vector)(p1, p2, pout),
            (true, false) => pout.copy_from_slice(p1),
            (false, true) => pout.copy_from_slice(p2),
            (false, false) => pout.fill(0),
        }
    }
    hout.trivial_symbol = h2.trivial_symbol;
    hout.is_used = h2.is_used;
    combine_flags(h1, hout);
}

/// Performs out = a + b, computing the cost C(a+b) - C(a) - C(b) while
/// comparing to the threshold value 'cost_threshold'. The score returned is
///  Score = C(a+b) - C(a) - C(b), where C(a) + C(b) is known and fixed.
/// Since the previous score passed is 'cost_threshold', we only need to compare
/// the partial cost against 'cost_threshold + C(a) + C(b)' to possibly bail-out
/// early.
/// Returns whether the cost is less than the threshold.
fn histogram_add_eval(
    a: &Histogram<'_>,
    b: &Histogram<'_>,
    out: &mut Histogram<'_>,
    cost_threshold: i64,
) -> Result<bool, EncodeError> {
    let sum_cost = a.bit_cost.wrapping_add(b.bit_cost) as i64;
    let threshold = saturate_add(sum_cost, cost_threshold);
    let Some((bit_cost, costs)) = get_combined_histogram_entropy(a, b, threshold) else {
        return Ok(false);
    };
    out.own_counts()?;
    histogram_add(a, b, out);
    out.update_cost(bit_cost, costs);
    Ok(true)
}

/// Same as [`histogram_add_eval`], except that the resulting histogram is not
/// stored. Only the cost C(a+b) - C(a) is evaluated. We omit the term C(b)
/// which is constant over all the evaluations.
#[inline]
fn histogram_add_thresh(a: &Histogram<'_>, b: &Histogram<'_>, cost_threshold: i64) -> Option<i64> {
    let threshold = saturate_add(a.bit_cost as i64, cost_threshold);
    let (cost, _) = get_combined_histogram_entropy(a, b, threshold)?;
    Some((cost as i64).wrapping_sub(a.bit_cost as i64))
}

// -----------------------------------------------------------------------------

/// The position of a cost in a range, in one of `NUM_PARTITIONS` parts.
fn get_bin_id_for_entropy((min, max): (u64, u64), val: u64) -> usize {
    let range = max - min;
    if range > 0 {
        let delta = val - min;
        ((NUM_PARTITIONS as f64 - 1e-6) * delta as f64 / range as f64) as usize
    } else {
        0
    }
}

/// Construct the histograms from backward references. The counts of each tile
/// are next to those of the previous one.
fn histogram_build<P: Pixel>(
    xsize: usize,
    histo_bits: u32,
    argb: Pixels<'_, P>,
    backward_refs: &BackwardRefs,
    cache_bits: u32,
    counts: &mut [u32],
) {
    debug_assert!(histo_bits > 0);
    let num_counts = num_counts(cache_bits);
    backward_refs.for_each_piece(argb, xsize, histo_bits, |tile, piece| {
        let counts = &mut counts[tile * num_counts..][..num_counts];
        add_piece(counts, argb, backward_refs, piece, |distance| distance);
    });
}

/// Partition histograms to different entropy bins for three dominant (literal,
/// red and blue) symbol costs and compute the histogram aggregate bit_cost.
fn histogram_analyze_entropy_bin(image_histo: &mut [Histogram<'_>], low_effort: bool) {
    // Analyze the dominant (literal, red and blue) entropy costs.
    let mut cost_range = [(u64::MAX, 0u64); 3];
    for histo in &*image_histo {
        for (index, range) in cost_range.iter_mut().enumerate() {
            range.0 = range.0.min(histo.costs[index].bits);
            range.1 = range.1.max(histo.costs[index].bits);
        }
    }

    // bin-hash histograms on three of the dominant (literal, red and blue)
    // symbol costs and store the resulting bin_id for each histogram.
    for histo in image_histo.iter_mut() {
        let mut bin_id = get_bin_id_for_entropy(cost_range[LITERAL], histo.costs[LITERAL].bits);
        if !low_effort {
            for index in [RED, BLUE] {
                bin_id = bin_id * NUM_PARTITIONS
                    + get_bin_id_for_entropy(cost_range[index], histo.costs[index].bits);
            }
        }
        histo.bin_id = bin_id as u16;
    }
}

/// Merges some histograms with same bin_id together if it's advantageous.
/// 'combine_cost_factor' has to be divided by 100.
fn histogram_combine_entropy_bin<'a>(
    image_histo: &mut Vec<Histogram<'a>>,
    cur_combo: &mut Histogram<'a>,
    combine_cost_factor: i64,
    low_effort: bool,
) -> Result<(), EncodeError> {
    /// The number of failures after which histograms are merged anyway.
    const MAX_COMBINE_FAILURES: u16 = 32;

    // For each bin, the position of the histogram that accumulates all
    // histograms with the same bin_id, and the number of combine failures.
    let mut bin_info = [(None::<usize>, 0u16); BIN_SIZE];
    let has_non_trivial = |histo: &Histogram<'_>| {
        [RED, BLUE, ALPHA]
            .iter()
            .any(|&index| histo.trivial_symbol[index] == NON_TRIVIAL_SYM)
    };

    let mut idx = 0;
    while idx < image_histo.len() {
        let (first, num_combine_failures) = &mut bin_info[usize::from(image_histo[idx].bin_id)];
        let Some(first) = *first else {
            *first = Some(idx);
            idx += 1;
            continue;
        };
        if low_effort {
            // The first one is before this one, so it stays where it is.
            let histo = image_histo.swap_remove(idx);
            image_histo[first].merge(histo)?;
            continue;
        }
        // try to merge #idx into #first (both share the same bin_id)
        let histo = &image_histo[idx];
        let histo_first = &image_histo[first];
        let bit_cost_thresh = -div_round(
            (histo.bit_cost as i64).wrapping_mul(combine_cost_factor),
            100,
        );
        if histogram_add_eval(histo_first, histo, cur_combo, bit_cost_thresh)? {
            // Try to merge two histograms only if the combo is a trivial one or
            // the two candidate histograms are already non-trivial.
            // For some images, 'try_combine' turns out to be false for a lot of
            // histogram pairs. In that case, we fallback to combining
            // histograms as usual to avoid increasing the header size.
            let try_combine = !has_non_trivial(cur_combo)
                || (has_non_trivial(histo) && has_non_trivial(histo_first));
            if try_combine || *num_combine_failures >= MAX_COMBINE_FAILURES {
                // move the (better) merged histogram to its final slot
                std::mem::swap(cur_combo, &mut image_histo[first]);
                image_histo.swap_remove(idx);
                continue;
            }
            *num_combine_failures += 1;
        }
        idx += 1;
    }
    if low_effort {
        // for low_effort case, update the final cost when everything is merged
        for histo in image_histo.iter_mut() {
            histo.compute_cost();
        }
    }
    Ok(())
}

/// Implement a Lehmer random number generator with a multiplicative constant
/// of 48271 and a modulo constant of 2^31 - 1.
fn my_rand(seed: &mut u32) -> u32 {
    *seed = (u64::from(*seed) * 48271 % 2_147_483_647) as u32;
    *seed
}

// -----------------------------------------------------------------------------
// Histogram pairs priority queue

/// Pair of histograms.
#[derive(Clone, Copy)]
struct HistogramPair {
    idx1: usize,
    idx2: usize,
    cost_diff: i64,
    cost_combo: u64,
    costs: [PopulationCost; 5],
}

/// A queue of pairs, the best of which is the first.
struct HistoQueue {
    queue: Vec<HistogramPair>,
    max_size: usize,
}

impl HistoQueue {
    fn new(max_size: usize) -> HistoQueue {
        HistoQueue {
            queue: Vec::new(),
            max_size,
        }
    }

    /// Check whether a pair in the queue should be updated as head or not.
    fn update_head(&mut self, pair: usize) {
        debug_assert!(self.queue[pair].cost_diff < 0);
        if self.queue[pair].cost_diff < self.queue[0].cost_diff {
            // Replace the best pair.
            self.queue.swap(pair, 0);
        }
    }

    /// Create a pair from indices "idx1" and "idx2" provided its cost
    /// is inferior to "threshold", a negative entropy.
    /// It returns the cost of the pair, or 0 if it superior to threshold.
    fn push(
        &mut self,
        histograms: &[Histogram<'_>],
        idx1: usize,
        idx2: usize,
        threshold: i64,
    ) -> i64 {
        // Stop here if the queue is full.
        if self.queue.len() == self.max_size {
            return 0;
        }
        debug_assert!(threshold <= 0);
        let mut pair = HistogramPair {
            idx1: idx1.min(idx2),
            idx2: idx1.max(idx2),
            cost_diff: 0,
            cost_combo: 0,
            costs: [PopulationCost::default(); 5],
        };
        // Do not even consider the pair if it does not improve the entropy.
        if !pair.update(histograms, threshold) {
            return 0;
        }
        self.queue.push(pair);
        self.update_head(self.queue.len() - 1);
        pair.cost_diff
    }
}

impl HistogramPair {
    /// Replaces the bad_id with good_id in the pair.
    fn fix(&mut self, bad_id: usize, good_id: usize) {
        if self.idx1 == bad_id {
            self.idx1 = good_id;
        }
        if self.idx2 == bad_id {
            self.idx2 = good_id;
        }
        if self.idx1 > self.idx2 {
            std::mem::swap(&mut self.idx1, &mut self.idx2);
        }
    }

    /// Update the cost diff and combo of a pair of histograms. This needs to be
    /// called when the histograms have been merged with a third one.
    /// Returns whether the cost diff is less than the threshold.
    fn update(&mut self, histograms: &[Histogram<'_>], cost_threshold: i64) -> bool {
        let h1 = &histograms[self.idx1];
        let h2 = &histograms[self.idx2];
        let sum_cost = h1.bit_cost.wrapping_add(h2.bit_cost) as i64;
        let threshold = saturate_add(sum_cost, cost_threshold);
        let Some((cost_combo, costs)) = get_combined_histogram_entropy(h1, h2, threshold) else {
            return false;
        };
        self.cost_combo = cost_combo;
        self.costs = costs;
        self.cost_diff = (cost_combo as i64).wrapping_sub(sum_cost);
        true
    }
}

// -----------------------------------------------------------------------------

/// Combines histograms by continuously choosing the one with the highest cost
/// reduction.
fn histogram_combine_greedy(image_histo: &mut Vec<Histogram<'_>>) -> Result<(), EncodeError> {
    let image_histo_size = image_histo.len();
    // image_histo_size^2 for the queue size is safe: every pair is inserted at
    // most once at first, and then image_histo_size - 1 of them for the first
    // merge, image_histo_size - 2 for the second one, etc.
    let mut histo_queue = HistoQueue::new(image_histo_size * image_histo_size);

    // Initialize the queue.
    for i in 0..image_histo_size {
        for j in i + 1..image_histo_size {
            histo_queue.push(image_histo, i, j, 0);
        }
    }

    while let Some(&HistogramPair {
        idx1,
        idx2,
        cost_combo,
        costs,
        ..
    }) = histo_queue.queue.first()
    {
        // Remove the second histogram and merge it into the first, which is
        // before it and so stays where it is.
        let histo = image_histo.swap_remove(idx2);
        image_histo[idx1].merge(histo)?;
        image_histo[idx1].update_cost(cost_combo, costs);

        // Remove pairs intersecting the just combined best pair.
        let mut i = 0;
        while i < histo_queue.queue.len() {
            let p = &mut histo_queue.queue[i];
            if p.idx1 == idx1 || p.idx2 == idx1 || p.idx1 == idx2 || p.idx2 == idx2 {
                histo_queue.queue.swap_remove(i);
            } else {
                p.fix(image_histo.len(), idx2);
                histo_queue.update_head(i);
                i += 1;
            }
        }

        // Push new pairs formed with combined histogram to the queue.
        for i in 0..image_histo.len() {
            if i != idx1 {
                histo_queue.push(image_histo, idx1, i, 0);
            }
        }
    }
    Ok(())
}

/// Perform histogram aggregation using a stochastic approach.
/// Returns whether a greedy approach needs to be performed afterwards.
fn histogram_combine_stochastic(
    image_histo: &mut Vec<Histogram<'_>>,
    min_cluster_size: usize,
) -> Result<bool, EncodeError> {
    /// Its size impacts the quality of the compression and the speed: the
    /// smaller the faster but the worse for the compression.
    const HISTO_QUEUE_SIZE: usize = 9;

    let mut seed = 1;
    let mut tries_with_no_success = 0;
    let outer_iters = image_histo.len();
    let num_tries_no_success = outer_iters / 2;
    let mut histo_queue = HistoQueue::new(HISTO_QUEUE_SIZE);

    if image_histo.len() < min_cluster_size {
        return Ok(true);
    }

    // Collapse similar histograms in 'image_histo'.
    for _ in 0..outer_iters {
        if image_histo.len() < min_cluster_size {
            break;
        }
        tries_with_no_success += 1;
        if tries_with_no_success >= num_tries_no_success {
            break;
        }
        let mut best_cost = histo_queue.queue.first().map_or(0, |pair| pair.cost_diff);
        let size = image_histo.len() as u32;
        // size / 2 was chosen empirically. Less means faster but worse
        // compression.
        let num_tries = size / 2;

        // Pick random samples.
        if size >= 2 {
            let rand_range = (size - 1) * size;
            for _ in 0..num_tries {
                // Choose two different histograms at random and try to combine
                // them.
                let tmp = my_rand(&mut seed) % rand_range;
                let idx1 = tmp / (size - 1);
                let mut idx2 = tmp % (size - 1);
                if idx2 >= idx1 {
                    idx2 += 1;
                }

                // Calculate cost reduction on combination.
                let curr_cost =
                    histo_queue.push(image_histo, idx1 as usize, idx2 as usize, best_cost);
                if curr_cost < 0 {
                    // found a better pair?
                    best_cost = curr_cost;
                    // Empty the queue if we reached full capacity.
                    if histo_queue.queue.len() == histo_queue.max_size {
                        break;
                    }
                }
            }
        }
        // Get the best histograms.
        let Some(&HistogramPair {
            idx1: best_idx1,
            idx2: best_idx2,
            cost_combo,
            costs,
            ..
        }) = histo_queue.queue.first()
        else {
            continue;
        };
        // Merge the histograms and remove best_idx2 from the queue.
        // The first is before the second and so stays where it is.
        let histo = image_histo.swap_remove(best_idx2);
        image_histo[best_idx1].merge(histo)?;
        image_histo[best_idx1].update_cost(cost_combo, costs);
        // Parse the queue and update each pair that deals with best_idx1,
        // best_idx2 or the histogram that was last.
        let mut j = 0;
        while j < histo_queue.queue.len() {
            let p = &mut histo_queue.queue[j];
            let is_idx1_best = p.idx1 == best_idx1 || p.idx1 == best_idx2;
            let is_idx2_best = p.idx2 == best_idx1 || p.idx2 == best_idx2;
            // The front pair could have been duplicated by a random pick so
            // check for it all the time nevertheless.
            if is_idx1_best && is_idx2_best {
                histo_queue.queue.swap_remove(j);
                continue;
            }
            // Any pair containing one of the two best indices should only refer
            // to best_idx1. Its cost should also be updated.
            if is_idx1_best || is_idx2_best {
                p.fix(best_idx2, best_idx1);
                // The histogram that was last has moved to
                // best_idx2; libwebp could still read it at its old index.
                p.fix(image_histo.len(), best_idx2);
                // Re-evaluate the cost of an updated pair.
                if !p.update(image_histo, 0) {
                    histo_queue.queue.swap_remove(j);
                    continue;
                }
            }
            p.fix(image_histo.len(), best_idx2);
            histo_queue.update_head(j);
            j += 1;
        }
        tries_with_no_success = 0;
    }
    Ok(image_histo.len() <= min_cluster_size)
}

// -----------------------------------------------------------------------------
// Histogram refinement

/// Finds the best 'out' histogram for each of the 'in' histograms, and returns
/// the 'out' histograms that follow from that.
/// At call-time, 'out' contains the histograms of the clusters.
/// Note: we assume that the bit_cost of 'out' is already up-to-date.
fn histogram_remap(
    in_histo: &[Histogram<'_>],
    out: Vec<Histogram<'_>>,
    symbols: &mut [u32],
    cache_bits: u32,
) -> Result<Vec<Histogram<'static>>, EncodeError> {
    if out.len() > 1 {
        let mut previous = 0;
        for (histo, symbol) in in_histo.iter().zip(&mut *symbols) {
            // Arbitrarily set to the previous value if unused to help future
            // LZ77.
            if !histo.is_empty() {
                let mut best_bits = i64::MAX;
                previous = 0;
                for (k, out_histo) in out.iter().enumerate() {
                    if let Some(cur_bits) = histogram_add_thresh(out_histo, histo, best_bits) {
                        best_bits = cur_bits;
                        previous = k as u32;
                    }
                }
            }
            *symbol = previous;
        }
    } else {
        symbols.fill(0);
    }

    // Recompute each out based on raw and symbols.
    let out_size = out.len();
    drop(out);
    let mut out = Vec::new();
    out.try_reserve_exact(out_size)
        .map_err(|_| EncodeError::OutOfMemory)?;
    for _ in 0..out_size {
        out.push(Histogram::new(cache_bits)?);
    }
    for (histo, &symbol) in in_histo.iter().zip(&*symbols) {
        if !histo.is_empty() {
            histogram_add_eq(histo, &mut out[symbol as usize]);
        }
    }
    Ok(out)
}

fn get_combine_cost_factor(histo_size: usize, quality: i32) -> i64 {
    let mut combine_cost_factor = 16;
    if quality < 90 {
        if histo_size > 256 {
            combine_cost_factor /= 2;
        }
        if histo_size > 512 {
            combine_cost_factor /= 2;
        }
        if histo_size > 1024 {
            combine_cost_factor /= 2;
        }
        if quality <= 50 {
            combine_cost_factor /= 2;
        }
    }
    combine_cost_factor
}

/// Builds the histogram image: the clustered histograms of the tiles, and for
/// each tile in `histogram_symbols` the one it uses.
#[expect(clippy::too_many_arguments, reason = "the signature is libwebp's")]
pub(super) fn get_histo_image_symbols<P: Pixel>(
    xsize: usize,
    ysize: usize,
    argb: Pixels<'_, P>,
    refs: &BackwardRefs,
    quality: i32,
    low_effort: bool,
    histogram_bits: u32,
    cache_bits: u32,
    histogram_symbols: &mut [u32],
) -> Result<Vec<Histogram<'static>>, EncodeError> {
    let histo_xsize = sub_sample_size(xsize, histogram_bits);
    let histo_ysize = sub_sample_size(ysize, histogram_bits);
    let image_histo_raw_size = histo_xsize * histo_ysize;
    let num_counts = num_counts(cache_bits);
    let mut counts = try_vec(image_histo_raw_size * num_counts, 0)?;
    // Don't attempt linear bin-partition heuristic for
    // histograms of small sizes (as bin_map will be very sparse) and
    // maximum quality q==100 (to preserve the compression gains at that level).
    let entropy_combine_num_bins = if low_effort { NUM_PARTITIONS } else { BIN_SIZE };

    // Construct the histograms from backward references.
    histogram_build(xsize, histogram_bits, argb, refs, cache_bits, &mut counts);
    // Compute their bit_cost.
    let orig_histo: Vec<_> = counts
        .chunks_exact(num_counts)
        .map(|counts| {
            let mut histo = Histogram::from_counts(Cow::Borrowed(counts));
            histo.compute_cost();
            histo
        })
        .collect();
    // Skip the histograms that are completely empty, which can happen for
    // tiles with no information (when they are skipped because of LZ77).
    let used = orig_histo.iter().filter(|histo| !histo.is_empty());
    let mut image_histo: Vec<_> = used.cloned().collect();
    let entropy_combine = image_histo.len() > entropy_combine_num_bins * 2 && quality < 100;

    if entropy_combine {
        let combine_cost_factor = get_combine_cost_factor(image_histo_raw_size, quality);
        histogram_analyze_entropy_bin(&mut image_histo, low_effort);
        // Collapse histograms with similar entropy.
        histogram_combine_entropy_bin(
            &mut image_histo,
            &mut Histogram::new(cache_bits)?,
            combine_cost_factor,
            low_effort,
        )?;
    }

    // Don't combine the histograms using stochastic and greedy heuristics for
    // low-effort compression mode.
    if !low_effort || !entropy_combine {
        // cubic ramp between 1 and MAX_HISTO_GREEDY:
        let quality = i64::from(quality);
        let threshold_size = 1 + div_round(
            quality * quality * quality * (MAX_HISTO_GREEDY - 1),
            100 * 100 * 100,
        );
        if histogram_combine_stochastic(&mut image_histo, threshold_size as usize)? {
            histogram_combine_greedy(&mut image_histo)?;
        }
    }

    // Find the optimal map from original histograms to the final ones.
    histogram_remap(&orig_histo, image_histo, histogram_symbols, cache_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A histogram of a tile whose values are up to about `spread` from zero.
    fn histogram(seed: &mut u32, cache_bits: u32, spread: u32) -> Histogram<'static> {
        let mut histo = Histogram::new(cache_bits).unwrap();
        for _ in 0..my_rand(seed) % 5000 {
            for index in [RED, BLUE, ALPHA, LITERAL] {
                let value = my_rand(seed) % spread * (my_rand(seed) % spread) / spread;
                let value = if my_rand(seed) & 1 == 0 {
                    value
                } else {
                    value.wrapping_neg()
                };
                let value = if index == ALPHA { 255 } else { value % 256 };
                histo.population_mut(index)[value as usize] += 1;
            }
            let literals = histo.population_mut(LITERAL);
            let rest = literals.len() as u32 - 256;
            literals[256 + (my_rand(seed) % rest * (my_rand(seed) % spread) / 256) as usize] += 1;
            histo.population_mut(DISTANCE)[(my_rand(seed) % spread / 8) as usize] += 1;
        }
        histo.compute_cost();
        histo
    }

    #[test]
    fn pairs_are_rejected_by_their_cost_only() {
        let mut seed = 1;
        for round in 0..300 {
            let cache_bits = [0, 1, 4, 10][round % 4];
            let spread = |seed: &mut u32| [2, 9, 40, 200][(my_rand(seed) % 4) as usize];
            let (spread1, spread2) = (spread(&mut seed), spread(&mut seed));
            let a = histogram(&mut seed, cache_bits, spread1);
            let mut b = histogram(&mut seed, cache_bits, spread2);
            // Some have large counts.
            if round % 5 == 0 {
                for index in 0..5 {
                    b.population_mut(index).iter_mut().for_each(|n| *n *= 300);
                }
                b.compute_cost();
            }
            let (cost, costs) = get_combined_histogram_entropy(&a, &b, i64::MAX).unwrap();
            let mut sum = Histogram::new(cache_bits).unwrap();
            for index in 0..5 {
                let counts = a.population(index).iter().zip(b.population(index));
                let out = sum.population_mut(index).iter_mut();
                out.zip(counts).for_each(|(out, (n1, n2))| *out = n1 + n2);
                let entropy = bits_entropy_unrefined(sum.population(index)).entropy;
                assert!(min_combined_entropy(&a, &b, index) <= entropy as i64);
            }
            sum.compute_cost();
            assert_eq!(cost, sum.bit_cost);
            for (cost, expected) in costs.iter().zip(&sum.costs) {
                assert_eq!(cost.bits, expected.bits);
            }
            for threshold in [cost / 2, cost - cost / 100, cost] {
                assert!(get_combined_histogram_entropy(&a, &b, threshold as i64).is_none());
            }
            assert!(get_combined_histogram_entropy(&a, &b, cost as i64 + 1).is_some());
        }
    }

    #[test]
    fn many_counts_of_one_symbol_do_not_raise_the_bound() {
        let red = |counts: &dyn Fn(usize) -> u32| {
            let mut histo = Histogram::new(0).unwrap();
            let population = histo.population_mut(RED).iter_mut().enumerate();
            population.for_each(|(i, n)| *n = counts(i));
            histo.compute_cost();
            histo
        };
        // The logarithms of these are far from their approximations.
        for (few, many, others) in [(16, 2_226_513, 839), (16, 150_418, 93)] {
            let few = red(&|i| if i == 0 { few } else { 0 });
            let many = red(&|i| if i == 0 { many } else { 0 });
            let others = red(&|_| others);
            for (a, b) in [(&few, &many), (&many, &few)] {
                let mut merged = Histogram::new(0).unwrap();
                assert!(histogram_add_eval(a, b, &mut merged, i64::MAX).unwrap());
                let mut sum = Histogram::new(0).unwrap();
                histogram_add(&merged, &others, &mut sum);
                sum.compute_cost();
                let entropy = bits_entropy_unrefined(sum.population(RED)).entropy;
                assert!(min_combined_entropy(&merged, &others, RED) <= entropy as i64);
                let threshold = sum.bit_cost as i64 + 1;
                assert!(get_combined_histogram_entropy(&merged, &others, threshold).is_some());
            }
        }
    }
}
