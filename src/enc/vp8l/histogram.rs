// Ported from libwebp 1.6.0 (4fa2191): src/enc/histogram_enc.c, src/enc/histogram_enc.h
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; a set
// owns its histograms, and swaps them where the original moved pointers.

//! Histograms of the symbols of a tile, and their clustering.

use std::ops::Range;

use super::{backward_refs::PixOrCopy, try_vec};
use crate::{
    dsp::lossless_enc::{
        BitEntropy, LOG_2_PRECISION_BITS, NON_TRIVIAL_SYM, Streaks, bits_entropy_unrefined,
        div_round, dsp, prefix_encode_bits, sub_sample_size,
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

/// A simple container for histograms of data.
#[derive(Clone, Debug)]
pub(super) struct Histogram {
    counts: Vec<u32>,
    /// Index of the unique value of a population if any, `NON_TRIVIAL_SYM`
    /// otherwise.
    trivial_symbol: [u32; 5],
    /// Cached value of total bit cost.
    bit_cost: u64,
    /// Cached values of entropy costs.
    costs: [u64; 5],
    is_used: [bool; 5],
    /// Entropy bin index.
    bin_id: u16,
}

impl Histogram {
    /// An empty histogram.
    pub(super) fn new(cache_bits: u32) -> Result<Histogram, EncodeError> {
        Ok(Histogram {
            counts: try_vec(LITERAL_START + histogram_num_codes(cache_bits), 0)?,
            trivial_symbol: [NON_TRIVIAL_SYM; 5],
            bit_cost: 0,
            costs: [0; 5],
            // By default, the histogram is assumed to be used.
            is_used: [true; 5],
            bin_id: 0,
        })
    }

    /// The histogram of some symbols.
    pub(super) fn create(refs: &[PixOrCopy], cache_bits: u32) -> Result<Histogram, EncodeError> {
        let mut histo = Histogram::new(cache_bits)?;
        for v in refs {
            histo.add_single_pix_or_copy(v, |distance| distance);
        }
        Ok(histo)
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
        &mut self.counts[range]
    }

    /// Counts the components of a pixel.
    #[inline]
    pub(super) fn add_literal(&mut self, argb: u32) {
        self.counts[ALPHA_START + (argb >> 24) as usize] += 1;
        self.counts[RED_START + ((argb >> 16) & 0xFF) as usize] += 1;
        self.counts[LITERAL_START + ((argb >> 8) & 0xFF) as usize] += 1;
        self.counts[BLUE_START + (argb & 0xFF) as usize] += 1;
    }

    /// Counts a slot of the colour cache.
    #[inline]
    pub(super) fn add_cache_idx(&mut self, idx: usize) {
        self.counts[LITERAL_START + NUM_LITERAL_CODES + NUM_LENGTH_CODES + idx] += 1;
    }

    /// Counts the prefix code of a length.
    #[inline]
    pub(super) fn add_length_code(&mut self, code: u32) {
        self.counts[LITERAL_START + NUM_LITERAL_CODES + code as usize] += 1;
    }

    /// Counts a symbol, after a change to its distance if it has one.
    #[inline]
    pub(super) fn add_single_pix_or_copy(
        &mut self,
        v: &PixOrCopy,
        distance_modifier: impl Fn(u32) -> u32,
    ) {
        match *v {
            PixOrCopy::Literal(argb) => self.add_literal(argb),
            PixOrCopy::CacheIdx(idx) => self.add_cache_idx(usize::from(idx)),
            PixOrCopy::Copy { distance, len } => {
                let (code, _) = prefix_encode_bits(u32::from(len));
                self.add_length_code(code);
                let (code, _) = prefix_encode_bits(distance_modifier(distance));
                self.counts[DISTANCE_START + code as usize] += 1;
            }
        }
    }

    /// Whether nothing was counted. Known once the costs are.
    fn is_empty(&self) -> bool {
        self.is_used == [false; 5]
    }

    fn copy_from(&mut self, src: &Histogram) {
        self.counts.copy_from_slice(&src.counts);
        self.trivial_symbol = src.trivial_symbol;
        self.bit_cost = src.bit_cost;
        self.costs = src.costs;
        self.is_used = src.is_used;
        self.bin_id = src.bin_id;
    }

    /// Sets everything to zero, which marks the populations as not used.
    fn zero(&mut self) {
        self.counts.fill(0);
        self.trivial_symbol = [0; 5];
        self.bit_cost = 0;
        self.costs = [0; 5];
        self.is_used = [false; 5];
        self.bin_id = 0;
    }

    fn compute_cost(&mut self) {
        // No need to add the extra cost for length and distance as it is a
        // constant that does not influence the histograms.
        for i in 0..5 {
            (self.costs[i], self.trivial_symbol[i], self.is_used[i]) =
                population_cost(self.population(i));
        }
        self.bit_cost = self.costs.iter().sum();
    }

    fn update_cost(&mut self, bit_cost: u64, costs: [u64; 5]) {
        self.bit_cost = bit_cost;
        self.costs = costs;
    }

    /// Estimates the Entropy + Huffman + other block overhead size cost.
    pub(super) fn estimate_bits(&self) -> u64 {
        let mut cost = 0;
        for i in 0..5 {
            cost += population_cost(self.population(i)).0;
        }
        let lengths = &self.population(LITERAL)[NUM_LITERAL_CODES..][..NUM_LENGTH_CODES];
        let extra_cost = dsp().extra_cost;
        let extra = extra_cost(lengths).wrapping_add(extra_cost(self.population(DISTANCE)));
        cost + (u64::from(extra) << LOG_2_PRECISION_BITS)
    }
}

/// Histograms, the first `size` of which are in use.
pub(super) struct HistogramSet {
    histograms: Vec<Histogram>,
    size: usize,
}

impl HistogramSet {
    fn new(size: usize, cache_bits: u32) -> Result<HistogramSet, EncodeError> {
        let mut histograms = Vec::new();
        histograms
            .try_reserve_exact(size)
            .map_err(|_| EncodeError::OutOfMemory)?;
        for _ in 0..size {
            histograms.push(Histogram::new(cache_bits)?);
        }
        Ok(HistogramSet { histograms, size })
    }

    pub(super) fn in_use(&self) -> &[Histogram] {
        &self.histograms[..self.size]
    }

    pub(super) fn in_use_mut(&mut self) -> &mut [Histogram] {
        &mut self.histograms[..self.size]
    }

    /// Replaces a histogram with the last one.
    fn remove(&mut self, i: usize) {
        self.size -= 1;
        debug_assert!(self.size > 0);
        self.histograms.swap(i, self.size);
    }

    /// Adds histogram `from` to histogram `to`.
    fn merge(&mut self, from: usize, to: usize) {
        debug_assert_ne!(from, to);
        let (from, to) = if from < to {
            let (head, tail) = self.histograms.split_at_mut(to);
            (&head[from], &mut tail[0])
        } else {
            let (head, tail) = self.histograms.split_at_mut(from);
            (&tail[0], &mut head[to])
        };
        histogram_add_eq(from, to);
    }
}

// -----------------------------------------------------------------------------
// Entropy-related functions.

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

/// The entropy of a population, its only symbol if there is just one, and
/// whether it has any.
fn population_cost(population: &[u32]) -> (u64, u32, bool) {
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
        bits_entropy_refine(&bit_entropy) + final_huffman_cost(&stats),
        trivial_symbol,
        is_used,
    )
}

/// The entropy of the sum of a population of two histograms.
#[inline]
fn get_combined_entropy(h1: &Histogram, h2: &Histogram, index: usize) -> u64 {
    let is_h1_used = h1.is_used[index];
    let is_h2_used = h2.is_used[index];
    // Both populations have only one element that is non-zero: both the zero-th
    // one, or both the last one.
    let is_trivial = h1.trivial_symbol[index] != NON_TRIVIAL_SYM
        && h1.trivial_symbol[index] == h2.trivial_symbol[index];

    if is_trivial || !is_h1_used || !is_h2_used {
        return if is_h1_used {
            h1.costs[index]
        } else {
            h2.costs[index]
        };
    }

    let mut bit_entropy = BitEntropy::default();
    let mut stats = Streaks::default();
    (dsp().get_combined_entropy_unrefined)(
        h1.population(index),
        h2.population(index),
        &mut bit_entropy,
        &mut stats,
    );
    bits_entropy_refine(&bit_entropy) + final_huffman_cost(&stats)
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
    a: &Histogram,
    b: &Histogram,
    cost_threshold: i64,
) -> Option<(u64, [u64; 5])> {
    if cost_threshold <= 0 {
        return None;
    }
    let mut costs = [0; 5];
    let mut cost = 0u64;
    // No need to add the extra cost for length and distance as it is a constant
    // that does not influence the histograms.
    for (i, symbol_cost) in costs.iter_mut().enumerate() {
        *symbol_cost = get_combined_entropy(a, b, i);
        cost = cost.wrapping_add(*symbol_cost);
        if cost >= cost_threshold as u64 {
            return None;
        }
    }
    Some((cost, costs))
}

fn combine_flags(h1: &Histogram, out: &mut Histogram) {
    for i in 0..5 {
        if h1.trivial_symbol[i] != out.trivial_symbol[i] {
            out.trivial_symbol[i] = NON_TRIVIAL_SYM;
        }
        out.is_used[i] |= h1.is_used[i];
    }
}

/// Adds a histogram to another.
fn histogram_add_eq(h1: &Histogram, hout: &mut Histogram) {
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
fn histogram_add(h1: &Histogram, h2: &Histogram, hout: &mut Histogram) {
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
    a: &Histogram,
    b: &Histogram,
    out: &mut Histogram,
    cost_threshold: i64,
) -> bool {
    let sum_cost = a.bit_cost.wrapping_add(b.bit_cost) as i64;
    let threshold = saturate_add(sum_cost, cost_threshold);
    let Some((bit_cost, costs)) = get_combined_histogram_entropy(a, b, threshold) else {
        return false;
    };
    histogram_add(a, b, out);
    out.update_cost(bit_cost, costs);
    true
}

/// Same as [`histogram_add_eval`], except that the resulting histogram is not
/// stored. Only the cost C(a+b) - C(a) is evaluated. We omit the term C(b)
/// which is constant over all the evaluations.
#[inline]
fn histogram_add_thresh(a: &Histogram, b: &Histogram, cost_threshold: i64) -> Option<i64> {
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

/// Construct the histograms from backward references.
fn histogram_build(
    xsize: usize,
    histo_bits: u32,
    backward_refs: &[PixOrCopy],
    image_histo: &mut HistogramSet,
) {
    debug_assert!(histo_bits > 0);
    let histo_xsize = sub_sample_size(xsize, histo_bits);
    let mut x = 0;
    let mut y = 0;
    for v in backward_refs {
        let ix = (y >> histo_bits) * histo_xsize + (x >> histo_bits);
        image_histo.histograms[ix].add_single_pix_or_copy(v, |distance| distance);
        x += v.len();
        while x >= xsize {
            x -= xsize;
            y += 1;
        }
    }
}

/// Copies the histograms and computes its bit_cost.
fn histogram_copy_and_analyze(orig_histo: &mut HistogramSet, image_histo: &mut HistogramSet) {
    image_histo.size = 0;
    for histo in &mut orig_histo.histograms {
        histo.compute_cost();
        // Skip the histogram if it is completely empty, which can happen for
        // tiles with no information (when they are skipped because of LZ77).
        if !histo.is_empty() {
            image_histo.histograms[image_histo.size].copy_from(histo);
            image_histo.size += 1;
        }
    }
}

/// Partition histograms to different entropy bins for three dominant (literal,
/// red and blue) symbol costs and compute the histogram aggregate bit_cost.
fn histogram_analyze_entropy_bin(image_histo: &mut HistogramSet, low_effort: bool) {
    // Analyze the dominant (literal, red and blue) entropy costs.
    let mut cost_range = [(u64::MAX, 0u64); 3];
    for histo in image_histo.in_use() {
        for (index, range) in cost_range.iter_mut().enumerate() {
            range.0 = range.0.min(histo.costs[index]);
            range.1 = range.1.max(histo.costs[index]);
        }
    }

    // bin-hash histograms on three of the dominant (literal, red and blue)
    // symbol costs and store the resulting bin_id for each histogram.
    for histo in image_histo.in_use_mut() {
        let mut bin_id = get_bin_id_for_entropy(cost_range[LITERAL], histo.costs[LITERAL]);
        if !low_effort {
            for index in [RED, BLUE] {
                bin_id = bin_id * NUM_PARTITIONS
                    + get_bin_id_for_entropy(cost_range[index], histo.costs[index]);
            }
        }
        histo.bin_id = bin_id as u16;
    }
}

/// Merges some histograms with same bin_id together if it's advantageous.
/// 'combine_cost_factor' has to be divided by 100.
fn histogram_combine_entropy_bin(
    image_histo: &mut HistogramSet,
    cur_combo: &mut Histogram,
    combine_cost_factor: i64,
    low_effort: bool,
) {
    /// The number of failures after which histograms are merged anyway.
    const MAX_COMBINE_FAILURES: u16 = 32;

    // For each bin, the position of the histogram that accumulates all
    // histograms with the same bin_id, and the number of combine failures.
    let mut bin_info = [(None::<usize>, 0u16); BIN_SIZE];
    let has_non_trivial = |histo: &Histogram| {
        [RED, BLUE, ALPHA]
            .iter()
            .any(|&index| histo.trivial_symbol[index] == NON_TRIVIAL_SYM)
    };

    let mut idx = 0;
    while idx < image_histo.size {
        let (first, num_combine_failures) =
            &mut bin_info[usize::from(image_histo.histograms[idx].bin_id)];
        let Some(first) = *first else {
            *first = Some(idx);
            idx += 1;
            continue;
        };
        if low_effort {
            image_histo.merge(idx, first);
            image_histo.remove(idx);
            continue;
        }
        // try to merge #idx into #first (both share the same bin_id)
        let histo = &image_histo.histograms[idx];
        let histo_first = &image_histo.histograms[first];
        let bit_cost_thresh = -div_round(
            (histo.bit_cost as i64).wrapping_mul(combine_cost_factor),
            100,
        );
        if histogram_add_eval(histo_first, histo, cur_combo, bit_cost_thresh) {
            // Try to merge two histograms only if the combo is a trivial one or
            // the two candidate histograms are already non-trivial.
            // For some images, 'try_combine' turns out to be false for a lot of
            // histogram pairs. In that case, we fallback to combining
            // histograms as usual to avoid increasing the header size.
            let try_combine = !has_non_trivial(cur_combo)
                || (has_non_trivial(histo) && has_non_trivial(histo_first));
            if try_combine || *num_combine_failures >= MAX_COMBINE_FAILURES {
                // move the (better) merged histogram to its final slot
                std::mem::swap(cur_combo, &mut image_histo.histograms[first]);
                image_histo.remove(idx);
                continue;
            }
            *num_combine_failures += 1;
        }
        idx += 1;
    }
    if low_effort {
        // for low_effort case, update the final cost when everything is merged
        for histo in image_histo.in_use_mut() {
            histo.compute_cost();
        }
    }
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
    costs: [u64; 5],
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
    fn push(&mut self, histograms: &[Histogram], idx1: usize, idx2: usize, threshold: i64) -> i64 {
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
            costs: [0; 5],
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
    fn update(&mut self, histograms: &[Histogram], cost_threshold: i64) -> bool {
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
fn histogram_combine_greedy(image_histo: &mut HistogramSet) {
    let image_histo_size = image_histo.size;
    // image_histo_size^2 for the queue size is safe: every pair is inserted at
    // most once at first, and then image_histo_size - 1 of them for the first
    // merge, image_histo_size - 2 for the second one, etc.
    let mut histo_queue = HistoQueue::new(image_histo_size * image_histo_size);

    // Initialize the queue.
    for i in 0..image_histo_size {
        for j in i + 1..image_histo_size {
            histo_queue.push(image_histo.in_use(), i, j, 0);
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
        image_histo.merge(idx2, idx1);
        image_histo.histograms[idx1].update_cost(cost_combo, costs);

        // Remove merged histogram.
        image_histo.remove(idx2);

        // Remove pairs intersecting the just combined best pair.
        let mut i = 0;
        while i < histo_queue.queue.len() {
            let p = &mut histo_queue.queue[i];
            if p.idx1 == idx1 || p.idx2 == idx1 || p.idx1 == idx2 || p.idx2 == idx2 {
                histo_queue.queue.swap_remove(i);
            } else {
                p.fix(image_histo.size, idx2);
                histo_queue.update_head(i);
                i += 1;
            }
        }

        // Push new pairs formed with combined histogram to the queue.
        for i in 0..image_histo.size {
            if i != idx1 {
                histo_queue.push(image_histo.in_use(), idx1, i, 0);
            }
        }
    }
}

/// Perform histogram aggregation using a stochastic approach.
/// Returns whether a greedy approach needs to be performed afterwards.
fn histogram_combine_stochastic(image_histo: &mut HistogramSet, min_cluster_size: usize) -> bool {
    /// Its size impacts the quality of the compression and the speed: the
    /// smaller the faster but the worse for the compression.
    const HISTO_QUEUE_SIZE: usize = 9;

    let mut seed = 1;
    let mut tries_with_no_success = 0;
    let outer_iters = image_histo.size;
    let num_tries_no_success = outer_iters / 2;
    let mut histo_queue = HistoQueue::new(HISTO_QUEUE_SIZE);

    if image_histo.size < min_cluster_size {
        return true;
    }

    // Collapse similar histograms in 'image_histo'.
    for _ in 0..outer_iters {
        if image_histo.size < min_cluster_size {
            break;
        }
        tries_with_no_success += 1;
        if tries_with_no_success >= num_tries_no_success {
            break;
        }
        let mut best_cost = histo_queue.queue.first().map_or(0, |pair| pair.cost_diff);
        let size = image_histo.size as u32;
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
                let curr_cost = histo_queue.push(
                    image_histo.in_use(),
                    idx1 as usize,
                    idx2 as usize,
                    best_cost,
                );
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
        image_histo.merge(best_idx2, best_idx1);
        image_histo.histograms[best_idx1].update_cost(cost_combo, costs);
        image_histo.remove(best_idx2);
        // Parse the queue and update each pair that deals with best_idx1,
        // best_idx2 or image_histo_size.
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
                // 'remove' swaps, so the histogram that was last is now only at
                // best_idx2; libwebp could still read it at its old index.
                p.fix(image_histo.size, best_idx2);
                // Re-evaluate the cost of an updated pair.
                if !p.update(&image_histo.histograms, 0) {
                    histo_queue.queue.swap_remove(j);
                    continue;
                }
            }
            p.fix(image_histo.size, best_idx2);
            histo_queue.update_head(j);
            j += 1;
        }
        tries_with_no_success = 0;
    }
    image_histo.size <= min_cluster_size
}

// -----------------------------------------------------------------------------
// Histogram refinement

/// Find the best 'out' histogram for each of the 'in' histograms.
/// At call-time, 'out' contains the histograms of the clusters.
/// Note: we assume that the bit_cost of 'out' is already up-to-date.
fn histogram_remap(in_histo: &HistogramSet, out: &mut HistogramSet, symbols: &mut [u32]) {
    let out_size = out.size;
    if out_size > 1 {
        let mut previous = 0;
        for (histo, symbol) in in_histo.histograms.iter().zip(&mut *symbols) {
            // Arbitrarily set to the previous value if unused to help future
            // LZ77.
            if !histo.is_empty() {
                let mut best_bits = i64::MAX;
                previous = 0;
                for (k, out_histo) in out.in_use().iter().enumerate() {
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
    for histo in &mut out.histograms {
        histo.zero();
    }
    for (histo, &symbol) in in_histo.histograms.iter().zip(&*symbols) {
        if !histo.is_empty() {
            histogram_add_eq(histo, &mut out.histograms[symbol as usize]);
        }
    }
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
pub(super) fn get_histo_image_symbols(
    xsize: usize,
    ysize: usize,
    refs: &[PixOrCopy],
    quality: i32,
    low_effort: bool,
    histogram_bits: u32,
    cache_bits: u32,
    histogram_symbols: &mut [u32],
) -> Result<HistogramSet, EncodeError> {
    let histo_xsize = sub_sample_size(xsize, histogram_bits);
    let histo_ysize = sub_sample_size(ysize, histogram_bits);
    let image_histo_raw_size = histo_xsize * histo_ysize;
    let mut orig_histo = HistogramSet::new(image_histo_raw_size, cache_bits)?;
    let mut image_histo = HistogramSet::new(image_histo_raw_size, cache_bits)?;
    // Don't attempt linear bin-partition heuristic for
    // histograms of small sizes (as bin_map will be very sparse) and
    // maximum quality q==100 (to preserve the compression gains at that level).
    let entropy_combine_num_bins = if low_effort { NUM_PARTITIONS } else { BIN_SIZE };

    // Construct the histograms from backward references.
    histogram_build(xsize, histogram_bits, refs, &mut orig_histo);
    // Copies the histograms and computes its bit_cost.
    histogram_copy_and_analyze(&mut orig_histo, &mut image_histo);
    let entropy_combine = image_histo.size > entropy_combine_num_bins * 2 && quality < 100;

    if entropy_combine {
        let combine_cost_factor = get_combine_cost_factor(image_histo_raw_size, quality);
        histogram_analyze_entropy_bin(&mut image_histo, low_effort);
        // Collapse histograms with similar entropy.
        histogram_combine_entropy_bin(
            &mut image_histo,
            &mut Histogram::new(cache_bits)?,
            combine_cost_factor,
            low_effort,
        );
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
        if histogram_combine_stochastic(&mut image_histo, threshold_size as usize) {
            histogram_combine_greedy(&mut image_histo);
        }
    }

    // Find the optimal map from original histograms to the final ones.
    histogram_remap(&orig_histo, &mut image_histo, histogram_symbols);
    Ok(image_histo)
}
