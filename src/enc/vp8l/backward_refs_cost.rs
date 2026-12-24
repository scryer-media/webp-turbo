// Ported from libwebp 1.6.0 (4fa2191): src/enc/backward_references_cost_enc.c
//
// Copyright 2017 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the
// intervals are in a vector and linked by index.

//! Improves backward references with the estimated cost of each symbol.

use super::{
    backward_refs::{
        BackwardRefs, HashChain, MAX_LENGTH, PixOrCopy, add_ref, distance_to_plane_code,
    },
    color_cache::ColorCache,
    histogram::{
        ALPHA, BLUE, DISTANCE, Histogram, LITERAL, NUM_DISTANCE_CODES, NUM_LENGTH_CODES,
        NUM_LITERAL_CODES, RED,
    },
    try_vec,
};
use crate::{
    dsp::lossless_enc::{LOG_2_PRECISION_BITS, div_round, fast_log2, prefix_encode_bits},
    enc::EncodeError,
};

/// The bits each symbol takes.
struct CostModel {
    alpha: [u32; NUM_LITERAL_CODES],
    red: [u32; NUM_LITERAL_CODES],
    blue: [u32; NUM_LITERAL_CODES],
    distance: [u32; NUM_DISTANCE_CODES],
    literal: Vec<u32>,
}

fn convert_population_count_table_to_bit_estimates(population_counts: &[u32], output: &mut [u32]) {
    let mut sum = 0u32;
    let mut nonzeros = 0;
    for &count in population_counts {
        sum = sum.wrapping_add(count);
        nonzeros += u32::from(count > 0);
    }
    if nonzeros <= 1 {
        output.fill(0);
    } else {
        let logsum = fast_log2(sum);
        for (output, &count) in output.iter_mut().zip(population_counts) {
            *output = logsum.wrapping_sub(fast_log2(count));
        }
    }
}

impl CostModel {
    fn build(xsize: usize, cache_bits: u32, refs: &BackwardRefs) -> Result<CostModel, EncodeError> {
        // The distances are converted to plane codes.
        let mut histo = Histogram::new(cache_bits)?;
        for v in refs {
            histo.add_single_pix_or_copy(v, |distance| distance_to_plane_code(xsize, distance));
        }
        let mut model = CostModel {
            alpha: [0; NUM_LITERAL_CODES],
            red: [0; NUM_LITERAL_CODES],
            blue: [0; NUM_LITERAL_CODES],
            distance: [0; NUM_DISTANCE_CODES],
            literal: try_vec(histo.population(LITERAL).len(), 0)?,
        };
        for (index, output) in [
            (LITERAL, &mut model.literal[..]),
            (RED, &mut model.red),
            (BLUE, &mut model.blue),
            (ALPHA, &mut model.alpha),
            (DISTANCE, &mut model.distance),
        ] {
            convert_population_count_table_to_bit_estimates(histo.population(index), output);
        }
        Ok(model)
    }

    #[inline]
    fn literal_cost(&self, v: u32) -> i64 {
        i64::from(self.alpha[(v >> 24) as usize])
            + i64::from(self.red[((v >> 16) & 0xFF) as usize])
            + i64::from(self.literal[((v >> 8) & 0xFF) as usize])
            + i64::from(self.blue[(v & 0xFF) as usize])
    }

    #[inline]
    fn cache_cost(&self, idx: usize) -> i64 {
        i64::from(self.literal[NUM_LITERAL_CODES + NUM_LENGTH_CODES + idx])
    }

    #[inline]
    fn length_cost(&self, length: usize) -> i64 {
        let (code, extra_bits) = prefix_encode_bits(length as u32);
        i64::from(self.literal[NUM_LITERAL_CODES + code as usize])
            + (i64::from(extra_bits) << LOG_2_PRECISION_BITS)
    }

    #[inline]
    fn distance_cost(&self, distance: u32) -> i64 {
        let (code, extra_bits) = prefix_encode_bits(distance);
        i64::from(self.distance[code as usize]) + (i64::from(extra_bits) << LOG_2_PRECISION_BITS)
    }
}

// -----------------------------------------------------------------------------
// CostManager and interval handling

/// Empirical value to avoid high memory consumption but good for performance.
const COST_CACHE_INTERVAL_SIZE_MAX: usize = 500;

/// The position of an interval in the list, if there is one.
type Link = Option<u16>;

/// To perform backward reference every pixel at index 'index' is considered and
/// the cost for the MAX_LENGTH following pixels computed. Those following
/// pixels at index 'index' + k (k from 0 to MAX_LENGTH) have a cost of:
///     cost = distance cost at index + length_cost(k)
/// and the minimum value is kept. length_cost(k) is cached in an array of size
/// MAX_LENGTH.
/// Instead of performing MAX_LENGTH comparisons per pixel, we keep track of the
/// minimal values using intervals of constant cost.
/// An interval is defined by the 'index' of the pixel that generated it and
/// is only useful in a range of indices from 'start' to 'end' (exclusive), i.e.
/// it contains the minimum value for pixels between start and end.
/// Intervals are stored in a linked list and ordered by 'start'. When a new
/// interval has a better value, old intervals are split or removed. There are
/// therefore no overlapping intervals.
#[derive(Clone, Copy)]
struct CostInterval {
    cost: i64,
    start: usize,
    end: usize,
    index: usize,
    previous: Link,
    next: Link,
}

/// A run of lengths that have the same cost.
struct CostCacheInterval {
    cost: i64,
    start: usize,
    /// Exclusive.
    end: usize,
}

/// This structure is in charge of managing intervals and costs.
/// It caches the different CostCacheInterval, caches the different
/// length_cost(k) in cost_cache and the CostInterval's (whose number is limited
/// by COST_CACHE_INTERVAL_SIZE_MAX).
struct CostManager<'a> {
    head: Link,
    intervals: Vec<CostInterval>,
    /// The positions in `intervals` that are not in the list.
    free_intervals: Vec<u16>,
    cache_intervals: Vec<CostCacheInterval>,
    cost_cache: Vec<i64>,
    costs: Vec<i64>,
    dist_array: &'a mut [u16],
}

impl CostManager<'_> {
    fn new<'a>(
        dist_array: &'a mut [u16],
        cost_model: &CostModel,
    ) -> Result<CostManager<'a>, EncodeError> {
        let pix_count = dist_array.len();
        let cost_cache: Vec<i64> = (0..pix_count.min(MAX_LENGTH))
            .map(|length| cost_model.length_cost(length))
            .collect();
        // Consecutive values in 'cost_cache' are compared and if a difference
        // is found, a new interval is created and bounded.
        // With the current cost model, we usually have below 20 intervals.
        let mut cache_intervals = Vec::<CostCacheInterval>::new();
        for (i, &cost) in cost_cache.iter().enumerate() {
            match cache_intervals.last_mut() {
                Some(cur) if cur.cost == cost => cur.end = i + 1,
                _ => cache_intervals.push(CostCacheInterval {
                    cost,
                    start: i,
                    end: i + 1,
                }),
            }
        }
        Ok(CostManager {
            head: None,
            intervals: Vec::new(),
            free_intervals: Vec::new(),
            cache_intervals,
            cost_cache,
            // The cost of every pixel starts at the largest value, as we will
            // keep the minimum.
            costs: try_vec(pix_count, i64::MAX)?,
            dist_array,
        })
    }

    #[inline]
    fn at(&self, interval: u16) -> &CostInterval {
        &self.intervals[usize::from(interval)]
    }

    #[inline]
    fn at_mut(&mut self, interval: u16) -> &mut CostInterval {
        &mut self.intervals[usize::from(interval)]
    }

    /// Given the cost and the position that define an interval, update the cost
    /// at pixel 'i' if it is smaller than the previously computed value.
    #[inline]
    fn update_cost(&mut self, i: usize, position: usize, cost: i64) {
        let k = i - position;
        debug_assert!(k < MAX_LENGTH);
        if self.costs[i] > cost {
            self.costs[i] = cost;
            self.dist_array[i] = k as u16 + 1;
        }
    }

    /// Given the cost and the position that define an interval, update the cost
    /// for all the pixels between 'start' and 'end' excluded.
    #[inline]
    fn update_cost_per_interval(&mut self, start: usize, end: usize, position: usize, cost: i64) {
        for i in start..end {
            self.update_cost(i, position, cost);
        }
    }

    /// Given two intervals, make 'prev' be the previous one of 'next'.
    #[inline]
    fn connect_intervals(&mut self, prev: Link, next: Link) {
        match prev {
            Some(prev) => self.at_mut(prev).next = next,
            None => self.head = next,
        }
        if let Some(next) = next {
            self.at_mut(next).previous = prev;
        }
    }

    /// Pop an interval in the manager.
    #[inline]
    fn pop_interval(&mut self, interval: u16) {
        let CostInterval { previous, next, .. } = *self.at(interval);
        self.connect_intervals(previous, next);
        self.free_intervals.push(interval);
    }

    /// Update the cost at index i by going over all the stored intervals that
    /// overlap with i.
    /// If 'do_clean_intervals' is set, intervals that end before 'i' will be
    /// popped.
    #[inline]
    fn update_cost_at_index(&mut self, i: usize, do_clean_intervals: bool) {
        let mut link = self.head;
        while let Some(current) = link {
            let interval = *self.at(current);
            if interval.start > i {
                break;
            }
            if interval.end <= i {
                if do_clean_intervals {
                    // We have an outdated interval, remove it.
                    self.pop_interval(current);
                }
            } else {
                self.update_cost(i, interval.index, interval.cost);
            }
            link = interval.next;
        }
    }

    /// Given a current orphan interval and its previous interval, before
    /// it was orphaned (which can be None), set it at the right place in the
    /// list of intervals using the 'start' ordering and the previous interval
    /// as a hint.
    #[inline]
    fn position_orphan_interval(&mut self, current: u16, previous: Link) {
        let start = self.at(current).start;
        let mut previous = previous.or(self.head);
        while let Some(prev) = previous
            && start < self.at(prev).start
        {
            previous = self.at(prev).previous;
        }
        while let Some(prev) = previous
            && let Some(next) = self.at(prev).next
            && self.at(next).start < start
        {
            previous = Some(next);
        }

        let next = match previous {
            Some(prev) => self.at(prev).next,
            None => self.head,
        };
        self.connect_intervals(Some(current), next);
        self.connect_intervals(previous, Some(current));
    }

    /// Insert an interval in the list by starting at 'interval_in' as a hint.
    /// The intervals are sorted by 'start' value.
    #[inline]
    fn insert_interval(
        &mut self,
        interval_in: Link,
        cost: i64,
        position: usize,
        start: usize,
        end: usize,
    ) {
        if start >= end {
            return;
        }
        let count = self.intervals.len() - self.free_intervals.len();
        if count >= COST_CACHE_INTERVAL_SIZE_MAX {
            // Serialize the interval if we cannot store it.
            self.update_cost_per_interval(start, end, position, cost);
            return;
        }
        let interval = CostInterval {
            cost,
            start,
            end,
            index: position,
            previous: None,
            next: None,
        };
        let interval_new = if let Some(free) = self.free_intervals.pop() {
            *self.at_mut(free) = interval;
            free
        } else {
            self.intervals.push(interval);
            self.intervals.len() as u16 - 1
        };
        self.position_orphan_interval(interval_new, interval_in);
    }

    /// Given a new cost interval defined by its start at position, its length
    /// value and distance_cost, add its contributions to the previous intervals
    /// and costs.
    /// If handling the interval or one of its subintervals becomes to heavy,
    /// its contribution is added to the costs right away.
    fn push_interval(&mut self, distance_cost: i64, position: usize, len: usize) {
        /// If the interval is small enough, no need to deal with the heavy
        /// interval logic, just serialize it right away. This constant is
        /// empirical.
        const SKIP_DISTANCE: usize = 10;

        if len < SKIP_DISTANCE {
            for k in 0..len {
                self.update_cost(position + k, position, distance_cost + self.cost_cache[k]);
            }
            return;
        }

        let mut link = self.head;
        for i in 0..self.cache_intervals.len() {
            let cache_interval = &self.cache_intervals[i];
            if cache_interval.start >= len {
                break;
            }
            // Define the intersection of the ith interval with the new one.
            let mut start = position + cache_interval.start;
            let end = position + cache_interval.end.min(len);
            let cost = distance_cost + cache_interval.cost;

            while let Some(current) = link {
                let interval = *self.at(current);
                if interval.start >= end {
                    break;
                }

                // Make sure we have some overlap
                if start >= interval.end {
                    link = interval.next;
                    continue;
                }

                if cost >= interval.cost {
                    // When intervals are represented, the lower, the better.
                    // [**********************************************************[
                    // start                                                    end
                    //                   [----------------------------------[
                    //                   interval.start        interval.end
                    // If we are worse than what we already have, add whatever we
                    // have so far up to interval.
                    self.insert_interval(link, cost, position, start, interval.start);
                    start = interval.end;
                    if start >= end {
                        break;
                    }
                    link = interval.next;
                    continue;
                }

                if start <= interval.start {
                    if interval.end <= end {
                        //                   [----------------------------------[
                        //                   interval.start        interval.end
                        // [**************************************************************[
                        // start                                                        end
                        // We can safely remove the old interval as it is fully
                        // included.
                        self.pop_interval(current);
                    } else {
                        //              [------------------------------------[
                        //              interval.start          interval.end
                        // [*****************************[
                        // start                       end
                        self.at_mut(current).start = end;
                        break;
                    }
                } else if end < interval.end {
                    // [--------------------------------------------------------------[
                    // interval.start                                    interval.end
                    //                     [*****************************[
                    //                     start                       end
                    // We have to split the old interval as it fully contains the
                    // new one.
                    self.at_mut(current).end = start;
                    self.insert_interval(link, interval.cost, interval.index, end, interval.end);
                    link = self.at(current).next;
                    break;
                } else {
                    // [------------------------------------[
                    // interval.start          interval.end
                    //                     [*****************************[
                    //                     start                       end
                    self.at_mut(current).end = start;
                }
                link = interval.next;
            }
            // Insert the remaining interval from start to end.
            self.insert_interval(link, cost, position, start, end);
        }
    }
}

/// Adds the cost of a pixel on its own.
#[inline]
fn add_single_literal_with_cost_model(
    color: u32,
    hashers: &mut Option<ColorCache>,
    cost_model: &CostModel,
    idx: usize,
    prev_cost: i64,
    cost_manager: &mut CostManager<'_>,
) {
    let mut cost_val = prev_cost;
    if let Some(ix) = hashers.as_ref().and_then(|hashers| hashers.contains(color)) {
        cost_val += div_round(cost_model.cache_cost(ix) * 68, 100);
    } else {
        if let Some(hashers) = hashers {
            hashers.insert(color);
        }
        cost_val += div_round(cost_model.literal_cost(color) * 82, 100);
    }
    if cost_manager.costs[idx] > cost_val {
        cost_manager.costs[idx] = cost_val;
        cost_manager.dist_array[idx] = 1; // only one is inserted.
    }
}

/// Finds, for each pixel, the length of the cheapest symbol that ends there.
fn backward_references_hash_chain_distance_only(
    xsize: usize,
    argb: &[u32],
    cache_bits: u32,
    hash_chain: &HashChain,
    refs: &BackwardRefs,
    dist_array: &mut [u16],
) -> Result<(), EncodeError> {
    let pix_count = argb.len();
    let mut hashers = (cache_bits > 0).then(|| ColorCache::new(cache_bits));
    let cost_model = CostModel::build(xsize, cache_bits, refs)?;
    let mut cost_manager = CostManager::new(dist_array, &cost_model)?;
    let mut offset_prev = None;
    let mut len_prev = 0;
    let mut offset_cost = 0;
    let mut first_offset_is_constant = false;
    let mut reach = 0;

    // We loop one pixel at a time, but store all currently best points to
    // non-processed locations from this point.
    // Add first pixel as literal.
    add_single_literal_with_cost_model(argb[0], &mut hashers, &cost_model, 0, 0, &mut cost_manager);

    for i in 1..pix_count {
        let prev_cost = cost_manager.costs[i - 1];
        let offset = hash_chain.find_offset(i);
        let len = hash_chain.find_length(i);

        // Try adding the pixel as a literal.
        add_single_literal_with_cost_model(
            argb[i],
            &mut hashers,
            &cost_model,
            i,
            prev_cost,
            &mut cost_manager,
        );

        // If we are dealing with a non-literal.
        if len >= 2 {
            if Some(offset) != offset_prev {
                let code = distance_to_plane_code(xsize, offset);
                offset_cost = cost_model.distance_cost(code);
                first_offset_is_constant = true;
                cost_manager.push_interval(prev_cost + offset_cost, i, len);
            } else {
                // Instead of considering all contributions from a pixel i by
                // calling:
                //         push_interval(prev_cost + offset_cost, i, len);
                // we optimize these contributions in case offset_cost stays the
                // same for consecutive pixels. This describes a set of pixels
                // similar to a previous set (e.g. constant color regions).
                if first_offset_is_constant {
                    reach = i - 1 + len_prev - 1;
                    first_offset_is_constant = false;
                }

                if i + len - 1 > reach {
                    // We can only be go further with the same offset if the
                    // previous length was maxed, hence len_prev == len ==
                    // MAX_LENGTH.
                    // Already consider the pixel at "reach" to add intervals
                    // that are better than whatever we add.
                    debug_assert!(len == MAX_LENGTH || len == pix_count - i);
                    // Figure out the last consecutive pixel within
                    // [i, reach + 1] with the same offset.
                    let mut len_j = 0;
                    let mut j = i;
                    while j <= reach {
                        len_j = hash_chain.find_length(j + 1);
                        if hash_chain.find_offset(j + 1) != offset {
                            len_j = hash_chain.find_length(j);
                            break;
                        }
                        j += 1;
                    }
                    // Update the cost at j - 1 and j.
                    cost_manager.update_cost_at_index(j - 1, false);
                    cost_manager.update_cost_at_index(j, false);

                    let distance_cost = cost_manager.costs[j - 1] + offset_cost;
                    cost_manager.push_interval(distance_cost, j, len_j);
                    reach = (j + len_j).saturating_sub(1);
                }
            }
        }

        cost_manager.update_cost_at_index(i, true);
        offset_prev = Some(offset);
        len_prev = len;
    }
    Ok(())
}

/// We pack the path at the end of dist_array and return where it starts.
/// Example:
/// dist_array = [1x2xx3x2] => packed [1x2x1232], chosen_path = [1232]
fn pack_chosen_path(dist_array: &mut [u16]) -> usize {
    let mut path = dist_array.len();
    let mut remaining = dist_array.len();
    while remaining > 0 {
        let k = dist_array[remaining - 1];
        debug_assert!(k > 0);
        path -= 1;
        dist_array[path] = k;
        remaining = remaining.saturating_sub(usize::from(k.max(1)));
    }
    path
}

fn backward_references_hash_chain_follow_chosen_path(
    argb: &[u32],
    cache_bits: u32,
    chosen_path: &[u16],
    hash_chain: &HashChain,
    refs: &mut BackwardRefs,
) -> Result<(), EncodeError> {
    let mut hashers = (cache_bits > 0).then(|| ColorCache::new(cache_bits));
    let mut i = 0;
    refs.clear();
    for &len in chosen_path {
        if len != 1 {
            let distance = hash_chain.find_offset(i);
            add_ref(refs, PixOrCopy::Copy { distance, len })?;
            let end = i + usize::from(len);
            if let Some(hashers) = &mut hashers {
                for &pixel in &argb[i..end] {
                    hashers.insert(pixel);
                }
            }
            i = end;
        } else {
            let mut v = PixOrCopy::Literal(argb[i]);
            if let Some(hashers) = &mut hashers {
                if let Some(idx) = hashers.contains(argb[i]) {
                    // push pixel as a color cache index
                    v = PixOrCopy::CacheIdx(idx as u16);
                } else {
                    hashers.insert(argb[i]);
                }
            }
            add_ref(refs, v)?;
            i += 1;
        }
    }
    Ok(())
}

/// Finds the cheapest symbols, with the costs that `refs_src` lead to.
pub(super) fn trace_backwards(
    xsize: usize,
    ysize: usize,
    argb: &[u32],
    cache_bits: u32,
    hash_chain: &HashChain,
    refs_src: &BackwardRefs,
    refs_dst: &mut BackwardRefs,
) -> Result<(), EncodeError> {
    let argb = &argb[..xsize * ysize];
    let mut dist_array = try_vec(argb.len(), 0u16)?;
    backward_references_hash_chain_distance_only(
        xsize,
        argb,
        cache_bits,
        hash_chain,
        refs_src,
        &mut dist_array,
    )?;
    let path = pack_chosen_path(&mut dist_array);
    backward_references_hash_chain_follow_chosen_path(
        argb,
        cache_bits,
        &dist_array[path..],
        hash_chain,
        refs_dst,
    )
}
