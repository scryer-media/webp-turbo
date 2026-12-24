// Ported from libwebp 1.6.0 (4fa2191): src/enc/backward_references_cost_enc.c
//
// Copyright 2017 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the intervals are in one array
// and linked by index; costs are kept only for the pixels that are still to be
// decided; pixels that follow each other in an interval, with the same offset,
// are passed over in one step; the pixels are colours or bytes that stand for
// them.

//! Improves backward references with the estimated cost of each symbol.

use super::{
    backward_refs::{
        BackwardRefs, HashChain, MAX_LENGTH, distance_to_plane_code, match_length, match_offset,
    },
    color_cache::ColorCache,
    histogram::{
        ALPHA, BLUE, DISTANCE, Histogram, LITERAL, NUM_DISTANCE_CODES, NUM_LENGTH_CODES,
        NUM_LITERAL_CODES, RED,
    },
    pixels::{Pixel, Pixels},
    try_vec,
};
use crate::{
    dsp::lossless_enc::{LOG_2_PRECISION_BITS, fast_log2, prefix_encode_bits},
    enc::EncodeError,
};

/// The bits each symbol takes.
struct CostModel {
    alpha: [u32; NUM_LITERAL_CODES],
    red: [u32; NUM_LITERAL_CODES],
    blue: [u32; NUM_LITERAL_CODES],
    distance: [u32; NUM_DISTANCE_CODES],
    green: [u32; NUM_LITERAL_CODES],
    length: [u32; NUM_LENGTH_CODES],
    cache: Vec<u32>,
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
    fn build<P: Pixel>(
        xsize: usize,
        argb: Pixels<'_, P>,
        cache_bits: u32,
        refs: &BackwardRefs,
    ) -> Result<CostModel, EncodeError> {
        // The distances are converted to plane codes.
        let histo = Histogram::create(argb, refs, cache_bits, |distance| {
            distance_to_plane_code(xsize, distance)
        })?;
        let mut model = CostModel {
            alpha: [0; NUM_LITERAL_CODES],
            red: [0; NUM_LITERAL_CODES],
            blue: [0; NUM_LITERAL_CODES],
            distance: [0; NUM_DISTANCE_CODES],
            green: [0; NUM_LITERAL_CODES],
            length: [0; NUM_LENGTH_CODES],
            cache: Vec::new(),
        };
        // Greens, lengths and slots of the colour cache share one code.
        let mut literal = try_vec(histo.population(LITERAL).len(), 0)?;
        for (index, output) in [
            (LITERAL, &mut literal[..]),
            (RED, &mut model.red),
            (BLUE, &mut model.blue),
            (ALPHA, &mut model.alpha),
            (DISTANCE, &mut model.distance),
        ] {
            convert_population_count_table_to_bit_estimates(histo.population(index), output);
        }
        model.green.copy_from_slice(&literal[..NUM_LITERAL_CODES]);
        literal.drain(..NUM_LITERAL_CODES);
        model.length.copy_from_slice(&literal[..NUM_LENGTH_CODES]);
        literal.drain(..NUM_LENGTH_CODES);
        model.cache = literal;
        Ok(model)
    }

    #[inline]
    fn literal_cost(&self, v: u32) -> i64 {
        i64::from(self.alpha[(v >> 24) as usize])
            + i64::from(self.red[((v >> 16) & 0xFF) as usize])
            + i64::from(self.green[((v >> 8) & 0xFF) as usize])
            + i64::from(self.blue[(v & 0xFF) as usize])
    }

    /// Whether a pixel on its own never comes for free.
    fn singles_have_a_cost(&self) -> bool {
        // Those of the smallest costs are not rounded to nothing.
        self.green.iter().chain(&self.cache).all(|&cost| cost > 0)
    }

    #[inline]
    fn cache_cost(&self, idx: usize) -> i64 {
        i64::from(self.cache[idx])
    }

    #[inline]
    fn length_cost(&self, length: usize) -> i64 {
        let (code, extra_bits) = prefix_encode_bits(length as u32);
        i64::from(self.length[code as usize]) + (i64::from(extra_bits) << LOG_2_PRECISION_BITS)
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

/// The room for intervals: a power of two, so that no index is out of bounds
/// once masked.
const NUM_INTERVALS: usize = 512;

/// The position of an interval, or [`NO_INTERVAL`].
type Link = u16;

const NO_INTERVAL: Link = Link::MAX;

/// The number of pixels whose costs are kept. An interval starts at the
/// current pixel or at most `MAX_LENGTH` pixels after it, and is no longer than
/// that, so the costs in use never share a slot.
const NUM_COSTS: usize = 1 << 14;
const _: () = assert!(NUM_COSTS > 2 * MAX_LENGTH + 2);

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
    start: u32,
    end: u32,
    index: u32,
    previous: Link,
    next: Link,
}

/// Copies of a value on the heap.
fn boxed<T: Clone, const N: usize>(value: T) -> Result<Box<[T; N]>, EncodeError> {
    let values = try_vec(N, value)?.into_boxed_slice();
    values.try_into().map_err(|_| EncodeError::OutOfMemory)
}

/// A run of lengths that have the same cost.
struct CostCacheInterval {
    cost: i64,
    start: usize,
    /// Exclusive.
    end: usize,
}

/// If an interval is shorter than this, no need to deal with the heavy interval
/// logic, just serialize it right away. This constant is empirical.
const SKIP_DISTANCE: usize = 10;

/// The costs of the shortest lengths, and the runs of lengths that cost the
/// same.
struct LengthCosts {
    cache_intervals: Vec<CostCacheInterval>,
    cost_cache: [i64; SKIP_DISTANCE],
}

impl LengthCosts {
    fn new(pix_count: usize, cost_model: &CostModel) -> LengthCosts {
        let cost_cache = std::array::from_fn(|length| cost_model.length_cost(length));
        // Consecutive lengths are compared and if a difference in cost is
        // found, a new interval is created and bounded. All lengths with the
        // same prefix code cost the same.
        // With the current cost model, we usually have below 20 intervals.
        let mut cache_intervals = Vec::<CostCacheInterval>::new();
        let size = pix_count.min(MAX_LENGTH);
        let mut start = 0;
        while start < size {
            let cost = cost_model.length_cost(start);
            let (_, extra_bits) = prefix_encode_bits(start as u32);
            let end = (start + (1 << extra_bits)).min(size);
            match cache_intervals.last_mut() {
                Some(cur) if cur.cost == cost => cur.end = end,
                _ => cache_intervals.push(CostCacheInterval { cost, start, end }),
            }
            start = end;
        }
        LengthCosts {
            cache_intervals,
            cost_cache,
        }
    }
}

/// This structure is in charge of managing intervals and costs.
/// It keeps the CostInterval's, whose number is limited by
/// COST_CACHE_INTERVAL_SIZE_MAX.
struct CostManager<'a> {
    head: Link,
    intervals: Box<[CostInterval; NUM_INTERVALS]>,
    /// The number of intervals in the list.
    count: usize,
    /// The first of the intervals that are not in the list, linked by `next`.
    free: Link,
    /// The cost of a pixel is at its index modulo the size.
    costs: Box<[i64; NUM_COSTS]>,
    dist_array: &'a mut [u16],
}

impl CostManager<'_> {
    fn new(dist_array: &mut [u16]) -> Result<CostManager<'_>, EncodeError> {
        let mut intervals = boxed(CostInterval {
            cost: 0,
            start: 0,
            end: 0,
            index: 0,
            previous: NO_INTERVAL,
            next: NO_INTERVAL,
        })?;
        for (i, interval) in intervals.iter_mut().enumerate().take(NUM_INTERVALS - 1) {
            interval.next = i as Link + 1;
        }
        Ok(CostManager {
            head: NO_INTERVAL,
            intervals,
            count: 0,
            free: 0,
            // The cost of every pixel starts at the largest value, as we will
            // keep the minimum.
            costs: boxed(i64::MAX)?,
            dist_array,
        })
    }

    #[inline]
    fn at(&self, interval: Link) -> &CostInterval {
        &self.intervals[usize::from(interval) % NUM_INTERVALS]
    }

    #[inline]
    fn at_mut(&mut self, interval: Link) -> &mut CostInterval {
        &mut self.intervals[usize::from(interval) % NUM_INTERVALS]
    }

    /// The cost of a pixel from the one before the current one on.
    #[inline]
    fn cost(&self, i: usize) -> i64 {
        self.costs[i % NUM_COSTS]
    }

    /// Makes room for the cost of a pixel further on, once that of `i` is no
    /// longer needed.
    #[inline]
    fn retire_cost(&mut self, i: usize) {
        self.costs[i % NUM_COSTS] = i64::MAX;
    }

    /// Given the cost and the position that define an interval, update the cost
    /// at pixel 'i' if it is smaller than the previously computed value.
    #[inline]
    fn update_cost(&mut self, i: usize, position: usize, cost: i64) {
        let k = i - position;
        debug_assert!(k < MAX_LENGTH);
        let slot = &mut self.costs[i % NUM_COSTS];
        if *slot > cost {
            *slot = cost;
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
        if prev == NO_INTERVAL {
            self.head = next;
        } else {
            self.at_mut(prev).next = next;
        }
        if next != NO_INTERVAL {
            self.at_mut(next).previous = prev;
        }
    }

    /// Pop an interval in the manager.
    #[inline]
    fn pop_interval(&mut self, interval: Link) {
        let CostInterval { previous, next, .. } = *self.at(interval);
        self.connect_intervals(previous, next);
        self.at_mut(interval).next = self.free;
        self.free = interval;
        self.count -= 1;
    }

    /// Update the cost at index i with the stored interval that overlaps with i,
    /// if there is one.
    #[inline]
    fn update_cost_at_index(&mut self, i: usize) {
        let mut link = self.head;
        while link != NO_INTERVAL {
            let interval = *self.at(link);
            if interval.start as usize > i {
                break;
            }
            if interval.end as usize > i {
                self.update_cost(i, interval.index as usize, interval.cost);
                // The next ones start where this one ends or later.
                debug_assert!(
                    interval.next == NO_INTERVAL || self.at(interval.next).start >= interval.end
                );
                break;
            }
            link = interval.next;
        }
    }

    /// Does the same for the current pixel, removes the intervals that end
    /// before it, and returns the cost, which is
    /// final. An outdated interval is always the first of the list: the
    /// intervals are sorted, not empty and do not overlap.
    #[inline]
    fn settle_cost(&mut self, i: usize) -> i64 {
        while self.head != NO_INTERVAL {
            let head = self.head;
            let interval = *self.at(head);
            if interval.end as usize > i {
                if interval.start as usize <= i {
                    self.update_cost(i, interval.index as usize, interval.cost);
                }
                break;
            }
            self.head = interval.next;
            if interval.next != NO_INTERVAL {
                self.at_mut(interval.next).previous = NO_INTERVAL;
            }
            self.at_mut(head).next = self.free;
            self.free = head;
            self.count -= 1;
        }
        self.cost(i)
    }

    /// The pixels after `i`, whose cost is known, that cost the same because
    /// they are in the same interval: where they end, and the pixel that the
    /// interval is of. There may be none.
    #[inline]
    fn rest_of_interval(&self, i: usize, cost: i64) -> (usize, usize) {
        if self.head != NO_INTERVAL {
            let head = self.at(self.head);
            if head.cost == cost && head.start as usize <= i {
                return (head.end as usize, head.index as usize);
            }
        }
        (0, 0)
    }

    /// Given a current orphan interval and its previous interval, before
    /// it was orphaned (which can be [`NO_INTERVAL`]), set it at the right
    /// place in the list of intervals using the 'start' ordering and the
    /// previous interval as a hint.
    #[inline]
    fn position_orphan_interval(&mut self, current: Link, mut previous: Link) {
        let start = self.at(current).start;
        if previous == NO_INTERVAL {
            previous = self.head;
        }
        while previous != NO_INTERVAL && start < self.at(previous).start {
            previous = self.at(previous).previous;
        }
        let mut next = self.head;
        if previous != NO_INTERVAL {
            next = self.at(previous).next;
            while next != NO_INTERVAL && self.at(next).start < start {
                previous = next;
                next = self.at(next).next;
            }
        }
        self.connect_intervals(current, next);
        self.connect_intervals(previous, current);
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
        if self.count >= COST_CACHE_INTERVAL_SIZE_MAX {
            // Serialize the interval if we cannot store it.
            self.update_cost_per_interval(start, end, position, cost);
            return;
        }
        let interval = self.free;
        self.free = self.at(interval).next;
        self.count += 1;
        *self.at_mut(interval) = CostInterval {
            cost,
            start: start as u32,
            end: end as u32,
            index: position as u32,
            previous: NO_INTERVAL,
            next: NO_INTERVAL,
        };
        self.position_orphan_interval(interval, interval_in);
    }

    /// Given a new cost interval defined by its start at position, its length
    /// value and distance_cost, add its contributions to the previous intervals
    /// and costs.
    /// If handling the interval or one of its subintervals becomes to heavy,
    /// its contribution is added to the costs right away.
    fn push_interval(
        &mut self,
        lengths: &LengthCosts,
        distance_cost: i64,
        position: usize,
        len: usize,
    ) {
        if len < SKIP_DISTANCE {
            let codes = &mut self.dist_array[position..position + len];
            for ((k, code), length_cost) in (1..).zip(codes).zip(&lengths.cost_cache[..len]) {
                let slot = &mut self.costs[(position + usize::from(k) - 1) % NUM_COSTS];
                let cost = distance_cost + length_cost;
                if *slot > cost {
                    *slot = cost;
                    *code = k;
                }
            }
            return;
        }

        let mut link = self.head;
        for cache_interval in &lengths.cache_intervals {
            if cache_interval.start >= len {
                break;
            }
            // Define the intersection of the ith interval with the new one.
            let mut start = position + cache_interval.start;
            let end = position + cache_interval.end.min(len);
            let cost = distance_cost + cache_interval.cost;

            while link != NO_INTERVAL {
                let current = link;
                let interval = *self.at(current);
                let interval_start = interval.start as usize;
                let interval_end = interval.end as usize;
                if interval_start >= end {
                    break;
                }

                // Make sure we have some overlap
                if start >= interval_end {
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
                    self.insert_interval(link, cost, position, start, interval_start);
                    start = interval_end;
                    if start >= end {
                        break;
                    }
                    link = interval.next;
                    continue;
                }

                if start <= interval_start {
                    if interval_end <= end {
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
                        self.at_mut(current).start = end as u32;
                        break;
                    }
                } else if end < interval_end {
                    // [--------------------------------------------------------------[
                    // interval.start                                    interval.end
                    //                     [*****************************[
                    //                     start                       end
                    // We have to split the old interval as it fully contains the
                    // new one.
                    self.at_mut(current).end = start as u32;
                    self.insert_interval(
                        link,
                        interval.cost,
                        interval.index as usize,
                        end,
                        interval_end,
                    );
                    link = self.at(current).next;
                    break;
                } else {
                    // [------------------------------------[
                    // interval.start          interval.end
                    //                     [*****************************[
                    //                     start                       end
                    self.at_mut(current).end = start as u32;
                }
                link = interval.next;
            }
            // Insert the remaining interval from start to end.
            self.insert_interval(link, cost, position, start, end);
        }
    }
}

/// Adds the cost of a pixel on its own.
#[inline(always)]
fn add_single_literal_with_cost_model(
    color: u32,
    hashers: &mut Option<ColorCache>,
    cost_model: &CostModel,
    idx: usize,
    prev_cost: i64,
    cost_manager: &mut CostManager<'_>,
) {
    // The costs are not negative, so they are rounded as unsigned numbers.
    let scale = |cost: i64, percent: u64| ((cost as u64 * percent + 50) / 100) as i64;
    let mut cost_val = prev_cost;
    let slot = hashers
        .as_mut()
        .and_then(|hashers| hashers.find_or_insert(color));
    if let Some(slot) = slot {
        cost_val += scale(cost_model.cache_cost(slot), 68);
    } else {
        cost_val += scale(cost_model.literal_cost(color), 82);
    }
    cost_manager.update_cost(idx, idx, cost_val); // only one is inserted.
}

/// Finds, for each pixel, the length of the cheapest symbol that ends there.
fn backward_references_hash_chain_distance_only<P: Pixel>(
    xsize: usize,
    argb: Pixels<'_, P>,
    cache_bits: u32,
    hash_chain: &HashChain,
    refs: &BackwardRefs,
    dist_array: &mut [u16],
) -> Result<(), EncodeError> {
    let cost_model = CostModel::build(xsize, argb, cache_bits, refs)?;
    let lengths = LengthCosts::new(argb.len(), &cost_model);
    find_cheapest_symbols(
        xsize,
        argb,
        (cache_bits > 0).then(|| ColorCache::new(cache_bits)),
        &hash_chain.matches()[..argb.len()],
        &cost_model,
        &lengths,
        &mut CostManager::new(dist_array)?,
        cost_model.singles_have_a_cost(),
    );
    Ok(())
}

/// The loop over the pixels. It is a function of its own so that the models
/// are behind pointers and not deep in a large stack frame.
///
/// `singles_have_a_cost` is what [`CostModel::singles_have_a_cost`] says, or
/// false to look at every pixel.
#[expect(clippy::too_many_arguments, reason = "all that the loop needs")]
#[inline(never)]
fn find_cheapest_symbols<P: Pixel>(
    xsize: usize,
    argb: Pixels<'_, P>,
    mut hashers: Option<ColorCache>,
    matches: &[u32],
    cost_model: &CostModel,
    lengths: &LengthCosts,
    cost_manager: &mut CostManager<'_>,
    singles_have_a_cost: bool,
) {
    let pix_count = argb.len();
    // No offset is that large.
    let mut offset_prev = u32::MAX;
    let mut len_prev = 0;
    let mut offset_cost = 0;
    let mut first_offset_is_constant = false;
    let mut reach = 0;

    // We loop one pixel at a time, but store all currently best points to
    // non-processed locations from this point.
    // Add first pixel as literal.
    add_single_literal_with_cost_model(
        argb.color(argb[0]),
        &mut hashers,
        cost_model,
        0,
        0,
        cost_manager,
    );
    let mut prev_cost = cost_manager.cost(0);

    let matches = &matches[..pix_count];
    let mut i = 1;
    while i < pix_count {
        let (color, found) = (argb.color(argb[i]), matches[i]);
        let (offset, len) = (match_offset(found), match_length(found));

        // Try adding the pixel as a literal.
        add_single_literal_with_cost_model(
            color,
            &mut hashers,
            cost_model,
            i,
            prev_cost,
            cost_manager,
        );

        // If we are dealing with a non-literal.
        if len >= 2 {
            if offset != offset_prev {
                let code = distance_to_plane_code(xsize, offset);
                offset_cost = cost_model.distance_cost(code);
                first_offset_is_constant = true;
                cost_manager.push_interval(lengths, prev_cost + offset_cost, i, len);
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
                    let (mut j, mut len_j) = (i, 0);
                    if i <= reach {
                        let ahead = &matches[i + 1..reach + 2];
                        let other = ahead.iter().position(|&next| match_offset(next) != offset);
                        j += other.unwrap_or(ahead.len());
                        len_j = match_length(matches[j]);
                    }
                    // Update the cost at j - 1 and j.
                    cost_manager.update_cost_at_index(j - 1);
                    cost_manager.update_cost_at_index(j);

                    let distance_cost = cost_manager.cost(j - 1) + offset_cost;
                    cost_manager.push_interval(lengths, distance_cost, j, len_j);
                    reach = (j + len_j).saturating_sub(1);
                }
            }
        }

        prev_cost = cost_manager.settle_cost(i);
        cost_manager.retire_cost(i - 1);
        offset_prev = offset;
        len_prev = len;
        i += 1;

        // The pixels that follow in the same interval cost as much as this one,
        // unless a short copy that was found before is cheaper. A pixel on its
        // own is not, as it costs something on top. As long as they have the
        // same offset and go no further, they add nothing either.
        let (end, position) = cost_manager.rest_of_interval(i - 1, prev_cost);
        if i < end && !first_offset_is_constant && singles_have_a_cost {
            let first = i;
            let mut previous = color;
            for (&pixel, &found) in argb[i..end].iter().zip(&matches[i..end]) {
                let color = argb.color(pixel);
                let len = match_length(found);
                let slot = &mut cost_manager.costs[i % NUM_COSTS];
                if match_offset(found) != offset
                    || len < 2
                    || i + len - 1 > reach
                    || *slot < prev_cost
                {
                    break;
                }
                if *slot > prev_cost {
                    cost_manager.dist_array[i] = (i - position) as u16 + 1;
                }
                *slot = i64::MAX;
                if color != previous {
                    previous = color;
                    if let Some(hashers) = &mut hashers {
                        hashers.insert(color);
                    }
                }
                len_prev = len;
                i += 1;
            }
            if i > first {
                cost_manager.retire_cost(first - 1);
                cost_manager.costs[(i - 1) % NUM_COSTS] = prev_cost;
            }
        }
    }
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

fn backward_references_hash_chain_follow_chosen_path<P: Pixel>(
    argb: Pixels<'_, P>,
    cache_bits: u32,
    chosen_path: &[u16],
    hash_chain: &HashChain,
    refs: &mut BackwardRefs,
) -> Result<(), EncodeError> {
    let mut i = 0;
    refs.clear();
    for &len in chosen_path {
        let len = usize::from(len);
        if len == 1 {
            refs.push_single();
        } else {
            refs.push_copy(hash_chain.find_offset(i), len)?;
        }
        i += len;
    }
    refs.use_cache(argb, cache_bits)
}

/// Finds the cheapest symbols, with the costs that `refs_src` lead to.
pub(super) fn trace_backwards<P: Pixel>(
    xsize: usize,
    ysize: usize,
    argb: Pixels<'_, P>,
    cache_bits: u32,
    hash_chain: &HashChain,
    refs_src: &BackwardRefs,
    refs_dst: &mut BackwardRefs,
) -> Result<(), EncodeError> {
    let argb = argb.part(0..xsize * ysize);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intervals_have_the_cost_of_each_length() {
        let length = std::array::from_fn(|i| ((i as u32 * 7919) % 1000) << 13);
        let cost_model = CostModel {
            alpha: [1; NUM_LITERAL_CODES],
            red: [1; NUM_LITERAL_CODES],
            blue: [1; NUM_LITERAL_CODES],
            distance: [1; NUM_DISTANCE_CODES],
            green: [1; NUM_LITERAL_CODES],
            length,
            cache: Vec::new(),
        };
        for pix_count in [1, 9, 1000, 100_000] {
            let lengths = LengthCosts::new(pix_count, &cost_model);
            let mut next = 0;
            for interval in &lengths.cache_intervals {
                assert_eq!(interval.start, next);
                for length in interval.start..interval.end {
                    assert_eq!(interval.cost, cost_model.length_cost(length));
                }
                next = interval.end;
            }
            assert_eq!(next, pix_count.min(MAX_LENGTH));
        }
    }

    #[test]
    fn pixels_passed_over_have_the_symbols_they_would_have() {
        let mut state = 1u32;
        let mut random = |n: u32| {
            state = state.wrapping_mul(0x915F_77F5).wrapping_add(0x2545_F491);
            (state >> 8) % n
        };
        let (xsize, ysize) = (93, 200);
        for changes in [3, 30, 300] {
            // Rows like the ones above but for some pixels, and runs.
            let mut argb: Vec<u32> = (0..xsize as u32).map(|i| (i / 8) << 8).collect();
            while argb.len() < xsize * ysize {
                let above = argb[argb.len() - xsize];
                let is_new = random(changes) == 0;
                argb.push(if is_new { random(20) << 8 } else { above });
            }
            argb[3000..9000].fill(0x300);
            argb.copy_within(1000..2500, 12_000);
            let mut hash_chain = HashChain::new(argb.len()).unwrap();
            hash_chain
                .fill(75, Pixels::argb(&argb), xsize, ysize, false)
                .unwrap();
            for cache_bits in [0, 5] {
                let mut refs = BackwardRefs::new(argb.len());
                refs.push_single();
                refs.push_copy(1, 3).unwrap();
                (4..argb.len()).for_each(|_| refs.push_single());
                refs.use_cache(Pixels::argb(&argb), cache_bits).unwrap();
                let cost_model =
                    CostModel::build(xsize, Pixels::argb(&argb), cache_bits, &refs).unwrap();
                assert!(cost_model.singles_have_a_cost());
                let lengths = LengthCosts::new(argb.len(), &cost_model);
                let [stepwise, passed] = [false, true].map(|singles_have_a_cost| {
                    let mut dist_array = vec![0; argb.len()];
                    find_cheapest_symbols(
                        xsize,
                        Pixels::argb(&argb),
                        (cache_bits > 0).then(|| ColorCache::new(cache_bits)),
                        &hash_chain.matches()[..argb.len()],
                        &cost_model,
                        &lengths,
                        &mut CostManager::new(&mut dist_array).unwrap(),
                        singles_have_a_cost,
                    );
                    dist_array
                });
                assert!(stepwise == passed, "{changes} {cache_bits}");
            }
        }
    }
}
