// Ported from libwebp 1.6.0 (4fa2191): src/enc/frame_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the progress hook and the
// statistics for the caller are left out.

//! The coding loops: statistics, multi-pass convergence and coefficients.

use super::bit_writer::{BitWriter, Run};
use super::cost::{Levels, calculate_level_costs, record_coeffs};
use super::filter::{adjust_filter_strength, init_filter, store_filter_stats};
use super::iterator::Iterator;
use super::quant::{decimate, set_segment_params};
use super::tables::{COEFFS_PROBA0, COEFFS_UPDATE_PROBA};
use super::token::{CAT3, CAT4, CAT5, CAT6};
use super::types::{Encoder, ModeScore, NUM_MB_SEGMENTS, Proba, RdLevel};
use crate::dsp::enc::cost::bit_cost;
use crate::dsp::enc::{ENC_BANDS, NUM_BANDS, NUM_CTX, NUM_PROBAS, NUM_TYPES, ProbaArray};
use crate::enc::Config;

//------------------------------------------------------------------------------
// multi-pass convergence

// RIFF header, chunk header and frame header.
const HEADER_SIZE_ESTIMATE: u64 = 12 + 8 + 10;
const DQ_LIMIT: f64 = 0.4; // convergence is considered reached if dq < DQ_LIMIT
// we allow 2k of extra head-room in PARTITION0 limit.
const PARTITION0_SIZE_LIMIT: u64 = (super::syntax::MAX_PARTITION0_SIZE as u64 - 2048) << 11;

fn clamp(v: f32, min: f32, max: f32) -> f32 {
    if v < min {
        min
    } else if v > max {
        max
    } else {
        v
    }
}

/// Organizes convergence in either size or PSNR.
struct PassStats {
    is_first: bool,
    dq: f32,
    q: f32,
    last_q: f32,
    qmin: f32,
    qmax: f32,
    value: f64, // PSNR or size
    last_value: f64,
    target: f64,
    do_size_search: bool,
}

impl PassStats {
    fn new(config: &Config) -> Self {
        let do_size_search = config.target_size != 0;
        let qmin = f32::from(config.qmin);
        let qmax = f32::from(config.qmax);
        let q = clamp(config.quality, qmin, qmax);
        PassStats {
            is_first: true,
            dq: 10.,
            q,
            last_q: q,
            qmin,
            qmax,
            value: 0.,
            last_value: 0.,
            target: if do_size_search {
                config.target_size.into()
            } else if config.target_psnr > 0. {
                config.target_psnr.into()
            } else {
                40. // default, just in case
            },
            do_size_search,
        }
    }

    fn compute_next_q(&mut self) {
        let dq = if self.is_first {
            self.is_first = false;
            if self.value > self.target {
                -self.dq
            } else {
                self.dq
            }
        } else if self.value != self.last_value {
            let slope = (self.target - self.value) / (self.last_value - self.value);
            (slope * f64::from(self.last_q - self.q)) as f32
        } else {
            0. // we're done?!
        };
        // Limit variable to avoid large swings.
        self.dq = clamp(dq, -30., 30.);
        self.last_q = self.q;
        self.last_value = self.value;
        self.q = clamp(self.q + self.dq, self.qmin, self.qmax);
    }

    fn has_converged(&self) -> bool {
        f64::from(self.dq).abs() <= DQ_LIMIT
    }
}

//------------------------------------------------------------------------------
// Skip decision probability

const SKIP_PROBA_THRESHOLD: u8 = 250; // value below which using skip_proba is OK.

fn calc_skip_proba(nb: u64, total: u64) -> u8 {
    (total.saturating_sub(nb) * 255)
        .checked_div(total)
        .map_or(255, |proba| proba as u8)
}

// Returns the bit-cost for coding the skip probability.
fn finalize_skip_proba(enc: &mut Encoder) -> i32 {
    let nb_mbs = (enc.mb_w * enc.mb_h) as i32;
    let proba = &mut enc.proba;
    let nb_events = proba.nb_skip;
    proba.skip_proba = calc_skip_proba(nb_events as u64, nb_mbs as u64);
    proba.use_skip_proba = proba.skip_proba < SKIP_PROBA_THRESHOLD;
    let mut size = 256; // 'use_skip_proba' bit
    if proba.use_skip_proba {
        let skipped = nb_events.wrapping_mul(bit_cost(true, proba.skip_proba));
        let coded = (nb_mbs - nb_events).wrapping_mul(bit_cost(false, proba.skip_proba));
        size = skipped.wrapping_add(coded).wrapping_add(size);
        size = size.wrapping_add(8 * 256); // cost of signaling the 'skip_proba' itself.
    }
    size
}

// Collect statistics and deduce probabilities for next coding pass.
// Return the total bit-cost for coding the probability updates.
fn calc_token_proba(nb: i32, total: i32) -> u8 {
    if nb != 0 {
        (255 - nb * 255 / total) as u8
    } else {
        255
    }
}

// Cost of coding 'nb' 1's and 'total-nb' 0's using 'proba' probability.
fn branch_cost(nb: i32, total: i32, proba: u8) -> i32 {
    nb * bit_cost(true, proba) + (total - nb) * bit_cost(false, proba)
}

fn reset_token_stats(enc: &mut Encoder) {
    enc.proba.stats = [[[[0; NUM_PROBAS]; NUM_CTX]; NUM_BANDS]; NUM_TYPES];
}

fn finalize_token_probas(proba: &mut Proba) -> i32 {
    let mut has_changed = false;
    let mut size = 0;
    for t in 0..NUM_TYPES {
        for b in 0..NUM_BANDS {
            for c in 0..NUM_CTX {
                for p in 0..NUM_PROBAS {
                    let stats = proba.stats[t][b][c][p];
                    let nb = (stats & 0xffff) as i32;
                    let total = (stats >> 16) as i32;
                    let update_proba = COEFFS_UPDATE_PROBA[t][b][c][p];
                    let old_p = COEFFS_PROBA0[t][b][c][p];
                    let new_p = calc_token_proba(nb, total);
                    let old_cost = branch_cost(nb, total, old_p) + bit_cost(false, update_proba);
                    let new_cost =
                        branch_cost(nb, total, new_p) + bit_cost(true, update_proba) + 8 * 256;
                    let use_new_p = old_cost > new_cost;
                    size += bit_cost(use_new_p, update_proba);
                    proba.coeffs[t][b][c][p] = if use_new_p {
                        // only use proba that seem meaningful enough.
                        has_changed |= new_p != old_p;
                        size += 8 * 256;
                        new_p
                    } else {
                        old_p
                    };
                }
            }
        }
    }
    proba.dirty = has_changed;
    size
}

//------------------------------------------------------------------------------
// Finalize Segment probability based on the coding tree

fn get_proba(a: i32, b: i32) -> u8 {
    let total = a + b;
    if total == 0 {
        255 // that's the default probability.
    } else {
        ((255 * a + total / 2) / total) as u8 // rounded proba
    }
}

fn set_segment_probas(enc: &mut Encoder) {
    let mut p = [0i32; NUM_MB_SEGMENTS];
    for mb in &enc.mb_info {
        p[usize::from(mb.segment)] += 1;
    }
    if enc.segment_hdr.num_segments > 1 {
        let probas = [
            get_proba(p[0] + p[1], p[2] + p[3]),
            get_proba(p[0], p[1]),
            get_proba(p[2], p[3]),
        ];
        enc.proba.segments = probas;

        enc.segment_hdr.update_map = probas != [255; 3];
        if !enc.segment_hdr.update_map {
            for mb in &mut enc.mb_info {
                mb.segment = 0;
            }
        }
        let cost = |n: usize| {
            let (high, low) = (n >= 2, n & 1 != 0);
            let bits = bit_cost(high, probas[0]) + bit_cost(low, probas[1 + usize::from(high)]);
            p[n].wrapping_mul(bits)
        };
        enc.segment_hdr.size = (0..NUM_MB_SEGMENTS).fold(0, |sum, n| sum.wrapping_add(cost(n)));
    } else {
        enc.segment_hdr.update_map = false;
        enc.segment_hdr.size = 0;
    }
}

//------------------------------------------------------------------------------
// Coefficient coding

#[inline(always)]
fn put_coeffs(bw: &mut Run, ctx: u32, res: &Levels, prob: &ProbaArray) -> bool {
    let mut n = res.first;
    // should be prob[ENC_BANDS[n]], but it's equivalent for n=0 or 1
    let mut p = &prob[n][ctx as usize];
    if !bw.put_bit(res.last >= 0, p[0]) {
        return false;
    }

    while n < 16 {
        let c = i32::from(res.coeffs[n]);
        n += 1;
        let mut v = c.abs();
        let next = &prob[usize::from(ENC_BANDS[n])];
        if !bw.put_bit(v != 0, p[1]) {
            p = &next[0];
            continue;
        }
        if !bw.put_bit(v > 1, p[2]) {
            p = &next[1];
        } else {
            if !bw.put_bit(v > 4, p[3]) {
                if bw.put_bit(v != 2, p[4]) {
                    bw.put_bit(v == 4, p[5]);
                }
            } else if !bw.put_bit(v > 10, p[6]) {
                if !bw.put_bit(v > 6, p[7]) {
                    bw.put_bit(v == 6, 159);
                } else {
                    bw.put_bit(v >= 9, 165);
                    bw.put_bit(v & 1 == 0, 145);
                }
            } else {
                let tab: &[u8] = if v < 3 + (8 << 1) {
                    // CAT3  (3b)
                    bw.put_bit(false, p[8]);
                    bw.put_bit(false, p[9]);
                    v -= 3 + 8;
                    &CAT3
                } else if v < 3 + (8 << 2) {
                    // CAT4  (4b)
                    bw.put_bit(false, p[8]);
                    bw.put_bit(true, p[9]);
                    v -= 3 + (8 << 1);
                    &CAT4
                } else if v < 3 + (8 << 3) {
                    // CAT5  (5b)
                    bw.put_bit(true, p[8]);
                    bw.put_bit(false, p[10]);
                    v -= 3 + (8 << 2);
                    &CAT5
                } else {
                    // CAT6 (11b)
                    bw.put_bit(true, p[8]);
                    bw.put_bit(true, p[10]);
                    v -= 3 + (8 << 3);
                    &CAT6
                };
                for (i, &proba) in tab.iter().enumerate() {
                    bw.put_bit(v & (1 << (tab.len() - 1 - i)) != 0, proba);
                }
            }
            p = &next[2];
        }
        bw.put_bit_uniform(c < 0);
        if n == 16 || !bw.put_bit(n as i32 <= res.last, p[0]) {
            return true; // EOB
        }
    }
    true
}

/// Hands the levels of the current macroblock to `code` in coding order, each
/// with its context. `code` returns whether there was a non-zero level.
fn for_each_residual(
    it: &mut Iterator,
    enc: &mut Encoder,
    rd: &ModeScore,
    mut code: impl FnMut(&mut Encoder, u32, &Levels) -> bool,
) {
    it.nz_to_bytes(enc);

    let (first, coeff_type) = if enc.mb_info[it.mb].i16 {
        let res = Levels::new(enc, 0, 1, &rd.y_dc_levels);
        let nz = u32::from(code(enc, it.top_nz[8] + it.left_nz[8], &res));
        it.top_nz[8] = nz;
        it.left_nz[8] = nz;
        (1, 0)
    } else {
        (0, 3)
    };

    // luma-AC
    for (n, levels) in rd.y_ac_levels.iter().enumerate() {
        let (x, y) = (n & 3, n >> 2);
        let res = Levels::new(enc, first, coeff_type, levels);
        let nz = u32::from(code(enc, it.top_nz[x] + it.left_nz[y], &res));
        it.top_nz[x] = nz;
        it.left_nz[y] = nz;
    }

    // U/V
    for (n, levels) in rd.uv_levels.iter().enumerate() {
        let ch = 4 + (n >> 2) * 2;
        let (x, y) = (ch + (n & 1), ch + ((n >> 1) & 1));
        let res = Levels::new(enc, 0, 2, levels);
        let nz = u32::from(code(enc, it.top_nz[x] + it.left_nz[y], &res));
        it.top_nz[x] = nz;
        it.left_nz[y] = nz;
    }

    it.bytes_to_nz(enc);
}

fn code_residuals(it: &mut Iterator, enc: &mut Encoder, rd: &ModeScore) {
    let part = it.bw;
    for_each_residual(it, enc, rd, |enc, ctx, res| {
        let prob = &enc.proba.coeffs[res.coeff_type];
        enc.parts[part].run(|bw| put_coeffs(bw, ctx, res, prob))
    });
}

// Same as code_residuals, but doesn't actually write anything.
// Instead, it just records the event distribution.
fn record_residuals(it: &mut Iterator, enc: &mut Encoder, rd: &ModeScore) {
    for_each_residual(it, enc, rd, |enc, ctx, res| {
        record_coeffs(ctx, res, &mut enc.proba.stats[res.coeff_type])
    });
}

fn record_tokens(it: &mut Iterator, enc: &mut Encoder, rd: &ModeScore) {
    for_each_residual(it, enc, rd, |enc, ctx, res| {
        let stats = &mut enc.proba.stats[res.coeff_type];
        enc.tokens.record_coeffs(ctx, res, stats)
    });
}

fn get_psnr(mse: u64, size: u64) -> f64 {
    if mse > 0 && size > 0 {
        10. * (255. * 255. * size as f64 / mse as f64).log10()
    } else {
        99.
    }
}

//------------------------------------------------------------------------------
//  stat_loop(): only collect statistics (number of skips, token usage, ...).
//  This is used for deciding optimal probabilities. It also modifies the
//  quantizer value if some target (size, PSNR) was specified.

fn set_loop_params(enc: &mut Encoder, q: f32) {
    // Make sure the quality parameter is inside valid bounds
    let q = clamp(q, 0., 100.);

    set_segment_params(enc, q); // setup segment quantizations and filters
    set_segment_probas(enc); // compute segment probabilities

    // Reset the statistics about: number of skips, token proba, level cost,...
    calculate_level_costs(&mut enc.proba);
    enc.proba.nb_skip = 0;
}

fn one_stat_pass(
    enc: &mut Encoder,
    rd_opt: RdLevel,
    mut nb_mbs: usize,
    stats: &mut PassStats,
) -> u64 {
    let mut size = 0u64;
    let mut size_p0 = 0u64;
    let mut distortion = 0u64;
    let pixel_count = nb_mbs as u64 * 384;

    let mut it = Iterator::new(enc);
    let mut info = ModeScore::default();
    set_loop_params(enc, stats.q);
    loop {
        it.import(enc, false);
        if decimate(&mut it, enc, &mut info, rd_opt) {
            // Just record the number of skips and act like skip_proba is not used.
            enc.proba.nb_skip += 1;
        }
        record_residuals(&mut it, enc, &info);
        size = size.wrapping_add((info.rd.r + info.rd.h) as u64);
        size_p0 = size_p0.wrapping_add(info.rd.h as u64);
        distortion = distortion.wrapping_add(info.rd.d as u64);
        it.save_boundary(enc);
        if !it.next(enc) {
            break;
        }
        nb_mbs -= 1;
        if nb_mbs == 0 {
            break;
        }
    }

    size_p0 = size_p0.wrapping_add(enc.segment_hdr.size as u64);
    if stats.do_size_search {
        size = size.wrapping_add(finalize_skip_proba(enc) as u64);
        size = size.wrapping_add(finalize_token_probas(&mut enc.proba) as u64);
        size = (size.wrapping_add(size_p0).wrapping_add(1024) >> 11) + HEADER_SIZE_ESTIMATE;
        stats.value = size as f64;
    } else {
        stats.value = get_psnr(distortion, pixel_count);
    }
    size_p0
}

fn stat_loop(enc: &mut Encoder) {
    let method = enc.method;
    let do_search = enc.do_search;
    let fast_probe = (method == 0 || method == 3) && !do_search;
    let mut num_pass_left = enc.config.pass;
    let rd_opt = if method >= 3 || do_search {
        RdLevel::Basic
    } else {
        RdLevel::None
    };
    let mut nb_mbs = enc.mb_w * enc.mb_h;
    let mut stats = PassStats::new(enc.config);

    reset_token_stats(enc);

    // Fast mode: quick analysis pass over few mbs. Better than nothing.
    if fast_probe {
        nb_mbs = match (method, nb_mbs > 200) {
            // we need more stats for method 3 to be reliable.
            (3, true) => nb_mbs >> 1,
            (3, false) => 100,
            (_, true) => nb_mbs >> 2,
            (_, false) => 50,
        };
    }

    while num_pass_left > 0 {
        num_pass_left -= 1;
        let is_last_pass =
            stats.has_converged() || num_pass_left == 0 || enc.max_i4_header_bits == 0;
        let size_p0 = one_stat_pass(enc, rd_opt, nb_mbs, &mut stats);
        if size_p0 == 0 {
            return;
        }
        if enc.max_i4_header_bits > 0 && size_p0 > PARTITION0_SIZE_LIMIT {
            num_pass_left += 1;
            enc.max_i4_header_bits >>= 1; // strengthen header bit limitation...
            continue; // ...and start over
        }
        if is_last_pass {
            break;
        }
        // If no target size: just do several pass without changing 'q'
        if do_search {
            stats.compute_next_q();
            if stats.has_converged() {
                break;
            }
        }
    }
    if !do_search || !stats.do_size_search {
        // Need to finalize probas now, since it wasn't done during the search.
        finalize_skip_proba(enc);
        finalize_token_probas(&mut enc.proba);
    }
    calculate_level_costs(&mut enc.proba); // finalize costs
}

//------------------------------------------------------------------------------
// Main loops
//

const AVERAGE_BYTES_PER_MB: [usize; 8] = [50, 24, 16, 9, 7, 5, 3, 2];

fn pre_loop_initialize(enc: &mut Encoder) {
    let average_bytes_per_mb = AVERAGE_BYTES_PER_MB[(enc.base_quant >> 4) as usize];
    let bytes_per_parts = enc.mb_w * enc.mb_h * average_bytes_per_mb / enc.num_parts;
    // Initialize the bit-writers
    enc.parts = (0..enc.num_parts)
        .map(|_| BitWriter::new(bytes_per_parts))
        .collect();
}

fn post_loop_finalize(enc: &mut Encoder) {
    for part in &mut enc.parts {
        part.finish();
    }
    adjust_filter_strength(enc); // ...and store filter stats.
}

//------------------------------------------------------------------------------
//  encode_loop(): does the final bitstream coding.

fn reset_after_skip(it: &mut Iterator, enc: &mut Encoder) {
    if enc.mb_info[it.mb].i16 {
        enc.nz[it.nz] = 0; // reset all predictors
        it.left_nz[8] = 0;
    } else {
        enc.nz[it.nz] &= 1 << 24; // preserve the dc_nz bit
    }
}

/// Collects statistics, then codes the picture into the token partitions.
pub(super) fn encode_loop(enc: &mut Encoder) {
    pre_loop_initialize(enc);

    stat_loop(enc); // stats-collection loop

    let rd_opt = enc.rd_opt_level;
    let dont_use_skip = !enc.proba.use_skip_proba;
    let mut info = ModeScore::default();
    let mut it = Iterator::new(enc);
    init_filter(enc);
    loop {
        it.import(enc, false);
        // Warning! order is important: first call decimate() and
        // *then* decide how to code the skip decision if there's one.
        if !decimate(&mut it, enc, &mut info, rd_opt) || dont_use_skip {
            code_residuals(&mut it, enc, &info);
        } else {
            // reset predictors after a skip
            reset_after_skip(&mut it, enc);
        }
        store_filter_stats(&mut it, enc);
        it.save_boundary(enc);
        if !it.next(enc) {
            break;
        }
    }

    post_loop_finalize(enc);
}

//------------------------------------------------------------------------------
// Single pass using Token Buffer.

const MIN_COUNT: usize = 96; // minimum number of macroblocks before updating stats

/// Records the picture as tokens and refines the probabilities on the way.
pub(super) fn encode_token_loop(enc: &mut Encoder) {
    // Roughly refresh the proba eight times per pass
    let max_count = ((enc.mb_w * enc.mb_h) >> 3).max(MIN_COUNT);
    let mut num_pass_left = enc.config.pass;
    let do_search = enc.do_search;
    let rd_opt = enc.rd_opt_level;
    let pixel_count = (enc.mb_w * enc.mb_h) as u64 * 384;
    let mut stats = PassStats::new(enc.config);
    let mut info = ModeScore::default();

    pre_loop_initialize(enc);

    while num_pass_left > 0 {
        num_pass_left -= 1;
        let is_last_pass =
            stats.has_converged() || num_pass_left == 0 || enc.max_i4_header_bits == 0;
        let mut size_p0 = 0u64;
        let mut distortion = 0u64;
        let mut cnt = max_count;
        let mut it = Iterator::new(enc);
        set_loop_params(enc, stats.q);
        if is_last_pass {
            reset_token_stats(enc);
            init_filter(enc); // don't collect stats until last pass (too costly)
        }
        enc.tokens.clear();
        loop {
            it.import(enc, false);
            if cnt == 0 {
                finalize_token_probas(&mut enc.proba);
                calculate_level_costs(&mut enc.proba); // refresh cost tables for rd-opt
                cnt = max_count;
            } else {
                cnt -= 1;
            }
            decimate(&mut it, enc, &mut info, rd_opt);
            record_tokens(&mut it, enc, &info);
            size_p0 = size_p0.wrapping_add(info.rd.h as u64);
            distortion = distortion.wrapping_add(info.rd.d as u64);
            if is_last_pass {
                store_filter_stats(&mut it, enc);
            }
            it.save_boundary(enc);
            if !it.next(enc) {
                break;
            }
        }

        size_p0 = size_p0.wrapping_add(enc.segment_hdr.size as u64);
        if stats.do_size_search {
            let mut size = finalize_token_probas(&mut enc.proba) as u64;
            size = size.wrapping_add(enc.tokens.estimate_size(&enc.proba.coeffs));
            size = size.wrapping_add(size_p0).wrapping_add(1024) >> 11; // -> size in bytes
            size += HEADER_SIZE_ESTIMATE;
            stats.value = size as f64;
        } else {
            // compute and store PSNR
            stats.value = get_psnr(distortion, pixel_count);
        }

        if enc.max_i4_header_bits > 0 && size_p0 > PARTITION0_SIZE_LIMIT {
            num_pass_left += 1;
            enc.max_i4_header_bits >>= 1; // strengthen header bit limitation...
            continue; // ...and start over
        }
        if is_last_pass {
            break; // done
        }
        if do_search {
            stats.compute_next_q(); // Adjust q
        }
    }
    if !stats.do_size_search {
        finalize_token_probas(&mut enc.proba);
    }
    enc.tokens.emit(&mut enc.parts[0], &enc.proba.coeffs);
    post_loop_finalize(enc);
}
