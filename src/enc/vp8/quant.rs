// Ported from libwebp 1.6.0 (4fa2191): src/enc/quant_enc.c, src/dsp/quant.h
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; swapped pointers to scratch
// blocks became indices of two blocks, or copies of the block that is kept; the
// trellis search computes what depends on a coefficient alone beforehand; the
// ten predictions of a 4x4 block are tried together; the cost of the levels is
// only computed for the modes that can still be the best.

//! Quantisation, trellis search and the choice of the prediction modes.

use super::cost::{get_cost_luma4, get_cost_luma16, get_cost_uv};
use super::filter::filter_strength_from_delta;
use super::iterator::Iterator;
use super::tables::{
    AC_TABLE, AC_TABLE2, DC_TABLE, FIXED_COSTS_I4, FIXED_COSTS_I16, FIXED_COSTS_UV,
};
use super::types::{
    Encoder, MAX_COST, ModeScore, NUM_MB_SEGMENTS, NUM_PRED_MODES, RdLevel, RdScore, Score,
    SegmentInfo,
};
use crate::dsp::enc::cost::bit_cost;
use crate::dsp::enc::filter::transform_wht;
use crate::dsp::enc::{
    BPS, C8DC8, C8HE8, C8TM8, C8VE8, DSP_SCAN, ENC_BANDS, I4Coeffs, I4DC4, I4HD4, I4HE4, I4HU4,
    I4LD4, I4RD4, I4Scores, I4TM4, I4VE4, I4VL4, I4VR4, I16DC16, I16HE16, I16TM16, I16VE16,
    LEVEL_FIXED_COSTS, MAX_LEVEL, MAX_VARIABLE_LEVEL, NUM_BANDS, NUM_BMODES, QFIX, U_OFF_ENC,
    Vp8Matrix, Y_OFF_ENC, ZIGZAG, copy4x4, copy16x8, quantdiv,
};
use crate::enc::FilterType;

const MID_ALPHA: i32 = 64; // neutral value for susceptibility
const MIN_ALPHA: i32 = 30; // lowest usable value for susceptibility
const MAX_ALPHA: i32 = 100; // higher meaningful value for susceptibility

// Scaling constant between the sns value and the QP power-law modulation. Must
// be strictly less than 1.
const SNS_TO_DQ: f64 = 0.9;

// number of non-zero coeffs below which we consider the block very flat
// (and apply a penalty to complex predictions)
const FLATNESS_LIMIT_I16: u32 = 0; // I16 mode (special case)
const FLATNESS_LIMIT_I4: u32 = 3; // I4 mode
const FLATNESS_LIMIT_UV: u32 = 2; // UV mode
const FLATNESS_PENALTY: Score = 140; // roughly ~1bit per block

const RD_DISTO_MULT: Score = 256; // distortion multiplier (equivalent of lambda)

fn mult_8b(a: i32, b: i32) -> Score {
    Score::from((a * b + 128) >> 8)
}

const fn bias(b: u32) -> u32 {
    b << (QFIX - 8)
}

const BIAS_MATRICES: [[u8; 2]; 3] = [
    // [luma-ac,luma-dc,chroma][dc,ac]
    [96, 110],
    [96, 108],
    [110, 115],
];

// Sharpening by (slightly) raising the hi-frequency coeffs.
// Hack-ish but helpful for mid-bitrate range. Use with care.
const SHARPEN_BITS: u32 = 11; // number of descaling bits for sharpening bias
#[rustfmt::skip]
const FREQ_SHARPENING: [u8; 16] = [
    0, 30, 60, 90,
    30, 60, 90, 90,
    60, 90, 90, 90,
    90, 90, 90, 90,
];

//------------------------------------------------------------------------------
// Initialize quantization parameters

/// Fills in the matrix from its first two steps. Returns the average quantizer.
fn expand_matrix(m: &mut Vp8Matrix, kind: usize) -> i32 {
    for i in 0..2 {
        m.iq[i] = ((1 << QFIX) / u32::from(m.q[i])) as u16;
        m.bias[i] = bias(BIAS_MATRICES[kind][i].into());
        // zthresh is the exact value such that quantdiv(coeff, iq, bias) is:
        //   * zero if coeff <= zthresh
        //   * non-zero if coeff > zthresh
        m.zthresh[i] = ((1 << QFIX) - 1 - m.bias[i]) / u32::from(m.iq[i]);
    }
    for i in 2..16 {
        m.q[i] = m.q[1];
        m.iq[i] = m.iq[1];
        m.bias[i] = m.bias[1];
        m.zthresh[i] = m.zthresh[1];
    }
    let mut sum = 0;
    for i in 0..16 {
        m.sharpen[i] = if kind == 0 {
            // we only use sharpening for AC luma coeffs
            ((u32::from(FREQ_SHARPENING[i]) * u32::from(m.q[i])) >> SHARPEN_BITS) as u16
        } else {
            0
        };
        sum += i32::from(m.q[i]);
    }
    (sum + 8) >> 4
}

fn setup_matrices(enc: &mut Encoder) {
    let tlambda_scale = if enc.method >= 4 {
        i32::from(enc.config.sns_strength)
    } else {
        0
    };
    let (dq_y1_dc, dq_y2_dc, dq_y2_ac) = (enc.dq_y1_dc, enc.dq_y2_dc, enc.dq_y2_ac);
    let (dq_uv_dc, dq_uv_ac) = (enc.dq_uv_dc, enc.dq_uv_ac);
    let num_segments = enc.segment_hdr.num_segments;
    for m in &mut enc.dqm[..num_segments] {
        let at = |dq: i32, max: i32| (m.quant + dq).clamp(0, max) as usize;
        m.y1.q[0] = DC_TABLE[at(dq_y1_dc, 127)].into();
        m.y1.q[1] = AC_TABLE[at(0, 127)];

        m.y2.q[0] = u16::from(DC_TABLE[at(dq_y2_dc, 127)]) * 2;
        m.y2.q[1] = AC_TABLE2[at(dq_y2_ac, 127)];

        m.uv.q[0] = DC_TABLE[at(dq_uv_dc, 117)].into();
        m.uv.q[1] = AC_TABLE[at(dq_uv_ac, 127)];

        let q_i4 = expand_matrix(&mut m.y1, 0);
        let q_i16 = expand_matrix(&mut m.y2, 1);
        let q_uv = expand_matrix(&mut m.uv, 2);

        // none of these constants should be < 1
        m.lambda_i4 = ((3 * q_i4 * q_i4) >> 7).max(1);
        m.lambda_i16 = (3 * q_i16 * q_i16).max(1);
        m.lambda_uv = ((3 * q_uv * q_uv) >> 6).max(1);
        m.lambda_mode = ((q_i4 * q_i4) >> 7).max(1);
        m.lambda_trellis_i4 = ((7 * q_i4 * q_i4) >> 3).max(1);
        m.lambda_trellis_i16 = ((q_i16 * q_i16) >> 2).max(1);
        m.lambda_trellis_uv = ((q_uv * q_uv) << 1).max(1);
        m.tlambda = ((tlambda_scale * q_i4) >> 5).max(1);

        m.min_disto = 20 * i32::from(m.y1.q[0]); // quantization-aware min disto
        m.max_edge = 0;

        m.i4_penalty = Score::from(1000 * q_i4 * q_i4);
    }
}

//------------------------------------------------------------------------------
// Initialize filtering parameters

// Very small filter-strength values have close to no visual effect. So we can
// save a little decoding-CPU by turning filtering off for these.
const FSTRENGTH_CUTOFF: i32 = 2;

fn setup_filter_strength(enc: &mut Encoder) {
    // level0 is in [0..500]. Using '-f 50' as filter_strength is mid-filtering.
    let level0 = 5 * i32::from(enc.config.filter_strength);
    for m in &mut enc.dqm {
        // We focus on the quantization of AC coeffs.
        let qstep = i32::from(AC_TABLE[m.quant.clamp(0, 127) as usize]) >> 2;
        let base_strength = filter_strength_from_delta(enc.filter_hdr.sharpness, qstep);
        // Segments with lower complexity ('beta') will be less filtered.
        let f = base_strength * level0 / (256 + m.beta);
        m.fstrength = if f < FSTRENGTH_CUTOFF { 0 } else { f.min(63) };
    }
    // We record the initial strength (mainly for the case of 1-segment only).
    enc.filter_hdr.level = enc.dqm[0].fstrength;
    enc.filter_hdr.simple = enc.config.filter_type == FilterType::Simple;
    enc.filter_hdr.sharpness = enc.config.filter_sharpness.into();
}

//------------------------------------------------------------------------------

// Note: if you change the values below, remember that the max range
// allowed by the syntax for DQ_UV is [-16,16].
const MAX_DQ_UV: i32 = 6;
const MIN_DQ_UV: i32 = -4;

// We want to emulate jpeg-like behaviour where the expected "good" quality
// is around q=75. Internally, our "good" middle is around c=50. So we
// map accordingly using linear piece-wise function
fn quality_to_compression(c: f64) -> f64 {
    let linear_c = if c < 0.75 { c * (2. / 3.) } else { 2. * c - 1. };
    // The file size roughly scales as pow(quantizer, 3.). Actually, the
    // exponent is somewhere between 2.8 and 3.2, but we're mostly interested
    // in the mid-quant range. So we scale the compressibility inversely to
    // this power-law: quant ~= compression ^ 1/3. This law holds well for
    // low quant. Finer modeling for high-quant would make use of AC_TABLE
    // more explicitly.
    linear_c.powf(1. / 3.)
}

fn quality_to_jpeg_compression(c: f64, alpha: f64) -> f64 {
    // We map the complexity 'alpha' and quality setting 'c' to a compression
    // exponent empirically matched to the compression curve of libjpeg6b.
    // On average, the WebP output size will be roughly similar to that of a
    // JPEG file compressed with same quality factor.
    let amin = 0.30;
    let amax = 0.85;
    let exp_min = 0.4;
    let exp_max = 0.9;
    let slope = (exp_min - exp_max) / (amax - amin);
    // Linearly interpolate 'expn' from exp_min to exp_max
    // in the [amin, amax] range.
    let expn = if alpha > amax {
        exp_min
    } else if alpha < amin {
        exp_max
    } else {
        exp_max + slope * (alpha - amin)
    };
    c.powf(expn)
}

fn segments_are_equivalent(s1: &SegmentInfo, s2: &SegmentInfo) -> bool {
    s1.quant == s2.quant && s1.fstrength == s2.fstrength
}

fn simplify_segments(enc: &mut Encoder) {
    let mut map = [0u8, 1, 2, 3];
    let num_segments = enc.segment_hdr.num_segments;
    let mut num_final_segments = 1;
    for s1 in 1..num_segments {
        // find similar segments
        let found = enc.dqm[..num_final_segments]
            .iter()
            .position(|s2| segments_are_equivalent(&enc.dqm[s1], s2));
        map[s1] = found.unwrap_or(num_final_segments) as u8;
        if found.is_none() {
            if num_final_segments != s1 {
                enc.dqm[num_final_segments] = enc.dqm[s1];
            }
            num_final_segments += 1;
        }
    }
    if num_final_segments < num_segments {
        // Remap
        for mb in &mut enc.mb_info {
            mb.segment = map[usize::from(mb.segment)];
        }
        enc.segment_hdr.num_segments = num_final_segments;
        // Replicate the trailing segment infos (it's mostly cosmetics)
        for i in num_final_segments..num_segments {
            enc.dqm[i] = enc.dqm[num_final_segments - 1];
        }
    }
}

/// Sets the quantisers and filter strengths for a quality.
pub(super) fn set_segment_params(enc: &mut Encoder, quality: f32) {
    let num_segments = enc.segment_hdr.num_segments;
    let sns_strength = i32::from(enc.config.sns_strength);
    let amp = SNS_TO_DQ * f64::from(sns_strength) / 100. / 128.;
    let q = f64::from(quality) / 100.;
    let c_base = if enc.config.emulate_jpeg_size {
        quality_to_jpeg_compression(q, f64::from(enc.alpha) / 255.)
    } else {
        quality_to_compression(q)
    };
    for dqm in &mut enc.dqm[..num_segments] {
        // We modulate the base coefficient to accommodate for the quantization
        // susceptibility and allow denser segments to be quantized more.
        let expn = 1. - amp * f64::from(dqm.alpha);
        let c = c_base.powf(expn);
        dqm.quant = ((127. * (1. - c)) as i32).clamp(0, 127);
    }

    // purely indicative in the bitstream (except for the 1-segment case)
    enc.base_quant = enc.dqm[0].quant;

    // fill-in values for the unused segments (required by the syntax)
    for i in num_segments..NUM_MB_SEGMENTS {
        enc.dqm[i].quant = enc.base_quant;
    }

    // uv_alpha is normally spread around ~60. The useful range is
    // typically ~30 (quite bad) to ~100 (ok to decimate UV more).
    // We map it to the safe maximal range of MAX/MIN_DQ_UV for dq_uv.
    let dq_uv_ac = (enc.uv_alpha - MID_ALPHA) * (MAX_DQ_UV - MIN_DQ_UV) / (MAX_ALPHA - MIN_ALPHA);
    // we rescale by the user-defined strength of adaptation
    let dq_uv_ac = dq_uv_ac * sns_strength / 100;
    // and make it safe.
    let dq_uv_ac = dq_uv_ac.clamp(MIN_DQ_UV, MAX_DQ_UV);
    // We also boost the dc-uv-quant a little, based on sns-strength, since
    // U/V channels are quite more reactive to high quants (flat DC-blocks
    // tend to appear, and are unpleasant).
    let dq_uv_dc = -4 * sns_strength / 100;
    let dq_uv_dc = dq_uv_dc.clamp(-15, 15); // 4bit-signed max allowed

    enc.dq_y1_dc = 0;
    enc.dq_y2_dc = 0;
    enc.dq_y2_ac = 0;
    enc.dq_uv_dc = dq_uv_dc;
    enc.dq_uv_ac = dq_uv_ac;

    setup_filter_strength(enc); // initialize segments' filtering, eventually

    if num_segments > 1 {
        simplify_segments(enc);
    }

    setup_matrices(enc); // finalize quantization matrices
}

//------------------------------------------------------------------------------
// Predictions

// Must be ordered using {DC_PRED, TM_PRED, V_PRED, H_PRED} as index
const I16_MODE_OFFSETS: [usize; NUM_PRED_MODES] = [I16DC16, I16TM16, I16VE16, I16HE16];
const UV_MODE_OFFSETS: [usize; NUM_PRED_MODES] = [C8DC8, C8TM8, C8VE8, C8HE8];

// Must be indexed using {B_DC_PRED -> B_HU_PRED} as index
const I4_MODE_OFFSETS: [usize; NUM_BMODES] = [
    I4DC4, I4TM4, I4VE4, I4HE4, I4RD4, I4VR4, I4LD4, I4VL4, I4HD4, I4HU4,
];

// Layout:
// +----+----+
// |YYYY|UUVV| 0
// |YYYY|UUVV| 4
// |YYYY|....| 8
// |YYYY|....| 12
// +----+----+

const SCAN_UV: [usize; 8] = {
    let mut scan = [0; 8];
    let mut n = 0;
    while n < 8 {
        scan[n] = DSP_SCAN[16 + n];
        n += 1;
    }
    scan
};

//------------------------------------------------------------------------------
// Distortion measurement

const WEIGHT_Y: [u16; 16] = [38, 32, 20, 9, 32, 28, 17, 7, 20, 17, 10, 4, 9, 7, 4, 2];
const WEIGHT_TRELLIS: [u16; 16] = [30, 27, 19, 11, 27, 24, 17, 10, 19, 17, 12, 8, 11, 10, 8, 6];

impl RdScore {
    /// The worst score.
    fn worst() -> Self {
        RdScore {
            score: MAX_COST,
            ..RdScore::default()
        }
    }

    fn add(&mut self, other: &RdScore) {
        self.d += other.d;
        self.sd += other.sd;
        self.r += other.r;
        self.h += other.h;
        self.nz |= other.nz; // here, new nz bits are accumulated.
        self.score += other.score;
    }

    fn set_score(&mut self, lambda: i32) {
        self.score = (self.r + self.h) * Score::from(lambda) + RD_DISTO_MULT * (self.d + self.sd);
    }
}

/// Whether at most `thresh` AC levels are not zero.
#[inline]
fn is_flat(levels: &[[i16; 16]], thresh: u32) -> bool {
    let mut score = 0;
    for levels in levels {
        // omit DC, we're only interested in AC
        let nonzero: u16 = levels.iter().map(|&v| u16::from(v != 0)).sum();
        score += u32::from(nonzero) - u32::from(levels[0] != 0);
        if score > thresh {
            return false;
        }
    }
    true
}

/// The number of levels that are not zero.
#[inline]
fn count_nonzero(levels: &[[i16; 16]]) -> u32 {
    let levels = levels.as_flattened().iter();
    levels.map(|&v| u16::from(v != 0)).sum::<u16>().into()
}

/// The least that so many levels cost: the sign of each of them takes a bit.
fn min_cost(nonzero: u32) -> Score {
    const {
        let mut level = 1;
        while level < LEVEL_FIXED_COSTS.len() {
            assert!(LEVEL_FIXED_COSTS[level] >= LEVEL_FIXED_COSTS[1]);
            level += 1;
        }
    }
    Score::from(nonzero) * Score::from(LEVEL_FIXED_COSTS[1])
}

/// Whether all samples of a 16x16 block are the same.
fn is_flat_source16(src: &[u8]) -> bool {
    let v = [src[0]; 16];
    (0..16).all(|y| src[y * BPS..][..16] == v)
}

//------------------------------------------------------------------------------
// Performs trellis-optimized quantization.

// Trellis node
#[derive(Clone, Copy, Default)]
struct Node {
    prev: u8,   // best previous node
    level: i16, // level
}

// If a coefficient was quantized to a value Q (using a neutral bias),
// we test all alternate possibilities between [Q-MIN_DELTA, Q+MAX_DELTA],
// with MIN_DELTA = 0 and MAX_DELTA = 1.
// We don't test negative values though.
const NUM_NODES: usize = 2;

/// The position after that of each coefficient in the zigzag order.
const ZIGZAG_END: [i32; 16] = {
    let mut end = [0; 16];
    let mut n = 0;
    while n < 16 {
        end[ZIGZAG[n] as usize] = n as i32 + 1;
        n += 1;
    }
    end
};

fn rd_score_trellis(lambda: i32, rate: i32, distortion: i32) -> Score {
    Score::from(rate) * Score::from(lambda) + RD_DISTO_MULT * Score::from(distortion)
}

// Coefficient types.
const TYPE_I16_AC: usize = 0;
const TYPE_I4_AC: usize = 3;

fn trellis_quantize_block(
    enc: &Encoder,
    input: &mut [i16; 16],
    out: &mut [i16; 16],
    ctx0: usize,
    coeff_type: usize,
    mtx: &Vp8Matrix,
    lambda: i32,
) -> bool {
    let band = |n: usize| usize::from(ENC_BANDS[n]);
    let probas = &enc.proba.coeffs[coeff_type];
    let costs = &enc.proba.level_cost[coeff_type];
    let first = usize::from(coeff_type == TYPE_I16_AC);
    let mut nodes = [[Node::default(); NUM_NODES]; 16];

    let thresh = i32::from(mtx.q[1]) * i32::from(mtx.q[1]) / 4;
    let last_proba = probas[band(first)][ctx0][0];

    // note: it's important to take sign of the _original_ coeff,
    // so we don't have to consider level < 0 afterward.
    let original = *input;

    // What depends on a coefficient alone is computed for all of them at once.
    let mut levels0 = [0i32; 16];
    let mut thresh_levels = [0i32; 16];
    let mut delta_errors = [[0i32; 16]; NUM_NODES];
    let [deltas0, deltas1] = &mut delta_errors;
    for j in 0..16 {
        let v = i32::from(original[j]);
        let q = u32::from(mtx.q[j]);
        let iq = u32::from(mtx.iq[j]);
        let coeff0 = v.unsigned_abs() + u32::from(mtx.sharpen[j]);
        let level0 = quantdiv(coeff0, iq, bias(0x00)).min(MAX_LEVEL); // neutral bias
        levels0[j] = level0;
        thresh_levels[j] = quantdiv(coeff0, iq, bias(0x80)).min(MAX_LEVEL);
        // Compute delta_error = how much coding a level will
        // subtract to max_error as distortion.
        // Here, distortion = sum of (|coeff_i| - level_i * Q_i)^2
        let max_error = coeff0.wrapping_mul(coeff0);
        let weight = u32::from(WEIGHT_TRELLIS[j]);
        let delta_error = |error: u32| {
            let delta = error.wrapping_mul(error).wrapping_sub(max_error);
            weight.wrapping_mul(delta) as i32
        };
        let error0 = coeff0.wrapping_sub((level0 as u32).wrapping_mul(q));
        deltas0[j] = delta_error(error0);
        deltas1[j] = delta_error(error0.wrapping_sub(q));
    }

    // compute the position of the last interesting coefficient
    // we don't need to go inspect up to n = 16 coeffs. We can just go up
    // to last + 1 (inclusive) without losing much.
    let mut last = 0;
    // The position after that of the last coefficient whose level can be other
    // than zero. A path never ends on a later one.
    let mut end = 0;
    for j in 0..16 {
        let v = i32::from(original[j]);
        last = last.max(if v * v > thresh { ZIGZAG_END[j] } else { 0 });
        end = end.max(if thresh_levels[j] > 0 {
            ZIGZAG_END[j]
        } else {
            0
        });
    }
    let end = (end as usize).min((last as usize).clamp(first, 15) + 1);

    // compute 'skip' score. This is the max score one can do.
    let mut best_score = rd_score_trellis(lambda, bit_cost(false, last_proba), 0);

    // initialize source node. A state is a partial RD score and the costs of
    // the next level.
    let rate = if ctx0 == 0 {
        bit_cost(true, last_proba)
    } else {
        0
    };
    let mut scores = [rd_score_trellis(lambda, rate, 0); NUM_NODES];
    let mut tables = [&costs[band(first)][ctx0]; NUM_NODES];
    let mut best_path = None; // best-last/best-level

    // traverse trellis. There is no branch on the levels or the scores, which
    // could not be predicted.
    for (n, nodes) in nodes.iter_mut().enumerate().take(end).skip(first) {
        let j = usize::from(ZIGZAG[n]) % 16;
        let next_band = band(n + 1) % NUM_BANDS;
        let (next_costs, next_probas) = (&costs[next_band], &probas[next_band]);

        // What the level costs after each node. Retain only the best one.
        // Dead nodes (with a score >= MAX_COST) are automatically eliminated
        // since their score can't be better than the other one.
        let visit = |level: i32, delta_error: i32| {
            // A level of MAX_LEVEL + 1 is dead: its costs do not matter.
            let level = level as usize % LEVEL_FIXED_COSTS.len();
            let variable_level = level.min(MAX_VARIABLE_LEVEL);
            let score0 = scores[0] + rd_score_trellis(lambda, tables[0][variable_level].into(), 0);
            let score1 = scores[1] + rd_score_trellis(lambda, tables[1][variable_level].into(), 0);
            let fixed_cost = LEVEL_FIXED_COSTS[level].into();
            let score = score0.min(score1) + rd_score_trellis(lambda, fixed_cost, delta_error);
            let node = Node {
                prev: u8::from(score1 < score0),
                level: level as i16,
            };
            // The context of the next level, and what it costs to end here.
            let ctx = level.min(2);
            let last_pos_cost = if n < 15 {
                rd_score_trellis(lambda, bit_cost(false, next_probas[ctx][0]), 0)
            } else {
                0
            };
            (score, node, &next_costs[ctx], last_pos_cost)
        };

        // test all alternate level values around level0.
        let level = levels0[j];
        let (score0, node0, table0, last_pos_cost0) = visit(level, deltas0[j]);
        let (score1, node1, table1, last_pos_cost1) = visit(level + 1, deltas1[j]);
        let score1 = if level < thresh_levels[j] {
            score1
        } else {
            MAX_COST // Node is dead.
        };
        // Store best finding in current nodes.
        *nodes = [node0, node1];
        scores = [score0, score1];
        tables = [table0, table1];

        // Now, record best terminal node (and thus best entry in the graph).
        let end_score = score0 + last_pos_cost0;
        if (level != 0) & (end_score < best_score) {
            best_score = end_score;
            best_path = Some((n, 0));
        }
        let end_score = score1 + last_pos_cost1;
        if end_score < best_score {
            best_score = end_score;
            best_path = Some((n, 1));
        }
    }

    // Fresh start
    // Beware! We must preserve input[0]/out[0] value for TYPE_I16_AC case.
    let dc = (input[0], out[0]);
    *input = [0; 16];
    *out = [0; 16];
    if first == 1 {
        (input[0], out[0]) = dc;
    }
    let Some((last, mut best_node)) = best_path else {
        return false; // skip!
    };

    // Unwind the best path.
    let mut nz = false;
    for n in (first..=last).rev() {
        let node = &nodes[n][best_node];
        let j = usize::from(ZIGZAG[n]) % 16;
        out[n] = if original[j] < 0 {
            -node.level
        } else {
            node.level
        };
        nz |= node.level != 0;
        input[j] = (i32::from(out[n]) * i32::from(mtx.q[j])) as i16;
        best_node = usize::from(node.prev) % NUM_NODES;
    }
    nz
}

//------------------------------------------------------------------------------
// Performs: difference, transform, quantize, back-transform, add
// all at once. Output is the reconstructed block in the chosen buffer, and the
// quantized levels in *levels.

/// The buffer to reconstruct a block in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    YuvOut,
    YuvOut2,
}

/// Splits coefficients into pairs of blocks.
fn pairs(coeffs: &mut [i16]) -> &mut [[i16; 32]] {
    coeffs.as_chunks_mut().0
}

fn reconstruct_intra16(
    it: &mut Iterator,
    enc: &Encoder,
    rd: &mut ModeScore,
    target: Target,
    mode: u8,
) -> u32 {
    if it.do_trellis {
        it.nz_to_bytes(enc);
    }
    let yuv_out = match target {
        Target::YuvOut => &mut it.yuv_out,
        Target::YuvOut2 => &mut it.yuv_out2,
    };
    let yuv_out = &mut yuv_out[Y_OFF_ENC..];
    let reference = &it.yuv_p[I16_MODE_OFFSETS[usize::from(mode)]..];
    let src = &it.yuv_in[Y_OFF_ENC..];
    let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
    let mut tmp = [0i16; 256];
    let mut dc_tmp = [0i16; 16];

    for (n, tmp) in pairs(&mut tmp).iter_mut().enumerate() {
        let scan = DSP_SCAN[2 * n];
        (enc.dsp.ftransform2)(&src[scan..], &reference[scan..], tmp);
    }
    (enc.dsp.ftransform_wht)(&tmp, &mut dc_tmp);
    let has_dc = (enc.dsp.quantize_block_wht)(&mut dc_tmp, &mut rd.y_dc_levels, &dqm.y2);
    let mut nz = u32::from(has_dc) << 24;

    if it.do_trellis {
        let blocks = tmp.as_chunks_mut::<16>().0;
        for (n, (tmp, levels)) in blocks.iter_mut().zip(&mut rd.y_ac_levels).enumerate() {
            let (x, y) = (n & 3, n >> 2);
            let ctx = it.top_nz[x] + it.left_nz[y];
            let non_zero = trellis_quantize_block(
                enc,
                tmp,
                levels,
                ctx as usize,
                TYPE_I16_AC,
                &dqm.y1,
                dqm.lambda_trellis_i16,
            );
            let non_zero = u32::from(non_zero);
            it.top_nz[x] = non_zero;
            it.left_nz[y] = non_zero;
            levels[0] = 0;
            nz |= non_zero << n;
        }
    } else {
        let levels = pairs(rd.y_ac_levels.as_flattened_mut());
        for (n, (tmp, levels)) in pairs(&mut tmp).iter_mut().zip(levels).enumerate() {
            // Zero-out the first coeff, so that: a) nz is correct below, and
            // b) finding the last non-zero coeffs is simplified.
            tmp[0] = 0;
            tmp[16] = 0;
            nz |= (enc.dsp.quantize2_blocks)(tmp, levels, &dqm.y1) << (2 * n);
        }
    }

    // Transform back
    transform_wht(&dc_tmp, &mut tmp);
    for (n, tmp) in pairs(&mut tmp).iter().enumerate() {
        let scan = DSP_SCAN[2 * n];
        (enc.dsp.itransform)(&reference[scan..], tmp, &mut yuv_out[scan..], true);
    }
    nz
}

/// Reconstructs the current 4x4 block into `yuv_out`.
fn reconstruct_intra4(
    it: &Iterator,
    enc: &Encoder,
    levels: &mut [i16; 16],
    yuv_out: &mut [u8],
    mode: usize,
) -> bool {
    let reference = &it.yuv_p[I4_MODE_OFFSETS[mode]..];
    let src = &it.yuv_in[Y_OFF_ENC + DSP_SCAN[it.i4]..];
    let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
    let mut tmp = [0i16; 16];

    (enc.dsp.ftransform)(src, reference, &mut tmp);
    let nz = if it.do_trellis {
        let (x, y) = (it.i4 & 3, it.i4 >> 2);
        let ctx = it.top_nz[x] + it.left_nz[y];
        trellis_quantize_block(
            enc,
            &mut tmp,
            levels,
            ctx as usize,
            TYPE_I4_AC,
            &dqm.y1,
            dqm.lambda_trellis_i4,
        )
    } else {
        (enc.dsp.quantize_block)(&mut tmp, levels, &dqm.y1)
    };
    (enc.dsp.itransform)(reference, &tmp, yuv_out, false);
    nz
}

/// The same, into the block's place in a buffer of the iterator.
fn reconstruct_intra4_in_place(
    it: &mut Iterator,
    enc: &Encoder,
    levels: &mut [i16; 16],
    target: Target,
    mode: usize,
) -> u32 {
    let mut block = [0; 4 * BPS];
    let nz = reconstruct_intra4(it, enc, levels, &mut block, mode);
    let yuv_out = match target {
        Target::YuvOut => &mut it.yuv_out,
        Target::YuvOut2 => &mut it.yuv_out2,
    };
    copy4x4(&block, &mut yuv_out[Y_OFF_ENC + DSP_SCAN[it.i4]..]);
    u32::from(nz) << it.i4
}

//------------------------------------------------------------------------------
// DC-error diffusion

// Diffusion weights. We under-correct a bit (15/16th of the error is actually
// diffused) to avoid 'rainbow' chessboard pattern of blocks at q~=0.
const C1: i32 = 7; // fraction of error sent to the 4x4 block below
const C2: i32 = 8; // fraction of error sent to the 4x4 block on the right
const DSHIFT: i32 = 4;
const DSCALE: i32 = 1; // storage descaling, needed to make the error fit i8

// Quantize as usual, but also compute and return the quantization error.
// Error is already divided by DSHIFT.
fn quantize_single(v: &mut i16, mtx: &Vp8Matrix) -> i32 {
    let sign = *v < 0;
    let value = i32::from(*v).abs();
    let signed = |v: i32| if sign { -v } else { v };
    if value > mtx.zthresh[0] as i32 {
        let level = quantdiv(value as u32, mtx.iq[0].into(), mtx.bias[0]);
        let q_value = level * i32::from(mtx.q[0]);
        *v = signed(q_value) as i16;
        return signed(value - q_value) >> DSCALE;
    }
    *v = 0;
    signed(value) >> DSCALE
}

fn correct_dc_values(
    top: &[[i8; 2]; 2],
    left: &[[i8; 2]; 2],
    mtx: &Vp8Matrix,
    tmp: &mut [i16; 128],
    derr: &mut [[i8; 3]; 2],
) {
    //         | top[0] | top[1]
    // --------+--------+---------
    // left[0] | tmp[0]   tmp[1]  <->   err0 err1
    // left[1] | tmp[2]   tmp[3]        err2 err3
    //
    // Final errors {err1,err2,err3} are preserved and later restored
    // as top[]/left[] on the next block.
    for ch in 0..2 {
        let top = top[ch].map(i32::from);
        let left = left[ch].map(i32::from);
        let c = &mut tmp[ch * 64..];
        let mut correct = |n: usize, above: i32, before: i32| {
            let v = &mut c[n * 16];
            *v = (i32::from(*v) + ((C1 * above + C2 * before) >> (DSHIFT - DSCALE))) as i16;
            quantize_single(v, mtx)
        };
        let err0 = correct(0, top[0], left[0]);
        let err1 = correct(1, top[1], err0);
        let err2 = correct(2, err0, left[1]);
        let err3 = correct(3, err1, err2);
        // error 'err' is bounded by mtx.q[0] which is 132 at max. Hence
        // err >> DSCALE will fit in an i8 if DSCALE>=1.
        derr[ch] = [err1 as i8, err2 as i8, err3 as i8];
    }
}

fn store_diffusion_errors(it: &mut Iterator, enc: &mut Encoder, rd: &ModeScore) {
    let Some(top_derr) = &mut enc.top_derr else {
        return;
    };
    for ch in 0..2 {
        let [err1, err2, err3] = rd.derr[ch];
        let left1 = ((3 * i32::from(err3)) >> 2) as i8; // 3/4th of err3
        it.left_derr[ch] = [err1, left1];
        top_derr[it.x][ch] = [err2, (i32::from(err3) - i32::from(left1)) as i8]; // 1/4th of err3.
    }
}

//------------------------------------------------------------------------------

fn reconstruct_uv(
    it: &mut Iterator,
    enc: &Encoder,
    rd: &mut ModeScore,
    target: Target,
    mode: u8,
) -> u32 {
    let yuv_out = match target {
        Target::YuvOut => &mut it.yuv_out,
        Target::YuvOut2 => &mut it.yuv_out2,
    };
    let yuv_out = &mut yuv_out[U_OFF_ENC..];
    let reference = &it.yuv_p[UV_MODE_OFFSETS[usize::from(mode)]..];
    let src = &it.yuv_in[U_OFF_ENC..];
    let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
    let mut nz = 0;
    let mut tmp = [0i16; 128];

    for (n, tmp) in pairs(&mut tmp).iter_mut().enumerate() {
        let scan = SCAN_UV[2 * n];
        (enc.dsp.ftransform2)(&src[scan..], &reference[scan..], tmp);
    }
    if let Some(top_derr) = &enc.top_derr {
        correct_dc_values(
            &top_derr[it.x],
            &it.left_derr,
            &dqm.uv,
            &mut tmp,
            &mut rd.derr,
        );
    }

    let levels = pairs(rd.uv_levels.as_flattened_mut());
    for (n, (tmp, levels)) in pairs(&mut tmp).iter_mut().zip(levels).enumerate() {
        nz |= (enc.dsp.quantize2_blocks)(tmp, levels, &dqm.uv) << (2 * n);
    }

    for (n, tmp) in pairs(&mut tmp).iter().enumerate() {
        let scan = SCAN_UV[2 * n];
        (enc.dsp.itransform)(&reference[scan..], tmp, &mut yuv_out[scan..], true);
    }
    nz << 16
}

//------------------------------------------------------------------------------
// RD-opt decision. Reconstruct each modes, evalue distortion and bit-cost.
// Pick the mode is lower RD-cost = Rate + lambda * Distortion.

fn store_max_delta(dqm: &mut SegmentInfo, dcs: &[i16; 16]) {
    // We look at the first three AC coefficients to determine what is the average
    // delta between each sub-4x4 block.
    let max_v = [dcs[1], dcs[2], dcs[4]]
        .into_iter()
        .map(|v| i32::from(v).abs())
        .fold(0, i32::max);
    dqm.max_edge = dqm.max_edge.max(max_v);
}

fn swap_out(it: &mut Iterator) {
    std::mem::swap(&mut it.yuv_out, &mut it.yuv_out2);
}

fn pick_best_intra16(it: &mut Iterator, enc: &mut Encoder, rd: &mut ModeScore) {
    let segment = usize::from(enc.mb_info[it.mb].segment);
    let dqm = &enc.dqm[segment];
    let lambda = dqm.lambda_i16;
    let tlambda = dqm.tlambda;
    let lambda_mode = dqm.lambda_mode;
    let mut flat = is_flat_source16(&it.yuv_in[Y_OFF_ENC..]);
    let mut scores = [ModeScore::default(); 2];
    let mut best = 1;

    for mode in 0..NUM_PRED_MODES {
        let cur = 1 - best;
        let rd_cur = &mut scores[cur];
        rd_cur.mode_i16 = mode as u8;

        // Reconstruct
        rd_cur.rd.nz = reconstruct_intra16(it, enc, rd_cur, Target::YuvOut2, mode as u8);

        // Measure RD-score
        let src = &it.yuv_in[Y_OFF_ENC..];
        let tmp_dst = &it.yuv_out2[Y_OFF_ENC..];
        rd_cur.rd.d = (enc.dsp.sse16x16)(src, tmp_dst).into();
        rd_cur.rd.sd = if tlambda != 0 {
            mult_8b(tlambda, (enc.dsp.tdisto16x16)(src, tmp_dst, &WEIGHT_Y))
        } else {
            0
        };
        rd_cur.rd.h = FIXED_COSTS_I16[mode].into();
        if flat {
            // refine the first impression (which was in pixel space)
            flat = is_flat(&rd_cur.y_ac_levels, FLATNESS_LIMIT_I16);
            if flat {
                // Block is very flat. We put emphasis on the distortion being very low!
                rd_cur.rd.d *= 2;
                rd_cur.rd.sd *= 2;
            }
        }

        // The cost of the levels only adds to the score: do without it if the mode
        // is not better even with the least that they may cost.
        let nonzero = count_nonzero(&rd_cur.y_ac_levels) + count_nonzero(&[rd_cur.y_dc_levels]);
        rd_cur.rd.r = min_cost(nonzero);
        rd_cur.rd.set_score(lambda);
        if mode > 0 && rd_cur.rd.score >= scores[best].rd.score {
            continue;
        }

        // Since we always examine Intra16 first, we can overwrite *rd directly.
        let rd_cur = &mut scores[cur];
        rd_cur.rd.r = get_cost_luma16(it, enc, rd_cur).into();
        rd_cur.rd.set_score(lambda);
        if mode == 0 || scores[cur].rd.score < scores[best].rd.score {
            best = cur;
            swap_out(it);
        }
    }
    *rd = scores[best];
    rd.rd.set_score(lambda_mode); // finalize score for mode decision.
    it.set_intra16_mode(enc, rd.mode_i16);

    // we have a blocky macroblock (only DCs are non-zero) with fairly high
    // distortion, record max delta so we can later adjust the minimal filtering
    // strength needed to smooth these blocks out.
    let dqm = &mut enc.dqm[segment];
    if rd.rd.nz & 0x100ffff == 0x1000000 && rd.rd.d > Score::from(dqm.min_disto) {
        store_max_delta(dqm, &rd.y_dc_levels);
    }
}

//------------------------------------------------------------------------------

/// The costs of the modes given the surrounding prediction modes.
fn get_cost_mode_i4(it: &Iterator, enc: &Encoder, modes: &[u8; 16]) -> &'static [u16; NUM_BMODES] {
    let preds_w = enc.preds_w;
    let (x, y) = (it.i4 & 3, it.i4 >> 2);
    let left = if x == 0 {
        enc.preds[it.preds + y * preds_w - 1]
    } else {
        modes[it.i4 - 1]
    };
    let top = if y == 0 {
        enc.preds[it.preds - preds_w + x]
    } else {
        modes[it.i4 - 4]
    };
    &FIXED_COSTS_I4[usize::from(top)][usize::from(left)]
}

/// Quantizes the current block with each mode. Returns the numbers of levels that
/// are not zero.
fn trellis_quantize_modes(
    it: &Iterator,
    enc: &Encoder,
    coeffs: &mut I4Coeffs,
    levels: &mut I4Coeffs,
) -> [u8; NUM_BMODES] {
    let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
    let ctx = it.top_nz[it.i4 & 3] + it.left_nz[it.i4 >> 2];
    let transformed = *coeffs;
    let mut nonzero = [0; NUM_BMODES];
    for mode in 0..NUM_BMODES {
        // In a flat area many predictions are the same.
        let same = |other: &usize| transformed[*other] == transformed[mode];
        if let Some(other) = (0..mode).find(same) {
            coeffs[mode] = coeffs[other];
            levels[mode] = levels[other];
            nonzero[mode] = nonzero[other];
            continue;
        }
        trellis_quantize_block(
            enc,
            &mut coeffs[mode],
            &mut levels[mode],
            ctx as usize,
            TYPE_I4_AC,
            &dqm.y1,
            dqm.lambda_trellis_i4,
        );
        nonzero[mode] = levels[mode].iter().map(|&v| u8::from(v != 0)).sum();
    }
    nonzero
}

fn pick_best_intra4(it: &mut Iterator, enc: &mut Encoder, rd: &mut ModeScore) -> bool {
    let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
    let lambda = dqm.lambda_i4;
    let tlambda = dqm.tlambda;
    let lambda_mode = dqm.lambda_mode;
    let mut total_header_bits = 0;

    if enc.max_i4_header_bits == 0 {
        return false;
    }

    let mut rd_best = RdScore::worst();
    let mut best_levels = [[0i16; 16]; 16];
    rd_best.h = 211; // '211' is the value of bit_cost(false, 145)
    rd_best.set_score(lambda_mode);
    // The coefficients, levels and samples of the current block with each mode.
    let mut coeffs = [[0i16; 16]; NUM_BMODES];
    let mut levels = [[0i16; 16]; NUM_BMODES];
    let mut scores = I4Scores::default();
    let weights = (tlambda != 0).then_some(&WEIGHT_Y);
    it.start_i4(enc);
    loop {
        let mode_costs = get_cost_mode_i4(it, enc, &rd.modes_i4);
        let scan = Y_OFF_ENC + DSP_SCAN[it.i4];

        // Reconstruct the block with each mode.
        it.make_intra4_preds(enc);
        let src = &it.yuv_in[scan..];
        let preds = &it.yuv_p[I4DC4..];
        (enc.dsp.transform_modes)(src, preds, &mut coeffs);
        let nonzero = if it.do_trellis {
            trellis_quantize_modes(it, enc, &mut coeffs, &mut levels)
        } else {
            (enc.dsp.quantize_modes)(&mut coeffs, &mut levels, &dqm.y1)
        };
        (enc.dsp.score_modes)(src, preds, &coeffs, weights, &mut scores);

        // Compute the RD-scores, still with the least that the levels may cost.
        let mut trials = [RdScore::default(); NUM_BMODES];
        let mut first = 0;
        for (mode, rd_tmp) in trials.iter_mut().enumerate() {
            rd_tmp.nz = u32::from(nonzero[mode] != 0) << it.i4;
            rd_tmp.d = scores.sse[mode].into();
            rd_tmp.sd = mult_8b(tlambda, scores.disto[mode]);
            rd_tmp.h = mode_costs[mode].into();
            // Add flatness penalty, to avoid flat area to be mispredicted
            // by a complex mode.
            let num_ac = u32::from(nonzero[mode]) - u32::from(levels[mode][0] != 0);
            if mode > 0 && num_ac <= FLATNESS_LIMIT_I4 {
                rd_tmp.r = FLATNESS_PENALTY;
            }
            rd_tmp.r += min_cost(nonzero[mode].into());
            rd_tmp.set_score(lambda);
        }
        for (mode, rd_tmp) in trials.iter().enumerate() {
            if rd_tmp.score < trials[first].score {
                first = mode;
            }
        }

        // The best mode has the lowest score, and is the first one of those that
        // do. The cost of the levels only adds to a score, so the modes that are
        // already above the best one need no more work. Starting with the mode
        // that is ahead so far leaves few others.
        let finish = |mode: usize| {
            let mut rd_tmp = trials[mode];
            rd_tmp.r -= min_cost(nonzero[mode].into());
            rd_tmp.r += Score::from(get_cost_luma4(it, enc, &levels[mode]));
            rd_tmp.set_score(lambda);
            rd_tmp
        };
        let mut best = first;
        let mut rd_i4 = finish(first);
        for mode in 0..NUM_BMODES {
            let beats = |score: Score, rd_i4: &RdScore, best: usize| {
                score < rd_i4.score || (score == rd_i4.score && mode < best)
            };
            if mode == first || !beats(trials[mode].score, &rd_i4, best) {
                continue;
            }
            let rd_tmp = finish(mode);
            if beats(rd_tmp.score, &rd_i4, best) {
                rd_i4 = rd_tmp;
                best = mode;
            }
        }
        for (y, row) in scores.samples[best].iter().enumerate() {
            it.yuv_out2[scan + y * BPS..][..4].copy_from_slice(row);
        }
        best_levels[it.i4] = levels[best];
        rd_i4.set_score(lambda_mode);
        rd_best.add(&rd_i4);
        if rd_best.score >= rd.rd.score {
            return false;
        }
        total_header_bits += rd_i4.h as i32; // <- equal to mode_costs[best];
        if total_header_bits > enc.max_i4_header_bits {
            return false;
        }
        rd.modes_i4[it.i4] = best as u8;
        let nz = u32::from(rd_i4.nz != 0);
        it.top_nz[it.i4 & 3] = nz;
        it.left_nz[it.i4 >> 2] = nz;
        if !it.rotate_i4() {
            break;
        }
    }

    // finalize state
    rd.rd = rd_best;
    it.set_intra4_mode(enc, &rd.modes_i4);
    swap_out(it);
    rd.y_ac_levels = best_levels;
    true // select intra4x4 over intra16x16
}

//------------------------------------------------------------------------------

fn pick_best_uv(it: &mut Iterator, enc: &mut Encoder, rd: &mut ModeScore) {
    let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
    let lambda = dqm.lambda_uv;
    let mut rd_best = RdScore::worst();
    let mut rd_uv = ModeScore::default();

    for (mode, &mode_cost) in FIXED_COSTS_UV.iter().enumerate() {
        // Reconstruct
        rd_uv.rd.nz = reconstruct_uv(it, enc, &mut rd_uv, Target::YuvOut2, mode as u8);

        // Compute RD-score
        let src = &it.yuv_in[U_OFF_ENC..];
        rd_uv.rd.d = (enc.dsp.sse16x8)(src, &it.yuv_out2[U_OFF_ENC..]).into();
        rd_uv.rd.sd = 0; // not calling TDisto here: it tends to flatten areas.
        rd_uv.rd.h = mode_cost.into();
        let penalty = if mode > 0 && is_flat(&rd_uv.uv_levels, FLATNESS_LIMIT_UV) {
            FLATNESS_PENALTY * 8
        } else {
            0
        };
        // The cost of the levels only adds to the score: do without it if the mode
        // is not better even with the least that they may cost.
        rd_uv.rd.r = penalty + min_cost(count_nonzero(&rd_uv.uv_levels));
        rd_uv.rd.set_score(lambda);
        if mode > 0 && rd_uv.rd.score >= rd_best.score {
            continue;
        }

        rd_uv.rd.r = penalty + Score::from(get_cost_uv(it, enc, &rd_uv));
        rd_uv.rd.set_score(lambda);
        if mode == 0 || rd_uv.rd.score < rd_best.score {
            rd_best = rd_uv.rd;
            rd.mode_uv = mode as u8;
            rd.uv_levels = rd_uv.uv_levels;
            rd.derr = rd_uv.derr;
            copy16x8(&it.yuv_out2[U_OFF_ENC..], &mut it.yuv_out[U_OFF_ENC..]);
        }
    }
    it.set_intra_uv_mode(enc, rd.mode_uv);
    rd.rd.add(&rd_best);
    // store diffusion errors for next block
    store_diffusion_errors(it, enc, rd);
}

//------------------------------------------------------------------------------
// Final reconstruction and quantization.

fn simple_quantize(it: &mut Iterator, enc: &Encoder, rd: &mut ModeScore) {
    let mb = enc.mb_info[it.mb];
    let mut nz = 0;

    if mb.i16 {
        nz = reconstruct_intra16(it, enc, rd, Target::YuvOut, enc.preds[it.preds]);
    } else {
        it.start_i4(enc);
        loop {
            let mode = enc.preds[it.preds + (it.i4 & 3) + (it.i4 >> 2) * enc.preds_w];
            it.make_intra4_preds(enc);
            let levels = &mut rd.y_ac_levels[it.i4];
            nz |= reconstruct_intra4_in_place(it, enc, levels, Target::YuvOut, mode.into());
            if !it.rotate_i4_with_yuv_out() {
                break;
            }
        }
    }

    nz |= reconstruct_uv(it, enc, rd, Target::YuvOut, mb.uv_mode());
    rd.rd.nz = nz;
}

// Refine intra16/intra4 sub-modes based on distortion only (not rate).
fn refine_using_distortion(
    it: &mut Iterator,
    enc: &mut Encoder,
    mut try_both_modes: bool,
    refine_uv_mode: bool,
    rd: &mut ModeScore,
) {
    let mut best_score = MAX_COST;
    let mut nz = 0;
    let mut is_i16 = try_both_modes || enc.mb_info[it.mb].i16;

    // Some empiric constants, of approximate order of magnitude.
    let lambda_d_i16 = 106;
    let lambda_d_i4 = 11;
    let lambda_d_uv = 120;
    let mut score_i4 = enc.dqm[usize::from(enc.mb_info[it.mb].segment)].i4_penalty;
    let mut i4_bit_sum = 0;
    let bit_limit = if try_both_modes {
        enc.mb_header_limit
    } else {
        MAX_COST // no early-out allowed
    };

    if is_i16 {
        // First, evaluate Intra16 distortion
        let mut best_mode = 0;
        let src = &it.yuv_in[Y_OFF_ENC..];
        for (mode, &offset) in I16_MODE_OFFSETS.iter().enumerate() {
            let cost = Score::from(FIXED_COSTS_I16[mode]);
            let score = Score::from((enc.dsp.sse16x16)(src, &it.yuv_p[offset..])) * RD_DISTO_MULT
                + cost * lambda_d_i16;
            if mode > 0 && cost > bit_limit {
                continue;
            }
            if score < best_score {
                best_mode = mode as u8;
                best_score = score;
            }
        }
        // avoid starting a checkerboard resonance from the border. See bug #432.
        if (it.x == 0 || it.y == 0) && is_flat_source16(src) {
            best_mode = if it.x == 0 { 0 } else { 2 };
            try_both_modes = false; // stick to i16
        }
        it.set_intra16_mode(enc, best_mode);
        // we'll reconstruct later, if i16 mode actually gets selected
    }

    // Next, evaluate Intra4
    if try_both_modes || !is_i16 {
        // We don't evaluate the rate here, but just account for it through a
        // constant penalty (i4 mode usually needs more bits compared to i16).
        is_i16 = false;
        it.start_i4(enc);
        loop {
            let mut best_i4_mode = 0;
            let mut best_i4_score = MAX_COST;
            let mode_costs = get_cost_mode_i4(it, enc, &rd.modes_i4);

            it.make_intra4_preds(enc);
            let src = &it.yuv_in[Y_OFF_ENC + DSP_SCAN[it.i4]..];
            let sse = (enc.dsp.sse_modes)(src, &it.yuv_p[I4DC4..]);
            for (mode, (&sse, &cost)) in sse.iter().zip(mode_costs).enumerate() {
                let score = Score::from(sse) * RD_DISTO_MULT + Score::from(cost) * lambda_d_i4;
                if score < best_i4_score {
                    best_i4_mode = mode;
                    best_i4_score = score;
                }
            }
            i4_bit_sum += Score::from(mode_costs[best_i4_mode]);
            rd.modes_i4[it.i4] = best_i4_mode as u8;
            score_i4 += best_i4_score;
            if score_i4 >= best_score || i4_bit_sum > bit_limit {
                // Intra4 won't be better than Intra16. Bail out and pick Intra16.
                is_i16 = true;
                break;
            }
            // reconstruct partial block inside yuv_out2 buffer
            let levels = &mut rd.y_ac_levels[it.i4];
            nz |= reconstruct_intra4_in_place(it, enc, levels, Target::YuvOut2, best_i4_mode);
            if !it.rotate_i4() {
                break;
            }
        }
    }

    // Final reconstruction, depending on which mode is selected.
    if !is_i16 {
        it.set_intra4_mode(enc, &rd.modes_i4);
        swap_out(it);
        best_score = score_i4;
    } else {
        nz = reconstruct_intra16(it, enc, rd, Target::YuvOut, enc.preds[it.preds]);
    }

    // ... and UV!
    if refine_uv_mode {
        let mut best_mode = 0;
        let mut best_uv_score = MAX_COST;
        let src = &it.yuv_in[U_OFF_ENC..];
        for (mode, &offset) in UV_MODE_OFFSETS.iter().enumerate() {
            let score = Score::from((enc.dsp.sse16x8)(src, &it.yuv_p[offset..])) * RD_DISTO_MULT
                + Score::from(FIXED_COSTS_UV[mode]) * lambda_d_uv;
            if score < best_uv_score {
                best_mode = mode as u8;
                best_uv_score = score;
            }
        }
        it.set_intra_uv_mode(enc, best_mode);
    }
    let uv_mode = enc.mb_info[it.mb].uv_mode();
    nz |= reconstruct_uv(it, enc, rd, Target::YuvOut, uv_mode);

    rd.rd.nz = nz;
    rd.rd.score = best_score;
}

/// Picks the best modes and quantization for the current macroblock.
/// Returns true if it is skipped.
pub(super) fn decimate(
    it: &mut Iterator,
    enc: &mut Encoder,
    rd: &mut ModeScore,
    rd_opt: RdLevel,
) -> bool {
    let method = enc.method;

    rd.rd = RdScore::worst();

    // We can perform predictions for Luma16x16 and Chroma8x8 already.
    // Luma4x4 predictions needs to be done as-we-go.
    it.make_luma16_preds(enc);
    it.make_chroma8_preds(enc);

    if rd_opt > RdLevel::None {
        it.do_trellis = rd_opt >= RdLevel::TrellisAll;
        pick_best_intra16(it, enc, rd);
        if method >= 2 {
            pick_best_intra4(it, enc, rd);
        }
        pick_best_uv(it, enc, rd);
        if rd_opt == RdLevel::Trellis {
            // finish off with trellis-optim now
            it.do_trellis = true;
            simple_quantize(it, enc, rd);
        }
    } else {
        // At this point we have heuristically decided intra16 / intra4.
        // For method >= 2, pick the best intra4/intra16 based on SSE (~tad slower).
        // For method <= 1, we don't re-examine the decision but just go ahead with
        // quantization/reconstruction.
        refine_using_distortion(it, enc, method >= 2, method >= 1, rd);
    }
    let is_skipped = rd.rd.nz == 0;
    it.set_skip(enc, is_skipped);
    is_skipped
}
