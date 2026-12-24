// Ported from libwebp 1.6.0 (4fa2191): src/enc/quant_enc.c, src/dsp/quant.h
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; swapped pointers to scratch
// blocks became indices of two blocks, or copies of the block that is kept; the
// trellis search is a kernel, in src/dsp/enc/trellis.rs; the ten predictions of
// a 4x4 block are tried together; the mode that seems the best one is tried
// first, and the others are given up as soon as they cannot be better, for which
// the least that a number of levels costs is known; modes with the same prediction are
// tried once; the level costs are updated here, and only with rate-distortion
// optimisation.

//! Quantisation, trellis search and the choice of the prediction modes.

use std::hint::select_unpredictable;

use super::cost::{calculate_level_costs, get_cost_luma4, get_cost_luma16, get_cost_uv};
use super::filter::filter_strength_from_delta;
use super::iterator::Iterator;
use super::tables::{
    AC_TABLE, AC_TABLE2, DC_TABLE, FIXED_COSTS_I4, FIXED_COSTS_I16, FIXED_COSTS_UV,
};
use super::types::{
    Encoder, MAX_COST, ModeScore, NUM_MB_SEGMENTS, NUM_PRED_MODES, RdLevel, RdScore, Score,
    SegmentInfo,
};
use crate::contraction::mul_add_f64;
use crate::dsp::dec::DecDsp;
use crate::dsp::enc::{
    BPS, C8DC8, C8HE8, C8TM8, C8VE8, DSP_SCAN, I4Coeffs, I4DC4, I4HD4, I4HE4, I4HU4, I4LD4, I4RD4,
    I4Scores, I4TM4, I4VE4, I4VL4, I4VR4, I16DC16, I16HE16, I16TM16, I16VE16, NUM_BMODES, NUM_CTX,
    QFIX, Trellis, U_OFF_ENC, Vp8Matrix, Y_OFF_ENC, copy16x8, quantdiv,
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
#[allow(
    clippy::needless_range_loop,
    reason = "the index is used for several arrays in step"
)]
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
        mul_add_f64(slope, alpha - amin, exp_max)
    };
    c.powf(expn)
}

fn segments_are_equivalent(s1: &SegmentInfo, s2: &SegmentInfo) -> bool {
    s1.quant == s2.quant && s1.fstrength == s2.fstrength
}

#[allow(
    clippy::needless_range_loop,
    reason = "the index is used for several arrays in step"
)]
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
        let expn = mul_add_f64(-amp, dqm.alpha.into(), 1.);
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

/// The least that blocks with these numbers of levels may cost, whatever is around
/// them.
#[inline]
fn min_cost(min_costs: &[[u16; 17]; NUM_CTX + 1], counts: &[u8]) -> i32 {
    let cost = |&count: &u8| i32::from(min_costs[NUM_CTX][usize::from(count) % 17]);
    counts.iter().map(cost).sum()
}

/// The number of levels that are not zero.
#[inline]
fn count_nonzero(levels: &[i16; 16]) -> u8 {
    levels.iter().map(|&v| u16::from(v != 0)).sum::<u16>() as u8
}

/// Whether all samples of a 16x16 block are the same.
fn is_flat_source16(src: &[u8]) -> bool {
    let v = [src[0]; 16];
    (0..16).all(|y| src[y * BPS..][..16] == v)
}

//------------------------------------------------------------------------------
// Performs trellis-optimized quantization.

// Coefficient types.
const TYPE_I16_AC: usize = 0;
const TYPE_I4_AC: usize = 3;

/// Quantizes a block in place. Returns the number of levels that are not zero.
fn trellis_quantize_block(
    enc: &Encoder,
    input: &mut [i16; 16],
    out: &mut [i16; 16],
    ctx0: u32,
    coeff_type: usize,
    mtx: &Vp8Matrix,
    lambda: i32,
) -> u32 {
    let params = Trellis {
        first: usize::from(coeff_type == TYPE_I16_AC),
        ctx0: ctx0 as usize,
        level_costs: &enc.proba.level_cost[coeff_type],
        costs: &enc.proba.trellis_costs[coeff_type],
        mtx,
        lambda,
    };
    (enc.dsp.trellis_quantize_block)(input, out, &params)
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

/// A bit for each block, whether it has levels.
fn nonzero_bits(counts: [u8; 2]) -> u32 {
    u32::from(counts[0] != 0) | u32::from(counts[1] != 0) << 1
}

/// Transforms the difference of the luma and its 16x16 prediction into `tmp`, and
/// quantises the DCs. Returns them, and the bit that says whether they have levels.
#[inline(always)]
fn transform_intra16(
    enc: &Encoder,
    src: &[u8],
    reference: &[u8],
    tmp: &mut [i16; 256],
    y_dc_levels: &mut [i16; 16],
    dqm: &SegmentInfo,
) -> ([i16; 16], u32) {
    for (n, tmp) in pairs(tmp).iter_mut().enumerate() {
        let scan = DSP_SCAN[2 * n];
        (enc.dsp.ftransform2)(&src[scan..], &reference[scan..], tmp);
    }
    let mut dc_tmp = [0i16; 16];
    (enc.dsp.ftransform_wht)(tmp, &mut dc_tmp);
    let has_dc = (enc.dsp.quantize_block_wht)(&mut dc_tmp, y_dc_levels, &dqm.y2);
    (dc_tmp, u32::from(has_dc) << 24)
}

/// Quantises the row `y` of the 4x4 blocks of a macroblock with a 16x16 prediction.
/// Returns the bits of the blocks that have levels, and the numbers of levels that
/// are not zero.
#[inline(always)]
fn quantize_intra16_row(
    enc: &Encoder,
    trellis: Option<(&mut [u32; 9], &mut u32)>,
    y: usize,
    tmp: &mut [i16; 64],
    levels: &mut [[i16; 16]; 4],
    dqm: &SegmentInfo,
) -> (u32, [u8; 4]) {
    let mut counts = [0; 4];
    let mut nz = 0;
    if let Some((top_nz, left_nz)) = trellis {
        let blocks = tmp.as_chunks_mut::<16>().0.iter_mut().zip(levels);
        for (x, ((tmp, levels), top_nz)) in blocks.zip(top_nz).enumerate() {
            let count = trellis_quantize_block(
                enc,
                tmp,
                levels,
                *top_nz + *left_nz,
                TYPE_I16_AC,
                &dqm.y1,
                dqm.lambda_trellis_i16,
            );
            counts[x] = count as u8;
            let non_zero = u32::from(count != 0);
            *top_nz = non_zero;
            *left_nz = non_zero;
            nz |= non_zero << x;
        }
    } else {
        let blocks = pairs(tmp).iter_mut().zip(pairs(levels.as_flattened_mut()));
        for (x, (tmp, levels)) in blocks.enumerate() {
            // Zero-out the first coeff, so that: a) nz is correct below, and
            // b) finding the last non-zero coeffs is simplified.
            tmp[0] = 0;
            tmp[16] = 0;
            let pair = (enc.dsp.quantize2_blocks)(tmp, levels, &dqm.y1);
            counts.as_chunks_mut().0[x] = pair;
            nz |= nonzero_bits(pair) << (2 * x);
        }
    }
    (nz << (4 * y), counts)
}

/// Reconstructs the luma with a 16x16 prediction into `yuv_out2`, four 4x4 blocks at
/// a time. After each four, `stop` gets the levels, the source, the samples and the
/// numbers of levels that are not zero in the blocks so far.
/// Returns nothing if it says that the mode is not worth more work.
fn try_intra16(
    it: &mut Iterator,
    enc: &Encoder,
    rd: &mut ModeScore,
    mode: usize,
    mut stop: impl FnMut(&ModeScore, &[u8], &[u8], &[u8]) -> bool,
) -> Option<u32> {
    if it.do_trellis {
        it.nz_to_bytes(enc);
    }
    let yuv_out = &mut it.yuv_out2[Y_OFF_ENC..];
    let reference = &it.yuv_p[I16_MODE_OFFSETS[mode]..];
    let src = &it.yuv_in[Y_OFF_ENC..];
    let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
    let mut tmp = [0i16; 256];
    let mut dcs = [0i16; 256];
    let mut counts = [0; 16];

    let (dc_tmp, mut nz) =
        transform_intra16(enc, src, reference, &mut tmp, &mut rd.y_dc_levels, dqm);
    DecDsp::get().transform_wht(&dc_tmp, &mut dcs);

    let rows = tmp.as_chunks_mut::<64>().0.iter_mut();
    for (y, (tmp, dcs)) in rows.zip(dcs.as_chunks::<64>().0).enumerate() {
        let levels = &mut rd.y_ac_levels.as_chunks_mut::<4>().0[y];
        let trellis = it
            .do_trellis
            .then_some((&mut it.top_nz, &mut it.left_nz[y]));
        let (row_nz, row_counts) = quantize_intra16_row(enc, trellis, y, tmp, levels, dqm);
        nz |= row_nz;
        counts.as_chunks_mut().0[y] = row_counts;

        // Transform back
        for x in 0..4 {
            tmp[16 * x] = dcs[16 * x];
        }
        for (x, tmp) in pairs(tmp).iter().enumerate() {
            let scan = DSP_SCAN[4 * y + 2 * x];
            (enc.dsp.itransform)(&reference[scan..], tmp, &mut yuv_out[scan..], true);
        }
        if stop(rd, src, yuv_out, &counts[..4 * y + 4]) {
            return None;
        }
    }
    Some(nz)
}

/// Reconstructs the luma with the 16x16 prediction that was chosen into `yuv_out`.
fn reconstruct_intra16(it: &mut Iterator, enc: &Encoder, rd: &mut ModeScore) -> u32 {
    if it.do_trellis {
        it.nz_to_bytes(enc);
    }
    let mode = usize::from(enc.preds[it.preds]);
    let yuv_out = &mut it.yuv_out[Y_OFF_ENC..];
    let reference = &it.yuv_p[I16_MODE_OFFSETS[mode]..];
    let src = &it.yuv_in[Y_OFF_ENC..];
    let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
    let mut tmp = [0i16; 256];

    let (dc_tmp, mut nz) =
        transform_intra16(enc, src, reference, &mut tmp, &mut rd.y_dc_levels, dqm);
    let rows = tmp.as_chunks_mut::<64>().0.iter_mut();
    let levels = rd.y_ac_levels.as_chunks_mut::<4>().0;
    for (y, (tmp, levels)) in rows.zip(levels).enumerate() {
        let trellis = it
            .do_trellis
            .then_some((&mut it.top_nz, &mut it.left_nz[y]));
        nz |= quantize_intra16_row(enc, trellis, y, tmp, levels, dqm).0;
    }

    // Transform back
    DecDsp::get().transform_wht(&dc_tmp, &mut tmp);
    for (n, tmp) in pairs(&mut tmp).iter().enumerate() {
        let scan = DSP_SCAN[2 * n];
        (enc.dsp.itransform)(&reference[scan..], tmp, &mut yuv_out[scan..], true);
    }
    nz
}

/// Reconstructs the current 4x4 block into its place in a buffer of the iterator.
fn reconstruct_intra4(
    it: &mut Iterator,
    enc: &Encoder,
    levels: &mut [i16; 16],
    target: Target,
    mode: usize,
) -> u32 {
    let at = Y_OFF_ENC + DSP_SCAN[it.i4];
    let reference = &it.yuv_p[I4_MODE_OFFSETS[mode]..];
    let src = &it.yuv_in[at..];
    let yuv_out = match target {
        Target::YuvOut => &mut it.yuv_out[at..],
        Target::YuvOut2 => &mut it.yuv_out2[at..],
    };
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
            ctx,
            TYPE_I4_AC,
            &dqm.y1,
            dqm.lambda_trellis_i4,
        ) != 0
    } else {
        (enc.dsp.quantize_block)(&mut tmp, levels, &dqm.y1)
    };
    (enc.dsp.itransform)(reference, &tmp, yuv_out, false);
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

#[inline(always)]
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

#[allow(
    clippy::needless_range_loop,
    reason = "the index is used for several arrays in step"
)]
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

/// Reconstructs the chroma, unless `stop` says that with these levels, and these
/// numbers of them that are not zero, the mode is not worth more work.
fn reconstruct_uv(
    it: &mut Iterator,
    enc: &Encoder,
    rd: &mut ModeScore,
    target: Target,
    mode: u8,
    stop: impl FnOnce(&ModeScore, &[u8; 8]) -> bool,
) -> Option<u32> {
    let yuv_out = match target {
        Target::YuvOut => &mut it.yuv_out,
        Target::YuvOut2 => &mut it.yuv_out2,
    };
    let yuv_out = &mut yuv_out[U_OFF_ENC..];
    let reference = &it.yuv_p[UV_MODE_OFFSETS[usize::from(mode)]..];
    let src = &it.yuv_in[U_OFF_ENC..];
    let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
    let mut nz = 0;
    let mut counts = [0; 8];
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
        let pair = (enc.dsp.quantize2_blocks)(tmp, levels, &dqm.uv);
        counts[2 * n..2 * n + 2].copy_from_slice(&pair);
        nz |= nonzero_bits(pair) << (2 * n);
    }
    if stop(rd, &counts) {
        return None;
    }

    for (n, tmp) in pairs(&mut tmp).iter().enumerate() {
        let scan = SCAN_UV[2 * n];
        (enc.dsp.itransform)(&reference[scan..], tmp, &mut yuv_out[scan..], true);
    }
    Some(nz << 16)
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

/// The mode with the best score so far.
///
/// A score is the sum of what is lost and of what the bits cost, and neither is
/// ever negative. So a mode is out as soon as a part of its score is enough to be
/// no better, and the order in which the modes are tried only matters for how soon
/// that is.
#[derive(Clone, Copy)]
struct Leader {
    score: Score,
    mode: usize,
}

impl Leader {
    /// The score that `mode` has to be below to be the best one: of several with
    /// the same score, that is the first.
    #[inline(always)]
    fn limit(self, mode: usize) -> Score {
        self.score + Score::from(mode < self.mode)
    }
}

/// The lowest rate, headers included, with which a score reaches `limit`.
fn rate_limit(limit: Score, distortion: Score, lambda: i32) -> Score {
    let lambda = Score::from(lambda);
    (limit - RD_DISTO_MULT * distortion + lambda - 1).div_euclid(lambda)
}

/// The modes, a bit each, less those whose prediction is that of a mode with a
/// cheaper header, or with one that costs the same and comes first. All else that they
/// cost is the same, so that they cannot be better. `errors` has what the predictions
/// differ from the source by, and `size` the width and height of them.
fn distinct_modes(
    preds: &[u8],
    offsets: &[usize; NUM_PRED_MODES],
    size: [usize; 2],
    errors: &[i32; NUM_PRED_MODES],
    headers: &[u16; NUM_PRED_MODES],
) -> u32 {
    let is_same = |a: usize, b: usize| {
        let rows = |mode: usize| preds[offsets[mode]..].chunks(BPS).take(size[1]);
        let mut rows = rows(a).zip(rows(b));
        rows.all(|(a, b)| a[..size[0]] == b[..size[0]])
    };
    let mut modes = 0;
    for mode in 0..NUM_PRED_MODES {
        let is_beaten = (0..NUM_PRED_MODES).any(|other| {
            errors[other] == errors[mode]
                && (headers[other], other) < (headers[mode], mode)
                && is_same(other, mode)
        });
        modes |= u32::from(!is_beaten) << mode;
    }
    modes
}

/// Puts the mode with the lowest guess first.
fn first_guess(guesses: [Score; NUM_PRED_MODES]) -> [usize; NUM_PRED_MODES] {
    let mut order = [0, 1, 2, 3];
    let mut first = 0;
    for mode in 1..NUM_PRED_MODES {
        first = select_unpredictable(guesses[mode] < guesses[first], mode, first);
    }
    order.swap(0, first);
    order
}

fn pick_best_intra16(it: &mut Iterator, enc: &mut Encoder, rd: &mut ModeScore) {
    let segment = usize::from(enc.mb_info[it.mb].segment);
    let dqm = &enc.dqm[segment];
    let lambda = dqm.lambda_i16;
    let tlambda = dqm.tlambda;
    let lambda_mode = dqm.lambda_mode;
    let min_costs = &enc.proba.min_costs;
    let mut flat = is_flat_source16(&it.yuv_in[Y_OFF_ENC..]);
    let mut scores = [ModeScore::default(); 2];
    let mut best = 1;
    let mut leader = Leader {
        score: MAX_COST,
        mode: 0,
    };

    let errors = std::array::from_fn(|mode| {
        let pred = &it.yuv_p[I16_MODE_OFFSETS[mode]..];
        (enc.dsp.sse16x16)(&it.yuv_in[Y_OFF_ENC..], pred)
    });
    let headers = &FIXED_COSTS_I16;
    let mut modes = distinct_modes(&it.yuv_p[..], &I16_MODE_OFFSETS, [16, 16], &errors, headers);
    let order = if flat {
        // Whether a mode counts as flat depends on the ones before it, so they only
        // are the same if all of them are.
        if modes != 1 {
            modes = ALL_PRED_MODES;
        }
        [0, 1, 2, 3]
    } else {
        first_guess(std::array::from_fn(|mode| {
            Score::from(errors[mode]) * RD_DISTO_MULT
                + Score::from(headers[mode]) * Score::from(lambda)
        }))
    };
    for mode in order {
        if modes >> mode & 1 == 0 {
            continue;
        }
        let cur = 1 - best;
        let rd_cur = &mut scores[cur];
        let limit = leader.limit(mode);
        let header = Score::from(FIXED_COSTS_I16[mode]);
        rd_cur.mode_i16 = mode as u8;

        // Reconstruct
        let do_trellis = it.do_trellis;
        let mut least = RdScore {
            h: header,
            ..RdScore::default()
        };
        // The least that the DC levels and each four blocks may cost.
        let mut min_rates = [0; 5];
        let stop = |rd: &ModeScore, src: &[u8], out: &[u8], counts: &[u8]| {
            let done = counts.len();
            if done == 4 {
                min_rates[0] = min_cost(&min_costs[1], &[count_nonzero(&rd.y_dc_levels)]);
                least.r = min_rates[0].into();
            }
            let rate = min_cost(&min_costs[TYPE_I16_AC], &counts[done - 4..]);
            min_rates[done / 4] = rate;
            least.r += Score::from(rate);
            if flat {
                return false;
            }
            if do_trellis {
                for scan in &DSP_SCAN[done - 4..done] {
                    least.d += Score::from((enc.dsp.sse4x4)(&src[*scan..], &out[*scan..]));
                }
            }
            least.set_score(lambda);
            least.score >= limit
        };
        let Some(nz) = try_intra16(it, enc, rd_cur, mode, stop) else {
            continue;
        };
        rd_cur.rd.nz = nz;

        // Measure RD-score
        let src = &it.yuv_in[Y_OFF_ENC..];
        let tmp_dst = &it.yuv_out2[Y_OFF_ENC..];
        rd_cur.rd.d = (enc.dsp.sse16x16)(src, tmp_dst).into();
        least.d = rd_cur.rd.d;
        least.set_score(lambda);
        if !flat && least.score >= limit {
            continue;
        }
        rd_cur.rd.sd = if tlambda != 0 {
            mult_8b(tlambda, (enc.dsp.tdisto16x16)(src, tmp_dst, &WEIGHT_Y))
        } else {
            0
        };
        rd_cur.rd.h = header;
        if flat {
            // refine the first impression (which was in pixel space)
            flat = is_flat(&rd_cur.y_ac_levels, FLATNESS_LIMIT_I16);
            if flat {
                // Block is very flat. We put emphasis on the distortion being very low!
                rd_cur.rd.d *= 2;
                rd_cur.rd.sd *= 2;
            }
        }

        let rd_cur = &mut scores[cur];
        let max_rate = rate_limit(limit, rd_cur.rd.d + rd_cur.rd.sd, lambda) - header;
        rd_cur.rd.r = get_cost_luma16(it, enc, rd_cur, &min_rates, max_rate).into();
        rd_cur.rd.set_score(lambda);
        if rd_cur.rd.score < limit {
            leader = Leader {
                score: rd_cur.rd.score,
                mode,
            };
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

/// How much the guesses at the best mode of a 4x4 block add for each level to the
/// least that it may cost.
const I4_LEVEL_GUESS: i32 = 256;
/// How much of the error of a prediction such a guess expects to be left.
const I4_ERROR_GUESS: i32 = 64;

/// The lowest cost of a mode of a 4x4 block.
const MIN_COST_I4_MODE: u16 = {
    let costs = FIXED_COSTS_I4.as_flattened().as_flattened();
    let (mut min, mut n) = (u16::MAX, 0);
    while n < costs.len() {
        if costs[n] < min {
            min = costs[n];
        }
        n += 1;
    }
    min
};

const ALL_PRED_MODES: u32 = (1 << NUM_PRED_MODES) - 1;
const ALL_BMODES: u32 = (1 << NUM_BMODES) - 1;

/// The coefficients, levels and samples of a 4x4 block with each mode.
#[derive(Default)]
struct I4Trials {
    coeffs: I4Coeffs,
    levels: I4Coeffs,
    /// The numbers of levels that are not zero.
    nonzero: [u8; NUM_BMODES],
    scores: I4Scores,
}

impl I4Trials {
    /// Finds the best mode of the current block, and leaves its samples in
    /// `yuv_out2`.
    fn pick(&mut self, it: &mut Iterator, enc: &Encoder, modes: &[u8; 16]) -> (usize, RdScore) {
        let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
        let scan = Y_OFF_ENC + DSP_SCAN[it.i4];
        let src = &it.yuv_in[scan..];
        let preds = &it.yuv_p[I4DC4..];
        let mode_costs = get_cost_mode_i4(it, enc, modes);
        if it.has_flat_i4_boundary() {
            return self.pick_for_one_prediction(it, enc, mode_costs);
        }

        // Reconstruct the block with each mode.
        (enc.dsp.transform_modes)(src, preds, &mut self.coeffs);
        let modes = if it.do_trellis {
            self.trellis_quantize(it, enc, mode_costs)
        } else {
            self.nonzero = (enc.dsp.quantize_modes)(&mut self.coeffs, &mut self.levels, &dqm.y1);
            ALL_BMODES
        };
        let weights = (dqm.tlambda != 0).then_some(&WEIGHT_Y);
        (enc.dsp.score_modes)(src, preds, &self.coeffs, weights, &mut self.scores);

        let (best, rd) = self.best_of(it, enc, mode_costs, modes);
        for (y, row) in self.scores.samples[best].iter().enumerate() {
            it.yuv_out2[scan + y * BPS..][..4].copy_from_slice(row);
        }
        (best, rd)
    }

    /// The same as [`I4Trials::pick`] if all modes have the same prediction: then only
    /// the cost of the mode is different, and the penalty for being flat.
    fn pick_for_one_prediction(
        &mut self,
        it: &mut Iterator,
        enc: &Encoder,
        mode_costs: &[u16; NUM_BMODES],
    ) -> (usize, RdScore) {
        let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
        let at = Y_OFF_ENC + DSP_SCAN[it.i4];
        let (src, reference) = (&it.yuv_in[at..], &it.yuv_p[I4DC4..]);
        let (mut coeffs, mut levels) = ([0; 16], [0; 16]);
        (enc.dsp.ftransform)(src, reference, &mut coeffs);
        if it.do_trellis {
            let (ctx, lambda) = (i4_context(it), dqm.lambda_trellis_i4);
            let (coeffs, levels) = (&mut coeffs, &mut levels);
            trellis_quantize_block(enc, coeffs, levels, ctx, TYPE_I4_AC, &dqm.y1, lambda);
        } else {
            (enc.dsp.quantize_block)(&mut coeffs, &mut levels, &dqm.y1);
        }
        let out = &mut it.yuv_out2[at..];
        (enc.dsp.itransform)(reference, &coeffs, out, false);

        let is_flat = is_flat(&[levels], FLATNESS_LIMIT_I4);
        let penalty = if is_flat { FLATNESS_PENALTY } else { 0 };
        let header =
            |mode: usize| Score::from(mode_costs[mode]) + if mode > 0 { penalty } else { 0 };
        let mut best = 0;
        for mode in 1..NUM_BMODES {
            if header(mode) < header(best) {
                best = mode;
            }
        }
        let mut rd = RdScore {
            d: (enc.dsp.sse4x4)(src, out).into(),
            h: mode_costs[best].into(),
            ..RdScore::default()
        };
        if dqm.tlambda != 0 {
            rd.sd = mult_8b(dqm.tlambda, (enc.dsp.tdisto4x4)(src, out, &WEIGHT_Y));
        }
        rd.r = header(best) - rd.h + Score::from(get_cost_luma4(it, enc, &levels));
        rd.nz = u32::from(levels != [0; 16]) << it.i4;
        rd.set_score(dqm.lambda_i4);
        self.levels[best] = levels;
        (best, rd)
    }

    /// The mode with the lowest score, and the first one of those that do. `modes`
    /// has a bit for each mode to look at.
    #[inline(always)]
    fn best_of(
        &self,
        it: &Iterator,
        enc: &Encoder,
        mode_costs: &[u16; NUM_BMODES],
        modes: u32,
    ) -> (usize, RdScore) {
        let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
        let (lambda, tlambda) = (dqm.lambda_i4, dqm.tlambda);
        let min_costs = &enc.proba.min_costs[TYPE_I4_AC][i4_context(it) as usize % NUM_CTX];

        // Compute the RD-scores, with the least that the levels may cost. They fit:
        // the errors are at most 16 * 255^2, the spectral ones a fraction of that,
        // and lambda is below 600.
        let nonzero = self.nonzero.map(i32::from);
        let min_rates: [i32; NUM_BMODES] =
            std::array::from_fn(|m| min_costs[usize::from(self.nonzero[m]) % 17].into());
        let has_dc: [i32; NUM_BMODES] = std::array::from_fn(|m| (self.levels[m][0] != 0).into());
        let mut penalties = [0; NUM_BMODES];
        let mut spectral = [0; NUM_BMODES];
        let mut least = [0; NUM_BMODES];
        let mut guesses = [0; NUM_BMODES];
        for mode in 0..NUM_BMODES {
            // Add flatness penalty, to avoid flat area to be mispredicted
            // by a complex mode.
            let is_flat = nonzero[mode] - has_dc[mode] <= FLATNESS_LIMIT_I4 as i32;
            penalties[mode] = if is_flat { FLATNESS_PENALTY as i32 } else { 0 };
        }
        penalties[0] = 0;
        for mode in 0..NUM_BMODES {
            let rate = i32::from(mode_costs[mode]) + penalties[mode] + min_rates[mode];
            spectral[mode] = (tlambda * self.scores.disto[mode] + 128) >> 8;
            let distortion = self.scores.sse[mode] + spectral[mode];
            least[mode] = rate * lambda + distortion * RD_DISTO_MULT as i32;
            guesses[mode] = least[mode] + I4_LEVEL_GUESS * nonzero[mode] * lambda;
            let is_out = modes >> mode & 1 == 0;
            guesses[mode] = select_unpredictable(is_out, i32::MAX, guesses[mode]);
        }
        // Which mode is ahead cannot be predicted, so there is no branch on it.
        let mut first = 0;
        let mut lowest = guesses[0];
        for (mode, &guess) in guesses.iter().enumerate().skip(1) {
            let lower = guess < lowest;
            first = select_unpredictable(lower, mode, first);
            lowest = select_unpredictable(lower, guess, lowest);
        }

        // The rest of the cost only adds to a score, so the modes that are already
        // above the best one need no more work. Starting with the mode that seems to
        // be ahead leaves few others.
        let rate = |mode: usize| get_cost_luma4(it, enc, &self.levels[mode]);
        let finish = |mode: usize, rate: i32| least[mode] + (rate - min_rates[mode]) * lambda;
        let mut best = first;
        let mut best_rate = rate(first);
        let mut best_score = finish(first, best_rate);
        // The modes that are left, a bit each.
        let mut others = 0u32;
        for (mode, &least) in least.iter().enumerate() {
            others |= u32::from(least < best_score + i32::from(mode < first)) << mode;
        }
        others &= modes & !(1 << first);
        while others != 0 {
            let mode = others.trailing_zeros() as usize % NUM_BMODES;
            others &= others - 1;
            let limit = best_score + i32::from(mode < best);
            if least[mode] >= limit {
                continue;
            }
            let rate = rate(mode);
            debug_assert!(rate >= min_rates[mode]);
            let score = finish(mode, rate);
            if score < limit {
                (best, best_rate, best_score) = (mode, rate, score);
            }
        }
        let rd = RdScore {
            d: self.scores.sse[best].into(),
            sd: spectral[best].into(),
            h: mode_costs[best].into(),
            r: (penalties[best] + best_rate).into(),
            score: best_score.into(),
            nz: u32::from(nonzero[best] != 0) << it.i4,
        };
        (best, rd)
    }

    /// Quantizes the current block with the modes that may be the best one. Returns
    /// a bit for each of them.
    ///
    /// The search takes so long that it is worth to have the score of one mode, and
    /// to leave out those that cannot be better whatever their levels turn out to be.
    fn trellis_quantize(
        &mut self,
        it: &Iterator,
        enc: &Encoder,
        mode_costs: &[u16; NUM_BMODES],
    ) -> u32 {
        let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
        let (lambda, tlambda) = (dqm.lambda_i4, dqm.tlambda);
        let src = &it.yuv_in[Y_OFF_ENC + DSP_SCAN[it.i4]..];
        let ctx = i4_context(it);
        let min_costs = &enc.proba.min_costs[TYPE_I4_AC][ctx as usize % NUM_CTX];
        // With levels, either there are few of them and a penalty, or there are more.
        let lowest = |costs: &[u16]| costs.iter().fold(u16::MAX, |min, &cost| min.min(cost));
        let any = i32::from(lowest(&min_costs[1..]));
        let many = i32::from(lowest(&min_costs[FLATNESS_LIMIT_I4 as usize + 1..]));

        let errors = (enc.dsp.sse_modes)(src, &it.yuv_p[I4DC4..]);
        let mut first = 0;
        let mut lowest = i32::MAX;
        let mut least = [0; NUM_BMODES];
        for mode in 0..NUM_BMODES {
            let header = i32::from(mode_costs[mode]);
            let penalty = if mode > 0 { FLATNESS_PENALTY as i32 } else { 0 };
            // Without levels, the error is that of the prediction.
            let without = (header + penalty + i32::from(min_costs[0])) * lambda
                + errors[mode] * RD_DISTO_MULT as i32;
            let with = (header + many.min(any + penalty)) * lambda;
            least[mode] = without.min(with);
            let guess = header * lambda + errors[mode] * I4_ERROR_GUESS;
            let lower = guess < lowest;
            first = select_unpredictable(lower, mode, first);
            lowest = select_unpredictable(lower, guess, lowest);
        }

        let quantize = |trials: &mut Self, mode: usize| {
            let (coeffs, levels) = (&mut trials.coeffs[mode], &mut trials.levels[mode]);
            let lambda = dqm.lambda_trellis_i4;
            let count =
                trellis_quantize_block(enc, coeffs, levels, ctx, TYPE_I4_AC, &dqm.y1, lambda);
            trials.nonzero[mode] = count as u8;
            count
        };
        let nonzero = quantize(self, first);
        let (coeffs, levels) = (&self.coeffs[first], &self.levels[first]);
        let mut block = [0; 4 * BPS];
        (enc.dsp.itransform)(
            &it.yuv_p[I4_MODE_OFFSETS[first]..],
            coeffs,
            &mut block,
            false,
        );
        let is_flat = first > 0 && nonzero - u32::from(levels[0] != 0) <= FLATNESS_LIMIT_I4;
        let penalty = if is_flat { FLATNESS_PENALTY } else { 0 };
        let mut rd = RdScore {
            d: (enc.dsp.sse4x4)(src, &block).into(),
            h: mode_costs[first].into(),
            r: penalty + Score::from(get_cost_luma4(it, enc, levels)),
            ..RdScore::default()
        };
        if tlambda != 0 {
            rd.sd = mult_8b(tlambda, (enc.dsp.tdisto4x4)(src, &block, &WEIGHT_Y));
        }
        rd.set_score(lambda);

        let mut modes = 1 << first;
        for (mode, &least) in least.iter().enumerate() {
            let limit = rd.score + Score::from(mode < first);
            modes |= u32::from(Score::from(least) < limit) << mode;
        }
        let mut others = modes & !(1 << first);
        while others != 0 {
            let mode = others.trailing_zeros() as usize % NUM_BMODES;
            others &= others - 1;
            quantize(self, mode);
        }
        modes
    }
}

/// The number of neighbours of the current 4x4 block with levels.
fn i4_context(it: &Iterator) -> u32 {
    it.top_nz[it.i4 & 3] + it.left_nz[it.i4 >> 2]
}

#[allow(
    clippy::needless_range_loop,
    reason = "the index is used for several arrays in step"
)]
fn pick_best_intra4(it: &mut Iterator, enc: &mut Encoder, rd: &mut ModeScore) -> bool {
    let dqm = &enc.dqm[usize::from(enc.mb_info[it.mb].segment)];
    let lambda_mode = dqm.lambda_mode;
    let mut total_header_bits = 0;

    if enc.max_i4_header_bits == 0 {
        return false;
    }

    let mut rd_best = RdScore::worst();
    let mut best_levels = [[0i16; 16]; 16];
    rd_best.h = 211; // '211' is the value of bit_cost(false, 145)
    rd_best.set_score(lambda_mode);
    // The least that each block adds to the score.
    let min_costs = &enc.proba.min_costs[TYPE_I4_AC][NUM_CTX];
    let min_rate = min_costs.iter().fold(u16::MAX, |min, &cost| min.min(cost));
    let least = Score::from(min_rate + MIN_COST_I4_MODE) * Score::from(lambda_mode);
    let mut trials = I4Trials::default();
    it.start_i4(enc);
    loop {
        it.make_intra4_preds(enc);
        let (best, mut rd_i4) = trials.pick(it, enc, &rd.modes_i4);
        best_levels[it.i4] = trials.levels[best];
        rd_i4.set_score(lambda_mode);
        rd_best.add(&rd_i4);
        if rd_best.score + least * (15 - it.i4 as Score) >= rd.rd.score {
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
    let min_costs = &enc.proba.min_costs[2];
    let mut rd_best = RdScore::worst();
    let mut rd_uv = ModeScore::default();
    let mut leader = Leader {
        score: MAX_COST,
        mode: 0,
    };

    let errors = std::array::from_fn(|mode| {
        let pred = &it.yuv_p[UV_MODE_OFFSETS[mode]..];
        (enc.dsp.sse16x8)(&it.yuv_in[U_OFF_ENC..], pred)
    });
    let headers = &FIXED_COSTS_UV;
    // The penalty is the same for all modes but the first, which has the cheapest
    // header.
    let modes = distinct_modes(&it.yuv_p[..], &UV_MODE_OFFSETS, [16, 8], &errors, headers);
    let order = first_guess(std::array::from_fn(|mode| {
        Score::from(errors[mode]) * RD_DISTO_MULT + Score::from(headers[mode]) * Score::from(lambda)
    }));
    for mode in order {
        if modes >> mode & 1 == 0 {
            continue;
        }
        let limit = leader.limit(mode);
        rd_uv.rd.h = FIXED_COSTS_UV[mode].into();
        let mut penalty = 0;
        // Reconstruct
        let stop = |rd: &ModeScore, counts: &[u8; 8]| {
            // omit DC, we're only interested in AC
            let count: u8 = counts.iter().sum();
            let dcs: u8 = rd.uv_levels.iter().map(|v| u8::from(v[0] != 0)).sum();
            if mode > 0 && u32::from(count - dcs) <= FLATNESS_LIMIT_UV {
                penalty = FLATNESS_PENALTY * 8;
            }
            let least = penalty + Score::from(min_cost(min_costs, counts));
            (least + rd.rd.h) * Score::from(lambda) >= limit
        };
        let nz = reconstruct_uv(it, enc, &mut rd_uv, Target::YuvOut2, mode as u8, stop);
        let Some(nz) = nz else {
            continue;
        };
        rd_uv.rd.nz = nz;

        // Compute RD-score
        let src = &it.yuv_in[U_OFF_ENC..];
        rd_uv.rd.d = (enc.dsp.sse16x8)(src, &it.yuv_out2[U_OFF_ENC..]).into();
        rd_uv.rd.sd = 0; // not calling TDisto here: it tends to flatten areas.

        let max_rate = rate_limit(limit, rd_uv.rd.d, lambda) - rd_uv.rd.h - penalty;
        rd_uv.rd.r = penalty + Score::from(get_cost_uv(it, enc, &rd_uv, max_rate));
        rd_uv.rd.set_score(lambda);
        if rd_uv.rd.score < limit {
            leader = Leader {
                score: rd_uv.rd.score,
                mode,
            };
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
        nz = reconstruct_intra16(it, enc, rd);
    } else {
        it.start_i4(enc);
        loop {
            let mode = enc.preds[it.preds + (it.i4 & 3) + (it.i4 >> 2) * enc.preds_w];
            it.make_intra4_preds(enc);
            let levels = &mut rd.y_ac_levels[it.i4];
            nz |= reconstruct_intra4(it, enc, levels, Target::YuvOut, mode.into());
            if !it.rotate_i4_with_yuv_out() {
                break;
            }
        }
    }

    nz |= reconstruct_uv(it, enc, rd, Target::YuvOut, mb.uv_mode(), |_, _| false).unwrap_or(0);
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
            nz |= reconstruct_intra4(it, enc, levels, Target::YuvOut2, best_i4_mode);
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
        nz = reconstruct_intra16(it, enc, rd);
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
    nz |= reconstruct_uv(it, enc, rd, Target::YuvOut, uv_mode, |_, _| false).unwrap_or(0);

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
        calculate_level_costs(&mut enc.proba);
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
