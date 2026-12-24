// Ported from libwebp 1.6.0 (4fa2191): src/enc/vp8i_enc.h
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the iterator no longer points back
// to the encoder; the progress and statistics fields are left out; the
// lowest costs of blocks are new.

//! The state of the lossy encoder.

use std::borrow::Cow;

use super::bit_writer::BitWriter;
use super::token::TokenBuffer;
use crate::dsp::enc::{
    CostArray, EncDsp, MAX_VARIABLE_LEVEL, NUM_BANDS, NUM_CTX, NUM_PROBAS, NUM_TYPES, ProbaArray,
    TrellisCosts, Vp8Matrix,
};
use crate::enc::{Config, Picture};

#[allow(dead_code)]
pub(super) const MAX_NUM_PARTITIONS: usize = 8;
pub(super) const NUM_MB_SEGMENTS: usize = 4;
/// The number of loop filter levels.
pub(super) const MAX_LF_LEVELS: usize = 64;
/// The quality up to which the error of the chroma DC values is diffused.
pub(super) const ERROR_DIFFUSION_QUALITY: f32 = 98.0;

/// Scores, rates and distortions.
pub(super) type Score = i64;
pub(super) const MAX_COST: Score = 0x7f_ffff_ffff_ffff;

// intra prediction modes
pub(super) const B_DC_PRED: u8 = 0;
pub(super) const DC_PRED: u8 = 0;
pub(super) const TM_PRED: u8 = 1;
pub(super) const V_PRED: u8 = 2;
pub(super) const H_PRED: u8 = 3;
pub(super) const NUM_PRED_MODES: usize = 4;

/// Rate-distortion optimisation levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum RdLevel {
    /// no rd-opt
    None,
    /// basic scoring (no trellis)
    Basic,
    /// perform trellis-quant on the final decision only
    Trellis,
    /// trellis-quant for every scoring (much slower)
    TrellisAll,
}

/// Segment header.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SegmentHeader {
    /// Actual number of segments. 1 segment only = unused.
    pub(super) num_segments: usize,
    /// Whether to write the segment map; false if there is one segment.
    pub(super) update_map: bool,
    /// Bit-cost for transmitting the segment map.
    pub(super) size: i32,
}

/// Counts of zeros (low 16 bits: ones, high 16 bits: total) by context.
pub(super) type StatsArray = [[[u32; NUM_PROBAS]; NUM_CTX]; NUM_BANDS];

/// The least that a block costs, by context and the number of levels that are not
/// zero; and in the last row whatever the context is.
pub(super) type MinCosts = [[u16; 17]; NUM_CTX + 1];

/// All frame-persistent probabilities.
pub(super) struct Proba {
    /// Probabilities for the segment tree.
    pub(super) segments: [u8; 3],
    /// Final probability of being skipped.
    pub(super) skip_proba: u8,
    pub(super) coeffs: [ProbaArray; NUM_TYPES],
    pub(super) stats: [StatsArray; NUM_TYPES],
    /// For how many macroblocks at least no count can become too large.
    pub(super) stats_room: u32,
    pub(super) level_cost: [CostArray; NUM_TYPES],
    /// The least that blocks cost.
    pub(super) min_costs: [MinCosts; NUM_TYPES],
    pub(super) trellis_costs: [TrellisCosts; NUM_TYPES],
    /// If true, the costs have to be computed again.
    pub(super) dirty: bool,
    /// Whether the costs were computed before, for `costs_probas`.
    pub(super) has_costs: bool,
    pub(super) costs_probas: [ProbaArray; NUM_TYPES],
    pub(super) use_skip_proba: bool,
    /// Number of skipped blocks.
    pub(super) nb_skip: i32,
}

impl Proba {
    pub(super) fn new() -> Self {
        Proba {
            segments: [255; 3],
            skip_proba: 0,
            coeffs: [[[[0; NUM_PROBAS]; NUM_CTX]; NUM_BANDS]; NUM_TYPES],
            stats: [[[[0; NUM_PROBAS]; NUM_CTX]; NUM_BANDS]; NUM_TYPES],
            stats_room: 0,
            level_cost: [[[[0; MAX_VARIABLE_LEVEL + 1]; NUM_CTX]; NUM_BANDS]; NUM_TYPES],
            min_costs: [[[0; 17]; NUM_CTX + 1]; NUM_TYPES],
            trellis_costs: [TrellisCosts::EMPTY; NUM_TYPES],
            dirty: true,
            has_costs: false,
            costs_probas: [[[[0; NUM_PROBAS]; NUM_CTX]; NUM_BANDS]; NUM_TYPES],
            use_skip_proba: false,
            nb_skip: 0,
        }
    }
}

/// Filter parameters.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FilterHeader {
    pub(super) simple: bool,
    /// Base filter level [0..63].
    pub(super) level: i32,
    /// [0..7]
    pub(super) sharpness: i32,
    /// Delta filter level for i4x4 relative to i16x16.
    pub(super) i4x4_lf_delta: i32,
}

/// What is known of a macroblock.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MbInfo {
    /// 16x16 prediction instead of 4x4.
    pub(super) i16: bool,
    /// The chroma prediction mode, and `SKIP` if the macroblock is skipped.
    pub(super) uv_mode_and_skip: u8,
    pub(super) segment: u8,
    /// Quantization-susceptibility.
    pub(super) alpha: u8,
}

// There is one for each macroblock, so it is no larger than in libwebp.
const _: () = assert!(size_of::<MbInfo>() == 4);

impl MbInfo {
    const SKIP: u8 = 1 << 7;

    pub(super) fn uv_mode(self) -> u8 {
        self.uv_mode_and_skip & !Self::SKIP
    }

    pub(super) fn set_uv_mode(&mut self, mode: u8) {
        self.uv_mode_and_skip = (self.uv_mode_and_skip & Self::SKIP) | mode;
    }

    pub(super) fn skip(self) -> bool {
        self.uv_mode_and_skip & Self::SKIP != 0
    }

    pub(super) fn set_skip(&mut self, skip: bool) {
        let skip = if skip { Self::SKIP } else { 0 };
        self.uv_mode_and_skip = self.uv_mode() | skip;
    }
}

/// Quantisation and filtering of a segment.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SegmentInfo {
    pub(super) y1: Vp8Matrix,
    pub(super) y2: Vp8Matrix,
    pub(super) uv: Vp8Matrix,
    /// Quant-susceptibility, range [-127,127]. Zero is neutral. Lower values
    /// indicate a lower risk of blurriness.
    pub(super) alpha: i32,
    /// Filter-susceptibility, range [0,255].
    pub(super) beta: i32,
    /// Final segment quantizer.
    pub(super) quant: i32,
    /// Final in-loop filtering strength.
    pub(super) fstrength: i32,
    /// Max edge delta (for filtering strength).
    pub(super) max_edge: i32,
    /// Minimum distortion required to trigger filtering record.
    pub(super) min_disto: i32,
    // reactivities
    pub(super) lambda_i16: i32,
    pub(super) lambda_i4: i32,
    pub(super) lambda_uv: i32,
    pub(super) lambda_mode: i32,
    pub(super) tlambda: i32,
    pub(super) lambda_trellis_i16: i32,
    pub(super) lambda_trellis_i4: i32,
    pub(super) lambda_trellis_uv: i32,
    /// Penalty for using Intra4.
    pub(super) i4_penalty: Score,
}

/// Diffused errors: `[u/v][top or left]`.
pub(super) type DError = [[i8; 2]; 2];

/// Sums of SSIM per segment and filter level.
pub(super) type LfStats = [[f64; MAX_LF_LEVELS]; NUM_MB_SEGMENTS];

/// Distortion and rate of a choice.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RdScore {
    /// Distortion.
    pub(super) d: Score,
    /// Spectral distortion.
    pub(super) sd: Score,
    /// Header bits.
    pub(super) h: Score,
    /// Rate.
    pub(super) r: Score,
    pub(super) score: Score,
    /// Non-zero blocks.
    pub(super) nz: u32,
}

/// Accumulates score and info during RD-optimization and mode evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ModeScore {
    pub(super) rd: RdScore,
    /// Quantized levels for luma-DC, luma-AC, chroma.
    pub(super) y_dc_levels: [i16; 16],
    pub(super) y_ac_levels: [[i16; 16]; 16],
    pub(super) uv_levels: [[i16; 16]; 4 + 4],
    pub(super) mode_i16: u8,
    pub(super) modes_i4: [u8; 16],
    pub(super) mode_uv: u8,
    /// DC diffusion errors for U/V for blocks #1/2/3.
    pub(super) derr: [[i8; 3]; 2],
}

/// The encoder.
pub(super) struct Encoder<'a, 'p> {
    pub(super) config: &'a Config,
    pub(super) pic: Cow<'a, Picture<'p>>,
    pub(super) dsp: &'static EncDsp,

    // headers
    pub(super) filter_hdr: FilterHeader,
    pub(super) segment_hdr: SegmentHeader,
    /// VP8's profile, deduced from Config.
    pub(super) profile: u32,

    // dimension, in macroblock units.
    pub(super) mb_w: usize,
    pub(super) mb_h: usize,
    /// Stride of the prediction modes (=4*mb_w + 1).
    pub(super) preds_w: usize,

    /// Number of partitions (1, 2, 4 or 8 = MAX_NUM_PARTITIONS).
    pub(super) num_parts: usize,
    /// Partition 0.
    pub(super) bw: BitWriter,
    /// Token partitions.
    pub(super) parts: Vec<BitWriter>,
    pub(super) tokens: TokenBuffer,

    /// The payload of the `ALPH` chunk, when there is transparency.
    pub(super) alpha_data: Option<Vec<u8>>,

    // quantization info (one set of DC/AC dequant factor per segment)
    pub(super) dqm: [SegmentInfo; NUM_MB_SEGMENTS],
    /// Nominal quantizer value. Only used for relative coding of segments' quant.
    pub(super) base_quant: i32,
    /// Global susceptibility (<=> complexity).
    pub(super) alpha: i32,
    /// U/V quantization susceptibility.
    pub(super) uv_alpha: i32,
    // global offset of quantizers, shared by all segments
    pub(super) dq_y1_dc: i32,
    pub(super) dq_y2_dc: i32,
    pub(super) dq_y2_ac: i32,
    pub(super) dq_uv_dc: i32,
    pub(super) dq_uv_ac: i32,

    // probabilities and statistics
    pub(super) proba: Box<Proba>,

    // quality/speed settings
    /// 0=fastest, 6=best/slowest.
    pub(super) method: u8,
    /// Deduced from method.
    pub(super) rd_opt_level: RdLevel,
    /// Partition #0 safeness factor.
    pub(super) max_i4_header_bits: i32,
    /// Rough limit for header bits per MB.
    pub(super) mb_header_limit: Score,
    /// Derived from the target size or PSNR.
    pub(super) do_search: bool,
    /// If true, use the token buffer.
    pub(super) use_tokens: bool,

    // Memory
    /// Contextual macroblock infos.
    pub(super) mb_info: Vec<MbInfo>,
    /// Prediction modes, with a border: (4*mb_w+1) * (4*mb_h+1). The first
    /// mode that belongs to the picture is at `preds_w + 1`.
    pub(super) preds: Vec<u8>,
    /// Non-zero bit contexts, after one entry that stays zero.
    pub(super) nz: Vec<u32>,
    /// Top luma samples.
    pub(super) y_top: Vec<u8>,
    /// Top u/v samples. U and V are packed into 16 bytes (8 U + 8 V).
    pub(super) uv_top: Vec<u8>,
    /// Autofilter stats (if None, autofilter is off).
    pub(super) lf_stats: Option<Box<LfStats>>,
    /// Diffusion error (None if disabled).
    pub(super) top_derr: Option<Vec<DError>>,
}
