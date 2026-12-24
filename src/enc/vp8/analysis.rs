// Ported from libwebp 1.6.0 (4fa2191): src/enc/analysis_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the second job works on an
// encoder of its own, whose rows are then copied.

//! Macroblock analysis: susceptibility to quantisation, and segmentation.

use std::borrow::Cow;
use std::mem;
use std::ops::Range;

use super::iterator::Iterator;
use super::new_encoder;
use super::types::{Encoder, MbInfo, NUM_MB_SEGMENTS};
use crate::dsp::enc::{BPS, C8DC8, C8TM8, I16DC16, I16TM16, U_OFF_ENC, Vp8Histogram, Y_OFF_ENC};
use crate::enc::encode::{in_parallel, uses_threads};
use crate::enc::{EncodeError, Picture};

const MAX_ITERS_K_MEANS: usize = 6;

/// Smooths the segment map by replacing isolated block by the majority of its
/// neighbours.
fn smooth_segment_map(enc: &mut Encoder) {
    let (w, h) = (enc.mb_w, enc.mb_h);
    let majority_cnt_3_x_3_grid = 5;
    if w < 3 || h < 3 {
        return;
    }
    let mut tmp = vec![0u8; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let mut cnt = [0; NUM_MB_SEGMENTS];
            let at = x + w * y;
            // Check the 8 neighbouring segment values.
            for n in [
                at - w - 1,
                at - w,
                at - w + 1,
                at - 1,
                at + 1,
                at + w - 1,
                at + w,
                at + w + 1,
            ] {
                cnt[usize::from(enc.mb_info[n].segment)] += 1;
            }
            tmp[at] = cnt
                .iter()
                .position(|&cnt| cnt >= majority_cnt_3_x_3_grid)
                .map_or(enc.mb_info[at].segment, |n| n as u8);
        }
    }
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            enc.mb_info[x + w * y].segment = tmp[x + w * y];
        }
    }
}

/// Sets the susceptibilities of the segments.
fn set_segment_alphas(enc: &mut Encoder, centers: &[i32; NUM_MB_SEGMENTS], mid: i32) {
    let nb = enc.segment_hdr.num_segments;
    let mut min = centers[0];
    let mut max = centers[0];
    for &center in &centers[..nb] {
        min = min.min(center);
        max = max.max(center);
    }
    if max == min {
        max = min + 1;
    }
    for (dqm, &center) in enc.dqm.iter_mut().zip(&centers[..nb]) {
        let alpha = 255 * (center - mid) / (max - min);
        let beta = 255 * (center - min) / (max - min);
        dqm.alpha = alpha.clamp(-127, 127);
        dqm.beta = beta.clamp(0, 255);
    }
}

//------------------------------------------------------------------------------
// Compute susceptibility based on DCT-coeff histograms:
// the higher, the "easier" the macroblock is to compress.

const MAX_ALPHA: i32 = 255; // 8b of precision for susceptibilities.
const ALPHA_SCALE: i32 = 2 * MAX_ALPHA; // scaling factor for alpha.
const DEFAULT_ALPHA: i32 = -1;

type Alphas = [i32; MAX_ALPHA as usize + 1];

fn final_alpha_value(alpha: i32) -> i32 {
    (MAX_ALPHA - alpha).clamp(0, MAX_ALPHA)
}

fn get_alpha(histo: &Vp8Histogram) -> i32 {
    // 'alpha' will later be clipped to [0..MAX_ALPHA] range, clamping outer
    // values which happen to be mostly noise. This leaves the maximum precision
    // for handling the useful small values which contribute most.
    if histo.max_value > 1 {
        ALPHA_SCALE * histo.last_non_zero / histo.max_value
    } else {
        0
    }
}

/// Simplified k-Means, to assign Nb segments based on alpha-histogram.
fn assign_segments(enc: &mut Encoder, alphas: &Alphas) {
    let nb = enc.segment_hdr.num_segments;
    let mut centers = [0i32; NUM_MB_SEGMENTS];
    let mut weighted_average = 0;
    let mut map = [0u8; MAX_ALPHA as usize + 1];

    // bracket the input
    let min_a = alphas.iter().position(|&n| n != 0).unwrap_or(0) as i32;
    let max_a = alphas.iter().rposition(|&n| n != 0).unwrap_or(0) as i32;
    let range_a = max_a - min_a;

    // Spread initial centers evenly
    for (k, center) in centers[..nb].iter_mut().enumerate() {
        *center = min_a + ((2 * k as i32 + 1) * range_a) / (2 * nb as i32);
    }

    for _ in 0..MAX_ITERS_K_MEANS {
        // few iters are enough
        let mut accum = [0i32; NUM_MB_SEGMENTS];
        let mut dist_accum = [0i32; NUM_MB_SEGMENTS];
        // Assign nearest center for each 'a'
        let mut n = 0; // track the nearest center for current 'a'
        for a in min_a..=max_a {
            let count = alphas[a as usize];
            if count != 0 {
                while n + 1 < nb && (a - centers[n + 1]).abs() < (a - centers[n]).abs() {
                    n += 1;
                }
                map[a as usize] = n as u8;
                // accumulate contribution into best centroid
                dist_accum[n] += a * count;
                accum[n] += count;
            }
        }
        // All point are classified. Move the centroids to the
        // center of their respective cloud.
        let mut displaced = 0;
        let mut total_weight = 0;
        weighted_average = 0;
        for n in 0..nb {
            if accum[n] != 0 {
                let new_center = (dist_accum[n] + accum[n] / 2) / accum[n];
                displaced += (centers[n] - new_center).abs();
                centers[n] = new_center;
                weighted_average += new_center * accum[n];
                total_weight += accum[n];
            }
        }
        weighted_average = (weighted_average + total_weight / 2) / total_weight.max(1);
        if displaced < 5 {
            break; // no need to keep on looping...
        }
    }

    // Map each original value to the closest centroid
    for mb in &mut enc.mb_info {
        let segment = map[usize::from(mb.alpha)];
        mb.segment = segment;
        mb.alpha = centers[usize::from(segment)] as u8; // for the record.
    }

    if nb > 1 && enc.config.preprocessing & 1 != 0 {
        smooth_segment_map(enc);
    }

    set_segment_alphas(enc, &centers, weighted_average); // pick some alphas.
}

//------------------------------------------------------------------------------
// Macroblock analysis: collect histogram for each mode, deduce the maximal
// susceptibility and set best modes for this macroblock.
// Segment assignment is done later.

// We don't need to test all the possible modes during the analysis phase: we
// risk falling into a local optimum, or be subject to boundary effect.
const INTRA16_MODES: [usize; 2] = [I16DC16, I16TM16];
const UV_MODES: [usize; 2] = [C8DC8, C8TM8];

fn analyze_best_intra16_mode(it: &mut Iterator, enc: &mut Encoder) -> i32 {
    let mut best_alpha = DEFAULT_ALPHA;
    let mut best_mode = 0;
    it.make_luma16_preds(enc);
    for (mode, &offset) in INTRA16_MODES.iter().enumerate() {
        let histo =
            (enc.dsp.collect_histogram)(&it.yuv_in[Y_OFF_ENC..], &it.yuv_p[offset..], 0, 16);
        let alpha = get_alpha(&histo);
        if alpha > best_alpha {
            best_alpha = alpha;
            best_mode = mode as u8;
        }
    }
    it.set_intra16_mode(enc, best_mode);
    best_alpha
}

fn fast_mb_analyze(it: &Iterator, enc: &mut Encoder) -> i32 {
    // Empirical cut-off value, should be around 16 (~=block size). We use the
    // [8-17] range and favor intra4 at high quality, intra16 for low quality.
    let q = enc.config.quality as i32;
    let threshold = (8 + (17 - 8) * q / 100) as u32;
    let mut m = 0u32;
    let mut m2 = 0u32;
    for k in (0..16).step_by(4) {
        let mut dc = [0; 4];
        (enc.dsp.mean16x4)(&it.yuv_in[Y_OFF_ENC + k * BPS..], &mut dc);
        for dc in dc {
            m += dc;
            m2 += dc * dc;
        }
    }
    if threshold.wrapping_mul(m2) < m.wrapping_mul(m) {
        it.set_intra16_mode(enc, 0); // DC16
    } else {
        it.set_intra4_mode(enc, &[0; 16]); // DC4
    }
    0
}

fn analyze_best_uv_mode(it: &mut Iterator, enc: &mut Encoder) -> i32 {
    let mut best_alpha = DEFAULT_ALPHA;
    let mut smallest_alpha = 0;
    let mut best_mode = 0;
    it.make_chroma8_preds(enc);
    for (mode, &offset) in UV_MODES.iter().enumerate() {
        let histo = (enc.dsp.collect_histogram)(
            &it.yuv_in[U_OFF_ENC..],
            &it.yuv_p[offset..],
            16,
            16 + 4 + 4,
        );
        let alpha = get_alpha(&histo);
        if alpha > best_alpha {
            best_alpha = alpha;
        }
        // The best prediction mode tends to be the one with the smallest alpha.
        if mode == 0 || alpha < smallest_alpha {
            smallest_alpha = alpha;
            best_mode = mode as u8;
        }
    }
    it.set_intra_uv_mode(enc, best_mode);
    best_alpha
}

/// Returns the susceptibilities of the macroblock and of its chroma.
fn mb_analyze(it: &mut Iterator, enc: &mut Encoder, alphas: &mut Alphas) -> (i32, i32) {
    it.set_intra16_mode(enc, 0); // default: Intra16, DC_PRED
    it.set_skip(enc, false); // not skipped
    enc.mb_info[it.mb].segment = 0; // default segment, spec-wise.

    let best_alpha = if enc.method <= 1 {
        fast_mb_analyze(it, enc)
    } else {
        analyze_best_intra16_mode(it, enc)
    };
    let best_uv_alpha = analyze_best_uv_mode(it, enc);

    // Final susceptibility mix
    let best_alpha = final_alpha_value((3 * best_alpha + best_uv_alpha + 2) >> 2);
    alphas[best_alpha as usize] += 1;
    enc.mb_info[it.mb].alpha = best_alpha as u8; // for later remapping.
    (best_alpha, best_uv_alpha)
}

/// What one job of the analysis collects.
struct SegmentJob {
    alphas: Alphas,
    alpha: i32,
    uv_alpha: i32,
}

/// `DoSegmentsJob`: analyses some rows, of which there is at least one.
fn analyze_rows(enc: &mut Encoder, pic: &Picture<'_>, rows: Range<usize>) -> SegmentJob {
    let mut job = SegmentJob {
        alphas: [0; MAX_ALPHA as usize + 1],
        alpha: 0,
        uv_alpha: 0,
    };
    let mut it = Iterator::new(enc);
    it.set_row(enc, rows.start);
    it.set_count_down(rows.len() * enc.mb_w);
    loop {
        // Let's pretend we have perfect lossless reconstruction.
        it.import(pic, true);
        let (alpha, uv_alpha) = mb_analyze(&mut it, enc, &mut job.alphas);
        // Accumulate for later complexity analysis.
        job.alpha += alpha; // mixed susceptibility (not just luma)
        job.uv_alpha += uv_alpha;
        if !it.next(enc) {
            break;
        }
    }
    job
}

/// Analyses the rows from `split_row` on in a second thread. The two parts
/// share nothing but the picture, so the split does not change the result.
fn analyze_in_parallel(
    enc: &mut Encoder,
    pic: &Picture<'_>,
    split_row: usize,
) -> Result<SegmentJob, EncodeError> {
    let (config, last_row) = (enc.config, enc.mb_h);
    let first_mb = split_row * enc.mb_w;
    let first_pred = (1 + 4 * split_row) * enc.preds_w;
    let side = || {
        let mut enc = new_encoder(config, Cow::Borrowed(pic));
        let job = analyze_rows(&mut enc, pic, split_row..last_row);
        Ok((job, enc.mb_info, enc.preds))
    };
    let ((side, mb_info, preds), mut job) =
        in_parallel(side, || Ok(analyze_rows(enc, pic, 0..split_row)))?;
    enc.mb_info[first_mb..].copy_from_slice(&mb_info[first_mb..]);
    enc.preds[first_pred..].copy_from_slice(&preds[first_pred..]);
    // `MergeJobs`
    for (sum, count) in job.alphas.iter_mut().zip(side.alphas) {
        *sum += count;
    }
    job.alpha += side.alpha;
    job.uv_alpha += side.uv_alpha;
    Ok(job)
}

/// Collects all susceptibilities for each macroblock and records their
/// distribution. Segments are assigned a-posteriori, based on this histogram.
/// We also pick an intra16 prediction mode, which shouldn't be considered
/// final except for fast-encode settings.
pub(super) fn analyze(enc: &mut Encoder) -> Result<(), EncodeError> {
    let do_segments = enc.config.emulate_jpeg_size // We need the complexity evaluation.
        || enc.segment_hdr.num_segments > 1
        || enc.method <= 1; // for method 0 - 1, we need preds[] to be filled.
    if do_segments {
        let total_mb = (enc.mb_w * enc.mb_h) as i32;
        let last_row = enc.mb_h;
        // We give a little more than a half work to the main thread.
        let split_row = (9 * last_row + 15) >> 4;
        // Two rows are too few to split; libwebp's second job then has none.
        // Taken out so that the encoder can be changed meanwhile.
        let pic = mem::replace(&mut enc.pic, Cow::Owned(Picture::default()));
        let job = if uses_threads(enc.config) && last_row > 2 {
            analyze_in_parallel(enc, &pic, split_row)?
        } else {
            analyze_rows(enc, &pic, 0..last_row)
        };
        enc.pic = pic;
        enc.alpha = job.alpha / total_mb;
        enc.uv_alpha = job.uv_alpha / total_mb;
        assign_segments(enc, &job.alphas);
    } else {
        // Use only one default segment.
        enc.mb_info.fill(MbInfo {
            i16: true,
            ..MbInfo::default()
        });
        // Default susceptibilities.
        enc.dqm[0].alpha = 0;
        enc.dqm[0].beta = 0;
        // Note: we can't compute this 'alpha' / 'uv_alpha' -> set to default value.
        enc.alpha = 0;
        enc.uv_alpha = 0;
    }
    Ok(())
}
