// Ported from libwebp 1.6.0 (4fa2191): src/enc/filter_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the iterator and the encoder are
// separate arguments; V is filtered in a copy.

//! Selecting the strength of the loop filter.

use super::iterator::Iterator;
use super::tables::LEVELS_FROM_DELTA;
use super::types::{Encoder, MAX_LF_LEVELS, NUM_MB_SEGMENTS};
use crate::dsp::dec::DecDsp;
use crate::dsp::enc::ssim::{SSIM_KERNEL, ssim_get_clipped};
use crate::dsp::enc::{BPS, U_OFF_ENC, V_OFF_ENC, Y_OFF_ENC, YUV_SIZE_ENC, copy};

/// The filter strength that smooths an edge of height `delta`.
pub(super) fn filter_strength_from_delta(sharpness: i32, delta: i32) -> i32 {
    let levels = &LEVELS_FROM_DELTA[sharpness as usize];
    levels[delta.clamp(0, levels.len() as i32 - 1) as usize].into()
}

//------------------------------------------------------------------------------
// Paragraph 15.4: compute the inner-edge filtering strength

fn get_ilevel(sharpness: i32, mut level: i32) -> i32 {
    if sharpness > 0 {
        level >>= if sharpness > 4 { 2 } else { 1 };
        level = level.min(9 - sharpness);
    }
    level.max(1)
}

fn do_filter(it: &mut Iterator, enc: &Encoder, level: i32) {
    let ilevel = get_ilevel(enc.config.filter_sharpness.into(), level);
    let limit = 2 * level + ilevel;

    // copy current block to yuv_out2
    it.yuv_out2.copy_from_slice(&it.yuv_out[..]);
    let dst = &mut it.yuv_out2[..];
    let dsp = DecDsp::get();

    if enc.filter_hdr.simple {
        dsp.simple_h_filter16i(dst, Y_OFF_ENC, BPS, limit);
        dsp.simple_v_filter16i(dst, Y_OFF_ENC, BPS, limit);
    } else {
        let hev_thresh = if level >= 40 {
            2
        } else if level >= 15 {
            1
        } else {
            0
        };
        dsp.h_filter16i(dst, Y_OFF_ENC, BPS, limit, ilevel, hev_thresh);
        dsp.v_filter16i(dst, Y_OFF_ENC, BPS, limit, ilevel, hev_thresh);

        // The chroma kernels take the planes as two slices, as the decoder has
        // them. Here the rows of U and V alternate in one buffer, which cannot
        // be borrowed twice, so V is filtered in a copy.
        let mut v = [0; 8 * BPS];
        copy(&dst[V_OFF_ENC..], &mut v, 8, 8);
        let u = &mut dst[U_OFF_ENC..];
        dsp.h_filter8i(u, &mut v, 0, BPS, limit, ilevel, hev_thresh);
        dsp.v_filter8i(u, &mut v, 0, BPS, limit, ilevel, hev_thresh);
        copy(&v, &mut dst[V_OFF_ENC..], 8, 8);
    }
}

//------------------------------------------------------------------------------
// SSIM metric for one macroblock

fn get_mb_ssim(yuv1: &[u8; YUV_SIZE_ENC], yuv2: &[u8; YUV_SIZE_ENC]) -> f64 {
    let ssim = |off: usize, x: usize, y: usize, size: usize| {
        ssim_get_clipped(&yuv1[off..], BPS, &yuv2[off..], BPS, x, y, size, size)
    };
    let mut sum = 0.;

    // compute SSIM in a 10 x 10 window
    for y in SSIM_KERNEL..16 - SSIM_KERNEL {
        for x in SSIM_KERNEL..16 - SSIM_KERNEL {
            sum += ssim(Y_OFF_ENC, x, y, 16);
        }
    }
    for x in 1..7 {
        for y in 1..7 {
            sum += ssim(U_OFF_ENC, x, y, 8);
            sum += ssim(V_OFF_ENC, x, y, 8);
        }
    }
    sum
}

//------------------------------------------------------------------------------
// Exposed APIs: Encoder should call the following 3 functions to adjust
// loop filter strength

/// Forgets the statistics.
pub(super) fn init_filter(enc: &mut Encoder) {
    if let Some(lf_stats) = &mut enc.lf_stats {
        lf_stats.as_flattened_mut().fill(0.);
    }
}

/// Measures the current macroblock with several filter strengths.
pub(super) fn store_filter_stats(it: &mut Iterator, enc: &mut Encoder) {
    // Taken out so that the rest of the encoder can be read meanwhile.
    let Some(mut lf_stats) = enc.lf_stats.take() else {
        return;
    };
    let mb = enc.mb_info[it.mb];
    let segment = usize::from(mb.segment);
    let level0 = enc.dqm[segment].fstrength;

    // explore +/-quant range of values around level0
    let delta_max = enc.dqm[segment].quant;
    let delta_min = -delta_max;
    let step_size = if delta_max - delta_min >= 4 { 4 } else { 1 };

    // NOTE: Currently we are applying filter only across the sublock edges
    // There are two reasons for that.
    // 1. Applying filter on macro block edges will change the pixels in
    // the left and top macro blocks. That will be hard to restore
    // 2. Macro Blocks on the bottom and right are not yet compressed. So we
    // cannot apply filter on the right and bottom macro block edges.
    if !(mb.i16 && mb.skip()) {
        let stats = &mut lf_stats[segment];
        // Always try filter level  zero
        stats[0] += get_mb_ssim(&it.yuv_in, &it.yuv_out);

        for d in (delta_min..=delta_max).step_by(step_size) {
            let level = level0 + d;
            if level <= 0 || level >= MAX_LF_LEVELS as i32 {
                continue;
            }
            do_filter(it, enc, level);
            stats[level as usize] += get_mb_ssim(&it.yuv_in, &it.yuv_out2);
        }
    }
    enc.lf_stats = Some(lf_stats);
}

/// Sets the final strengths.
pub(super) fn adjust_filter_strength(enc: &mut Encoder) {
    if let Some(lf_stats) = &enc.lf_stats {
        for (dqm, stats) in enc.dqm.iter_mut().zip(lf_stats.iter()) {
            let mut best_level = 0;
            // Improvement over filter level 0 should be at least 1e-5 (relatively)
            let mut best_v = 1.00001 * stats[0];
            for (i, &v) in stats.iter().enumerate().skip(1) {
                if v > best_v {
                    best_v = v;
                    best_level = i as i32;
                }
            }
            dqm.fstrength = best_level;
        }
        return;
    }
    if enc.config.filter_strength > 0 {
        let mut max_level = 0;
        for dqm in &mut enc.dqm[..NUM_MB_SEGMENTS] {
            // this '>> 3' accounts for some inverse WHT scaling
            let delta = (dqm.max_edge * i32::from(dqm.y2.q[1])) >> 3;
            let level = filter_strength_from_delta(enc.filter_hdr.sharpness, delta);
            dqm.fstrength = dqm.fstrength.max(level);
            max_level = max_level.max(dqm.fstrength);
        }
        enc.filter_hdr.level = max_level;
    }
}
