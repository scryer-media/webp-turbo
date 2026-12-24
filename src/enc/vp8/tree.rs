// Ported from libwebp 1.6.0 (4fa2191): src/enc/tree_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the tables are in tables.rs.

//! Coding of the token probabilities and the intra modes.

use super::bit_writer::BitWriter;
use super::tables::{B_MODES_PROBA, COEFFS_PROBA0, COEFFS_UPDATE_PROBA};
use super::types::{B_DC_PRED, DC_PRED, Encoder, H_PRED, Proba, TM_PRED, V_PRED};

const B_TM_PRED: u8 = 1;
const B_VE_PRED: u8 = 2;
const B_HE_PRED: u8 = 3;
const B_RD_PRED: u8 = 4;
const B_LD_PRED: u8 = 6;
const B_VL_PRED: u8 = 7;
const B_HD_PRED: u8 = 8;

/// Resets the token probabilities to their initial (default) values.
pub(super) fn default_probas(probas: &mut Proba) {
    probas.use_skip_proba = false;
    probas.segments = [255; 3];
    probas.coeffs = COEFFS_PROBA0;
    probas.dirty = true;
}

fn put_i4_mode(bw: &mut BitWriter, mode: u8, prob: &[u8; 9]) {
    if bw.put_bit(mode != B_DC_PRED, prob[0])
        && bw.put_bit(mode != B_TM_PRED, prob[1])
        && bw.put_bit(mode != B_VE_PRED, prob[2])
    {
        if !bw.put_bit(mode >= B_LD_PRED, prob[3]) {
            if bw.put_bit(mode != B_HE_PRED, prob[4]) {
                bw.put_bit(mode != B_RD_PRED, prob[5]);
            }
        } else if bw.put_bit(mode != B_LD_PRED, prob[6]) && bw.put_bit(mode != B_VL_PRED, prob[7]) {
            bw.put_bit(mode != B_HD_PRED, prob[8]);
        }
    }
}

fn put_i16_mode(bw: &mut BitWriter, mode: u8) {
    if bw.put_bit(mode == TM_PRED || mode == H_PRED, 156) {
        bw.put_bit(mode == TM_PRED, 128); // TM or HE
    } else {
        bw.put_bit(mode == V_PRED, 163); // VE or DC
    }
}

fn put_uv_mode(bw: &mut BitWriter, uv_mode: u8) {
    if bw.put_bit(uv_mode != DC_PRED, 142) && bw.put_bit(uv_mode != V_PRED, 114) {
        bw.put_bit(uv_mode != H_PRED, 183); // else: TM_PRED
    }
}

fn put_segment(bw: &mut BitWriter, s: u8, p: &[u8; 3]) {
    let high = bw.put_bit(s >= 2, p[0]);
    bw.put_bit(s & 1 != 0, p[1 + usize::from(high)]);
}

/// Writes the partition #0 modes (that is: all intra modes).
pub(super) fn code_intra_modes(enc: &mut Encoder) {
    let bw = &mut enc.bw;
    let preds_w = enc.preds_w;
    for y in 0..enc.mb_h {
        for x in 0..enc.mb_w {
            let mb = &enc.mb_info[y * enc.mb_w + x];
            let mut preds = preds_w + 1 + (y * preds_w + x) * 4;
            if enc.segment_hdr.update_map {
                put_segment(bw, mb.segment, &enc.proba.segments);
            }
            if enc.proba.use_skip_proba {
                bw.put_bit(mb.skip(), enc.proba.skip_proba);
            }
            if bw.put_bit(mb.i16, 145) {
                // i16x16
                put_i16_mode(bw, enc.preds[preds]);
            } else {
                for _ in 0..4 {
                    let mut left = enc.preds[preds - 1];
                    for x in 0..4 {
                        let top = enc.preds[preds - preds_w + x];
                        let mode = enc.preds[preds + x];
                        let probas = &B_MODES_PROBA[usize::from(top)][usize::from(left)];
                        put_i4_mode(bw, mode, probas);
                        left = mode;
                    }
                    preds += preds_w;
                }
            }
            put_uv_mode(bw, mb.uv_mode());
        }
    }
}

/// Writes the token probabilities.
pub(super) fn write_probas(bw: &mut BitWriter, probas: &Proba) {
    let new = probas.coeffs.as_flattened().as_flattened().as_flattened();
    let old = COEFFS_PROBA0.as_flattened().as_flattened().as_flattened();
    let update = COEFFS_UPDATE_PROBA
        .as_flattened()
        .as_flattened()
        .as_flattened();
    for ((&p0, &default), &update) in new.iter().zip(old).zip(update) {
        if bw.put_bit(p0 != default, update) {
            bw.put_bits(p0.into(), 8);
        }
    }
    if bw.put_bit_uniform(probas.use_skip_proba) {
        bw.put_bits(probas.skip_proba.into(), 8);
    }
}
