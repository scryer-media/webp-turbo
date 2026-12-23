// Ported from libwebp 1.6.0 (4fa2191): src/enc/token_enc.c, src/enc/frame_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the pages of tokens became one
// Vec in coding order.

//! The token buffer: the coding of the coefficients is recorded first and
//! written once the probabilities are known.

use super::bit_writer::BitWriter;
use super::cost::{Levels, record_stats};
use super::types::StatsArray;
use crate::dsp::enc::cost::bit_cost;
use crate::dsp::enc::{ENC_BANDS, NUM_BANDS, NUM_CTX, NUM_PROBAS, NUM_TYPES, ProbaArray};

pub(super) const CAT3: [u8; 3] = [173, 148, 140];
pub(super) const CAT4: [u8; 4] = [176, 155, 140, 135];
pub(super) const CAT5: [u8; 5] = [180, 157, 141, 134, 130];
pub(super) const CAT6: [u8; 11] = [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];

// bit #15: bit value
// bit #14: flags for constant proba or idx
// bits #0..13: slot or constant proba
const FIXED_PROBA_BIT: u16 = 1 << 14;

/// Tokens in coding order.
#[derive(Default)]
pub(super) struct TokenBuffer {
    tokens: Vec<u16>,
}

fn token_id(t: usize, b: usize, ctx: usize) -> usize {
    NUM_PROBAS * (ctx + NUM_CTX * (b + NUM_BANDS * t))
}

impl TokenBuffer {
    pub(super) fn clear(&mut self) {
        self.tokens.clear();
    }

    #[inline(always)]
    fn add(&mut self, bit: bool, proba_idx: usize, stats: &mut u32) -> bool {
        self.tokens.push(u16::from(bit) << 15 | proba_idx as u16);
        record_stats(bit, stats)
    }

    #[inline(always)]
    fn add_constant(&mut self, bit: bool, proba: u8) {
        self.tokens
            .push(u16::from(bit) << 15 | FIXED_PROBA_BIT | u16::from(proba));
    }

    /// Records the coding of coefficients without knowing the probabilities yet.
    pub(super) fn record_coeffs(&mut self, ctx: u32, res: &Levels, stats: &mut StatsArray) -> bool {
        let band = |n: usize| usize::from(ENC_BANDS[n]);
        let coeff_type = res.coeff_type;
        let last = res.last;
        let mut n = res.first;
        let mut base_id = token_id(coeff_type, band(n), ctx as usize);
        let mut s = &mut stats[band(n)][ctx as usize];
        if !self.add(last >= 0, base_id, &mut s[0]) {
            return false;
        }

        while n < 16 {
            let c = res.coeffs[n];
            n += 1;
            let v = u32::from(c.unsigned_abs());
            if !self.add(v != 0, base_id + 1, &mut s[1]) {
                base_id = token_id(coeff_type, band(n), 0); // ctx=0
                s = &mut stats[band(n)][0];
                continue;
            }
            if !self.add(v > 1, base_id + 2, &mut s[2]) {
                base_id = token_id(coeff_type, band(n), 1); // ctx=1
                s = &mut stats[band(n)][1];
            } else {
                if !self.add(v > 4, base_id + 3, &mut s[3]) {
                    if self.add(v != 2, base_id + 4, &mut s[4]) {
                        self.add(v == 4, base_id + 5, &mut s[5]);
                    }
                } else if !self.add(v > 10, base_id + 6, &mut s[6]) {
                    if !self.add(v > 6, base_id + 7, &mut s[7]) {
                        self.add_constant(v == 6, 159);
                    } else {
                        self.add_constant(v >= 9, 165);
                        self.add_constant(v & 1 == 0, 145);
                    }
                } else {
                    let mut residue = v - 3;
                    let tab: &[u8];
                    if residue < (8 << 1) {
                        // CAT3  (3b)
                        self.add(false, base_id + 8, &mut s[8]);
                        self.add(false, base_id + 9, &mut s[9]);
                        residue -= 8;
                        tab = &CAT3;
                    } else if residue < (8 << 2) {
                        // CAT4  (4b)
                        self.add(false, base_id + 8, &mut s[8]);
                        self.add(true, base_id + 9, &mut s[9]);
                        residue -= 8 << 1;
                        tab = &CAT4;
                    } else if residue < (8 << 3) {
                        // CAT5  (5b)
                        self.add(true, base_id + 8, &mut s[8]);
                        self.add(false, base_id + 10, &mut s[9]);
                        residue -= 8 << 2;
                        tab = &CAT5;
                    } else {
                        // CAT6 (11b)
                        self.add(true, base_id + 8, &mut s[8]);
                        self.add(true, base_id + 10, &mut s[9]);
                        residue -= 8 << 3;
                        tab = &CAT6;
                    }
                    for (i, &proba) in tab.iter().enumerate() {
                        self.add_constant(residue & (1 << (tab.len() - 1 - i)) != 0, proba);
                    }
                }
                base_id = token_id(coeff_type, band(n), 2); // ctx=2
                s = &mut stats[band(n)][2];
            }
            self.add_constant(c < 0, 128);
            if n == 16 || !self.add(n as i32 <= last, base_id, &mut s[0]) {
                return true; // EOB
            }
        }
        true
    }

    /// Writes the tokens with the final probabilities.
    pub(super) fn emit(&self, bw: &mut BitWriter, probas: &[ProbaArray; NUM_TYPES]) {
        let probas = probas.as_flattened().as_flattened().as_flattened();
        for &token in &self.tokens {
            let bit = token >> 15 != 0;
            if token & FIXED_PROBA_BIT != 0 {
                bw.put_bit(bit, token as u8); // constant proba
            } else {
                bw.put_bit(bit, probas[usize::from(token & 0x3fff)]);
            }
        }
    }

    /// Estimates the final coded size given a set of 'probas'.
    pub(super) fn estimate_size(&self, probas: &[ProbaArray; NUM_TYPES]) -> u64 {
        let probas = probas.as_flattened().as_flattened().as_flattened();
        let mut size = 0;
        for &token in &self.tokens {
            let bit = token >> 15 != 0;
            let proba = if token & FIXED_PROBA_BIT != 0 {
                token as u8
            } else {
                probas[usize::from(token & 0x3fff)]
            };
            size += bit_cost(bit, proba) as u64;
        }
        size
    }
}
