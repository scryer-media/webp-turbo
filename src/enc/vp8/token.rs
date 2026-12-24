// Ported from libwebp 1.6.0 (4fa2191): src/enc/token_enc.c, src/enc/frame_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; a page is only started
// between two blocks, so that a block has room for all its tokens; pages are kept
// for the next pass; a sign is not a token but part of the one before it.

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
// bit #14: whether a sign follows, a bit with even odds
// bit #13: the sign
// bits #0..11: slot, or FIXED_PROBA + constant proba
const FIXED_PROBA: usize = 2048;
const NUM_SLOTS: usize = 4096;
const SIGN_FOLLOWS: u16 = 1 << 14;
const NEGATIVE: u16 = 1 << 13;
const SIGN_PROBA: u8 = 128;

const MIN_PAGE_SIZE: usize = 2048; // number of tokens in the first page
/// How often the size of the next page doubles.
const PAGE_DOUBLINGS: usize = 4;
// More than what one block takes: 16 coefficients of up to 19 tokens, and one
// for the end of the block.
const MAX_BLOCK_TOKENS: usize = 512;

/// Some tokens in coding order.
struct Page {
    len: usize,
    tokens: Vec<u16>,
}

impl Page {
    /// The page after `count` others.
    fn new(count: usize) -> Self {
        Page {
            len: 0,
            tokens: vec![0; MIN_PAGE_SIZE << count.min(PAGE_DOUBLINGS)],
        }
    }

    fn tokens(&self) -> &[u16] {
        &self.tokens[..self.len]
    }
}

/// Tokens in coding order.
#[derive(Default)]
pub(super) struct TokenBuffer {
    /// The first `used` pages hold tokens, the others are spare.
    pages: Vec<Page>,
    used: usize,
}

/// The tokens of one block.
struct BlockTokens<'a> {
    tokens: &'a mut [u16; MAX_BLOCK_TOKENS],
    len: usize,
}

impl BlockTokens<'_> {
    #[inline(always)]
    fn push(&mut self, bit: bool, slot: usize) {
        self.tokens[self.len % MAX_BLOCK_TOKENS] = u16::from(bit) << 15 | slot as u16;
        self.len += 1;
    }

    /// Adds the sign of a level to its last token.
    #[inline(always)]
    fn add_sign(&mut self, negative: bool) {
        let sign = if negative { NEGATIVE } else { 0 };
        self.tokens[self.len.wrapping_sub(1) % MAX_BLOCK_TOKENS] |= SIGN_FOLLOWS | sign;
    }

    #[inline(always)]
    fn add(&mut self, bit: bool, proba_idx: usize, stats: &mut u32) -> bool {
        self.push(bit, proba_idx);
        record_stats(bit, stats)
    }

    #[inline(always)]
    fn add_constant(&mut self, bit: bool, proba: u8) {
        self.push(bit, FIXED_PROBA + usize::from(proba));
    }
}

/// The probability of each slot.
fn slot_probas(probas: &[ProbaArray; NUM_TYPES]) -> [u8; NUM_SLOTS] {
    let probas = probas.as_flattened().as_flattened().as_flattened();
    let mut slots = [0; NUM_SLOTS];
    slots[..probas.len()].copy_from_slice(probas);
    for (proba, slot) in slots[FIXED_PROBA..][..256].iter_mut().enumerate() {
        *slot = proba as u8;
    }
    slots
}

fn token_id(t: usize, b: usize, ctx: usize) -> usize {
    NUM_PROBAS * (ctx + NUM_CTX * (b + NUM_BANDS * t))
}

impl TokenBuffer {
    pub(super) fn clear(&mut self) {
        self.used = 0;
    }

    /// Records the coding of coefficients without knowing the probabilities yet.
    pub(super) fn record_coeffs(&mut self, ctx: u32, res: &Levels, stats: &mut StatsArray) -> bool {
        if self.used == 0 {
            self.start_page();
        }
        let page = &mut self.pages[self.used - 1];
        if let Some(tokens) = page.tokens[page.len..].first_chunk_mut() {
            let mut block = BlockTokens { tokens, len: 0 };
            let has_coeffs = block.record_coeffs(ctx, res, stats);
            page.len += block.len;
            return has_coeffs;
        }
        // The page may still have room for as many tokens as the block takes.
        let mut tokens = [0; MAX_BLOCK_TOKENS];
        let mut block = BlockTokens {
            tokens: &mut tokens,
            len: 0,
        };
        let has_coeffs = block.record_coeffs(ctx, res, stats);
        let tokens = &block.tokens[..block.len];
        if page.tokens.len() - page.len < tokens.len() {
            self.start_page();
        }
        let page = &mut self.pages[self.used - 1];
        page.tokens[page.len..][..tokens.len()].copy_from_slice(tokens);
        page.len += tokens.len();
        has_coeffs
    }

    /// Goes to the next page.
    #[cold]
    fn start_page(&mut self) {
        if self.used == self.pages.len() {
            self.pages.push(Page::new(self.pages.len()));
        }
        self.pages[self.used].len = 0;
        self.used += 1;
    }

    /// Writes the tokens with the final probabilities, and frees them.
    pub(super) fn emit(&mut self, bw: &mut BitWriter, probas: &[ProbaArray; NUM_TYPES]) {
        let probas = slot_probas(probas);
        self.pages.truncate(self.used);
        for page in self.pages.drain(..) {
            bw.run(|run| {
                for &token in page.tokens() {
                    let slot = usize::from(token) % NUM_SLOTS;
                    run.put_bit(token >> 15 != 0, probas[slot]);
                    if token & SIGN_FOLLOWS != 0 {
                        run.put_bit(token & NEGATIVE != 0, SIGN_PROBA);
                    }
                }
            });
        }
        *self = TokenBuffer::default();
    }

    /// Estimates the final coded size given a set of 'probas'.
    pub(super) fn estimate_size(&self, probas: &[ProbaArray; NUM_TYPES]) -> u64 {
        let probas = slot_probas(probas);
        let mut size = 0;
        for page in &self.pages[..self.used] {
            for &token in page.tokens() {
                let slot = usize::from(token) % NUM_SLOTS;
                size += bit_cost(token >> 15 != 0, probas[slot]) as u64;
                if token & SIGN_FOLLOWS != 0 {
                    size += bit_cost(token & NEGATIVE != 0, SIGN_PROBA) as u64;
                }
            }
        }
        size
    }
}

impl BlockTokens<'_> {
    fn record_coeffs(&mut self, ctx: u32, res: &Levels, stats: &mut StatsArray) -> bool {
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
            self.add_sign(c < 0);
            if n == 16 || !self.add(n as i32 <= last, base_id, &mut s[0]) {
                return true; // EOB
            }
        }
        true
    }
}
