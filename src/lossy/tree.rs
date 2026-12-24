// Ported from libwebp 1.6.0 (4fa2191): src/dec/tree_dec.c
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the default coefficient probabilities
// are those the rest of the crate has; the probabilities are copied for each
// of the seventeen positions, padded, instead of being reached through pointers;
// flags of probabilities that do not change are read many at a time.

//! Coding trees and probabilities (Sections 8, 9.9, 11 and 13 of RFC 6386).

use crate::dsp::dec::scalar::ScalarWork;

use super::bit_reader::BitReader;
use super::common::{COEFF_PROBS, COEFF_UPDATE_PROBS};
use super::vp8::MbData;

// Intra prediction modes, in the order of the predictors in `dsp::dec`. The
// 4x4 modes come first; those of whole blocks are the same numbers.
pub(super) const B_DC_PRED: u8 = 0;
const B_TM_PRED: u8 = 1;
const B_VE_PRED: u8 = 2;
const B_HE_PRED: u8 = 3;
const B_RD_PRED: u8 = 4;
const B_LD_PRED: u8 = 6;
const B_VL_PRED: u8 = 7;
const B_HD_PRED: u8 = 8;

pub(super) const DC_PRED: u8 = B_DC_PRED;
const TM_PRED: u8 = B_TM_PRED;
const V_PRED: u8 = B_VE_PRED;
const H_PRED: u8 = B_HE_PRED;

/// Which band of probabilities each coefficient uses.
const BANDS: [usize; 16 + 1] = [
    0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, //
    0, // extra entry as sentinel
];

/// The probabilities of a coefficient's token, for each context. There are
/// three contexts and eleven probabilities; with the rest, finding them takes
/// no multiplication.
pub(super) type BandProbas = [TokenProbas; 4];
pub(super) type TokenProbas = [u8; 16];

/// All the token-probas. Aligned, so that those of a coefficient are in one
/// cache line.
#[repr(C, align(64))]
pub(super) struct Proba {
    /// By type of block and then position. The types are: 0: Intra16-AC,
    /// 1: Intra16-DC, 2: Chroma, 3: Intra4.
    pub(super) bands: [[BandProbas; 16 + 1]; 4],
    /// The probability of a macroblock being without coefficients, if coded.
    skip_p: Option<u8>,
}

/// The default token-probas, by type of block and then position.
static DEFAULT_BANDS: [[BandProbas; 16 + 1]; 4] = {
    let mut bands = [[[[0; 16]; 4]; 16 + 1]; 4];
    let mut i = 0;
    while i < NUM_COEFF_PROBS {
        let (t, band, ctx, p) = coeff_position(i);
        let mut n = 0;
        while n < BANDS.len() {
            if BANDS[n] == band {
                bands[t][n][ctx][p] = COEFF_PROBS[t][band][ctx][p];
            }
            n += 1;
        }
        i += 1;
    }
    bands
};

/// How many probabilities of coefficients a frame has.
const NUM_COEFF_PROBS: usize = 4 * 8 * 3 * 11;

/// The type of block, band, context and place in the token's tree that a
/// probability is for, given its place in the file.
const fn coeff_position(i: usize) -> (usize, usize, usize, usize) {
    (i / (8 * 3 * 11), i / (3 * 11) % 8, i / 11 % 3, i % 11)
}

/// A flag that says whether a probability changes, and those after it that
/// have a probability of 255 themselves.
#[derive(Clone, Copy)]
struct UpdateFlags {
    prob: u8,
    num_255: u8,
}

/// All the flags of a frame. Most of them have a probability of 255.
static UPDATE_FLAGS: [UpdateFlags; NUM_UPDATE_FLAGS] = update_flags().0;
const NUM_UPDATE_FLAGS: usize = update_flags::<0>().1;

/// The groups of flags, and how many of them are used.
const fn update_flags<const N: usize>() -> ([UpdateFlags; N], usize) {
    let mut flags = [UpdateFlags {
        prob: 255,
        num_255: 0,
    }; N];
    let mut used = 0;
    let mut i = 0;
    while i < NUM_COEFF_PROBS {
        let (t, band, ctx, p) = coeff_position(i);
        let prob = COEFF_UPDATE_PROBS[t][band][ctx][p];
        if prob != 255 || used == 0 {
            if used < N {
                flags[used].prob = prob;
            }
            used += 1;
        } else if used <= N {
            flags[used - 1].num_255 += 1;
        }
        i += 1;
    }
    (flags, used)
}

/// Reads the probabilities at the end of the frame header.
pub(super) fn parse_proba(br: &mut BitReader<'_>) -> Proba {
    let mut bands = DEFAULT_BANDS;
    // A copy, so that it can stay in registers.
    let mut reader = *br;
    let mut start = 0;
    for flags in &UPDATE_FLAGS {
        let end = start + 1 + usize::from(flags.num_255);
        // Hardly any probability changes, so whole groups are passed over.
        if !reader.skip_zeros(flags.prob, flags.num_255) {
            let mut prob = flags.prob;
            for i in start..end {
                if reader.get_bit(prob) {
                    *br = reader;
                    let value = br.get_proba();
                    reader = *br;
                    let (t, band, ctx, p) = coeff_position(i);
                    for (probas, _) in bands[t].iter_mut().zip(BANDS).filter(|(_, b)| *b == band) {
                        probas[ctx][p] = value;
                    }
                }
                prob = 255;
            }
        }
        start = end;
    }
    *br = reader;
    let skip_p = br.get().then(|| br.get_proba());
    Proba { bands, skip_p }
}

/// What the modes of a macroblock depend on.
pub(super) struct IntraContext {
    /// The probabilities of the segment number, if each macroblock has one.
    pub(super) segments: Option<[u8; 3]>,
    /// Top intra modes values: 4 per macroblock.
    pub(super) intra_t: Vec<[u8; 4]>,
    /// Left intra modes values.
    pub(super) intra_l: [u8; 4],
}

#[inline(always)]
fn parse_intra_mode(
    br: &mut BitReader<'_>,
    segments: Option<[u8; 3]>,
    skip_p: Option<u8>,
    top: &mut [u8; 4],
    left: &mut [u8; 4],
    block: &mut MbData,
) {
    block.segment = match segments {
        // Hardcoded tree parsing
        Some(probas) => {
            if !br.get_bit(probas[0]) {
                br.get_bit_value(probas[1])
            } else {
                br.get_bit_value(probas[2]) + 2
            }
        }
        None => 0, // default for intra
    };
    block.skip = skip_p.is_some_and(|proba| br.get_bit(proba));

    block.is_i4x4 = !br.get_bit(145);
    if !block.is_i4x4 {
        // Hardcoded 16x16 intra-mode decision tree.
        let ymode = if br.get_bit(156) {
            if br.get_bit(128) { TM_PRED } else { H_PRED }
        } else if br.get_bit(163) {
            V_PRED
        } else {
            DC_PRED
        };
        block.imodes[0] = ymode;
        *top = [ymode; 4];
        *left = [ymode; 4];
    } else {
        for (modes, left) in block.imodes.chunks_exact_mut(4).zip(left) {
            let mut ymode = *left;
            for (top, mode) in top.iter_mut().zip(modes) {
                let prob = &BMODES_PROBA[usize::from(*top)][usize::from(ymode)];
                // Hardcoded tree parsing
                ymode = if !br.get_bit(prob[0]) {
                    B_DC_PRED
                } else if !br.get_bit(prob[1]) {
                    B_TM_PRED
                } else if !br.get_bit(prob[2]) {
                    B_VE_PRED
                } else if !br.get_bit(prob[3]) {
                    if !br.get_bit(prob[4]) {
                        B_HE_PRED
                    } else {
                        // B_RD_PRED or B_VR_PRED
                        B_RD_PRED + br.get_bit_value(prob[5])
                    }
                } else if !br.get_bit(prob[6]) {
                    B_LD_PRED
                } else if !br.get_bit(prob[7]) {
                    B_VL_PRED
                } else {
                    // B_HD_PRED or B_HU_PRED
                    B_HD_PRED + br.get_bit_value(prob[8])
                };
                *top = ymode;
                *mode = ymode;
            }
            *left = ymode;
        }
    }
    // Hardcoded UVMode decision tree
    block.uvmode = if !br.get_bit(142) {
        DC_PRED
    } else if !br.get_bit(114) {
        V_PRED
    } else if br.get_bit(183) {
        TM_PRED
    } else {
        H_PRED
    };
}

/// Reads the modes of a row of macroblocks. Gives false if the data ran out.
pub(super) struct ParseIntraModeRow<'a, 'data> {
    pub(super) br: &'a mut BitReader<'data>,
    pub(super) proba: &'a Proba,
    pub(super) context: &'a mut IntraContext,
    pub(super) mb_data: &'a mut [MbData],
}

impl ScalarWork for ParseIntraModeRow<'_, '_> {
    type Output = bool;

    #[inline(always)]
    fn run(self) -> bool {
        // A copy, so that it can stay in registers.
        let mut reader = *self.br;
        for (block, top) in self.mb_data.iter_mut().zip(&mut self.context.intra_t) {
            parse_intra_mode(
                &mut reader,
                self.context.segments,
                self.proba.skip_p,
                top,
                &mut self.context.intra_l,
                block,
            );
        }
        *self.br = reader;
        !reader.eof()
    }
}

/// The probabilities of a 4x4 mode, by the modes above and to the left. The encoder
/// has them from here too.
#[rustfmt::skip]
pub(crate) static BMODES_PROBA: [[[u8; 9]; 10]; 10] = [
    [
        [231, 120, 48, 89, 115, 113, 120, 152, 112],
        [152, 179, 64, 126, 170, 118, 46, 70, 95],
        [175, 69, 143, 80, 85, 82, 72, 155, 103],
        [56, 58, 10, 171, 218, 189, 17, 13, 152],
        [114, 26, 17, 163, 44, 195, 21, 10, 173],
        [121, 24, 80, 195, 26, 62, 44, 64, 85],
        [144, 71, 10, 38, 171, 213, 144, 34, 26],
        [170, 46, 55, 19, 136, 160, 33, 206, 71],
        [63, 20, 8, 114, 114, 208, 12, 9, 226],
        [81, 40, 11, 96, 182, 84, 29, 16, 36],
    ],
    [
        [134, 183, 89, 137, 98, 101, 106, 165, 148],
        [72, 187, 100, 130, 157, 111, 32, 75, 80],
        [66, 102, 167, 99, 74, 62, 40, 234, 128],
        [41, 53, 9, 178, 241, 141, 26, 8, 107],
        [74, 43, 26, 146, 73, 166, 49, 23, 157],
        [65, 38, 105, 160, 51, 52, 31, 115, 128],
        [104, 79, 12, 27, 217, 255, 87, 17, 7],
        [87, 68, 71, 44, 114, 51, 15, 186, 23],
        [47, 41, 14, 110, 182, 183, 21, 17, 194],
        [66, 45, 25, 102, 197, 189, 23, 18, 22],
    ],
    [
        [88, 88, 147, 150, 42, 46, 45, 196, 205],
        [43, 97, 183, 117, 85, 38, 35, 179, 61],
        [39, 53, 200, 87, 26, 21, 43, 232, 171],
        [56, 34, 51, 104, 114, 102, 29, 93, 77],
        [39, 28, 85, 171, 58, 165, 90, 98, 64],
        [34, 22, 116, 206, 23, 34, 43, 166, 73],
        [107, 54, 32, 26, 51, 1, 81, 43, 31],
        [68, 25, 106, 22, 64, 171, 36, 225, 114],
        [34, 19, 21, 102, 132, 188, 16, 76, 124],
        [62, 18, 78, 95, 85, 57, 50, 48, 51],
    ],
    [
        [193, 101, 35, 159, 215, 111, 89, 46, 111],
        [60, 148, 31, 172, 219, 228, 21, 18, 111],
        [112, 113, 77, 85, 179, 255, 38, 120, 114],
        [40, 42, 1, 196, 245, 209, 10, 25, 109],
        [88, 43, 29, 140, 166, 213, 37, 43, 154],
        [61, 63, 30, 155, 67, 45, 68, 1, 209],
        [100, 80, 8, 43, 154, 1, 51, 26, 71],
        [142, 78, 78, 16, 255, 128, 34, 197, 171],
        [41, 40, 5, 102, 211, 183, 4, 1, 221],
        [51, 50, 17, 168, 209, 192, 23, 25, 82],
    ],
    [
        [138, 31, 36, 171, 27, 166, 38, 44, 229],
        [67, 87, 58, 169, 82, 115, 26, 59, 179],
        [63, 59, 90, 180, 59, 166, 93, 73, 154],
        [40, 40, 21, 116, 143, 209, 34, 39, 175],
        [47, 15, 16, 183, 34, 223, 49, 45, 183],
        [46, 17, 33, 183, 6, 98, 15, 32, 183],
        [57, 46, 22, 24, 128, 1, 54, 17, 37],
        [65, 32, 73, 115, 28, 128, 23, 128, 205],
        [40, 3, 9, 115, 51, 192, 18, 6, 223],
        [87, 37, 9, 115, 59, 77, 64, 21, 47],
    ],
    [
        [104, 55, 44, 218, 9, 54, 53, 130, 226],
        [64, 90, 70, 205, 40, 41, 23, 26, 57],
        [54, 57, 112, 184, 5, 41, 38, 166, 213],
        [30, 34, 26, 133, 152, 116, 10, 32, 134],
        [39, 19, 53, 221, 26, 114, 32, 73, 255],
        [31, 9, 65, 234, 2, 15, 1, 118, 73],
        [75, 32, 12, 51, 192, 255, 160, 43, 51],
        [88, 31, 35, 67, 102, 85, 55, 186, 85],
        [56, 21, 23, 111, 59, 205, 45, 37, 192],
        [55, 38, 70, 124, 73, 102, 1, 34, 98],
    ],
    [
        [125, 98, 42, 88, 104, 85, 117, 175, 82],
        [95, 84, 53, 89, 128, 100, 113, 101, 45],
        [75, 79, 123, 47, 51, 128, 81, 171, 1],
        [57, 17, 5, 71, 102, 57, 53, 41, 49],
        [38, 33, 13, 121, 57, 73, 26, 1, 85],
        [41, 10, 67, 138, 77, 110, 90, 47, 114],
        [115, 21, 2, 10, 102, 255, 166, 23, 6],
        [101, 29, 16, 10, 85, 128, 101, 196, 26],
        [57, 18, 10, 102, 102, 213, 34, 20, 43],
        [117, 20, 15, 36, 163, 128, 68, 1, 26],
    ],
    [
        [102, 61, 71, 37, 34, 53, 31, 243, 192],
        [69, 60, 71, 38, 73, 119, 28, 222, 37],
        [68, 45, 128, 34, 1, 47, 11, 245, 171],
        [62, 17, 19, 70, 146, 85, 55, 62, 70],
        [37, 43, 37, 154, 100, 163, 85, 160, 1],
        [63, 9, 92, 136, 28, 64, 32, 201, 85],
        [75, 15, 9, 9, 64, 255, 184, 119, 16],
        [86, 6, 28, 5, 64, 255, 25, 248, 1],
        [56, 8, 17, 132, 137, 255, 55, 116, 128],
        [58, 15, 20, 82, 135, 57, 26, 121, 40],
    ],
    [
        [164, 50, 31, 137, 154, 133, 25, 35, 218],
        [51, 103, 44, 131, 131, 123, 31, 6, 158],
        [86, 40, 64, 135, 148, 224, 45, 183, 128],
        [22, 26, 17, 131, 240, 154, 14, 1, 209],
        [45, 16, 21, 91, 64, 222, 7, 1, 197],
        [56, 21, 39, 155, 60, 138, 23, 102, 213],
        [83, 12, 13, 54, 192, 255, 68, 47, 28],
        [85, 26, 85, 85, 128, 128, 32, 146, 171],
        [18, 11, 7, 63, 144, 171, 4, 4, 246],
        [35, 27, 10, 146, 174, 171, 12, 26, 128],
    ],
    [
        [190, 80, 35, 99, 180, 80, 126, 54, 45],
        [85, 126, 47, 87, 176, 51, 41, 20, 32],
        [101, 75, 128, 139, 118, 146, 116, 128, 85],
        [56, 41, 15, 176, 236, 85, 37, 9, 62],
        [71, 30, 17, 119, 118, 255, 17, 18, 138],
        [101, 38, 60, 138, 55, 70, 43, 26, 142],
        [146, 36, 19, 30, 171, 255, 97, 27, 20],
        [138, 45, 61, 62, 219, 1, 81, 188, 64],
        [32, 41, 20, 117, 151, 142, 20, 21, 163],
        [112, 19, 12, 61, 195, 128, 48, 4, 24],
    ],
];

#[cfg(test)]
mod tests {
    use super::*;

    /// The probabilities read one after the other, in the order of the format.
    fn read_one_by_one(br: &mut BitReader<'_>) -> [[BandProbas; 16 + 1]; 4] {
        let mut probas = COEFF_PROBS;
        for (probas, updates) in probas.iter_mut().zip(&COEFF_UPDATE_PROBS) {
            for (probas, updates) in probas.iter_mut().zip(updates) {
                for (probas, updates) in probas.iter_mut().zip(updates) {
                    for (proba, &update) in probas.iter_mut().zip(updates) {
                        if br.get_bit(update) {
                            *proba = br.get_proba();
                        }
                    }
                }
            }
        }
        probas.map(|by_band| {
            BANDS.map(|band| {
                let mut padded = [[0; 16]; 4];
                for (padded, probas) in padded.iter_mut().zip(&by_band[band]) {
                    padded[..11].copy_from_slice(probas);
                }
                padded
            })
        })
    }

    #[test]
    fn probabilities_are_read_in_order() {
        let mut x = 1_u32;
        // From data where hardly any changes to data where most do.
        for sparse in 0..64 {
            for len in [0, 1, 9, 40, 400, 3000] {
                let data: Vec<u8> = (0..len)
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 17;
                        x ^= x << 5;
                        let byte = (x >> 11) as u8;
                        if x >> 26 < sparse { 0 } else { byte }
                    })
                    .collect();
                let mut br = BitReader::new(&data);
                let mut expected = br;
                let proba = parse_proba(&mut br);
                assert_eq!(proba.bands, read_one_by_one(&mut expected));
                let skip_p = expected.get().then(|| expected.get_proba());
                assert_eq!(proba.skip_p, skip_p);
                assert_eq!(br.eof(), expected.eof());
                assert_eq!(br.get_value(31), expected.get_value(31));
            }
        }
    }
}
