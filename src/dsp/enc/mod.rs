// Ported from libwebp 1.6.0 (4fa2191): src/dsp/enc.c, src/dsp/dsp.h,
// src/dsp/quant.h, src/enc/vp8i_enc.h
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the global function pointers
// are the fields of one table that is filled once; pointers became slices; the
// ten predictions of a 4x4 block are tried in one call of a kernel; the
// quantisation of two blocks counts their levels.

//! Encoder kernels for lossy images: the forward and inverse transforms,
//! intra prediction, distortion metrics, quantisation and coefficient costs.
//! Ported from libwebp's `src/dsp/enc*.c`, `cost*.c` and `ssim*.c`.

use std::sync::OnceLock;

use crate::dsp::cpu::{self, features};

/// A kernel that needs instructions beyond the baseline, as a plain function.
#[allow(unused_macros)]
macro_rules! kernel {
    ($name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?) => {{
        fn entry($($arg: $ty),*) $(-> $ret)? {
            // SAFETY: `entry` is only reachable through the table of an
            // instruction set, and `dsp` hands that table out only after it
            // has found that the CPU has those instructions. All that a kernel
            // asks of its arguments is checked by the kernel.
            unsafe { $name($($arg),*) }
        }
        entry
    }};
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
pub(crate) mod cost;
mod cost_tables;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon_dotprod;
mod portable;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse2;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse41;
pub(crate) mod ssim;
#[cfg(test)]
pub(crate) mod tests;
mod trellis;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

pub(crate) use cost_tables::{ENTROPY_COST, LEVEL_FIXED_COSTS};
pub(crate) use trellis::{Trellis, TrellisCosts};

/// The stride of every work buffer of the encoder.
pub(crate) const BPS: usize = 32;

/// Offsets of the 16x16 luma predictions in the prediction buffer.
pub(crate) const I16DC16: usize = 0;
pub(crate) const I16TM16: usize = I16DC16 + 16;
pub(crate) const I16VE16: usize = 16 * BPS;
pub(crate) const I16HE16: usize = I16VE16 + 16;
/// Offsets of the 8x8 chroma predictions; V is 8 bytes to the right of U.
pub(crate) const C8DC8: usize = 2 * 16 * BPS;
pub(crate) const C8TM8: usize = C8DC8 + 16;
pub(crate) const C8VE8: usize = 2 * 16 * BPS + 8 * BPS;
pub(crate) const C8HE8: usize = C8VE8 + 16;
/// Offsets of the 4x4 luma predictions.
pub(crate) const I4DC4: usize = 3 * 16 * BPS;
pub(crate) const I4TM4: usize = I4DC4 + 4;
pub(crate) const I4VE4: usize = I4DC4 + 8;
pub(crate) const I4HE4: usize = I4DC4 + 12;
pub(crate) const I4RD4: usize = I4DC4 + 16;
pub(crate) const I4VR4: usize = I4DC4 + 20;
pub(crate) const I4LD4: usize = I4DC4 + 24;
pub(crate) const I4VL4: usize = I4DC4 + 28;
pub(crate) const I4HD4: usize = 3 * 16 * BPS + 4 * BPS;
pub(crate) const I4HU4: usize = I4HD4 + 4;
/// The number of 4x4 luma predictions.
pub(crate) const NUM_BMODES: usize = 10;
/// Where each two of them that are next to each other start, from the first one
/// on, in the order of the modes.
#[allow(
    clippy::eq_op,
    reason = "each entry is an offset from the first mode, the first one's too"
)]
const I4_PAIRS: [usize; NUM_BMODES / 2] = [
    I4DC4 - I4DC4,
    I4VE4 - I4DC4,
    I4RD4 - I4DC4,
    I4LD4 - I4DC4,
    I4HD4 - I4DC4,
];
/// The size of the prediction buffer.
pub(crate) const PRED_SIZE_ENC: usize = 32 * BPS + 16 * BPS + 8 * BPS;
/// The size of a buffer that holds one macroblock.
pub(crate) const YUV_SIZE_ENC: usize = BPS * 16;
/// Offsets of the planes in a macroblock buffer.
pub(crate) const Y_OFF_ENC: usize = 0;
pub(crate) const U_OFF_ENC: usize = 16;
pub(crate) const V_OFF_ENC: usize = 16 + 8;

/// Fixed-point precision of the reciprocal quantisers.
pub(crate) const QFIX: u32 = 17;
/// The largest coded level.
pub(crate) const MAX_LEVEL: i32 = 2047;
/// Levels above this one share their variable cost.
pub(crate) const MAX_VARIABLE_LEVEL: usize = 67;
/// The number of bins of a coefficient histogram, minus one.
pub(crate) const MAX_COEFF_THRESH: usize = 31;

pub(crate) const NUM_TYPES: usize = 4;
pub(crate) const NUM_BANDS: usize = 8;
pub(crate) const NUM_CTX: usize = 3;
pub(crate) const NUM_PROBAS: usize = 11;

/// Coefficient probabilities of one block type.
pub(crate) type ProbaArray = [[[u8; NUM_PROBAS]; NUM_CTX]; NUM_BANDS];
/// Level costs of one block type, by band, context and level. The last entry is for all the
/// levels from there on, and lacks what `cost::unshared_cost` gives.
pub(crate) type CostArray = [[[u16; MAX_VARIABLE_LEVEL + 1]; NUM_CTX]; NUM_BANDS];

/// Coefficient order.
pub(crate) const ZIGZAG: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// The probability band of each coefficient, with a sentinel.
pub(crate) const ENC_BANDS: [u8; 17] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0];

/// Offsets of the 4x4 blocks: 16 luma, then 4 U and 4 V relative to U.
#[rustfmt::skip]
pub(crate) const DSP_SCAN: [usize; 16 + 4 + 4] = [
    0, 4, 8, 12,
    4 * BPS, 4 + 4 * BPS, 8 + 4 * BPS, 12 + 4 * BPS,
    8 * BPS, 4 + 8 * BPS, 8 + 8 * BPS, 12 + 8 * BPS,
    12 * BPS, 4 + 12 * BPS, 8 + 12 * BPS, 12 + 12 * BPS,
    0, 4, 4 * BPS, 4 + 4 * BPS,
    8, 12, 8 + 4 * BPS, 12 + 4 * BPS,
];

/// The quantiser of one plane type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct Vp8Matrix {
    /// Quantiser steps.
    pub(crate) q: [u16; 16],
    /// Reciprocals, in `QFIX` fixed point.
    pub(crate) iq: [u16; 16],
    /// Rounding bias.
    pub(crate) bias: [u32; 16],
    /// Values up to this one quantise to zero.
    pub(crate) zthresh: [u32; 16],
    /// Frequency boosters for slight sharpening.
    pub(crate) sharpen: [u16; 16],
}

/// The coefficients or levels of a 4x4 block with each prediction.
pub(crate) type I4Coeffs = [[i16; 16]; NUM_BMODES];

/// What a 4x4 block becomes with each prediction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct I4Scores {
    /// The rows of the reconstructed block.
    pub(crate) samples: [[[u8; 4]; 4]; NUM_BMODES],
    /// Its squared errors.
    pub(crate) sse: [i32; NUM_BMODES],
    /// Its weighted spectral distortion, which is below 2^15 for any two blocks
    /// with the weights of the encoder.
    pub(crate) disto: [i32; NUM_BMODES],
}

/// How many levels besides the DC a 4x4 block may have to count as flat.
pub(crate) const FLATNESS_LIMIT_I4: u32 = 3;
/// What a mode that is not the simplest one costs more in a flat block.
pub(crate) const FLATNESS_PENALTY: i64 = 140; // roughly ~1bit per block
/// Distortion multiplier (equivalent of lambda).
pub(crate) const RD_DISTO_MULT: i64 = 256;
/// How much the guesses at the best mode of a 4x4 block add for each level to the
/// least that it may cost.
pub(crate) const I4_LEVEL_GUESS: i32 = 256;

/// What the scores of the modes of a 4x4 block are made of.
#[derive(Clone, Copy)]
pub(crate) struct I4Prices<'a> {
    pub(crate) mode_costs: &'a [u16; NUM_BMODES],
    /// The least that a number of levels costs.
    pub(crate) min_costs: &'a [u16; 17],
    /// Both are below 2^15.
    pub(crate) lambda: i32,
    pub(crate) tlambda: i32,
    /// A bit for each mode to look at.
    pub(crate) modes: u32,
}

/// What is known of the score of each mode before its levels are priced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct I4Bounds {
    /// For being flat.
    pub(crate) penalties: [i32; NUM_BMODES],
    /// The least that the levels cost.
    pub(crate) min_rates: [i32; NUM_BMODES],
    /// The spectral distortion, with its weight.
    pub(crate) spectral: [i32; NUM_BMODES],
    /// The lowest score with these.
    pub(crate) least: [i32; NUM_BMODES],
}

/// Summary of a coefficient histogram.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Vp8Histogram {
    pub(crate) max_value: i32,
    pub(crate) last_non_zero: i32,
}

/// The coefficients of one block and the tables that price them.
#[derive(Clone, Copy)]
pub(crate) struct Vp8Residual<'a> {
    pub(crate) first: usize,
    /// The index of the last non-zero coefficient, or -1.
    pub(crate) last: i32,
    pub(crate) coeffs: &'a [i16; 16],
    // Nothing outside the tests reads it.
    #[allow(dead_code)]
    pub(crate) coeff_type: usize,
    pub(crate) prob: &'a ProbaArray,
    pub(crate) costs: &'a CostArray,
}

/// `(ref, in, dst, do_two)`: adds the inverse transform of `in` to `ref`.
pub(crate) type ITransformFn = fn(&[u8], &[i16], &mut [u8], bool);
/// `(src, ref, out)`: transforms the difference of two blocks.
pub(crate) type FTransformFn = fn(&[u8], &[u8], &mut [i16]);
/// `(in, out)`: the Walsh-Hadamard transform of the sixteen DC values of `in`.
pub(crate) type FTransformWhtFn = fn(&[i16; 256], &mut [i16; 16]);
/// `(dst, left, top)`: writes all predictions of a block. `left[0]` is the
/// top-left sample; for chroma, V's top-left sample is `left[16]`.
pub(crate) type IntraPredsFn = fn(&mut [u8], Option<&[u8]>, Option<&[u8]>);
/// `(dst, edge)`: `edge` holds the 4 left samples from the bottom up, the
/// top-left one, 8 top samples and at least 3 bytes that are not used.
pub(crate) type Intra4PredsFn = fn(&mut [u8], &[u8]);
/// Sum of squared errors.
pub(crate) type MetricFn = fn(&[u8], &[u8]) -> i32;
/// Weighted spectral distortion.
pub(crate) type WMetricFn = fn(&[u8], &[u8], &[u16; 16]) -> i32;
/// Sums of the four 4x4 blocks of a 16x4 area.
pub(crate) type MeanMetricFn = fn(&[u8], &mut [u32; 4]);
/// Quantises `in` into `out` and leaves the dequantised values in `in`.
pub(crate) type QuantizeBlockFn = fn(&mut [i16; 16], &mut [i16; 16], &Vp8Matrix) -> bool;
/// The same for two blocks; returns the numbers of levels that are not zero.
pub(crate) type Quantize2BlocksFn = fn(&mut [i16; 32], &mut [i16; 32], &Vp8Matrix) -> [u8; 2];
/// Quantises `in` into `out` with a trellis search and leaves the dequantised
/// values in `in`; returns the number of levels that are not zero.
pub(crate) type TrellisQuantizeBlockFn = fn(&mut [i16; 16], &mut [i16; 16], &Trellis) -> u32;
/// `(src, preds, out)`: transforms the difference of a block and each of its
/// predictions, which start at `I4DC4`.
pub(crate) type TransformModesFn = fn(&[u8], &[u8], &mut I4Coeffs);
/// Quantises like `QuantizeBlockFn`; returns the numbers of levels that are not
/// zero.
pub(crate) type QuantizeModesFn = fn(&mut I4Coeffs, &mut I4Coeffs, &Vp8Matrix) -> [u8; NUM_BMODES];
/// `(src, preds, coeffs, weights, out)`: adds the inverse transforms to the
/// predictions and measures the results. Without weights there is no spectral
/// distortion, and it is 0.
pub(crate) type ScoreModesFn = fn(&[u8], &[u8], &I4Coeffs, Option<&[u16; 16]>, &mut I4Scores);
/// `(nonzero, levels, scores, prices, out)`: bounds the scores of the modes, given
/// their numbers of levels; returns the mode that seems the best one.
pub(crate) type BoundModesFn =
    fn(&[u8; NUM_BMODES], &I4Coeffs, &I4Scores, &I4Prices, &mut I4Bounds) -> usize;
/// `(src, preds)`: the squared errors of the predictions.
pub(crate) type SseModesFn = fn(&[u8], &[u8]) -> [i32; NUM_BMODES];
/// `(ref, pred, start_block, end_block)`.
pub(crate) type CHistoFn = fn(&[u8], &[u8], usize, usize) -> Vp8Histogram;
/// `(ctx0, residual)`: the cost of a block's coefficients.
pub(crate) type ResidualCostFn = fn(usize, &Vp8Residual) -> i32;
/// The index of the last non-zero coefficient, or -1.
pub(crate) type LastNonZeroFn = fn(&[i16; 16]) -> i32;
/// `(src1, stride1, src2, stride2)`: SSIM of the 7x7 windows.
pub(crate) type SsimGetFn = fn(&[u8], usize, &[u8], usize) -> f64;
/// Sum of squared errors of two rows.
pub(crate) type AccumulateSseFn = fn(&[u8], &[u8]) -> u32;

/// The kernels of the lossy encoder.
#[derive(Clone, Copy)]
pub(crate) struct EncDsp {
    pub(crate) itransform: ITransformFn,
    pub(crate) ftransform: FTransformFn,
    pub(crate) ftransform2: FTransformFn,
    pub(crate) ftransform_wht: FTransformWhtFn,
    pub(crate) pred_luma4: Intra4PredsFn,
    pub(crate) pred_luma16: IntraPredsFn,
    pub(crate) pred_chroma8: IntraPredsFn,
    pub(crate) sse16x16: MetricFn,
    pub(crate) sse16x8: MetricFn,
    // Nothing outside the tests reads it.
    #[allow(dead_code)]
    pub(crate) sse8x8: MetricFn,
    pub(crate) sse4x4: MetricFn,
    pub(crate) tdisto4x4: WMetricFn,
    pub(crate) tdisto16x16: WMetricFn,
    pub(crate) mean16x4: MeanMetricFn,
    pub(crate) quantize_block: QuantizeBlockFn,
    pub(crate) quantize2_blocks: Quantize2BlocksFn,
    /// For the second-order luma block, whose `sharpen` must be zero.
    pub(crate) quantize_block_wht: QuantizeBlockFn,
    pub(crate) trellis_quantize_block: TrellisQuantizeBlockFn,
    pub(crate) transform_modes: TransformModesFn,
    pub(crate) quantize_modes: QuantizeModesFn,
    pub(crate) score_modes: ScoreModesFn,
    pub(crate) bound_modes: BoundModesFn,
    pub(crate) sse_modes: SseModesFn,
    pub(crate) collect_histogram: CHistoFn,
    pub(crate) get_residual_cost: ResidualCostFn,
    pub(crate) last_non_zero: LastNonZeroFn,
    // Nothing outside the tests reads it.
    #[allow(dead_code)]
    pub(crate) ssim_get: SsimGetFn,
    // Nothing outside the tests reads it.
    #[allow(dead_code)]
    pub(crate) accumulate_sse: AccumulateSseFn,
}

/// The kernels written in portable Rust.
pub(crate) const PORTABLE: EncDsp = if cpu::VECTORS {
    PORTABLE_LANES
} else {
    PORTABLE_BLOCKS
};

/// Those for targets with vectors.
const PORTABLE_LANES: EncDsp = EncDsp {
    tdisto16x16: portable::lanes::disto16x16,
    transform_modes: portable::lanes::transform_modes,
    score_modes: portable::lanes::score_modes,
    collect_histogram: portable::lanes::collect_histogram,
    ..PORTABLE_BLOCKS
};

/// Those for targets without.
const PORTABLE_BLOCKS: EncDsp = EncDsp {
    itransform: portable::itransform,
    ftransform: portable::ftransform,
    ftransform2: portable::ftransform2,
    ftransform_wht: portable::ftransform_wht,
    pred_luma4: portable::intra4_preds,
    pred_luma16: portable::intra16_preds,
    pred_chroma8: portable::intra_chroma_preds,
    sse16x16: portable::sse16x16,
    sse16x8: portable::sse16x8,
    sse8x8: portable::sse8x8,
    sse4x4: portable::sse4x4,
    tdisto4x4: portable::disto4x4,
    tdisto16x16: portable::disto16x16,
    mean16x4: portable::mean16x4,
    quantize_block: portable::quantize_block,
    quantize2_blocks: portable::quantize2_blocks,
    quantize_block_wht: portable::quantize_block,
    trellis_quantize_block: trellis::trellis_quantize_block,
    transform_modes: portable::transform_modes,
    quantize_modes: portable::quantize_modes,
    score_modes: portable::score_modes,
    bound_modes: portable::bound_modes,
    sse_modes: portable::sse_modes,
    collect_histogram: portable::collect_histogram,
    get_residual_cost: cost::get_residual_cost,
    last_non_zero: cost::last_non_zero,
    ssim_get: ssim::ssim_get,
    accumulate_sse: ssim::accumulate_sse,
};

/// The kernels to use on this CPU.
pub(crate) fn dsp() -> &'static EncDsp {
    static TABLE: OnceLock<EncDsp> = OnceLock::new();
    TABLE.get_or_init(|| {
        let features = features();
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if features.dotprod {
            return neon_dotprod::TABLE;
        }
        #[cfg(target_arch = "aarch64")]
        if features.neon {
            return neon::TABLE;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if features.avx2 {
            return avx2::TABLE;
        } else if features.sse41 {
            return sse41::TABLE;
        } else if features.sse2 {
            return sse2::TABLE;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if features.simd128 {
            return wasm::TABLE;
        }
        let _ = features;
        PORTABLE
    })
}

/// The bins of the coefficients of blocks, a byte each.
///
/// Of a histogram, only the largest count and the last bin that is not empty are
/// used. Most coefficients are in the first bins. A kernel therefore counts one bin
/// after the other, until fewer coefficients are left than the largest count.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) struct Bins {
    bins: [[u8; 16]; DSP_SCAN.len()],
    len: usize,
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
impl Bins {
    /// What the bytes after the blocks are, which is no bin.
    const NONE: u8 = 0xff;

    #[inline(always)]
    pub(crate) fn new() -> Self {
        Bins {
            bins: [[Self::NONE; 16]; DSP_SCAN.len()],
            len: 0,
        }
    }

    /// The memory for the bins of the next block.
    #[inline(always)]
    pub(crate) fn next(&mut self) -> &mut [u8; 16] {
        let bins = &mut self.bins[self.len];
        self.len += 1;
        bins
    }

    /// The bins of all blocks.
    #[inline(always)]
    pub(crate) fn blocks(&self) -> &[[u8; 16]] {
        &self.bins[..self.len]
    }

    /// The same, `N` blocks at a time. There may be some without bins at the end.
    #[inline(always)]
    pub(crate) fn groups<const N: usize>(&self) -> &[[[u8; 16]; N]] {
        const { assert!(DSP_SCAN.len().is_multiple_of(N)) };
        &self.bins.as_chunks().0[..self.len.div_ceil(N)]
    }

    /// Finds the largest count with `count`, which counts a bin.
    #[inline(always)]
    pub(crate) fn histogram(&self, last_bin: u8, count: impl Fn(u8) -> i32) -> Vp8Histogram {
        if self.len == 0 {
            return set_histogram_data(&[0; MAX_COEFF_THRESH + 1]);
        }
        let mut max_value = 0;
        let mut left = 16 * self.len as i32;
        for bin in 0..=last_bin {
            let value = count(bin);
            max_value = max_value.max(value);
            left -= value;
            if left <= max_value {
                break;
            }
        }
        Vp8Histogram {
            max_value,
            last_non_zero: last_bin.into(),
        }
    }
}

/// Summarises the distribution of the coefficients.
pub(crate) fn set_histogram_data(distribution: &[i32; MAX_COEFF_THRESH + 1]) -> Vp8Histogram {
    let mut max_value = 0;
    for &value in distribution {
        max_value = max_value.max(value);
    }
    Vp8Histogram {
        max_value,
        last_non_zero: match distribution.iter().rposition(|&value| value > 0) {
            Some(last) => last as i32,
            None => 1,
        },
    }
}

/// `(n * iQ + B) >> QFIX`, in 32 bits.
#[inline(always)]
pub(crate) fn quantdiv(n: u32, iq: u32, b: u32) -> i32 {
    (n.wrapping_mul(iq).wrapping_add(b) >> QFIX) as i32
}

/// Copies a 16x8 block between buffers of stride `BPS`.
#[inline]
pub(crate) fn copy16x8(src: &[u8], dst: &mut [u8]) {
    copy(src, dst, 16, 8);
}

/// Copies a block between buffers of stride `BPS`.
#[inline(always)]
pub(crate) fn copy(src: &[u8], dst: &mut [u8], w: usize, h: usize) {
    for y in 0..h {
        dst[y * BPS..][..w].copy_from_slice(&src[y * BPS..][..w]);
    }
}
