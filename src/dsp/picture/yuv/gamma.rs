// Ported from libwebp 1.6.0 (4fa2191): src/enc/picture_csp_enc.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the tables are also kept in
// a form for vector lookups.

//! Gamma correction of chroma, which makes up for the resolution it loses to
//! subsampling: four pixels are averaged in linear light.

use std::sync::LazyLock;

const GAMMA: f64 = 0.80;
/// Fixed-point precision of linear values.
const GAMMA_FIX: u32 = 12;
/// Fractional bits of a table position.
pub(super) const GAMMA_TAB_FIX: u32 = 7;
pub(super) const GAMMA_TAB_SIZE: usize = 1 << (GAMMA_FIX - GAMMA_TAB_FIX);
const GAMMA_SCALE: f64 = ((1 << GAMMA_FIX) - 1) as f64;
const GAMMA_TAB_SCALE: u32 = 1 << GAMMA_TAB_FIX;

/// The tables between 8-bit values and linear ones.
pub(crate) struct GammaTables {
    linear_to_gamma: [u32; GAMMA_TAB_SIZE + 1],
    pub(super) gamma_to_linear: [u16; 256],
    /// What `gamma_to_linear` has over [`linear_base`].
    pub(super) linear_excess: [u8; 256],
    /// `linear_to_gamma` without its last value.
    pub(super) gamma_start: [u8; GAMMA_TAB_SIZE],
    /// The difference of each two neighbours in `linear_to_gamma`.
    pub(super) gamma_step: [u8; GAMMA_TAB_SIZE],
}

static TABLES: LazyLock<GammaTables> = LazyLock::new(|| {
    let scale = f64::from(GAMMA_TAB_SCALE) / GAMMA_SCALE;
    let norm = 1. / 255.;
    let linear_to_gamma: [u32; GAMMA_TAB_SIZE + 1] =
        std::array::from_fn(|v| (255. * (scale * v as f64).powf(1. / GAMMA) + 0.5) as u32);
    let gamma_to_linear: [u16; 256] =
        std::array::from_fn(|v| ((norm * v as f64).powf(GAMMA) * GAMMA_SCALE + 0.5) as u16);
    GammaTables {
        linear_excess: std::array::from_fn(|v| (gamma_to_linear[v] - linear_base(v as u8)) as u8),
        gamma_start: std::array::from_fn(|v| linear_to_gamma[v] as u8),
        gamma_step: std::array::from_fn(|v| (linear_to_gamma[v + 1] - linear_to_gamma[v]) as u8),
        linear_to_gamma,
        gamma_to_linear,
    }
});

/// A value a little below the linear one, simple enough to compute. The rest
/// fits 8 bits, which is what one vector lookup gives.
fn linear_base(v: u8) -> u16 {
    16 * u16::from(v) + 2 * u16::from(v.min(!v))
}

impl GammaTables {
    pub(crate) fn get() -> &'static GammaTables {
        &TABLES
    }

    #[inline]
    fn to_linear(&self, v: u8) -> u32 {
        self.gamma_to_linear[usize::from(v)].into()
    }

    /// Converts the sum of four linear values to the sum of four 8-bit ones,
    /// which is what the chroma kernels take.
    #[inline]
    #[allow(
        clippy::wrong_self_convention,
        reason = "the counterpart of `to_linear`: the value is linear, `self` holds the tables"
    )]
    pub(super) fn from_linear(&self, v: u32) -> u16 {
        // The remainder changes nothing, as the sum is at most 4 * 4095, but the
        // compiler does not know that.
        let position = (v >> (GAMMA_TAB_FIX + 2)) as usize % GAMMA_TAB_SIZE;
        let x = v & ((GAMMA_TAB_SCALE << 2) - 1);
        let v0 = self.linear_to_gamma[position];
        let v1 = self.linear_to_gamma[position + 1];
        let y = v1 * x + v0 * ((GAMMA_TAB_SCALE << 2) - x);
        ((y + (GAMMA_TAB_SCALE >> 1)) >> GAMMA_TAB_FIX) as u16
    }

    /// The sum of the linear values of a block, at most 4 * 4095.
    #[inline]
    pub(super) fn linear_sum_4(&self, block: [u8; 4]) -> u16 {
        let [a, b, c, d] = block.map(|v| self.gamma_to_linear[usize::from(v)]);
        a + b + c + d
    }

    /// The gamma-corrected sum of a 2x2 block of one channel.
    #[inline]
    pub(crate) fn sum_4(&self, block: [u8; 4]) -> u16 {
        self.from_linear(self.linear_sum_4(block).into())
    }

    /// The same with each value weighted by its alpha. `total_a` is the sum
    /// of the four, and not zero.
    #[inline]
    pub(crate) fn sum_4_weighted(&self, block: [u8; 4], alpha: [u8; 4], total_a: u32) -> u16 {
        let mut sum = 0;
        for (v, a) in block.into_iter().zip(alpha) {
            sum += u32::from(a) * self.to_linear(v);
        }
        // The result is four times the average, so the shift is two less.
        self.from_linear((sum * INV_ALPHA[total_a as usize]) >> (ALPHA_FIX - 2))
    }
}

/// Fixed-point precision of [`INV_ALPHA`]. With the sums that are divided by
/// alpha, this just fits 32 bits.
pub(super) const ALPHA_FIX: u32 = 19;

/// `(1 << ALPHA_FIX) / alpha` for a sum of four alpha values.
static INV_ALPHA: [u32; 4 * 0xFF + 1] = {
    let mut table = [0; 4 * 0xFF + 1];
    let mut alpha = 1;
    while alpha < table.len() {
        table[alpha] = (1 << ALPHA_FIX) / alpha as u32;
        alpha += 1;
    }
    table
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_tables_hold_the_values_of_the_others() {
        let tables = GammaTables::get();
        for v in 0..=255 {
            let i = usize::from(v);
            let linear = linear_base(v) + u16::from(tables.linear_excess[i]);
            assert_eq!(linear, tables.gamma_to_linear[i], "{v}");
        }
        for i in 0..GAMMA_TAB_SIZE {
            let start = u32::from(tables.gamma_start[i]);
            assert_eq!(start, tables.linear_to_gamma[i], "{i}");
            let next = start + u32::from(tables.gamma_step[i]);
            assert_eq!(next, tables.linear_to_gamma[i + 1], "{i}");
        }
    }
}
