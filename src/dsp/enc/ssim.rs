// Ported from libwebp 1.6.0 (4fa2191): src/dsp/ssim.c
//
// Copyright 2017 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; pointers became slices; the sums over
// the windows of a whole block are computed together.

//! Structural similarity and squared errors, for picking the loop filter.

/// Half the size of the window, minus one half.
pub(crate) const SSIM_KERNEL: usize = 3;

// hat-shaped filter. Sum of coefficients is equal to 16.
const WEIGHT: [u32; 2 * SSIM_KERNEL + 1] = [1, 2, 3, 4, 3, 2, 1];
const WEIGHT_SUM: u32 = 16 * 16; // sum{WEIGHT}^2

/// Weighted sums over a window.
#[derive(Clone, Copy, Default)]
pub(super) struct DistoStats {
    pub(super) w: u32,
    pub(super) xm: u32,
    pub(super) ym: u32,
    pub(super) xxm: u32,
    pub(super) xym: u32,
    pub(super) yym: u32,
}

fn ssim_calculation(stats: &DistoStats, n: u32) -> f64 {
    let w2 = n * n;
    let c1 = 20 * w2;
    let c2 = 60 * w2;
    let c3 = 8 * 8 * w2; // 'dark' limit ~= 6
    let xmxm = u64::from(stats.xm) * u64::from(stats.xm);
    let ymym = u64::from(stats.ym) * u64::from(stats.ym);
    if xmxm + ymym >= u64::from(c3) {
        let xmym = i64::from(stats.xm) * i64::from(stats.ym);
        let sxy = i64::from(stats.xym) * i64::from(n) - xmym; // can be negative
        let sxx = u64::from(stats.xxm) * u64::from(n) - xmxm;
        let syy = u64::from(stats.yym) * u64::from(n) - ymym;
        // we descale by 8 to prevent overflow during the fnum/fden multiply.
        let num_s = (2 * (sxy.max(0) as u64) + u64::from(c2)) >> 8;
        let den_s = (sxx + syy + u64::from(c2)) >> 8;
        let fnum = (2 * xmym as u64 + u64::from(c1)) * num_s;
        let fden = (xmxm + ymym + u64::from(c1)) * den_s;
        return fnum as f64 / fden as f64;
    }
    1. // area is too dark to contribute meaningfully
}

pub(super) fn ssim_from_stats(stats: &DistoStats) -> f64 {
    ssim_calculation(stats, WEIGHT_SUM)
}

/// SSIM of the window centred on `(xo, yo)`, clipped to a `w` by `h` picture.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ssim_get_clipped(
    src1: &[u8],
    stride1: usize,
    src2: &[u8],
    stride2: usize,
    xo: usize,
    yo: usize,
    w: usize,
    h: usize,
) -> f64 {
    let mut stats = DistoStats::default();
    let ymin = yo.saturating_sub(SSIM_KERNEL);
    let ymax = (yo + SSIM_KERNEL).min(h - 1);
    let xmin = xo.saturating_sub(SSIM_KERNEL);
    let xmax = (xo + SSIM_KERNEL).min(w - 1);
    for y in ymin..=ymax {
        for x in xmin..=xmax {
            let w = WEIGHT[SSIM_KERNEL + x - xo] * WEIGHT[SSIM_KERNEL + y - yo];
            let s1 = u32::from(src1[x + y * stride1]);
            let s2 = u32::from(src2[x + y * stride2]);
            stats.w += w;
            stats.xm += w * s1;
            stats.ym += w * s2;
            stats.xxm += w * s1 * s1;
            stats.xym += w * s1 * s2;
            stats.yym += w * s2 * s2;
        }
    }
    ssim_calculation(&stats, stats.w)
}

/// SSIM of the full windows at the start of `src1` and `src2`.
pub(super) fn ssim_get(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> f64 {
    let mut stats = DistoStats::default();
    for y in 0..=2 * SSIM_KERNEL {
        for x in 0..=2 * SSIM_KERNEL {
            let w = WEIGHT[x] * WEIGHT[y];
            let s1 = u32::from(src1[x + y * stride1]);
            let s2 = u32::from(src2[x + y * stride2]);
            stats.xm += w * s1;
            stats.ym += w * s2;
            stats.xxm += w * s1 * s1;
            stats.xym += w * s1 * s2;
            stats.yym += w * s2 * s2;
        }
    }
    ssim_from_stats(&stats)
}

/// The sums over the windows of a block, `H` in a row and `V` rows. `samples` starts
/// [`SSIM_KERNEL`] samples above and to the left of the first centre.
#[inline(always)]
fn window_sums<const C: usize, const R: usize, const H: usize, const V: usize>(
    samples: &[[u32; C]; R],
) -> [[u32; H]; V] {
    let mut sums = [[0; H]; V];
    for (sums, rows) in sums.iter_mut().zip(samples.windows(WEIGHT.len())) {
        let mut column_sums = [0; C];
        for (x, sum) in column_sums.iter_mut().enumerate() {
            let row = |y: usize| rows[y][x];
            *sum = row(0) + row(6) + 2 * (row(1) + row(5)) + 3 * (row(2) + row(4)) + 4 * row(3);
        }
        let [c0, c1, c2, c3, c4, c5, c6] =
            std::array::from_fn(|n| column_sums[n..].first_chunk::<H>().unwrap_or(&[0; H]));
        for (x, sum) in sums.iter_mut().enumerate() {
            *sum = c0[x] + c6[x] + 2 * (c1[x] + c5[x]) + 3 * (c2[x] + c4[x]) + 4 * c3[x];
        }
    }
    sums
}

/// A block that others are compared with, and its sums. The windows are clipped to the
/// block: around its samples are zeros, `PAD` in every direction. There are `H` windows
/// in a row, of which the last ones can be beyond the block, and `V` rows of them.
pub(crate) struct SsimBlock<
    const SIZE: usize,
    const PAD: usize,
    const C: usize,
    const R: usize,
    const H: usize,
    const V: usize,
> {
    samples: [[u32; C]; R],
    /// The weights of the samples in a window.
    weights: [[u32; H]; V],
    sums: [[u32; H]; V],
    /// `xxm * w - xm * xm`
    variances: [[u32; H]; V],
}

/// The luma of a macroblock, with the 10x10 windows that are within it.
pub(crate) type SsimLuma = SsimBlock<16, 0, 20, 16, 12, 10>;
/// One chroma plane of a macroblock, with the windows centred on all samples but the
/// outer ones.
pub(crate) type SsimChroma = SsimBlock<8, 2, 16, 12, 8, 6>;

impl<
    const SIZE: usize,
    const PAD: usize,
    const C: usize,
    const R: usize,
    const H: usize,
    const V: usize,
> SsimBlock<SIZE, PAD, C, R, H, V>
{
    fn load(block: &[u8], stride: usize) -> [[u32; C]; R] {
        let mut samples = [[0; C]; R];
        for (to, from) in samples[PAD..]
            .iter_mut()
            .zip(block.chunks(stride).take(SIZE))
        {
            for (to, &from) in to[PAD..].iter_mut().zip(&from[..SIZE]) {
                *to = from.into();
            }
        }
        samples
    }

    fn products(a: &[[u32; C]; R], b: &[[u32; C]; R]) -> [[u32; C]; R] {
        let mut products = [[0; C]; R];
        for (products, (a, b)) in products.iter_mut().zip(a.iter().zip(b)) {
            for (product, (a, b)) in products.iter_mut().zip(a.iter().zip(b)) {
                *product = a * b;
            }
        }
        products
    }

    /// All terms fit in 32 bits: a sum is at most `w * 255`, where `w` is at most 256,
    /// and a variance at most a quarter of the square of that.
    fn variances(
        samples: &[[u32; C]; R],
        sums: &[[u32; H]; V],
        weights: &[[u32; H]; V],
    ) -> [[u32; H]; V] {
        let mut variances = window_sums(&Self::products(samples, samples));
        for (variances, (sums, weights)) in variances.iter_mut().zip(sums.iter().zip(weights)) {
            for (variance, (sum, weight)) in variances.iter_mut().zip(sums.iter().zip(weights)) {
                *variance = *variance * weight - sum * sum;
            }
        }
        variances
    }

    pub(crate) fn new(block: &[u8], stride: usize) -> Self {
        let samples = Self::load(block, stride);
        let weights = window_sums(&Self::load(&[1; 256], SIZE));
        let sums = window_sums(&samples);
        Self {
            variances: Self::variances(&samples, &sums, &weights),
            samples,
            weights,
            sums,
        }
    }

    /// The SSIM of every window, the same as that of [`ssim_get_clipped`].
    pub(crate) fn ssim(&self, block: &[u8], stride: usize) -> [[f64; H]; V] {
        let samples = Self::load(block, stride);
        let sums = window_sums(&samples);
        let variances = Self::variances(&samples, &sums, &self.weights);
        let products: [[_; H]; V] = window_sums(&Self::products(&self.samples, &samples));
        let mut ssim = [[0.; H]; V];
        for y in 0..V {
            let (weights, products) = (&self.weights[y], &products[y]);
            let (xm, ym) = (&self.sums[y], &sums[y]);
            let (sxx, syy) = (&self.variances[y], &variances[y]);
            for (x, ssim) in ssim[y].iter_mut().enumerate() {
                let w2 = weights[x] * weights[x];
                let xmym = xm[x] * ym[x];
                // can be negative
                let sxy = (products[x] * weights[x]).saturating_sub(xmym);
                // we descale by 8 to prevent overflow during the fnum/fden multiply.
                let num_s = (sxy + 30 * w2) >> 7;
                let den_s = (sxx[x] + syy[x] + 60 * w2) >> 8;
                // The factors are exact, so that each product is rounded once, like the
                // conversion of the product of two integers.
                let squares = f64::from(xm[x] * xm[x]) + f64::from(ym[x] * ym[x]);
                let fnum = 2. * f64::from(xmym + 10 * w2) * f64::from(num_s);
                let fden = (squares + f64::from(20 * w2)) * f64::from(den_s);
                // Other areas are too dark to contribute meaningfully.
                *ssim = if squares >= f64::from(64 * w2) {
                    fnum / fden
                } else {
                    1.
                };
            }
        }
        ssim
    }
}

pub(super) fn accumulate_sse(src1: &[u8], src2: &[u8]) -> u32 {
    debug_assert!(src1.len() <= 65535); // so that the sum fits
    src1.iter()
        .zip(src2)
        .map(|(&a, &b)| {
            let diff = i32::from(a) - i32::from(b);
            (diff * diff) as u32
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::enc::tests::Rng;

    #[test]
    fn portable_ssim_of_a_block_is_that_of_its_windows() {
        let mut rng = Rng::new(5);
        for round in 0..if cfg!(miri) { 8 } else { 400 } {
            // Noise of all strengths around a level, and extreme values.
            let (level, range) = (rng.below(256), 1 + rng.below(1 << (round % 9)));
            let mut block = || -> Vec<u8> {
                let noise = |_| match round % 10 {
                    9 => 255 * (rng.below(2) as u8),
                    _ => (level + rng.below(range)).min(255) as u8,
                };
                (0..16 * 32).map(noise).collect()
            };
            let (a, b) = (block(), block());
            let b = if round % 4 == 0 { a.clone() } else { b };
            let luma = SsimLuma::new(&a, 32).ssim(&b, 32);
            for (y, row) in luma.iter().enumerate() {
                for (x, ssim) in row[..10].iter().enumerate() {
                    let expected = ssim_get_clipped(&a, 32, &b, 32, x + 3, y + 3, 16, 16);
                    assert_eq!(ssim.to_bits(), expected.to_bits(), "{round}: {x} {y}");
                }
            }
            let chroma = SsimChroma::new(&a, 32).ssim(&b, 32);
            for (y, row) in chroma.iter().enumerate() {
                for (x, ssim) in row[..6].iter().enumerate() {
                    let expected = ssim_get_clipped(&a, 32, &b, 32, x + 1, y + 1, 8, 8);
                    assert_eq!(ssim.to_bits(), expected.to_bits(), "{round}: {x} {y}");
                }
            }
        }
    }
}
