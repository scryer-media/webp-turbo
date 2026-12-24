// Ported from libwebp 1.6.0 (4fa2191): src/dsp/ssim.c
//
// Copyright 2017 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; pointers became slices.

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
