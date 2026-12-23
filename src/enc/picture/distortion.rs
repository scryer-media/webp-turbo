// Ported from libwebp 1.6.0 (4fa2191): src/enc/picture_psnr_enc.c,
// src/dsp/ssim.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the
// sums that are whole numbers are kept in integers.

//! How far one picture is from another.

use super::alloc::{plane_fits, zeroed};
use crate::{
    dsp::picture::argb_as_bytes,
    enc::{EncodeError, Picture},
};

/// What to measure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Metric {
    /// Peak signal-to-noise ratio.
    Psnr,
    /// Structural similarity.
    Ssim,
    /// The error against the best match near each pixel of the reference.
    /// This is not symmetrical.
    Lsim,
}

/// The distortion of a picture in dB, 99 when there is none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Distortion {
    /// Blue, green, red and alpha.
    pub(crate) bgra: [f32; 4],
    /// All of them together.
    pub(crate) all: f32,
}

/// A plane with no padding between its rows.
#[derive(Clone, Copy)]
struct Plane<'a> {
    samples: &'a [u8],
    width: usize,
    height: usize,
}

impl<'a> Plane<'a> {
    fn row(&self, y: usize) -> &'a [u8] {
        &self.samples[y * self.width..][..self.width]
    }
}

fn accumulate_sse(src: Plane<'_>, reference: Plane<'_>) -> f64 {
    let pairs = src.samples.iter().zip(reference.samples);
    let sum: u64 = pairs.map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2)).sum();
    sum as f64
}

/// How far to search for a match. This should not be too large.
const LSIM_RADIUS: usize = 2;

fn accumulate_lsim(src: Plane<'_>, reference: Plane<'_>) -> f64 {
    let (width, height) = (src.width, src.height);
    let mut total: u64 = 0;
    for y in 0..height {
        let rows = y.saturating_sub(LSIM_RADIUS)..(y + LSIM_RADIUS + 1).min(height);
        for (x, &value) in reference.row(y).iter().enumerate() {
            let columns = x.saturating_sub(LSIM_RADIUS)..(x + LSIM_RADIUS + 1).min(width);
            let mut best = u8::MAX;
            for row in rows.clone() {
                for &candidate in &src.row(row)[columns.clone()] {
                    best = best.min(candidate.abs_diff(value));
                }
            }
            total += u64::from(best).pow(2);
        }
    }
    total as f64
}

// LANE-SEAM: duplicates src/dsp/enc (the kernels of src/dsp/ssim.c).

/// Half the size of the window, without its centre.
const SSIM_KERNEL: usize = 3;

/// A hat-shaped filter. Its sum is 16.
const SSIM_WEIGHT: [u32; 2 * SSIM_KERNEL + 1] = [1, 2, 3, 4, 3, 2, 1];

/// `VP8DistoStats`: weighted sums over a window.
#[derive(Default)]
struct DistoStats {
    w: u32,
    xm: u32,
    ym: u32,
    xxm: u32,
    xym: u32,
    yym: u32,
}

impl DistoStats {
    /// `SSIMCalculation`.
    fn ssim(&self) -> f64 {
        let n = u64::from(self.w);
        let w2 = n * n;
        let c1 = 20 * w2;
        let c2 = 60 * w2;
        let c3 = 8 * 8 * w2; // The dark limit is about 6.
        let (xm, ym) = (u64::from(self.xm), u64::from(self.ym));
        let xmxm = xm * xm;
        let ymym = ym * ym;
        if xmxm + ymym < c3 {
            return 1.; // The area is too dark to contribute meaningfully.
        }
        let xmym = xm * ym;
        let sxy = (u64::from(self.xym) * n).saturating_sub(xmym); // Can be negative.
        let sxx = u64::from(self.xxm) * n - xmxm;
        let syy = u64::from(self.yym) * n - ymym;
        // These are divided by 256 so that the products do not overflow.
        let num_s = (2 * sxy + c2) >> 8;
        let den_s = (sxx + syy + c2) >> 8;
        let fnum = (2 * xmym + c1) * num_s;
        let fden = (xmxm + ymym + c1) * den_s;
        fnum as f64 / fden as f64
    }
}

/// `VP8SSIMGet` and `VP8SSIMGetClipped`: the similarity around a pixel, from
/// the part of the window that is inside the picture.
fn ssim_get(src: Plane<'_>, reference: Plane<'_>, xo: usize, yo: usize) -> f64 {
    // The first weight, and the range of samples.
    let window = |center: usize, end: usize| {
        let first = SSIM_KERNEL.saturating_sub(center);
        (
            first,
            center + first - SSIM_KERNEL..(center + SSIM_KERNEL + 1).min(end),
        )
    };
    let (first_row, rows) = window(yo, src.height);
    let (first_column, columns) = window(xo, src.width);
    let mut stats = DistoStats::default();
    for (y, weight_y) in rows.zip(&SSIM_WEIGHT[first_row..]) {
        let row1 = &src.row(y)[columns.clone()];
        let row2 = &reference.row(y)[columns.clone()];
        let samples = row1.iter().zip(row2);
        for ((&s1, &s2), weight_x) in samples.zip(&SSIM_WEIGHT[first_column..]) {
            let w = weight_x * weight_y;
            let (s1, s2) = (u32::from(s1), u32::from(s2));
            stats.w += w;
            stats.xm += w * s1;
            stats.ym += w * s2;
            stats.xxm += w * s1 * s1;
            stats.xym += w * s1 * s2;
            stats.yym += w * s2 * s2;
        }
    }
    stats.ssim()
}

fn accumulate_ssim(src: Plane<'_>, reference: Plane<'_>) -> f64 {
    let mut sum = 0.;
    for y in 0..src.height {
        for x in 0..src.width {
            sum += ssim_get(src, reference, x, y);
        }
    }
    sum
}

/// What stands for no distortion at all.
const MIN_DISTORTION_DB: f64 = 99.;

fn get_psnr(v: f64, size: f64) -> f64 {
    if v > 0. && size > 0. {
        -4.3429448 * (v / (size * 255. * 255.)).ln()
    } else {
        MIN_DISTORTION_DB
    }
}

fn get_log_ssim(v: f64, size: f64) -> f64 {
    let v = if size > 0. { v / size } else { 1. };
    if v < 1. {
        -10.0 * (1. - v).log10()
    } else {
        MIN_DISTORTION_DB
    }
}

impl Metric {
    /// Turns a sum over `size` samples into dB.
    fn to_db(self, sum: f64, size: f64) -> f32 {
        match self {
            Metric::Ssim => get_log_ssim(sum, size) as f32,
            Metric::Psnr | Metric::Lsim => get_psnr(sum, size) as f32,
        }
    }
}

/// `WebPPlaneDistortion`: the sum over the plane, and the same in dB. Samples
/// are `x_step` bytes apart.
pub(crate) fn plane_distortion(
    (src, src_stride): (&[u8], usize),
    (reference, reference_stride): (&[u8], usize),
    width: usize,
    height: usize,
    x_step: usize,
    metric: Metric,
) -> Result<(f32, f32), EncodeError> {
    if width == 0 || height == 0 || x_step == 0 {
        return Err(EncodeError::BadDimension);
    }
    // The bytes from the first sample of a row to the last.
    let row_len = (width - 1)
        .checked_mul(x_step)
        .and_then(|n| n.checked_add(1));
    let row_len = row_len.ok_or(EncodeError::BadDimension)?;
    let pack = |plane: &[u8], stride: usize| {
        if !plane_fits(plane.len(), row_len, height, stride) {
            return Err(EncodeError::InvalidConfiguration);
        }
        let mut samples = zeroed::<u8>(width.checked_mul(height))?;
        let rows = plane.chunks(stride).zip(samples.chunks_exact_mut(width));
        for (row, samples) in rows {
            for (sample, &v) in samples.iter_mut().zip(row.iter().step_by(x_step)) {
                *sample = v;
            }
        }
        Ok(samples)
    };
    let src = pack(src, src_stride)?;
    let reference = pack(reference, reference_stride)?;
    let plane = |samples| Plane {
        samples,
        width,
        height,
    };
    let (src, reference) = (plane(&src[..]), plane(&reference[..]));
    let sum = match metric {
        Metric::Psnr => accumulate_sse(src, reference),
        Metric::Ssim => accumulate_ssim(src, reference),
        Metric::Lsim => accumulate_lsim(src, reference),
    } as f32;
    let size = width as f64 * height as f64;
    Ok((sum, metric.to_db(sum.into(), size)))
}

impl Picture {
    /// `WebPPictureDistortion`: how far this picture is from `reference`,
    /// which has the same size. It is always measured in ARGB.
    pub(crate) fn distortion(
        &self,
        reference: &Picture,
        metric: Metric,
    ) -> Result<Distortion, EncodeError> {
        let (width, height) = (self.width, self.height);
        if (width, height) != (reference.width, reference.height) {
            return Err(EncodeError::BadDimension);
        }
        let (src, src_stride) = self.to_argb()?;
        let (reference, reference_stride) = reference.to_argb()?;
        let (src, reference) = (argb_as_bytes(&src), argb_as_bytes(&reference));

        let mut bgra = [0.; 4];
        let mut total = 0.;
        for (channel, result) in bgra.iter_mut().enumerate() {
            let offset = if cfg!(target_endian = "little") {
                channel
            } else {
                3 - channel
            };
            let (sum, db) = plane_distortion(
                (&src[offset..], 4 * src_stride),
                (&reference[offset..], 4 * reference_stride),
                width,
                height,
                4,
                metric,
            )?;
            total += f64::from(sum);
            *result = db;
        }
        let size = 4. * width as f64 * height as f64;
        Ok(Distortion {
            bgra,
            all: metric.to_db(total, size),
        })
    }
}

#[cfg(test)]
mod tests {
    use libwebp_oracle::picture as oracle;

    use super::*;
    use crate::{
        dsp::picture::test_util::Random,
        enc::picture::test_util::{SIZES, argb, pixels, yuva},
    };

    fn check(src: &Picture, reference: &Picture) {
        for (number, metric) in [Metric::Psnr, Metric::Ssim, Metric::Lsim]
            .into_iter()
            .enumerate()
        {
            let expected = oracle::distortion(&pixels(src), &pixels(reference), number as i32);
            let ours = src.distortion(reference, metric).unwrap();
            let [b, g, r, a] = ours.bgra;
            assert_eq!(
                Some([b, g, r, a, ours.all]),
                expected,
                "{}x{}, {metric:?}",
                src.width,
                src.height
            );
        }
    }

    #[test]
    fn metrics_match_libwebp() {
        let mut random = Random::new(11);
        for &(width, height) in SIZES {
            let first = argb(&mut random, width, height);
            let second = argb(&mut random, width, height);
            let planes = yuva(&mut random, width, height, true);
            // The first picture with a little noise.
            let mut close = first.clone();
            for argb in &mut close.argb {
                *argb ^= random.next() as u32 & 0x0303_0303;
            }
            check(&first, &first);
            check(&first, &second);
            check(&first, &close);
            check(&close, &planes);
        }
    }

    #[test]
    fn sizes_must_agree() {
        let mut random = Random::new(12);
        let first = argb(&mut random, 4, 4);
        let second = argb(&mut random, 4, 5);
        let result = first.distortion(&second, Metric::Psnr);
        assert_eq!(result, Err(EncodeError::BadDimension));
    }
}
