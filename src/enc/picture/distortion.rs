// Ported from libwebp 1.6.0 (4fa2191): src/enc/picture_psnr_enc.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the sums that are
// whole numbers are kept in integers.

//! How far one picture is from another.

use super::alloc::{plane_fits, zeroed};
use crate::{
    dsp::{
        enc::{
            dsp,
            ssim::{SSIM_KERNEL, ssim_get_clipped},
        },
        picture::argb_as_bytes,
    },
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
    /// How many samples the kernel takes at most.
    const MAX: usize = 65535;
    let accumulate_sse = dsp().accumulate_sse;
    let parts = src.samples.chunks(MAX).zip(reference.samples.chunks(MAX));
    let sum: u64 = parts.map(|(a, b)| u64::from(accumulate_sse(a, b))).sum();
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

fn accumulate_ssim(src: Plane<'_>, reference: Plane<'_>) -> f64 {
    let ssim_get = dsp().ssim_get;
    let (w, h) = (src.width, src.height);
    let (src, reference) = (src.samples, reference.samples);
    // Where the whole window is inside the picture. As in libwebp, the last such
    // position counts as an edge, which gives the same value.
    let inside = |i: usize, end: usize| i >= SSIM_KERNEL && i + SSIM_KERNEL + 1 < end;
    let mut sum = 0.;
    for y in 0..h {
        for x in 0..w {
            sum += if inside(x, w) && inside(y, h) {
                let first = (y - SSIM_KERNEL) * w + x - SSIM_KERNEL;
                ssim_get(&src[first..], w, &reference[first..], w)
            } else {
                ssim_get_clipped(src, w, reference, w, x, y, w, h)
            };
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

impl Picture<'_> {
    /// `WebPPictureDistortion`: how far this picture is from `reference`,
    /// which has the same size. It is always measured in ARGB.
    pub(crate) fn distortion(
        &self,
        reference: &Picture<'_>,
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

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::picture as oracle;

    use super::*;
    use crate::{
        dsp::picture::test_util::Random,
        enc::picture::test_util::{SIZES, argb, pixels, yuva},
    };

    fn check(src: &Picture<'_>, reference: &Picture<'_>) {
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
