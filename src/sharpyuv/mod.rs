// Ported from libwebp 1.6.0 (4fa2191): sharpyuv/sharpyuv.c, sharpyuv/sharpyuv.h
//
// Copyright 2022 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the sample types are type
// parameters, and strides and steps count samples rather than bytes.

//! Sharp RGB to YUV 4:2:0 conversion, which reduces the artefacts of chroma
//! subsampling by adjusting luma and chroma over a few iterations until the
//! upsampled result is close to the source. Ported from libwebp's `sharpyuv/`.

// WebP uses 8-bit samples and one matrix; the rest is the library's.
#![allow(dead_code)]

mod csp;
mod gamma;

pub(crate) use csp::{ConversionMatrix, MatrixType};
pub(crate) use gamma::TransferFunction;

use crate::dsp::picture::{
    self, Zeroable,
    sharpyuv::{self as dsp, SharpYuvKernels},
};
use gamma::{DirectTables, Gamma};

const NUM_ITERATIONS: usize = 4;

/// Fixed-point precision of the conversion matrices.
const YUV_FIX: u32 = 16;

/// The most bits for which the intermediate values fit in 16.
const MAX_BIT_DEPTH: i32 = 14;

/// A sample of the source or the result: `u8` for 8 bits, `u16` for more.
pub(crate) trait Sample: Copy + Into<i32> {
    /// Whether samples of `bit_depth` bits are stored in this type.
    fn holds(bit_depth: u32) -> bool;
    /// Clips a value to `bit_depth` bits.
    fn clip(v: i16, bit_depth: u32) -> Self;
}

impl Sample for u8 {
    fn holds(bit_depth: u32) -> bool {
        bit_depth == 8
    }

    fn clip(v: i16, _: u32) -> u8 {
        v.clamp(0, 255) as u8
    }
}

impl Sample for u16 {
    fn holds(bit_depth: u32) -> bool {
        bit_depth > 8
    }

    fn clip(v: i16, bit_depth: u32) -> u16 {
        v.clamp(0, (1 << bit_depth) - 1) as u16
    }
}

/// The source: three channels, each `step` samples from one pixel to the next
/// and `stride` from one row to the next.
pub(crate) struct RgbSource<'a, S> {
    pub(crate) r: &'a [S],
    pub(crate) g: &'a [S],
    pub(crate) b: &'a [S],
    pub(crate) step: usize,
    pub(crate) stride: usize,
    /// 8, 10, 12 or 16.
    pub(crate) bit_depth: u32,
}

/// The planes to fill.
pub(crate) struct YuvPlanes<'a, D> {
    pub(crate) y: &'a mut [D],
    pub(crate) u: &'a mut [D],
    pub(crate) v: &'a mut [D],
    pub(crate) y_stride: usize,
    pub(crate) uv_stride: usize,
    /// 8, 10 or 12.
    pub(crate) bit_depth: u32,
}

/// Why a conversion was not done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SharpYuvError {
    /// A size, bit depth or buffer does not fit the others.
    InvalidArgument,
    /// An allocation was refused.
    OutOfMemory,
}

/// The precision shift for a bit depth: two more bits where they fit, or as
/// many fewer as it takes.
fn precision_shift(rgb_bit_depth: u32) -> i32 {
    let rgb_bit_depth = rgb_bit_depth as i32;
    if rgb_bit_depth + 2 <= MAX_BIT_DEPTH {
        2
    } else {
        MAX_BIT_DEPTH - rgb_bit_depth
    }
}

#[inline]
fn shift(v: i32, shift: i32) -> i32 {
    if shift >= 0 { v << shift } else { v >> -shift }
}

fn rgb_to_gray(r: i64, g: i64, b: i64) -> i32 {
    let luma = 13933 * r + 46871 * g + 4732 * b + (1 << (YUV_FIX - 1));
    (luma >> YUV_FIX) as i32
}

/// The average of four samples, taken in linear light.
#[inline]
fn scale_down(a: [u16; 2], b: [u16; 2], gamma: &Gamma) -> u32 {
    let sum = gamma.to_linear(a[0])
        + gamma.to_linear(a[1])
        + gamma.to_linear(b[0])
        + gamma.to_linear(b[1]);
    gamma.from_linear((sum + 2) >> 2).into()
}

/// The three channels of a row, one after the other.
fn channels<T>(row: &[T]) -> (&[T], &[T], &[T]) {
    let w = row.len() / 3;
    let (r, gb) = row.split_at(w);
    let (g, b) = gb.split_at(w);
    (r, g, b)
}

/// The luma of a row, taken in linear light.
fn update_w(src: &[u16], dst: &mut [u16], gamma: &Gamma) {
    let (r, g, b) = channels(src);
    for (((dst, &r), &g), &b) in dst.iter_mut().zip(r).zip(g).zip(b) {
        let r = gamma.to_linear(r);
        let g = gamma.to_linear(g);
        let b = gamma.to_linear(b);
        let y = rgb_to_gray(r.into(), g.into(), b.into());
        *dst = gamma.from_linear(y as u32);
    }
}

/// The difference between each channel and the luma, at half resolution.
fn update_chroma(src1: &[u16], src2: &[u16], dst: &mut [i16], gamma: &Gamma) {
    let uv_w = dst.len() / 3;
    let (r1, g1, b1) = channels(src1);
    let (r2, g2, b2) = channels(src2);
    let (dst_r, dst_gb) = dst.split_at_mut(uv_w);
    let (dst_g, dst_b) = dst_gb.split_at_mut(uv_w);
    let pair = |row: &[u16], i: usize| [row[2 * i], row[2 * i + 1]];
    for i in 0..uv_w {
        let r = scale_down(pair(r1, i), pair(r2, i), gamma) as i32;
        let g = scale_down(pair(g1, i), pair(g2, i), gamma) as i32;
        let b = scale_down(pair(b1, i), pair(b2, i), gamma) as i32;
        let w = rgb_to_gray(r.into(), g.into(), b.into());
        dst_r[i] = (r - w) as i16;
        dst_g[i] = (g - w) as i16;
        dst_b[i] = (b - w) as i16;
    }
}

/// Works out the luma and chroma of pairs of rows, as [`update_w`] and
/// [`update_chroma`] do.
struct RowUpdater {
    gamma: Gamma,
    direct: Option<&'static DirectTables>,
    /// The linear values of two rows, or nothing without `direct`.
    linear: Vec<u16>,
    /// The averages of a row of chroma, likewise.
    average: Vec<u16>,
}

impl RowUpdater {
    /// For rows of `w` pixels, an even number.
    fn new(gamma: Gamma, w: usize) -> Result<Self, SharpYuvError> {
        let direct = gamma.direct();
        let row = if direct.is_some() { 3 * w } else { 0 };
        Ok(RowUpdater {
            gamma,
            direct,
            linear: zeroed(row, 2)?,
            average: zeroed(row / 2, 1)?,
        })
    }

    /// Fills two rows of luma and one of chroma from two rows of RGB.
    fn update(&mut self, src: &[u16], luma: &mut [u16], chroma: &mut [i16]) {
        let row = src.len() / 2;
        let w = row / 3;
        let Some(direct) = self.direct else {
            let (src1, src2) = src.split_at(row);
            update_w(src1, &mut luma[..w], &self.gamma);
            update_w(src2, &mut luma[w..], &self.gamma);
            update_chroma(src1, src2, chroma, &self.gamma);
            return;
        };

        // Luma and chroma share the way to linear light.
        for (linear, &v) in self.linear.iter_mut().zip(src) {
            *linear = direct.to_linear(v);
        }
        for (linear, luma) in self.linear.chunks_exact(row).zip(luma.chunks_exact_mut(w)) {
            store_gray(linear, luma);
        }
        for v in luma {
            *v = direct.from_linear(*v);
        }

        let (linear1, linear2) = self.linear.split_at(row);
        let pairs = linear1.chunks_exact(2).zip(linear2.chunks_exact(2));
        for (average, (a, b)) in self.average.iter_mut().zip(pairs) {
            let sum = u32::from(a[0]) + u32::from(a[1]) + u32::from(b[0]) + u32::from(b[1]);
            *average = ((sum + 2) >> 2) as u16;
        }
        for v in &mut self.average {
            *v = direct.from_linear(*v);
        }
        let uv_w = chroma.len() / 3;
        let (r, g, b) = channels(&self.average);
        let (dst_r, dst_gb) = chroma.split_at_mut(uv_w);
        let (dst_g, dst_b) = dst_gb.split_at_mut(uv_w);
        let src = r.iter().zip(g).zip(b);
        let dst = dst_r.iter_mut().zip(dst_g).zip(dst_b);
        for (((&r, &g), &b), ((dst_r, dst_g), dst_b)) in src.zip(dst) {
            let w = gray(r, g, b);
            // The values have too few bits for the differences to wrap.
            *dst_r = r.wrapping_sub(w) as i16;
            *dst_g = g.wrapping_sub(w) as i16;
            *dst_b = b.wrapping_sub(w) as i16;
        }
    }
}

/// `rgb_to_gray` for 16-bit values, for which 32 bits are enough: the
/// coefficients add up to `1 << 16`.
#[inline]
fn gray(r: u16, g: u16, b: u16) -> u16 {
    let luma = 13933 * u32::from(r) + 46871 * u32::from(g) + 4732 * u32::from(b);
    ((luma + (1 << (YUV_FIX - 1))) >> YUV_FIX) as u16
}

fn store_gray(rgb: &[u16], y: &mut [u16]) {
    let (r, g, b) = channels(rgb);
    for (((y, &r), &g), &b) in y.iter_mut().zip(r).zip(g).zip(b) {
        *y = gray(r, g, b);
    }
}

fn filter_2(a: i16, b: i16, w0: u16, bit_depth: u32) -> u16 {
    let v0 = (i32::from(a) * 3 + i32::from(b) + 2) >> 2;
    (v0 + i32::from(w0)).clamp(0, (1 << bit_depth) - 1) as u16
}

/// Reads one channel of a row whose samples are `STEP` apart. A constant step
/// is what lets the compiler vectorize this. The last sample ends `src`.
#[inline]
fn import_channel<S: Sample, const STEP: usize>(src: &[S], dst: &mut [u16], precision: i32) {
    let import = |v: S| shift(v.into(), precision) as u16;
    let last = dst.len() - 1;
    for (dst, src) in dst.iter_mut().zip(src.chunks_exact(STEP)) {
        *dst = import(src[0]);
    }
    dst[last] = import(src[last * STEP]);
}

/// Reads row `y` of the source, with its last pixel repeated when the width is
/// odd.
fn import_one_row<S: Sample>(rgb: &RgbSource<'_, S>, y: usize, width: usize, dst: &mut [u16]) {
    let precision = precision_shift(rgb.bit_depth);
    let w = dst.len() / 3;
    for (channel, dst) in [rgb.r, rgb.g, rgb.b].into_iter().zip(dst.chunks_mut(w)) {
        let src = &channel[y * rgb.stride..][..(width - 1) * rgb.step + 1];
        let dst_row = &mut dst[..width];
        match rgb.step {
            3 => import_channel::<_, 3>(src, dst_row, precision),
            4 => import_channel::<_, 4>(src, dst_row, precision),
            step => {
                for (dst, &src) in dst_row.iter_mut().zip(src.iter().step_by(step)) {
                    *dst = shift(src.into(), precision) as u16;
                }
            }
        }
        if width < w {
            dst[width] = dst[width - 1];
        }
    }
}

/// Upsamples the chroma of a row and adds the luma of the two rows above it.
/// `prev_uv` and `next_uv` are the chroma rows around `cur_uv`.
fn interpolate_two_rows(
    kernels: &SharpYuvKernels,
    best_y: &[u16],
    [prev_uv, cur_uv, next_uv]: [&[i16]; 3],
    out: &mut [u16],
    bit_depth: u32,
) {
    let w = best_y.len() / 2;
    let uv_w = w / 2;
    let (out1, out2) = out.split_at_mut(3 * w);
    let (best_y1, best_y2) = best_y.split_at(w);
    // One of the red, green and blue segments at a time.
    for channel in 0..3 {
        let uv = channel * uv_w..(channel + 1) * uv_w;
        let (prev, cur, next) = (&prev_uv[uv.clone()], &cur_uv[uv.clone()], &next_uv[uv]);
        let segment = channel * w..(channel + 1) * w;
        for (best_y, other, out) in [
            (best_y1, prev, &mut out1[segment.clone()]),
            (best_y2, next, &mut out2[segment]),
        ] {
            // The first and last samples have one chroma neighbour in the row.
            out[0] = filter_2(cur[0], other[0], best_y[0], bit_depth);
            (kernels.filter_row)(cur, other, &best_y[1..w - 1], &mut out[1..w - 1], bit_depth);
            out[w - 1] = filter_2(cur[uv_w - 1], other[uv_w - 1], best_y[w - 1], bit_depth);
        }
    }
}

#[inline]
fn rgb_to_yuv_component(r: i32, g: i32, b: i32, coeffs: &[i32; 4], sfix: i32) -> i16 {
    let descale = YUV_FIX as i32 + sfix;
    let rounder = 1 << (descale - 1);
    let luma = coeffs[0] * r + coeffs[1] * g + coeffs[2] * b + coeffs[3] + rounder;
    (luma >> descale) as i16
}

fn convert_wrgb_to_yuv<D: Sample>(
    best_y: &[u16],
    best_uv: &[i16],
    yuv: &mut YuvPlanes<'_, D>,
    rgb_bit_depth: u32,
    width: usize,
    height: usize,
    matrix: &ConversionMatrix,
) {
    let w = width.next_multiple_of(2);
    let uv_w = w / 2;
    let sfix = precision_shift(rgb_bit_depth);
    let bit_depth = yuv.bit_depth;

    for (j, best_y) in best_y.chunks_exact(w).take(height).enumerate() {
        let (r, g, b) = channels(&best_uv[(j / 2) * 3 * uv_w..][..3 * uv_w]);
        let dst = &mut yuv.y[j * yuv.y_stride..][..width];
        // Two samples of luma for each of chroma, and maybe one at the end.
        let convert = |luma: u16, r: i16, g: i16, b: i16| {
            let [r, g, b] = [r, g, b].map(|v| i32::from(v) + i32::from(luma));
            let y = rgb_to_yuv_component(r, g, b, &matrix.rgb_to_y, sfix);
            D::clip(y, bit_depth)
        };
        let chroma = r.iter().zip(g).zip(b);
        let mut pairs = dst.chunks_exact_mut(2);
        for ((dst, luma), ((&r, &g), &b)) in (&mut pairs).zip(best_y.chunks_exact(2)).zip(chroma) {
            dst[0] = convert(luma[0], r, g, b);
            dst[1] = convert(luma[1], r, g, b);
        }
        if let [dst] = pairs.into_remainder() {
            let i = uv_w - 1;
            *dst = convert(best_y[2 * i], r[i], g[i], b[i]);
        }
    }

    for (j, best_uv) in best_uv.chunks_exact(3 * uv_w).enumerate() {
        // These are off by the luma, but a constant added to all three does
        // not change U and V with a YCbCr matrix.
        let (r, g, b) = channels(best_uv);
        let dst_u = &mut yuv.u[j * yuv.uv_stride..][..uv_w];
        let dst_v = &mut yuv.v[j * yuv.uv_stride..][..uv_w];
        let dst = dst_u.iter_mut().zip(dst_v);
        for ((dst_u, dst_v), ((&r, &g), &b)) in dst.zip(r.iter().zip(g).zip(b)) {
            let (r, g, b) = (r.into(), g.into(), b.into());
            let u = rgb_to_yuv_component(r, g, b, &matrix.rgb_to_u, sfix);
            let v = rgb_to_yuv_component(r, g, b, &matrix.rgb_to_v, sfix);
            *dst_u = D::clip(u, bit_depth);
            *dst_v = D::clip(v, bit_depth);
        }
    }
}

fn zeroed<T: Zeroable>(a: usize, b: usize) -> Result<Vec<T>, SharpYuvError> {
    a.checked_mul(b)
        .and_then(picture::zeroed)
        .ok_or(SharpYuvError::OutOfMemory)
}

fn do_sharp_argb_to_yuv<S: Sample, D: Sample>(
    rgb: &RgbSource<'_, S>,
    yuv: &mut YuvPlanes<'_, D>,
    width: usize,
    height: usize,
    matrix: &ConversionMatrix,
    transfer: TransferFunction,
) -> Result<(), SharpYuvError> {
    // The right and bottom borders are expanded if needed.
    let w = width.next_multiple_of(2);
    let h = height.next_multiple_of(2);
    let uv_w = w / 2;
    let uv_h = h / 2;
    let y_bit_depth = (rgb.bit_depth as i32 + precision_shift(rgb.bit_depth)) as u32;
    let mut updater = RowUpdater::new(Gamma::new(transfer, y_bit_depth), w)?;
    let kernels = dsp::kernels();

    let mut tmp_buffer = zeroed::<u16>(w * 3, 2)?;
    let mut best_y = zeroed::<u16>(w, h)?;
    let mut target_y = zeroed::<u16>(w, h)?;
    let mut best_rgb_y = zeroed::<u16>(w, 2)?;
    let mut best_uv = zeroed::<i16>(uv_w * 3, uv_h)?;
    let mut target_uv = zeroed::<i16>(uv_w * 3, uv_h)?;
    let mut best_rgb_uv = zeroed::<i16>(uv_w * 3, 1)?;
    let diff_y_threshold = (3.0 * w as f64 * h as f64) as u64;

    // Import RGB samples to luma and the channels' differences from it.
    for (j, ((best_y, target_y), target_uv)) in best_y
        .chunks_exact_mut(2 * w)
        .zip(target_y.chunks_exact_mut(2 * w))
        .zip(target_uv.chunks_exact_mut(3 * uv_w))
        .enumerate()
    {
        let (src1, src2) = tmp_buffer.split_at_mut(3 * w);
        import_one_row(rgb, 2 * j, width, src1);
        if 2 * j + 1 < height {
            import_one_row(rgb, 2 * j + 1, width, src2);
        } else {
            src2.copy_from_slice(src1);
        }
        store_gray(src1, &mut best_y[..w]);
        store_gray(src2, &mut best_y[w..]);
        updater.update(&tmp_buffer, target_y, target_uv);
    }
    best_uv.copy_from_slice(&target_uv);

    // Iterate and resolve clipping conflicts.
    let mut prev_diff_y_sum = u64::MAX;
    for iter in 0..NUM_ITERATIONS {
        let mut diff_y_sum = 0;
        for j in 0..uv_h {
            let row = |j: usize| j * 3 * uv_w..(j + 1) * 3 * uv_w;
            let best_y = &mut best_y[j * 2 * w..][..2 * w];
            // The row above has been updated in this iteration already.
            let uv = [j.saturating_sub(1), j, (j + 1).min(uv_h - 1)].map(|j| &best_uv[row(j)]);
            interpolate_two_rows(kernels, best_y, uv, &mut tmp_buffer, y_bit_depth);

            updater.update(&tmp_buffer, &mut best_rgb_y, &mut best_rgb_uv);

            // Update two rows of Y and one row of RGB.
            let target_y = &target_y[j * 2 * w..][..2 * w];
            diff_y_sum += (kernels.update_y)(target_y, &best_rgb_y, best_y, y_bit_depth);
            (kernels.update_rgb)(&target_uv[row(j)], &best_rgb_uv, &mut best_uv[row(j)]);
        }
        if iter > 0 && (diff_y_sum < diff_y_threshold || diff_y_sum > prev_diff_y_sum) {
            break;
        }
        prev_diff_y_sum = diff_y_sum;
    }

    convert_wrgb_to_yuv(&best_y, &best_uv, yuv, rgb.bit_depth, width, height, matrix);
    Ok(())
}

/// Whether `len` samples hold `rows` rows of `width`, `step` apart.
fn fits(len: usize, width: usize, rows: usize, step: usize, stride: usize) -> bool {
    let Some(row) = (width - 1).checked_mul(step) else {
        return false;
    };
    let last = (rows - 1).checked_mul(stride);
    let end = last.and_then(|last| last.checked_add(row)?.checked_add(1));
    step > 0 && row < stride && end.is_some_and(|end| end <= len)
}

/// Converts an image, with `matrix` giving YUV from RGB and `transfer` saying
/// how the source's values relate to light.
pub(crate) fn convert_with_options<S: Sample, D: Sample>(
    rgb: &RgbSource<'_, S>,
    yuv: &mut YuvPlanes<'_, D>,
    width: usize,
    height: usize,
    matrix: &ConversionMatrix,
    transfer: TransferFunction,
) -> Result<(), SharpYuvError> {
    let max = i32::MAX as usize - 1;
    if !(1..=max).contains(&width)
        || !(1..=max).contains(&height)
        || !matches!(rgb.bit_depth, 8 | 10 | 12 | 16)
        || !matches!(yuv.bit_depth, 8 | 10 | 12)
        || !S::holds(rgb.bit_depth)
        || !D::holds(yuv.bit_depth)
    {
        return Err(SharpYuvError::InvalidArgument);
    }
    let (uv_width, uv_height) = (width.div_ceil(2), height.div_ceil(2));
    let sources = [rgb.r.len(), rgb.g.len(), rgb.b.len()];
    if !sources
        .iter()
        .all(|&len| fits(len, width, height, rgb.step, rgb.stride))
        || !fits(yuv.y.len(), width, height, 1, yuv.y_stride)
        || !fits(yuv.u.len(), uv_width, uv_height, 1, yuv.uv_stride)
        || !fits(yuv.v.len(), uv_width, uv_height, 1, yuv.uv_stride)
    {
        return Err(SharpYuvError::InvalidArgument);
    }

    // The matrix also scales from the source's bit depth to the result's, and
    // its offsets take the extra bits of precision.
    let mut scaled = *matrix;
    let sfix = precision_shift(rgb.bit_depth);
    let rgb_max = (1 << rgb.bit_depth) - 1;
    let rgb_round = 1 << (rgb.bit_depth - 1);
    let yuv_max = (1 << yuv.bit_depth) - 1;
    for row in [
        &mut scaled.rgb_to_y,
        &mut scaled.rgb_to_u,
        &mut scaled.rgb_to_v,
    ] {
        if rgb.bit_depth != yuv.bit_depth {
            for coeff in &mut row[..3] {
                *coeff = (*coeff * yuv_max + rgb_round) / rgb_max;
            }
        }
        row[3] = shift(row[3], sfix);
    }
    do_sharp_argb_to_yuv(rgb, yuv, width, height, &scaled, transfer)
}

/// Converts an image whose values are sRGB.
pub(crate) fn convert<S: Sample, D: Sample>(
    rgb: &RgbSource<'_, S>,
    yuv: &mut YuvPlanes<'_, D>,
    width: usize,
    height: usize,
    matrix: &ConversionMatrix,
) -> Result<(), SharpYuvError> {
    convert_with_options(rgb, yuv, width, height, matrix, TransferFunction::Srgb)
}

#[cfg(test)]
mod tests {
    use libwebp_oracle::picture as oracle;

    use super::*;
    use crate::dsp::picture::test_util::Random;

    #[test]
    fn eight_bits_match_libwebp() {
        let mut random = Random::new(1);
        for (width, height) in [(1, 1), (2, 1), (1, 2), (3, 3), (16, 16), (37, 21)] {
            let rgb = random.bytes(3 * width * height);
            for matrix_type in MatrixType::ALL {
                let matrix = matrix_type.matrix();
                let expected =
                    oracle::sharp_yuv_convert_8(&rgb, width, height, &matrix.coefficients());
                let (uv_width, uv_height) = (width.div_ceil(2), height.div_ceil(2));
                let mut y = vec![0; width * height];
                let mut u = vec![0; uv_width * uv_height];
                let mut v = u.clone();
                convert(
                    &RgbSource {
                        r: &rgb,
                        g: &rgb[1..],
                        b: &rgb[2..],
                        step: 3,
                        stride: 3 * width,
                        bit_depth: 8,
                    },
                    &mut YuvPlanes {
                        y: &mut y,
                        u: &mut u,
                        v: &mut v,
                        y_stride: width,
                        uv_stride: uv_width,
                        bit_depth: 8,
                    },
                    width,
                    height,
                    matrix,
                )
                .unwrap();
                assert!([y, u, v] == expected, "{width}x{height} {matrix_type:?}");
            }
        }
    }

    #[test]
    fn high_bit_depths_match_libwebp() {
        let mut random = Random::new(2);
        let (width, height) = (19_usize, 10_usize);
        let uv_width = width.div_ceil(2);
        for rgb_bit_depth in [10, 12, 16] {
            let max = (1_u32 << rgb_bit_depth) - 1;
            let rgb: Vec<u16> = (0..3 * width * height)
                .map(|_| random.below(max + 1) as u16)
                .collect();
            for yuv_bit_depth in [10, 12] {
                for transfer in [TransferFunction::Srgb, TransferFunction::Linear] {
                    let matrix = MatrixType::Rec709Limited.matrix();
                    let expected = oracle::sharp_yuv_convert_16(
                        &rgb,
                        width,
                        height,
                        (rgb_bit_depth, yuv_bit_depth),
                        &matrix.coefficients(),
                        transfer as i32,
                    );
                    let mut y = vec![0; width * height];
                    let mut u = vec![0; uv_width * height.div_ceil(2)];
                    let mut v = u.clone();
                    convert_with_options(
                        &RgbSource {
                            r: &rgb,
                            g: &rgb[1..],
                            b: &rgb[2..],
                            step: 3,
                            stride: 3 * width,
                            bit_depth: rgb_bit_depth,
                        },
                        &mut YuvPlanes {
                            y: &mut y,
                            u: &mut u,
                            v: &mut v,
                            y_stride: width,
                            uv_stride: uv_width,
                            bit_depth: yuv_bit_depth,
                        },
                        width,
                        height,
                        matrix,
                        transfer,
                    )
                    .unwrap();
                    assert!(
                        [y, u, v] == expected,
                        "{rgb_bit_depth} to {yuv_bit_depth} bits, {transfer:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn buffers_that_do_not_fit_are_refused() {
        let rgb = [0_u8; 3 * 4 * 4];
        let convert_to = |y_len: usize, stride: usize| {
            let (mut y, mut u, mut v) = (vec![0_u8; y_len], [0; 4], [0; 4]);
            convert(
                &RgbSource {
                    r: &rgb,
                    g: &rgb[1..],
                    b: &rgb[2..],
                    step: 3,
                    stride,
                    bit_depth: 8,
                },
                &mut YuvPlanes {
                    y: &mut y,
                    u: &mut u,
                    v: &mut v,
                    y_stride: 4,
                    uv_stride: 2,
                    bit_depth: 8,
                },
                4,
                4,
                MatrixType::WebP.matrix(),
            )
        };
        assert_eq!(convert_to(16, 12), Ok(()));
        assert_eq!(convert_to(15, 12), Err(SharpYuvError::InvalidArgument));
        assert_eq!(convert_to(16, 13), Err(SharpYuvError::InvalidArgument));
        assert_eq!(convert_to(16, 0), Err(SharpYuvError::InvalidArgument));
    }
}
