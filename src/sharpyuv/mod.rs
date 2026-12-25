// Ported from libwebp 1.6.0 (4fa2191): sharpyuv/sharpyuv.c, sharpyuv/sharpyuv.h
//
// Copyright 2022 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the sample types are type
// parameters, and strides and steps count samples rather than bytes; the rows can come a
// few at a time, and the iterations go over them together, with a window of rows in
// place of whole planes.

//! Sharp RGB to YUV 4:2:0 conversion, which reduces the artefacts of chroma
//! subsampling by adjusting luma and chroma over a few iterations until the
//! upsampled result is close to the source. Ported from libwebp's `sharpyuv/`.

// WebP uses 8-bit samples and one matrix; the rest is the library's.
#![allow(dead_code)]

mod csp;
mod gamma;

use std::ops::Range;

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

    /// Reads one channel of a row, whose samples are `step` apart, and shifts
    /// the values by `precision`. The last sample ends `src`.
    fn import_row(_: &SharpYuvKernels, src: &[Self], step: usize, dst: &mut [u16], precision: i32) {
        dsp::import_row(src, step, dst, |v| shift(v.into(), precision) as u16);
    }

    /// See `SharpYuvKernels::luma_bytes`.
    fn store_luma(
        _: &SharpYuvKernels,
        luma: &[u16],
        chroma: [&[i16]; 3],
        coeffs: &[i32; 4],
        descale: u32,
        dst: &mut [Self],
        bit_depth: u32,
    ) {
        dsp::luma_row(luma, chroma, coeffs, descale, dst, |v| {
            Self::clip(v, bit_depth)
        });
    }

    /// See `SharpYuvKernels::chroma_bytes`.
    fn store_chroma(
        _: &SharpYuvKernels,
        chroma: [&[i16]; 3],
        coeffs: [&[i32; 4]; 2],
        descale: u32,
        dst: [&mut [Self]; 2],
        bit_depth: u32,
    ) {
        dsp::chroma_row(chroma, coeffs, descale, dst, |v| Self::clip(v, bit_depth));
    }
}

impl Sample for u8 {
    fn holds(bit_depth: u32) -> bool {
        bit_depth == 8
    }

    fn clip(v: i16, _: u32) -> u8 {
        v.clamp(0, 255) as u8
    }

    fn import_row(
        kernels: &SharpYuvKernels,
        src: &[u8],
        step: usize,
        dst: &mut [u16],
        precision: i32,
    ) {
        // Samples of 8 bits always get more precision, never less.
        (kernels.import_bytes)(src, step, dst, precision as u32);
    }

    fn store_luma(
        kernels: &SharpYuvKernels,
        luma: &[u16],
        chroma: [&[i16]; 3],
        coeffs: &[i32; 4],
        descale: u32,
        dst: &mut [u8],
        _: u32,
    ) {
        (kernels.luma_bytes)(luma, chroma, coeffs, descale, dst);
    }

    fn store_chroma(
        kernels: &SharpYuvKernels,
        chroma: [&[i16]; 3],
        coeffs: [&[i32; 4]; 2],
        descale: u32,
        dst: [&mut [u8]; 2],
        _: u32,
    ) {
        (kernels.chroma_bytes)(chroma, coeffs, descale, dst);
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

/// The planes of an image, whose rows have nothing between them. U and V have half
/// the width and height, rounded up.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct YuvPlanes<D> {
    pub(crate) y: Vec<D>,
    pub(crate) u: Vec<D>,
    pub(crate) v: Vec<D>,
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
    kernels: &'static SharpYuvKernels,
    gamma: Gamma,
    direct: Option<&'static DirectTables>,
    /// The linear values of two rows, or nothing without `direct`.
    linear: Vec<u16>,
    /// The averages of a row of chroma, likewise.
    average: Vec<u16>,
}

impl RowUpdater {
    /// For rows of `w` pixels, an even number.
    fn new(
        kernels: &'static SharpYuvKernels,
        gamma: Gamma,
        w: usize,
    ) -> Result<Self, SharpYuvError> {
        let direct = gamma.direct();
        let row = if direct.is_some() { 3 * w } else { 0 };
        Ok(RowUpdater {
            kernels,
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
            (self.kernels.gray)(linear, luma);
        }
        (self.kernels.interpolate)(direct.interpolation_table(), luma);

        let (linear1, linear2) = self.linear.split_at(row);
        (self.kernels.average)([linear1, linear2], &mut self.average);
        (self.kernels.interpolate)(direct.interpolation_table(), &mut self.average);
        // The values have too few bits for the differences to wrap.
        (self.kernels.subtract_gray)(&self.average, chroma);
    }
}

fn filter_2(a: i16, b: i16, w0: u16, bit_depth: u32) -> u16 {
    let v0 = (i32::from(a) * 3 + i32::from(b) + 2) >> 2;
    (v0 + i32::from(w0)).clamp(0, (1 << bit_depth) - 1) as u16
}

/// Reads row `y` of the source, with its last pixel repeated when the width is
/// odd.
fn import_one_row<S: Sample>(
    kernels: &SharpYuvKernels,
    rgb: &RgbSource<'_, S>,
    y: usize,
    width: usize,
    dst: &mut [u16],
) {
    let precision = precision_shift(rgb.bit_depth);
    let w = dst.len() / 3;
    for (channel, dst) in [rgb.r, rgb.g, rgb.b].into_iter().zip(dst.chunks_mut(w)) {
        let src = &channel[y * rgb.stride..][..(width - 1) * rgb.step + 1];
        S::import_row(kernels, src, rgb.step, &mut dst[..width], precision);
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

fn zeroed<T: Zeroable>(a: usize, b: usize) -> Result<Vec<T>, SharpYuvError> {
    a.checked_mul(b)
        .and_then(picture::zeroed)
        .ok_or(SharpYuvError::OutOfMemory)
}

/// How many pairs of rows the iterations have to have at once: each is a pair behind
/// the one before it, reads the chroma of the pairs around its own, and the first
/// one is a pair behind the source.
const WINDOW: usize = NUM_ITERATIONS + 2;

/// The last [`WINDOW`] pairs of rows, in the places of those before them.
struct Window<T> {
    pairs: Vec<T>,
    /// The values of a pair.
    len: usize,
}

impl<T: Zeroable> Window<T> {
    fn new(len: usize) -> Result<Self, SharpYuvError> {
        let pairs = zeroed(len, WINDOW)?;
        Ok(Self { pairs, len })
    }

    fn pair(&self, index: usize) -> &[T] {
        &self.pairs[index % WINDOW * self.len..][..self.len]
    }

    fn pair_mut(&mut self, index: usize) -> &mut [T] {
        &mut self.pairs[index % WINDOW * self.len..][..self.len]
    }
}

/// Converts an image whose rows come from the top down, a few at a time:
/// `DoSharpArgbToYuv`.
///
/// libwebp goes over the whole image up to [`NUM_ITERATIONS`] times. A pair of rows
/// depends on those around it only, so that here all iterations go over it together,
/// one behind the other, with a few rows of the values in between. How many of them
/// count is known only at the end, so that the result has to be kept for each number of
/// them that there can be, which is two or more.
pub(crate) struct Converter<D> {
    kernels: &'static SharpYuvKernels,
    updater: RowUpdater,
    /// It also scales from the bit depth of the source to that of the result.
    matrix: ConversionMatrix,
    width: usize,
    height: usize,
    rgb_bit_depth: u32,
    yuv_bit_depth: u32,
    /// How many pairs of rows there were.
    num_pairs: usize,
    best_y: Window<u16>,
    target_y: Window<u16>,
    best_uv: Window<i16>,
    target_uv: Window<i16>,
    tmp_buffer: Vec<u16>,
    best_rgb_y: Vec<u16>,
    best_rgb_uv: Vec<i16>,
    /// How much each iteration changed luma.
    diff_y_sums: [u64; NUM_ITERATIONS],
    /// The iterations whose results are kept. Later ones are not done.
    kept: Range<usize>,
    results: Vec<YuvPlanes<D>>,
}

impl<D: Sample + Zeroable> Converter<D> {
    /// All iterations that can be the last one.
    pub(crate) const ALL: Range<usize> = 1..NUM_ITERATIONS;

    /// For an image of `width` by `height` with samples of `rgb_bit_depth` bits, 8, 10,
    /// 12 or 16. `matrix` gives YUV of `yuv_bit_depth` bits, 8, 10 or 12, from RGB, and
    /// `transfer` says how the source's values relate to light. The results of the
    /// iterations in `kept` are, of which [`Self::ALL`] has any that can be the last.
    pub(crate) fn new(
        width: usize,
        height: usize,
        [rgb_bit_depth, yuv_bit_depth]: [u32; 2],
        matrix: &ConversionMatrix,
        transfer: TransferFunction,
        kept: Range<usize>,
    ) -> Result<Self, SharpYuvError> {
        let max = i32::MAX as usize - 1;
        if !(1..=max).contains(&width)
            || !(1..=max).contains(&height)
            || !matches!(rgb_bit_depth, 8 | 10 | 12 | 16)
            || !matches!(yuv_bit_depth, 8 | 10 | 12)
            || !D::holds(yuv_bit_depth)
        {
            return Err(SharpYuvError::InvalidArgument);
        }

        // The offsets of the matrix take the extra bits of precision.
        let mut matrix = *matrix;
        let sfix = precision_shift(rgb_bit_depth);
        let rgb_max = (1 << rgb_bit_depth) - 1;
        let rgb_round = 1 << (rgb_bit_depth - 1);
        let yuv_max = (1 << yuv_bit_depth) - 1;
        for row in [
            &mut matrix.rgb_to_y,
            &mut matrix.rgb_to_u,
            &mut matrix.rgb_to_v,
        ] {
            if rgb_bit_depth != yuv_bit_depth {
                for coeff in &mut row[..3] {
                    *coeff = (*coeff * yuv_max + rgb_round) / rgb_max;
                }
            }
            row[3] = shift(row[3], sfix);
        }

        // The right and bottom borders are expanded if needed.
        let w = width.next_multiple_of(2);
        let (uv_w, uv_h) = (w / 2, height.div_ceil(2));
        let kernels = dsp::kernels();
        let y_bit_depth = (rgb_bit_depth as i32 + sfix) as u32;
        let planes = || {
            Ok(YuvPlanes {
                y: zeroed(width, height)?,
                u: zeroed(uv_w, uv_h)?,
                v: zeroed(uv_w, uv_h)?,
            })
        };
        Ok(Self {
            kernels,
            updater: RowUpdater::new(kernels, Gamma::new(transfer, y_bit_depth), w)?,
            matrix,
            width,
            height,
            rgb_bit_depth,
            yuv_bit_depth,
            num_pairs: 0,
            best_y: Window::new(2 * w)?,
            target_y: Window::new(2 * w)?,
            best_uv: Window::new(3 * uv_w)?,
            target_uv: Window::new(3 * uv_w)?,
            tmp_buffer: zeroed(w * 3, 2)?,
            best_rgb_y: zeroed(w, 2)?,
            best_rgb_uv: zeroed(uv_w * 3, 1)?,
            diff_y_sums: [0; NUM_ITERATIONS],
            results: kept.clone().map(|_| planes()).collect::<Result<_, _>>()?,
            kept,
        })
    }

    /// Takes the next `rows` rows of the image, which are those of `rgb`: an even
    /// number, except at the end of an image of an odd height.
    pub(crate) fn push<S: Sample>(
        &mut self,
        rgb: &RgbSource<'_, S>,
        rows: usize,
    ) -> Result<(), SharpYuvError> {
        let first = 2 * self.num_pairs;
        let sources = [rgb.r.len(), rgb.g.len(), rgb.b.len()];
        if rows > self.height.saturating_sub(first)
            || (!rows.is_multiple_of(2) && first + rows != self.height)
            || rgb.bit_depth != self.rgb_bit_depth
            || !S::holds(rgb.bit_depth)
            || (rows > 0 && !sources.iter().all(|&len| rgb.fits(len, self.width, rows)))
        {
            return Err(SharpYuvError::InvalidArgument);
        }
        for y in (0..rows).step_by(2) {
            // Import RGB samples to luma and the channels' differences from it.
            let (src1, src2) = self.tmp_buffer.split_at_mut(self.best_y.len / 2 * 3);
            import_one_row(self.kernels, rgb, y, self.width, src1);
            if y + 1 < rows {
                import_one_row(self.kernels, rgb, y + 1, self.width, src2);
            } else {
                src2.copy_from_slice(src1);
            }
            let pair = self.num_pairs;
            let (best_y1, best_y2) = self.best_y.pair_mut(pair).split_at_mut(src1.len() / 3);
            (self.kernels.gray)(src1, best_y1);
            (self.kernels.gray)(src2, best_y2);
            let target_uv = self.target_uv.pair_mut(pair);
            self.updater
                .update(&self.tmp_buffer, self.target_y.pair_mut(pair), target_uv);
            self.best_uv.pair_mut(pair).copy_from_slice(target_uv);
            self.num_pairs += 1;
            self.iterate_before(pair);
        }
        Ok(())
    }

    /// Does the first iteration of the pair of rows before `pair`, the second one of
    /// that before it, and so on.
    fn iterate_before(&mut self, pair: usize) {
        for iteration in 0..self.kept.end {
            let pair = pair.checked_sub(iteration + 1);
            if let Some(pair) = pair.filter(|&pair| pair < self.height.div_ceil(2)) {
                self.iterate(iteration, pair);
            }
        }
    }

    /// Resolves clipping conflicts of a pair of rows. The one above it has been updated
    /// in this iteration already, and the one below in the last.
    fn iterate(&mut self, iteration: usize, pair: usize) {
        let kernels = self.kernels;
        let y_bit_depth = (self.rgb_bit_depth as i32 + precision_shift(self.rgb_bit_depth)) as u32;
        let last = self.height.div_ceil(2) - 1;
        let uv = [pair.saturating_sub(1), pair, (pair + 1).min(last)];
        let uv = uv.map(|pair| self.best_uv.pair(pair));
        let best_y = self.best_y.pair_mut(pair);
        interpolate_two_rows(kernels, best_y, uv, &mut self.tmp_buffer, y_bit_depth);

        let (best_rgb_y, best_rgb_uv) = (&mut self.best_rgb_y, &mut self.best_rgb_uv);
        self.updater
            .update(&self.tmp_buffer, best_rgb_y, best_rgb_uv);

        // Update two rows of Y and one row of RGB.
        let target_y = self.target_y.pair(pair);
        self.diff_y_sums[iteration] +=
            (kernels.update_y)(target_y, best_rgb_y, best_y, y_bit_depth);
        let best_uv = self.best_uv.pair_mut(pair);
        (kernels.update_rgb)(self.target_uv.pair(pair), best_rgb_uv, best_uv);

        if let Some(result) = iteration.checked_sub(self.kept.start) {
            self.store(result, pair);
        }
    }

    /// `ConvertWRGBToYUV` for a pair of rows.
    fn store(&mut self, result: usize, pair: usize) {
        let (kernels, bit_depth) = (self.kernels, self.yuv_bit_depth);
        let descale = (YUV_FIX as i32 + precision_shift(self.rgb_bit_depth)) as u32;
        let yuv = &mut self.results[result];
        // These are off by the luma, but a constant added to all three does not
        // change U and V with a YCbCr matrix.
        let (r, g, b) = channels(self.best_uv.pair(pair));
        let uv_w = r.len();

        let best_y = self.best_y.pair(pair).chunks_exact(2 * uv_w);
        let rows = yuv.y[2 * pair * self.width..].chunks_exact_mut(self.width);
        for (best_y, dst) in best_y.zip(rows) {
            let coeffs = &self.matrix.rgb_to_y;
            D::store_luma(kernels, best_y, [r, g, b], coeffs, descale, dst, bit_depth);
        }

        let dst_u = &mut yuv.u[pair * uv_w..][..uv_w];
        let dst_v = &mut yuv.v[pair * uv_w..][..uv_w];
        let coeffs = [&self.matrix.rgb_to_u, &self.matrix.rgb_to_v];
        let dst = [dst_u, dst_v];
        D::store_chroma(kernels, [r, g, b], coeffs, descale, dst, bit_depth);
    }

    /// The planes, once all rows were given. `None` if they are the result of an
    /// iteration that was not kept.
    pub(crate) fn finish(mut self) -> Result<Option<YuvPlanes<D>>, SharpYuvError> {
        let uv_h = self.height.div_ceil(2);
        if self.num_pairs != uv_h {
            return Err(SharpYuvError::InvalidArgument);
        }
        for pair in uv_h..uv_h + NUM_ITERATIONS {
            self.iterate_before(pair);
        }
        let (w, h) = (2 * self.width.div_ceil(2), 2 * uv_h);
        let diff_y_threshold = (3.0 * w as f64 * h as f64) as u64;
        // libwebp stops after the first of these.
        let is_last = |&iteration: &usize| {
            let sum = self.diff_y_sums[iteration];
            sum < diff_y_threshold || sum > self.diff_y_sums[iteration - 1]
        };
        let last = (1..self.kept.end)
            .find(is_last)
            .unwrap_or(NUM_ITERATIONS - 1);
        let kept = last.checked_sub(self.kept.start);
        let mut results = self.results;
        Ok(kept
            .filter(|&kept| kept < results.len())
            .map(|kept| results.swap_remove(kept)))
    }
}

/// Converts an image that is there as a whole.
///
/// Mostly two iterations are enough. Then the others are not done, and their results do
/// not take memory. When they are not, all are done, from the start.
pub(crate) fn convert<S: Sample, D: Sample + Zeroable>(
    rgb: &RgbSource<'_, S>,
    width: usize,
    height: usize,
    yuv_bit_depth: u32,
    matrix: &ConversionMatrix,
    transfer: TransferFunction,
) -> Result<YuvPlanes<D>, SharpYuvError> {
    let bit_depths = [rgb.bit_depth, yuv_bit_depth];
    let run = |kept| {
        let mut converter = Converter::new(width, height, bit_depths, matrix, transfer, kept)?;
        converter.push(rgb, height)?;
        converter.finish()
    };
    if let Some(planes) = run(1..2)? {
        return Ok(planes);
    }
    run(2..NUM_ITERATIONS)?.ok_or(SharpYuvError::InvalidArgument)
}

impl<S> RgbSource<'_, S> {
    /// Whether `len` samples of a channel hold `rows` rows of `width`.
    fn fits(&self, len: usize, width: usize, rows: usize) -> bool {
        let Some(row) = (width - 1).checked_mul(self.step) else {
            return false;
        };
        let last = (rows - 1).checked_mul(self.stride);
        let end = last.and_then(|last| last.checked_add(row)?.checked_add(1));
        self.step > 0 && row < self.stride && end.is_some_and(|end| end <= len)
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::picture as oracle;

    use super::*;
    use crate::dsp::picture::test_util::Random;

    /// Converts an image, a number of pairs of rows at a time that `pairs` gives.
    fn convert_pairs<S: Sample, D: Sample + Zeroable>(
        rgb: &RgbSource<'_, S>,
        (width, height): (usize, usize),
        yuv_bit_depth: u32,
        matrix: &ConversionMatrix,
        transfer: TransferFunction,
        mut pairs: impl FnMut() -> usize,
    ) -> Result<YuvPlanes<D>, SharpYuvError> {
        let bit_depths = [rgb.bit_depth, yuv_bit_depth];
        let kept = Converter::<D>::ALL;
        let mut converter = Converter::new(width, height, bit_depths, matrix, transfer, kept)?;
        let mut y = 0;
        while y < height {
            let rows = pairs().saturating_mul(2).min(height - y);
            let [r, g, b] = [rgb.r, rgb.g, rgb.b].map(|channel| &channel[y * rgb.stride..]);
            converter.push(&RgbSource { r, g, b, ..*rgb }, rows)?;
            y += rows;
        }
        Ok(converter.finish()?.expect("all are kept"))
    }

    #[test]
    fn eight_bits_match_libwebp() {
        let mut random = Random::new(1);
        let mut noise = Random::new(3);
        for (width, height) in [
            (1, 1),
            (2, 1),
            (1, 2),
            (3, 3),
            (9, 5),
            (16, 16),
            (37, 21),
            (64, 64),
        ] {
            let random = random.bytes(3 * width * height);
            // Iterations stop at different ones for these.
            let flat = vec![90; 3 * width * height];
            let smooth = |i: usize| (i % (3 * width) + i / width) as u8 / 2;
            let smooth: Vec<u8> = (0..3 * width * height).map(smooth).collect();
            for rgb in [random, flat, smooth] {
                for matrix_type in MatrixType::ALL {
                    let matrix = matrix_type.matrix();
                    let expected =
                        oracle::sharp_yuv_convert_8(&rgb, width, height, &matrix.coefficients());
                    let source = RgbSource {
                        r: &rgb,
                        g: &rgb[1..],
                        b: &rgb[2..],
                        step: 3,
                        stride: 3 * width,
                        bit_depth: 8,
                    };
                    let transfer = TransferFunction::Srgb;
                    let whole = convert(&source, width, height, 8, matrix, transfer).unwrap();
                    let pairs = || 1 + noise.below(3) as usize;
                    let size = (width, height);
                    let pairs = convert_pairs(&source, size, 8, matrix, transfer, pairs).unwrap();
                    for YuvPlanes::<u8> { y, u, v } in [whole, pairs] {
                        assert!([y, u, v] == expected, "{width}x{height} {matrix_type:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn high_bit_depths_match_libwebp() {
        let mut random = Random::new(2);
        let (width, height) = (19_usize, 10_usize);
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
                    let source = RgbSource {
                        r: &rgb,
                        g: &rgb[1..],
                        b: &rgb[2..],
                        step: 3,
                        stride: 3 * width,
                        bit_depth: rgb_bit_depth,
                    };
                    let YuvPlanes::<u16> { y, u, v } =
                        convert(&source, width, height, yuv_bit_depth, matrix, transfer).unwrap();
                    assert!(
                        [y, u, v] == expected,
                        "{rgb_bit_depth} to {yuv_bit_depth} bits, {transfer:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn rows_that_do_not_fit_are_refused() {
        let rgb = [0_u8; 3 * 4 * 5];
        let new = || {
            let matrix = MatrixType::WebP.matrix();
            let kept = Converter::<u8>::ALL;
            Converter::<u8>::new(4, 5, [8, 8], matrix, TransferFunction::Srgb, kept).unwrap()
        };
        let source = |len: usize, stride: usize| RgbSource {
            r: &rgb[..len - 2],
            g: &rgb[1..len - 1],
            b: &rgb[2..len],
            step: 3,
            stride,
            bit_depth: 8,
        };
        let refused = Err(SharpYuvError::InvalidArgument);
        assert_eq!(new().push(&source(60, 12), 5), Ok(()));
        assert_eq!(new().push(&source(59, 12), 5), refused);
        assert_eq!(new().push(&source(60, 13), 5), refused);
        assert_eq!(new().push(&source(60, 0), 5), refused);
        // Too many, an odd number before the end, and too few.
        assert_eq!(new().push(&source(60, 1), 6), refused);
        assert_eq!(new().push(&source(60, 12), 3), refused);
        let mut converter = new();
        assert_eq!(converter.push(&source(60, 12), 4), Ok(()));
        assert_eq!(converter.finish().map(|_| ()), refused);
    }
}
