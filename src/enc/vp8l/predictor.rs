// Ported from libwebp 1.6.0 (4fa2191): src/enc/predictor_enc.c
//
// Copyright 2016 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the histograms are arrays of
// their own type; runs that need no change to the source are predicted by the
// batch kernels even when transparent pixels may be changed; costs leave out
// what is the same for all choices, and keep what is the same for several;
// channels that are constant around a tile are not predicted; the residuals of
// one channel in a large tile are counted in several histograms; only the counts
// that were used are reset for the smallest tiles; the cross-colour multipliers
// are chosen from the colours of a tile and their numbers when there are few; an
// image that has a byte for each pixel is predicted a few rows at a time, and its
// residuals are bytes again.

//! Image transform methods for the lossless encoder: the choice of the spatial
//! predictors and of the cross-colour multipliers, and their application.

use std::ops::Range;

use super::{
    color_cache::hash_pix,
    green_colors,
    pixels::{ColorTable, Pixel},
    try_vec,
};
use crate::{
    dsp::lossless_enc::{
        ARGB_BLACK, LOG_2_PRECISION_BITS, Multipliers, add_pixels, dsp, fast_slog2,
        near_lossless_bits, predict, sub_pixels, sub_sample_size,
    },
    enc::EncodeError,
};

/// The smallest size of a transform's tiles, as a power of two.
pub(super) const MIN_TRANSFORM_BITS: u32 = 2;
/// The largest size of a transform's tiles, as a power of two.
pub(super) const MAX_TRANSFORM_BITS: u32 = 9;

const SPATIAL_PREDICTOR_BIAS: i64 = 15 << LOG_2_PRECISION_BITS;
const PRED_LOW_EFFORT: usize = 11;
const MASK_ALPHA: u32 = 0xFF00_0000;
const NUM_PRED_MODES: usize = 14;
/// The size of a tile from which [`count_channel`] is worth its histograms.
const MIN_PIXELS_FOR_PARTS: usize = 256;

/// The histograms of the alpha, red, green and blue residuals.
type Histo = [[u32; 256]; 4];

//------------------------------------------------------------------------------
// Methods to calculate Entropy (Shannon).

/// The weights of the counts near zero in the bias: `exp_val`, which has a
/// scaling factor of 1/100, and what it decays to for each next symbol.
const fn bias_weights(exp_val: u64) -> [u64; SIGNIFICANT_SYMBOLS] {
    const EXP_DECAY_FACTOR: u64 = 6; // has a scaling factor of 1/10
    let mut weights = [0; SIGNIFICANT_SYMBOLS];
    let mut exp_val = exp_val << LOG_2_PRECISION_BITS;
    let mut i = 1;
    while i < SIGNIFICANT_SYMBOLS {
        weights[i] = exp_val;
        exp_val = (EXP_DECAY_FACTOR * exp_val + 5) / 10;
        i += 1;
    }
    weights
}

const SIGNIFICANT_SYMBOLS: usize = 256 >> 4;

/// Compute a bias for prediction entropy using a global heuristic to favor
/// values closer to 0. Hence the final negative sign.
fn prediction_cost_bias(
    counts: &[u32; 256],
    weight_0: u64,
    weights: &[u64; SIGNIFICANT_SYMBOLS],
) -> i64 {
    let mut bits = (weight_0 * u64::from(counts[0])) << LOG_2_PRECISION_BITS;
    for i in 1..SIGNIFICANT_SYMBOLS {
        let count = u64::from(counts[i].wrapping_add(counts[256 - i]));
        bits += (weights[i] * count + 50) / 100;
    }
    -(((bits + 5) / 10) as i64)
}

/// A histogram that others are added to, with the terms of its entropy.
struct Accumulated {
    counts: [u32; 256],
    /// `v * log2(v)` for each count.
    slog2: [u64; 256],
}

impl Accumulated {
    const NEW: Accumulated = Accumulated {
        counts: [0; 256],
        slog2: [0; 256],
    };

    /// Adds a histogram.
    fn add(&mut self, histo: &[u32; 256]) {
        let counts = self.counts.as_chunks_mut::<16>().0.iter_mut();
        let counts = counts.zip(self.slog2.as_chunks_mut::<16>().0);
        for (added, (counts, slog2)) in histo.as_chunks::<16>().0.iter().zip(counts) {
            // Most counts of a small tile are zero, in long runs.
            if added.iter().fold(0, |bits, &count| bits | count) == 0 {
                continue;
            }
            for (&added, (count, slog2)) in added.iter().zip(counts.iter_mut().zip(slog2)) {
                if added != 0 {
                    *count = count.wrapping_add(added);
                    *slog2 = fast_slog2(*count);
                }
            }
        }
    }

    /// `VP8LCombinedShannonEntropy(histo, self)`, less a value that is the
    /// same for all histograms with the same sum of counts.
    fn relative_entropy(&self, histo: &[u32; 256]) -> i64 {
        -((dsp().added_slog2)(histo, &self.counts, &self.slog2) as i64)
    }
}

/// The cost of a tile's residuals, up to a value that is the same for all of
/// its modes. The costs of the channels that are not known are filled in.
fn prediction_cost_spatial_histogram(
    accumulated: &[Accumulated; 4],
    tile: &Histo,
    channel_costs: &mut [Option<i64>; 4],
    mode: u32,
    left_mode: u32,
    above_mode: u32,
) -> i64 {
    const WEIGHTS: [u64; SIGNIFICANT_SYMBOLS] = bias_weights(94);
    let mut retval = 0;
    let channels = tile.iter().zip(accumulated).zip(channel_costs);
    for ((tile, accumulated), known) in channels {
        retval += *known.get_or_insert_with(|| {
            // Compute the new cost if 'tile' is added to 'accumulate' but also
            // add the cost of the current histogram to guide the spatial
            // predictor selection. Basically, favor low entropy, locally and
            // globally.
            prediction_cost_bias(tile, 1, &WEIGHTS) + accumulated.relative_entropy(tile)
        });
    }
    // Favor keeping the areas locally similar.
    if mode == left_mode {
        retval -= SPATIAL_PREDICTOR_BIAS;
    }
    if mode == above_mode {
        retval -= SPATIAL_PREDICTOR_BIAS;
    }
    retval
}

/// Counts the residuals of some of the channels.
#[inline]
fn update_histo(histo: &mut Histo, channels: [bool; 4], residuals: &[u32]) {
    let [alpha, red, green, blue] = histo;
    match channels {
        [with_alpha, true, true, true] => {
            for &argb in residuals {
                if with_alpha {
                    alpha[(argb >> 24) as usize] += 1;
                }
                red[((argb >> 16) & 0xFF) as usize] += 1;
                green[((argb >> 8) & 0xFF) as usize] += 1;
                blue[(argb & 0xFF) as usize] += 1;
            }
        }
        _ => {
            for (channel, counts) in histo.iter_mut().enumerate() {
                if channels[channel] {
                    for &argb in residuals {
                        counts[channel_of(argb, channel)] += 1;
                    }
                }
            }
        }
    }
}

/// Counts the residuals of a channel. Values next to each other go to separate
/// histograms, as an increment of a count that was just stored has to wait for
/// it.
#[inline]
fn count_channel(parts: &mut [[u32; 256]; 4], channel: usize, residuals: &[u32]) {
    let (groups, rest) = residuals.as_chunks::<4>();
    for group in groups {
        for (part, &argb) in parts.iter_mut().zip(group) {
            part[channel_of(argb, channel)] += 1;
        }
    }
    for &argb in rest {
        parts[0][channel_of(argb, channel)] += 1;
    }
}

/// The value of a channel, in the order of a [`Histo`].
#[inline]
fn channel_of(argb: u32, channel: usize) -> usize {
    ((argb << (8 * channel)) >> 24) as usize
}

//------------------------------------------------------------------------------
// Spatial transform functions.

/// The residuals of a run of the current row that starts at `x_start`. The
/// rows are one pixel longer than the image.
fn predict_batch(
    mode: usize,
    x_start: usize,
    y: usize,
    current: &[u32],
    upper: &[u32],
    out: &mut [u32],
) {
    let mut x_start = x_start;
    let mut out = out;
    if x_start == 0 {
        // ARGB_BLACK, or the top one.
        let pred = if y == 0 { ARGB_BLACK } else { upper[0] };
        out[0] = sub_pixels(current[0], pred);
        x_start = 1;
        out = &mut out[1..];
    }
    let num_pixels = out.len();
    if num_pixels == 0 {
        return;
    }
    let predictors_sub = &dsp().predictors_sub;
    let current = &current[x_start - 1..x_start + num_pixels];
    if y == 0 {
        // Left one.
        predictors_sub[1](current, &[], out);
    } else {
        let upper = &upper[x_start - 1..x_start + num_pixels + 1];
        predictors_sub[mode](current, upper, out);
    }
}

/// The same for transparent pixels, which take the red, green and blue of
/// their prediction, so that only alpha has a residual.
fn predict_transparent(
    mode: usize,
    x_start: usize,
    y: usize,
    current: &mut [u32],
    upper: &[u32],
    out: &mut [u32],
) {
    /// Predicts each pixel from the one before as changed.
    #[inline(always)]
    fn run(
        x_start: usize,
        current: &mut [u32],
        upper: &[u32],
        out: &mut [u32],
        predict: impl Fn(u32, u32, u32, u32) -> u32,
    ) {
        let mut left = current[x_start - 1];
        let current = &mut current[x_start..][..out.len()];
        let upper = upper[x_start - 1..].windows(3);
        for ((out, current), above) in out.iter_mut().zip(current).zip(upper) {
            let pred = predict(left, above[0], above[1], above[2]);
            *out = sub_pixels(*current, pred) & MASK_ALPHA;
            left = pred & !MASK_ALPHA;
            *current = left;
        }
    }

    if x_start == 0 {
        let pred = if y == 0 { ARGB_BLACK } else { upper[0] };
        out[0] = sub_pixels(current[0], pred) & MASK_ALPHA;
        current[0] = pred & !MASK_ALPHA;
        if out.len() > 1 {
            predict_transparent(mode, 1, y, current, upper, &mut out[1..]);
        }
        return;
    }
    macro_rules! run {
        ($mode:literal) => {
            run(
                x_start,
                current,
                upper,
                out,
                |left, top_left, top, top_right| predict($mode, left, top_left, top, top_right),
            )
        };
    }
    match if y == 0 { 1 } else { mode } {
        1 => run!(1),
        5 => run!(5),
        6 => run!(6),
        7 => run!(7),
        10 => run!(10),
        11 => run!(11),
        12 => run!(12),
        13 => run!(13),
        _ => {
            // The pixel to the left does not count.
            predict_batch(mode, x_start, y, current, upper, out);
            for (pixel, out) in current[x_start..].iter_mut().zip(out) {
                *pixel = sub_pixels(*pixel, *out) & !MASK_ALPHA;
                *out &= MASK_ALPHA;
            }
        }
    }
}

fn max_diff_between_pixels(p1: u32, p2: u32) -> u8 {
    let (p1, p2) = (p1.to_le_bytes(), p2.to_le_bytes());
    p1.iter()
        .zip(&p2)
        .fold(0, |max, (a, b)| max.max(a.abs_diff(*b)))
}

fn add_green_to_blue_and_red(argb: u32) -> u32 {
    let green = (argb >> 8) & 0xFF;
    let red_blue = (argb & 0x00FF_00FF) + ((green << 16) | green);
    (argb & 0xFF00_FF00) | (red_blue & 0x00FF_00FF)
}

/// The largest difference between each pixel and its four neighbours, for a
/// run of `width` pixels that starts at `start` in the image. The first and
/// the last of the run have none.
#[allow(
    clippy::needless_range_loop,
    reason = "the index is a position in several rows of the image"
)]
fn max_diffs_for_row(
    width: usize,
    stride: usize,
    argb: &[u32],
    start: usize,
    max_diffs: &mut [u8],
    used_subtract_green: bool,
) {
    if width <= 2 {
        return;
    }
    let read = |pos: usize| {
        if used_subtract_green {
            add_green_to_blue_and_red(argb[pos])
        } else {
            argb[pos]
        }
    };
    let mut current = read(start);
    let mut right = read(start + 1);
    for x in 1..width - 1 {
        let up = read(start + x - stride);
        let down = read(start + x + stride);
        let left = current;
        current = right;
        right = read(start + x + 1);
        max_diffs[x] = max_diff_between_pixels(current, up)
            .max(max_diff_between_pixels(current, down))
            .max(max_diff_between_pixels(current, left))
            .max(max_diff_between_pixels(current, right));
    }
}

/// Quantize the difference between the actual component value and its
/// prediction to a multiple of quantization, working modulo 256, taking care
/// not to cross a boundary (inclusive upper limit).
fn near_lossless_component(value: u8, predict: u8, boundary: u8, quantization: i32) -> u8 {
    let residual = i32::from(value.wrapping_sub(predict));
    let boundary_residual = i32::from(boundary.wrapping_sub(predict));
    let lower = residual & !(quantization - 1);
    let upper = lower + quantization;
    // Resolve ties towards a value closer to the prediction (i.e. towards
    // lower if value comes after prediction and towards upper otherwise).
    let bias = i32::from(i32::from(boundary.wrapping_sub(value)) < boundary_residual);
    if residual - lower < upper - residual + bias {
        // lower is closer to residual than upper.
        if residual > boundary_residual && lower <= boundary_residual {
            // Halve quantization step to avoid crossing boundary. This
            // midpoint is on the same side of boundary as residual because
            // midpoint >= residual (since lower is closer than upper) and
            // residual is above the boundary.
            return (lower + (quantization >> 1)) as u8;
        }
        lower as u8
    } else {
        // upper is closer to residual than lower.
        if residual <= boundary_residual && upper > boundary_residual {
            // Halve quantization step to avoid crossing boundary. This
            // midpoint is on the same side of boundary as residual because
            // midpoint <= residual (since upper is closer than lower) and
            // residual is below the boundary.
            return (lower + (quantization >> 1)) as u8;
        }
        upper as u8
    }
}

/// Quantize every component of the difference between the actual pixel value
/// and its prediction to a multiple of a quantization (a power of 2, not
/// larger than `max_quantization` which is a power of 2, smaller than
/// `max_diff`). Take care if value and predict have undergone subtract green,
/// which means that red and blue are represented as offsets from green.
fn near_lossless(
    value: u32,
    predict: u32,
    max_quantization: i32,
    max_diff: u8,
    used_subtract_green: bool,
) -> u32 {
    if max_diff <= 2 {
        return sub_pixels(value, predict);
    }
    let mut quantization = max_quantization;
    while quantization >= i32::from(max_diff) {
        quantization >>= 1;
    }
    let [value_b, value_g, value_r, value_a] = value.to_le_bytes();
    let [predict_b, predict_g, predict_r, predict_a] = predict.to_le_bytes();
    let a = if value_a == 0 || value_a == 0xFF {
        // Preserve transparency of fully transparent or fully opaque pixels.
        value_a.wrapping_sub(predict_a)
    } else {
        near_lossless_component(value_a, predict_a, 0xFF, quantization)
    };
    let g = near_lossless_component(value_g, predict_g, 0xFF, quantization);
    let (mut new_green, mut green_diff) = (0, 0);
    if used_subtract_green {
        // The green offset will be added to red and blue components during
        // decoding to obtain the actual red and blue values.
        new_green = predict_g.wrapping_add(g);
        // The amount by which green has been adjusted during quantization. It
        // is subtracted from red and blue for compensation, to avoid
        // accumulating two quantization errors in them.
        green_diff = new_green.wrapping_sub(value_g);
    }
    let r = near_lossless_component(
        value_r.wrapping_sub(green_diff),
        predict_r,
        0xFF - new_green,
        quantization,
    );
    let b = near_lossless_component(
        value_b.wrapping_sub(green_diff),
        predict_b,
        0xFF - new_green,
        quantization,
    );
    u32::from_le_bytes([b, g, r, a])
}

/// What stays the same while an image is predicted.
#[derive(Clone, Copy)]
struct Params {
    width: usize,
    height: usize,
    /// If above 1, near lossless processing is applied, quantizing residuals
    /// to multiples of quantization levels up to this one (the actual
    /// quantization level depends on smoothness near the given pixel).
    max_quantization: i32,
    exact: bool,
    used_subtract_green: bool,
}

/// Rows of context. The rows of pixels are one pixel longer than the image to
/// allow the top right pixel to point to the leftmost pixel of the next row
/// when at the right edge.
struct Scratch {
    upper_row: Vec<u32>,
    current_row: Vec<u32>,
    current_max_diffs: Vec<u8>,
    lower_max_diffs: Vec<u8>,
}

impl Scratch {
    fn new(width: usize) -> Result<Scratch, EncodeError> {
        Ok(Scratch {
            upper_row: try_vec(width + 1, 0)?,
            current_row: try_vec(width + 1, 0)?,
            current_max_diffs: try_vec(width, 0)?,
            lower_max_diffs: try_vec(width, 0)?,
        })
    }
}

/// Stores the difference between the pixels and their prediction in `out`.
/// In case of a lossy encoding, updates the source image to avoid propagating
/// the deviation further to pixels which depend on the current pixel for their
/// predictions.
fn get_residual(
    params: &Params,
    scratch: &mut Scratch,
    mode: usize,
    x_start: usize,
    y: usize,
    out: &mut [u32],
) {
    let Params {
        width,
        height,
        max_quantization,
        ..
    } = *params;
    let upper_row = &mut scratch.upper_row[..=width];
    let current_row = &mut scratch.current_row[..=width];
    if params.exact {
        predict_batch(mode, x_start, y, current_row, upper_row, out);
        return;
    }
    if max_quantization == 1 {
        // Only transparent pixels are changed.
        let mut start = 0;
        while start < out.len() {
            let x = x_start + start;
            let source = &current_row[x..x_start + out.len()];
            let is_opaque = source[0] & MASK_ALPHA != 0;
            let len = source
                .iter()
                .take_while(|&pixel| (pixel & MASK_ALPHA != 0) == is_opaque)
                .count();
            let out = &mut out[start..start + len];
            if is_opaque {
                predict_batch(mode, x, y, current_row, upper_row, out);
            } else {
                // The prediction for the rightmost pixel of a row uses the
                // leftmost one, which may be in the same run, and which is
                // about to be changed to its own prediction.
                if x == 0 && y != 0 {
                    upper_row[width] = upper_row[0] & !MASK_ALPHA;
                }
                predict_transparent(mode, x, y, current_row, upper_row, out);
            }
            start += len;
        }
        return;
    }
    for (i, out) in out.iter_mut().enumerate() {
        let x = x_start + i;
        let pred = if y == 0 {
            if x == 0 {
                ARGB_BLACK
            } else {
                current_row[x - 1] // Left.
            }
        } else if x == 0 {
            upper_row[x] // Top.
        } else {
            predict(
                mode,
                current_row[x - 1],
                upper_row[x - 1],
                upper_row[x],
                upper_row[x + 1],
            )
        };
        let mut residual;
        if mode == 0 || y == 0 || y == height - 1 || x == 0 || x == width - 1 {
            residual = sub_pixels(current_row[x], pred);
        } else {
            residual = near_lossless(
                current_row[x],
                pred,
                max_quantization,
                scratch.current_max_diffs[x],
                params.used_subtract_green,
            );
            // Update the source image.
            current_row[x] = add_pixels(pred, residual);
            // x is never 0 here so we do not need to update upper_row like
            // below.
        }
        if current_row[x] & MASK_ALPHA == 0 {
            // If alpha is 0, cleanup RGB. We can choose the RGB values of the
            // residual for best compression. The prediction of alpha itself
            // can be non-zero and must be kept though. We choose RGB of the
            // residual to be 0.
            residual &= MASK_ALPHA;
            // Update the source image.
            current_row[x] = pred & !MASK_ALPHA;
            // The prediction for the rightmost pixel in a row uses the
            // leftmost pixel in that row as its top-right context pixel. Hence
            // if we change the leftmost pixel of current_row, the
            // corresponding change must be applied to upper_row as well where
            // top-right context is being read from.
            if x == 0 && y != 0 {
                upper_row[width] = current_row[0];
            }
        }
        *out = residual;
    }
}

/// Some rows of an image, from one of them on.
#[derive(Clone, Copy)]
struct Rows<'a> {
    first: usize,
    argb: &'a [u32],
}

impl Rows<'_> {
    /// Where a row starts.
    #[inline]
    fn start_of(self, y: usize, width: usize) -> usize {
        (y - self.first) * width
    }
}

/// An image to find predictors for.
enum Image<'a> {
    Argb(&'a [u32]),
    /// The bytes that stand for its pixels, and room for the colours of some
    /// rows.
    Bytes {
        bytes: &'a [u8],
        colors: &'a ColorTable,
        argb: Vec<u32>,
    },
}

impl Image<'_> {
    /// The rows of a range, and maybe more.
    fn rows(&mut self, range: Range<usize>, width: usize) -> Result<Rows<'_>, EncodeError> {
        match self {
            Image::Argb(argb) => Ok(Rows { first: 0, argb }),
            Image::Bytes {
                bytes,
                colors,
                argb,
            } => {
                let bytes = &bytes[range.start * width..range.end * width];
                argb.clear();
                argb.try_reserve_exact(bytes.len())
                    .map_err(|_| EncodeError::OutOfMemory)?;
                argb.extend(bytes.iter().map(|&byte| byte.color(colors)));
                Ok(Rows {
                    first: range.start,
                    argb,
                })
            }
        }
    }
}

/// The histograms of every sampling. A sampling has one of each mode.
struct Search {
    all_argb: Vec<Histo>,
    all_accumulated_argb: Vec<[Accumulated; 4]>,
    all_pred_histos: Vec<[u32; NUM_PRED_MODES]>,
    /// The mode of every tile of a sampling.
    all_modes: Vec<Vec<u32>>,
    /// For the current tile of every sampling, the channels whose histograms
    /// are the same for all modes but the first.
    all_same: Vec<[bool; 4]>,
    /// The residuals of each mode in a tile of the smallest size, and one for
    /// the constant channels: they tell which counts to reset, as there are few.
    small_tile: [[u32; SMALL_TILE_SIZE * SMALL_TILE_SIZE + 1]; NUM_PRED_MODES],
}

/// The size of the smallest tiles.
const SMALL_TILE_SIZE: usize = 1 << MIN_TRANSFORM_BITS;

/// Which channels have one value in all pixels a prediction of a tile may read,
/// and so no residual but for the first mode, which predicts [`ARGB_BLACK`].
///
/// Those that this mode predicts too are always found. Others are not at the
/// edges of the image, where it predicts from the neighbours.
fn constant_channels(
    rows: Rows<'_>,
    width: usize,
    (start_x, start_y): (usize, usize),
    (max_x, max_y): (usize, usize),
) -> [bool; 4] {
    let argb = rows.argb;
    let first = argb[rows.start_of(start_y, width) + start_x];
    let mut different = 0;
    for y in start_y.saturating_sub(1)..start_y + max_y {
        // With a pixel to the left and one to the right, which is the first of
        // the next row at the end of a row.
        let start = rows.start_of(y, width) + start_x;
        let end = (start + max_x + 1).min(argb.len());
        let row = &argb[start.saturating_sub(1)..end];
        different |= row.iter().fold(0, |bits, &pixel| bits | (pixel ^ first));
    }
    let inside = start_x > 0 && start_y > 0;
    std::array::from_fn(|channel| {
        channel_of(different, channel) == 0
            && (inside || channel_of(first ^ ARGB_BLACK, channel) == 0)
    })
}

/// The mode in a pixel of the predictor image.
fn mode_of(pixel: u32) -> u32 {
    (pixel >> 8) & 0xFF
}

impl Search {
    /// Resets the histograms of the tiles up to a sampling, which are finished.
    fn reset(&mut self, subsampling_index: usize, tile_size: usize) {
        self.all_same[..=subsampling_index].fill([true; 4]);
        let mut finished = &mut self.all_argb[..NUM_PRED_MODES * (subsampling_index + 1)];
        if tile_size == SMALL_TILE_SIZE {
            let (first, others) = finished.split_at_mut(NUM_PRED_MODES);
            for (histo, residuals) in first.iter_mut().zip(&self.small_tile) {
                for &argb in residuals {
                    for (channel, counts) in histo.iter_mut().enumerate() {
                        counts[channel_of(argb, channel)] = 0;
                    }
                }
            }
            finished = others;
        }
        finished.fill([[0; 256]; 4]);
    }

    /// Find and store the best predictor for a tile at a subsampling.
    fn get_best_predictor_for_tile(
        &mut self,
        subsampling_index: usize,
        tile_x: usize,
        tile_y: usize,
        tiles_per_row: usize,
    ) {
        let accumulated_argb = &mut self.all_accumulated_argb[subsampling_index];
        let modes = &mut self.all_modes[subsampling_index];
        let pred_histos = &mut self.all_pred_histos[subsampling_index];
        let histos = &self.all_argb[subsampling_index * NUM_PRED_MODES..][..NUM_PRED_MODES];
        let position = tile_y * tiles_per_row + tile_x;
        // Prediction modes of the left and above neighbor tiles.
        let left_mode = if tile_x > 0 {
            mode_of(modes[position - 1])
        } else {
            0xFF
        };
        let above_mode = if tile_y > 0 {
            mode_of(modes[position - tiles_per_row])
        } else {
            0xFF
        };
        let mut best_diff = i64::MAX;
        let mut best_mode = 0;
        let same = &self.all_same[subsampling_index];
        let mut channel_costs = [None; 4];
        for (mode, histo_argb) in histos.iter().enumerate() {
            for (cost, &same) in channel_costs.iter_mut().zip(same) {
                if mode <= 1 || !same {
                    *cost = None;
                }
            }
            let cur_diff = prediction_cost_spatial_histogram(
                accumulated_argb,
                histo_argb,
                &mut channel_costs,
                mode as u32,
                left_mode,
                above_mode,
            );
            if cur_diff < best_diff {
                best_diff = cur_diff;
                best_mode = mode;
            }
        }
        // Update the accumulated histogram.
        for (histo, accumulated) in histos[best_mode].iter().zip(accumulated_argb) {
            accumulated.add(histo);
        }
        modes[position] = ARGB_BLACK | ((best_mode as u32) << 8);
        pred_histos[best_mode] += 1;
    }

    /// Computes the residuals for the different predictors.
    fn compute_residuals_for_tile(
        &mut self,
        params: &Params,
        scratch: &mut Scratch,
        (tile_x, tile_y): (usize, usize),
        min_bits: u32,
        update_up_to_index: usize,
        image_rows: Rows<'_>,
    ) {
        let argb = image_rows.argb;
        let Params { width, height, .. } = *params;
        let start_x = tile_x << min_bits;
        let start_y = tile_y << min_bits;
        let tile_size = 1 << min_bits;
        let max_y = tile_size.min(height - start_y);
        let max_x = tile_size.min(width - start_x);
        // Whether there exist columns just outside the tile.
        let have_left = usize::from(start_x > 0);
        // Position and size of the strip covering the tile and adjacent
        // columns if they exist.
        let context_start_x = start_x - have_left;
        let context_width = max_x + have_left + usize::from(max_x < width - start_x);
        let mut residuals = [0; 1 << MAX_TRANSFORM_BITS];
        let residuals = &mut residuals[..max_x];
        let Search {
            all_argb,
            all_same,
            small_tile,
            ..
        } = self;
        let mut keep = |mode: usize, start: usize, residuals: &[u32]| {
            if tile_size == SMALL_TILE_SIZE {
                small_tile[mode][start..][..residuals.len()].copy_from_slice(residuals);
            }
        };
        let start_of_row = |y: usize| 1 + (y - start_y) * SMALL_TILE_SIZE;
        // The histograms of the samplings that the residuals are counted for.
        let histos = &mut all_argb[..(update_up_to_index + 1) * NUM_PRED_MODES];
        let histos = histos.as_chunks_mut::<NUM_PRED_MODES>().0;
        // Where no pixel of the tile changes, the image can stand for the rows
        // of context.
        let start_of = |y: usize| image_rows.start_of(y, width);
        let mut rows = argb[start_of(start_y)..].chunks(width).take(max_y);
        if params.exact
            || (params.max_quantization == 1
                && rows.all(|row| {
                    let opaque = |alpha, &pixel: &u32| alpha & (pixel & MASK_ALPHA != 0);
                    row[start_x..start_x + max_x].iter().fold(true, opaque)
                }))
        {
            let start = (start_x, start_y);
            let constant = constant_channels(image_rows, width, start, (max_x, max_y));
            for same in &mut *all_same {
                for (same, constant) in same.iter_mut().zip(constant) {
                    *same &= constant;
                }
            }
            let varying = constant.map(|constant| !constant);
            if constant != [false; 4] {
                let first = sub_pixels(argb[start_of(start_y) + start_x], ARGB_BLACK);
                let count = (max_x * max_y) as u32;
                // It is zero for the other modes.
                keep(0, 0, &[first]);
                for histos in &mut *histos {
                    for (mode, histo) in histos.iter_mut().enumerate() {
                        let residual = if mode == 0 { first } else { 0 };
                        for channel in (0..4).filter(|&channel| constant[channel]) {
                            histo[channel][channel_of(residual, channel)] += count;
                        }
                    }
                }
                if constant == [true; 4] {
                    return;
                }
            }
            let only_varying = match varying {
                [true, false, false, false] => Some(0),
                [false, true, false, false] => Some(1),
                [false, false, true, false] => Some(2),
                [false, false, false, true] => Some(3),
                _ => None,
            };
            if let Some(channel) = only_varying
                && let [histos] = &mut *histos
                && max_x * max_y >= MIN_PIXELS_FOR_PARTS
            {
                for (mode, histo) in histos.iter_mut().enumerate() {
                    let mut parts = [[0; 256]; 4];
                    for y in start_y..start_y + max_y {
                        let current = &argb[start_of(y)..];
                        let upper = if y > 0 { &argb[start_of(y - 1)..] } else { &[] };
                        predict_batch(mode, start_x, y, current, upper, residuals);
                        count_channel(&mut parts, channel, residuals);
                    }
                    for part in &parts {
                        (dsp().add_vector_eq)(part, &mut histo[channel]);
                    }
                }
                return;
            }
            for y in start_y..start_y + max_y {
                let current = &argb[start_of(y)..];
                let upper = if y > 0 { &argb[start_of(y - 1)..] } else { &[] };
                for mode in 0..NUM_PRED_MODES {
                    predict_batch(mode, start_x, y, current, upper, residuals);
                    keep(mode, start_of_row(y), residuals);
                    for histos in &mut *histos {
                        update_histo(&mut histos[mode], varying, residuals);
                    }
                }
            }
            return;
        }
        all_same.fill([false; 4]);
        for mode in 0..NUM_PRED_MODES {
            if start_y > 0 {
                // Read the row above the tile which will become the first
                // upper_row. Include a pixel to the left if it exists; include
                // a pixel to the right in all cases (wrapping to the leftmost
                // pixel of the next row if it does not exist).
                let len = max_x + have_left + 1;
                let src = &argb[start_of(start_y - 1) + context_start_x..][..len];
                scratch.current_row[context_start_x..][..len].copy_from_slice(src);
            }
            for y in start_y..start_y + max_y {
                std::mem::swap(&mut scratch.upper_row, &mut scratch.current_row);
                // Read current_row. Include a pixel to the left if it exists;
                // include a pixel to the right in all cases except at the
                // bottom right corner of the image (wrapping to the leftmost
                // pixel of the next row if it does not exist in the current
                // row).
                let start = start_of(y) + context_start_x;
                let len = max_x + have_left + usize::from(y + 1 < height);
                scratch.current_row[context_start_x..][..len]
                    .copy_from_slice(&argb[start..][..len]);
                if params.max_quantization > 1 && y >= 1 && y + 1 < height {
                    max_diffs_for_row(
                        context_width,
                        width,
                        argb,
                        start,
                        &mut scratch.current_max_diffs[context_start_x..],
                        params.used_subtract_green,
                    );
                }

                get_residual(params, scratch, mode, start_x, y, residuals);
                keep(mode, start_of_row(y), residuals);
                for histos in &mut *histos {
                    update_histo(&mut histos[mode], [true; 4], residuals);
                }
            }
        }
    }
}

/// Converts pixels of the image to residuals with respect to predictions.
fn copy_image_with_prediction(
    params: &Params,
    scratch: &mut Scratch,
    bits: u32,
    modes: &[u32],
    argb: &mut [u32],
    low_effort: bool,
) {
    let Params { width, height, .. } = *params;
    let tiles_per_row = sub_sample_size(width, bits);
    for y in 0..height {
        std::mem::swap(&mut scratch.upper_row, &mut scratch.current_row);
        let start = y * width;
        let len = width + usize::from(y + 1 < height);
        scratch.current_row[..len].copy_from_slice(&argb[start..][..len]);

        if low_effort {
            predict_batch(
                PRED_LOW_EFFORT,
                0,
                y,
                &scratch.current_row,
                &scratch.upper_row,
                &mut argb[start..][..width],
            );
            continue;
        }
        if params.max_quantization > 1 {
            // Compute max_diffs for the lower row now, because that needs the
            // contents of argb for the current row, which we will overwrite
            // with residuals before proceeding with the next row.
            std::mem::swap(&mut scratch.current_max_diffs, &mut scratch.lower_max_diffs);
            if y + 2 < height {
                max_diffs_for_row(
                    width,
                    width,
                    argb,
                    start + width,
                    &mut scratch.lower_max_diffs,
                    params.used_subtract_green,
                );
            }
        }
        let modes = &modes[(y >> bits) * tiles_per_row..][..tiles_per_row];
        let row = &mut argb[start..][..width];
        for (tile_x, (out, &mode)) in row.chunks_mut(1 << bits).zip(modes).enumerate() {
            let mode = mode_of(mode) as usize;
            get_residual(params, scratch, mode, tile_x << bits, y, out);
        }
    }
}

/// `VP8LOptimizeSampling`: checks whether `image` can be subsampled by finding
/// the biggest power of 2 squares of uniform value it is made out of. Returns
/// the new sampling.
pub(super) fn optimize_sampling(
    image: &mut [u32],
    full_width: usize,
    full_height: usize,
    bits: u32,
    max_bits: u32,
) -> u32 {
    let old_width = sub_sample_size(full_width, bits);
    let old_height = sub_sample_size(full_height, bits);
    let mut best_bits = bits;
    // Check rows first.
    while best_bits < max_bits {
        let square_size = 1 << (best_bits - bits);
        // Check the first lines of consecutive line groups.
        let is_good = (0..old_height.saturating_sub(square_size))
            .step_by(2 * square_size)
            .all(|y| {
                image[y * old_width..][..old_width]
                    == image[(y + square_size) * old_width..][..old_width]
            });
        if !is_good {
            break;
        }
        best_bits += 1;
    }

    // Check columns.
    while best_bits > bits {
        let square_size = 1 << (best_bits - bits);
        let is_good = image[..old_width * old_height]
            .chunks_exact(old_width)
            .all(|row| {
                row.chunks(square_size)
                    .all(|square| square.iter().all(|&value| value == square[0]))
            });
        if is_good {
            break;
        }
        best_bits -= 1;
    }
    if best_bits == bits {
        return bits;
    }

    // Subsample the image.
    let square_size = 1 << (best_bits - bits);
    let width = sub_sample_size(full_width, best_bits);
    let height = sub_sample_size(full_height, best_bits);
    for y in 0..height {
        for x in 0..width {
            image[y * width + x] = image[square_size * (y * old_width + x)];
        }
    }
    best_bits
}

/// Computes the best predictor image.
/// Finds the best predictors per tile. Once done, finds the best predictor
/// image sampling.
/// The following requires some glossary:
/// - a tile is a square of side 2^min_bits pixels.
/// - a super-tile of a tile is a square of side 2^bits pixels with bits in
///   `[min_bits+1, max_bits]`.
/// - the max-tile of a tile is the square of 2^max_bits pixels containing it.
///   If this max-tile crosses the border of an image, it is cropped.
/// - tile, super-tiles and max_tile are aligned on powers of 2 in the original
///   image.
/// - coordinates for tile, super-tile, max-tile are respectively named
///   tile_x, super_tile_x, max_tile_x at their bit scale.
/// - in the max-tile, a tile has local coordinates (local_tile_x,
///   local_tile_y).
///
/// The tiles are processed in the following zigzag order to complete the
/// super-tiles as soon as possible:
/// ```text
///   1  2|  5  6
///   3  4|  7  8
/// --------------
///   9 10| 13 14
///  11 12| 15 16
/// ```
/// When computing the residuals for a tile, the histogram of the above
/// super-tile is updated. If this super-tile is finished, its histogram is
/// used to update the histogram of the next super-tile and so on up to the
/// max-tile.
fn get_best_predictors_and_sub_sampling(
    params: &Params,
    scratch: &mut Scratch,
    min_bits: u32,
    max_bits: u32,
    mut image: Image<'_>,
) -> Result<(Vec<u32>, u32), EncodeError> {
    let Params { width, height, .. } = *params;
    let tiles_per_row = sub_sample_size(width, min_bits);
    let tiles_per_col = sub_sample_size(height, min_bits);
    let max_subsampling_index = (max_bits - min_bits) as usize;
    let num_samplings = max_subsampling_index + 1;
    let mut search = Search {
        all_argb: try_vec(num_samplings * NUM_PRED_MODES, [[0; 256]; 4])?,
        all_accumulated_argb: (0..num_samplings).map(|_| [Accumulated::NEW; 4]).collect(),
        all_pred_histos: vec![[0; NUM_PRED_MODES]; num_samplings],
        all_modes: (min_bits..=max_bits)
            .map(|bits| {
                try_vec(
                    sub_sample_size(width, bits) * sub_sample_size(height, bits),
                    0,
                )
            })
            .collect::<Result<_, _>>()?,
        all_same: vec![[true; 4]; num_samplings],
        small_tile: [[0; SMALL_TILE_SIZE * SMALL_TILE_SIZE + 1]; NUM_PRED_MODES],
    };
    let max_tile_size = 1 << max_subsampling_index; // in tile size
    // When using the residuals of a tile for its super-tiles, you can either:
    // - use each residual to update the histogram of the super-tile, with a
    //   cost of 4 * (1<<n)^2 increment operations (4 for the number of
    //   channels, and (1<<n)^2 for the number of pixels in the tile)
    // - use the histogram of the tile to update the histogram of the
    //   super-tile, with a cost of 1024 (the size of the histograms)
    // The first method is therefore faster until n==4. 'update_up_to_index'
    // defines the maximum subsampling_index for which the residuals should be
    // individually added to the super-tile histogram.
    let update_up_to_index = (max_bits.min(4).max(min_bits) - min_bits) as usize;
    // Coordinates in the max-tile in tile units.
    let (mut local_tile_x, mut local_tile_y) = (0, 0);
    let (mut max_tile_x, mut max_tile_y) = (0, 0);
    let (mut tile_x, mut tile_y) = (0, 0);

    // The rows of a max-tile, with the one above and the one below.
    let rows_of = |max_tile_y: usize| {
        let start = max_tile_y << max_bits;
        start.saturating_sub(1)..(start + (1 << max_bits) + 1).min(height)
    };
    let mut rows = image.rows(rows_of(0), width)?;

    while tile_y < tiles_per_col {
        search.compute_residuals_for_tile(
            params,
            scratch,
            (tile_x, tile_y),
            min_bits,
            update_up_to_index,
            rows,
        );

        // Update all the super-tiles that are complete.
        let mut subsampling_index = 0;
        loop {
            let super_tiles_per_row = sub_sample_size(width, min_bits + subsampling_index as u32);
            search.get_best_predictor_for_tile(
                subsampling_index,
                tile_x >> subsampling_index,
                tile_y >> subsampling_index,
                super_tiles_per_row,
            );
            if subsampling_index == max_subsampling_index {
                break;
            }

            // Update the following super-tile histogram if it has not been
            // updated yet.
            let next = subsampling_index + 1;
            if next > update_up_to_index {
                let (from, to) = search.all_argb.split_at_mut(next * NUM_PRED_MODES);
                (dsp().add_vector_eq)(
                    from[subsampling_index * NUM_PRED_MODES..]
                        .as_flattened()
                        .as_flattened(),
                    to[..NUM_PRED_MODES].as_flattened_mut().as_flattened_mut(),
                );
            }
            // Check whether the super-tile is not complete (if the smallest
            // tile is not at the end of a line/column or at the beginning of a
            // super-tile of size (1 << subsampling_index)).
            let ends = |last: bool, local: usize| last || (local + 1).is_multiple_of(1 << next);
            if !(ends(tile_x == tiles_per_row - 1, local_tile_x)
                && ends(tile_y == tiles_per_col - 1, local_tile_y))
            {
                // subsampling_index is the index of the last finished
                // super-tile.
                break;
            }
            subsampling_index = next;
        }
        // Reset all the histograms belonging to finished tiles.
        search.reset(subsampling_index, 1 << min_bits);

        if subsampling_index == max_subsampling_index {
            // If a new max-tile is started.
            if tile_x == tiles_per_row - 1 {
                max_tile_x = 0;
                max_tile_y += 1;
                if max_tile_y << max_bits < height {
                    rows = image.rows(rows_of(max_tile_y), width)?;
                }
            } else {
                max_tile_x += 1;
            }
            local_tile_x = 0;
            local_tile_y = 0;
        } else {
            // Proceed with the Z traversal.
            let mut coord_x = local_tile_x >> subsampling_index;
            let mut coord_y = local_tile_y >> subsampling_index;
            if tile_x == tiles_per_row - 1 && coord_x % 2 == 0 {
                coord_y += 1;
            } else if coord_x % 2 == 0 {
                coord_x += 1;
            } else {
                // Z traversal.
                coord_y += 1;
                coord_x -= 1;
            }
            local_tile_x = coord_x << subsampling_index;
            local_tile_y = coord_y << subsampling_index;
        }
        tile_x = max_tile_x * max_tile_size + local_tile_x;
        tile_y = max_tile_y * max_tile_size + local_tile_y;
    }

    // Figure out the best sampling.
    let shannon_entropy = dsp().shannon_entropy;
    let mut best_cost = i64::MAX;
    let mut best_index = 0;
    let costs = search
        .all_pred_histos
        .iter()
        .zip(&search.all_accumulated_argb);
    for (subsampling_index, (pred_histos, accumulated)) in costs.enumerate() {
        let mut cost = shannon_entropy(pred_histos) as i64;
        for plane in accumulated {
            cost += shannon_entropy(&plane.counts) as i64;
        }
        if cost < best_cost {
            best_cost = cost;
            best_index = subsampling_index;
        }
    }
    let mut modes = search.all_modes.swap_remove(best_index);
    let best_bits = optimize_sampling(
        &mut modes,
        width,
        height,
        min_bits + best_index as u32,
        MAX_TRANSFORM_BITS,
    );
    Ok((modes, best_bits))
}

/// `VP8LResidualImage`: finds the best predictor for each tile, and converts
/// the image to residuals with respect to predictions. If
/// `near_lossless_quality < 100`, applies near lossless processing, shaving
/// off more bits of residuals for lower qualities. Returns the predictor image
/// and its sampling.
#[expect(clippy::too_many_arguments, reason = "the settings of the original")]
pub(super) fn residual_image(
    width: usize,
    height: usize,
    min_bits: u32,
    max_bits: u32,
    low_effort: bool,
    argb: &mut [u32],
    near_lossless_quality: u8,
    exact: bool,
    used_subtract_green: bool,
) -> Result<(Vec<u32>, u32), EncodeError> {
    let params = Params {
        width,
        height,
        max_quantization: 1 << near_lossless_bits(near_lossless_quality),
        exact,
        used_subtract_green,
    };
    let mut scratch = Scratch::new(width)?;
    let (modes, best_bits) = if low_effort {
        let tiles = sub_sample_size(width, max_bits) * sub_sample_size(height, max_bits);
        let modes = try_vec(tiles, ARGB_BLACK | ((PRED_LOW_EFFORT as u32) << 8))?;
        (modes, max_bits)
    } else {
        let image = Image::Argb(argb);
        get_best_predictors_and_sub_sampling(&params, &mut scratch, min_bits, max_bits, image)?
    };
    copy_image_with_prediction(&params, &mut scratch, best_bits, &modes, argb, low_effort);
    Ok((modes, best_bits))
}

/// The predictor of each tile, and the bits of the tile size.
type TileModes = (Vec<u32>, u32);

/// The same, without low effort, for an image that has a byte for each pixel. Its
/// colours only differ in the green channel, and their alpha is 0 or 255.
/// Transparent pixels keep their colour.
///
/// The bytes and their colours become those of the residuals. If there are too
/// many of these for bytes, the residuals are returned as colours too, and the
/// bytes are of no use.
pub(super) fn residual_bytes(
    width: usize,
    height: usize,
    min_bits: u32,
    max_bits: u32,
    bytes: &mut [u8],
    colors: &mut ColorTable,
) -> Result<(TileModes, Option<Vec<u32>>), EncodeError> {
    let params = Params {
        width,
        height,
        max_quantization: 1,
        exact: true,
        used_subtract_green: false,
    };
    let mut scratch = Scratch::new(width)?;
    let image = Image::Bytes {
        bytes,
        colors,
        argb: Vec::new(),
    };
    let (modes, bits) =
        get_best_predictors_and_sub_sampling(&params, &mut scratch, min_bits, max_bits, image)?;
    let used = copy_bytes_with_prediction(&params, &mut scratch, bits, &modes, bytes, colors)?;
    let argb = color_residuals(&params, bits, &modes, bytes, colors, &used)?;
    Ok(((modes, bits), argb))
}

/// The greens that the residuals of an image have, without and with an alpha.
type UsedGreens = [[bool; 256]; 2];

/// Replaces the bytes that stand for pixels by the green of their residuals.
fn copy_bytes_with_prediction(
    params: &Params,
    scratch: &mut Scratch,
    bits: u32,
    modes: &[u32],
    bytes: &mut [u8],
    colors: &ColorTable,
) -> Result<UsedGreens, EncodeError> {
    let Params { width, height, .. } = *params;
    let tiles_per_row = sub_sample_size(width, bits);
    let mut used = [[false; 256]; 2];
    let mut residuals = try_vec(width, 0u32)?;
    for y in 0..height {
        std::mem::swap(&mut scratch.upper_row, &mut scratch.current_row);
        let start = y * width;
        let len = width + usize::from(y + 1 < height);
        for (pixel, &byte) in scratch.current_row.iter_mut().zip(&bytes[start..][..len]) {
            *pixel = byte.color(colors);
        }
        let modes = &modes[(y >> bits) * tiles_per_row..][..tiles_per_row];
        for (tile_x, (out, &mode)) in residuals.chunks_mut(1 << bits).zip(modes).enumerate() {
            let mode = mode_of(mode) as usize;
            get_residual(params, scratch, mode, tile_x << bits, y, out);
        }
        for (byte, &residual) in bytes[start..].iter_mut().zip(&residuals) {
            debug_assert_eq!(residual & 0xFEFF_00FF, 0);
            *byte = (residual >> 8) as u8;
            used[(residual >> 24 & 1) as usize][usize::from(*byte)] = true;
        }
    }
    Ok(used)
}

/// Makes `colors` those of the residuals, whose green the bytes are.
///
/// The residuals of transparent pixels that are predicted from
/// [`ARGB_BLACK`] have an alpha of one. If others have the same green, they get
/// a byte that no pixel has. If there are none left, the residuals are returned
/// as colours.
fn color_residuals(
    params: &Params,
    bits: u32,
    modes: &[u32],
    bytes: &mut [u8],
    colors: &mut ColorTable,
    used: &UsedGreens,
) -> Result<Option<Vec<u32>>, EncodeError> {
    const ALPHA: u32 = 0x0100_0000;
    let Params { width, height, .. } = *params;
    *colors = green_colors(0);
    let [plain, with_alpha] = used;
    let mut free = (0..=255u8).filter(|&byte| {
        let byte = usize::from(byte);
        !plain[byte] && !with_alpha[byte]
    });
    let mut stand_ins: [u8; 256] = std::array::from_fn(|byte| byte as u8);
    let mut enough = true;
    for green in (0..256).filter(|&green| with_alpha[green]) {
        if plain[green] {
            match free.next() {
                Some(byte) => stand_ins[green] = byte,
                None => enough = false,
            }
        }
        colors[usize::from(stand_ins[green])] = ALPHA | (green as u32) << 8;
    }
    if enough && !(0..256).any(|green| plain[green] && with_alpha[green]) {
        return Ok(None);
    }

    // The first pixel, and those of the tiles with the first mode but for the
    // first row and column, which have modes of their own.
    let tiles_per_row = sub_sample_size(width, bits);
    let for_each_with_alpha = |f: &mut dyn FnMut(Range<usize>)| {
        f(0..1);
        for y in 1..height {
            let modes = &modes[(y >> bits) * tiles_per_row..][..tiles_per_row];
            for (tile_x, _) in modes
                .iter()
                .enumerate()
                .filter(|&(_, &mode)| mode_of(mode) == 0)
            {
                let start = (tile_x << bits).max(1);
                let end = ((tile_x + 1) << bits).min(width);
                f(y * width + start.min(end)..y * width + end);
            }
        }
    };
    if enough {
        for_each_with_alpha(&mut |range| {
            for byte in &mut bytes[range] {
                *byte = stand_ins[usize::from(*byte)];
            }
        });
        return Ok(None);
    }
    let mut argb = Vec::new();
    argb.try_reserve_exact(bytes.len())
        .map_err(|_| EncodeError::OutOfMemory)?;
    argb.extend(bytes.iter().map(|&green| u32::from(green) << 8));
    for_each_with_alpha(&mut |range| {
        for pixel in &mut argb[range] {
            *pixel |= ALPHA;
        }
    });
    Ok(Some(argb))
}

//------------------------------------------------------------------------------
// Color transform functions.

fn color_code_to_multipliers(color_code: u32) -> Multipliers {
    Multipliers {
        green_to_red: color_code as u8,
        green_to_blue: (color_code >> 8) as u8,
        red_to_blue: (color_code >> 16) as u8,
    }
}

fn multipliers_to_color_code(m: &Multipliers) -> u32 {
    u32::from_le_bytes([m.green_to_red, m.green_to_blue, m.red_to_blue, 0xFF])
}

/// The cost of a colour of a tile, up to a value that is the same for all
/// multipliers.
fn prediction_cost_cross_color(accumulated: &Accumulated, counts: &[u32; 256]) -> i64 {
    // Favor low entropy, locally and globally.
    // Favor small absolute values for prediction_cost_spatial_histogram.
    const WEIGHTS: [u64; SIGNIFICANT_SYMBOLS] = bias_weights(240);
    accumulated.relative_entropy(counts) + prediction_cost_bias(counts, 3, &WEIGHTS)
}

/// The colours of a tile, each with the number of its pixels, as far as a small
/// table finds that they are the same. A colour may be there more than once.
struct TileColors {
    /// Where the last colour of each hash may be. It need not be cleared: what
    /// it leads to is compared.
    places: Vec<u32>,
    colors: Vec<u32>,
    counts: Vec<u32>,
    /// The components of the colours; red and green have a sign.
    red: Vec<i16>,
    green: Vec<i16>,
    blue: Vec<i16>,
    /// The number of colours.
    len: usize,
}

impl TileColors {
    const HASH_BITS: u32 = 11;

    /// For tiles of up to `max_pixels`.
    fn new(max_pixels: usize) -> Result<TileColors, EncodeError> {
        Ok(TileColors {
            places: try_vec(1 << Self::HASH_BITS, 0)?,
            colors: try_vec(max_pixels, 0)?,
            counts: try_vec(max_pixels, 0)?,
            red: try_vec(max_pixels, 0)?,
            green: try_vec(max_pixels, 0)?,
            blue: try_vec(max_pixels, 0)?,
            len: 0,
        })
    }

    /// Collects the colours of the rows of a tile, if there are clearly fewer
    /// of them than of its `num_pixels` pixels. Returns whether that is so.
    fn fill<'a>(&mut self, rows: impl Iterator<Item = &'a [u32]>, num_pixels: usize) -> bool {
        let mut len = 0;
        let mut seen = 0;
        for row in rows {
            for &pixel in row {
                let color = pixel & !MASK_ALPHA;
                let place = &mut self.places[hash_pix(color, 32 - Self::HASH_BITS)];
                let known = *place as usize;
                // Without a branch, as it would be hard to predict.
                let is_known = known < len && self.colors[known] == color;
                let index = if is_known { known } else { len };
                let count = if is_known { self.counts[index] } else { 0 };
                *place = index as u32;
                self.colors[index] = color;
                self.counts[index] = count + 1;
                len += usize::from(!is_known);
            }
            seen += row.len();
            // If nearly all pixels of the first quarter are different, those of
            // the rest are too.
            if seen * 4 >= num_pixels && len * 32 > seen * 31 {
                return false;
            }
        }
        self.len = len;
        if len * 4 > num_pixels * 3 {
            return false;
        }
        let components = self.red.iter_mut().zip(&mut self.green).zip(&mut self.blue);
        for (((red, green), blue), &color) in components.zip(&self.colors[..len]) {
            *red = i16::from((color >> 16) as i8);
            *green = i16::from((color >> 8) as i8);
            *blue = (color & 0xFF) as i16;
        }
        true
    }

    /// Counts the values of a component from which multiples of others are
    /// taken, as `ColorTransformDelta` has them.
    #[inline]
    fn count<const N: usize>(
        &self,
        component: &[i16],
        others: [(&[i16], i32); N],
        histo: &mut [u32; 256],
    ) {
        const BLOCK: usize = 64;
        let mut values = [0i16; BLOCK];
        for start in (0..self.len).step_by(BLOCK) {
            let end = (start + BLOCK).min(self.len);
            let values = &mut values[..end - start];
            values.copy_from_slice(&component[start..end]);
            for (other, multiplier) in others {
                let multiplier = i16::from(multiplier as i8);
                for (value, &other) in values.iter_mut().zip(&other[start..end]) {
                    *value = value.wrapping_sub((other * multiplier) >> 5);
                }
            }
            for (&value, &count) in values.iter().zip(&self.counts[start..end]) {
                histo[usize::from(value as u8)] += count;
            }
        }
    }
}

/// What a tile's multipliers are chosen from.
struct ColorTile<'a> {
    /// The colours, if there are clearly fewer of them than pixels.
    colors: Option<&'a TileColors>,
    argb: &'a [u32],
    stride: usize,
    width: usize,
    height: usize,
    prev_x: Multipliers,
    prev_y: Multipliers,
    quality: i32,
    accumulated_red: &'a Accumulated,
    accumulated_blue: &'a Accumulated,
}

impl ColorTile<'_> {
    /// Favor keeping the areas locally similar, and zero.
    fn bonus(multiplier: i32, prev_x: u8, prev_y: u8) -> i64 {
        let matches = i64::from(multiplier as u8 == prev_x)
            + i64::from(multiplier as u8 == prev_y)
            + i64::from(multiplier == 0);
        matches * (3 << LOG_2_PRECISION_BITS)
    }

    fn cost_red(&self, green_to_red: i32) -> i64 {
        let mut histo = [0; 256];
        if let Some(colors) = self.colors {
            colors.count(&colors.red, [(&colors.green, green_to_red)], &mut histo);
        } else {
            (dsp().collect_color_red)(
                self.argb,
                self.stride,
                self.width,
                self.height,
                green_to_red,
                &mut histo,
            );
        }
        prediction_cost_cross_color(self.accumulated_red, &histo)
            - Self::bonus(
                green_to_red,
                self.prev_x.green_to_red,
                self.prev_y.green_to_red,
            )
    }

    fn best_green_to_red(&self) -> i32 {
        let max_iters = 4 + ((7 * self.quality) >> 8); // in range [4..6]
        let mut green_to_red_best = 0;
        let mut best_diff = self.cost_red(green_to_red_best);
        for iter in 0..max_iters {
            // ColorTransformDelta is a 3.5 bit fixed point, so 32 is equal to
            // one in color computation. Having initial delta here as 1 is
            // sufficient to explore the range of (-2, 2).
            let delta = 32 >> iter;
            // Try a negative and a positive delta from the best known value.
            for offset in [-delta, delta] {
                let green_to_red_cur = offset + green_to_red_best;
                let cur_diff = self.cost_red(green_to_red_cur);
                if cur_diff < best_diff {
                    best_diff = cur_diff;
                    green_to_red_best = green_to_red_cur;
                }
            }
        }
        green_to_red_best
    }

    fn cost_blue(&self, green_to_blue: i32, red_to_blue: i32) -> i64 {
        let mut histo = [0; 256];
        if let Some(colors) = self.colors {
            let others = [
                (&colors.green[..], green_to_blue),
                (&colors.red[..], red_to_blue),
            ];
            colors.count(&colors.blue, others, &mut histo);
        } else {
            (dsp().collect_color_blue)(
                self.argb,
                self.stride,
                self.width,
                self.height,
                green_to_blue,
                red_to_blue,
                &mut histo,
            );
        }
        prediction_cost_cross_color(self.accumulated_blue, &histo)
            - Self::bonus(
                green_to_blue,
                self.prev_x.green_to_blue,
                self.prev_y.green_to_blue,
            )
            - Self::bonus(
                red_to_blue,
                self.prev_x.red_to_blue,
                self.prev_y.red_to_blue,
            )
    }

    fn best_green_red_to_blue(&self) -> (i32, i32) {
        const OFFSET: [(i32, i32); 8] = [
            (0, -1),
            (0, 1),
            (-1, 0),
            (1, 0),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ];
        const DELTA_LUT: [i32; 7] = [16, 16, 8, 4, 2, 2, 2];
        // libwebp also limits the last iterations to axis-aligned offsets at
        // qualities below 25, which have a single iteration.
        let iters = match self.quality {
            ..25 => 1,
            25..=50 => 4,
            51.. => DELTA_LUT.len(),
        };
        let mut green_to_blue_best = 0;
        let mut red_to_blue_best = 0;
        // The pairs already tried, whose costs are no lower than the best.
        let mut tried = [0; 1 + 8 * DELTA_LUT.len()];
        let mut num_tried = 0;
        let mut is_new = |green_to_blue: i32, red_to_blue: i32| {
            let pair = u16::from_le_bytes([green_to_blue as u8, red_to_blue as u8]);
            if tried[..num_tried].contains(&pair) {
                return false;
            }
            tried[num_tried] = pair;
            num_tried += 1;
            true
        };
        is_new(0, 0);
        // Initial value at origin:
        let mut best_diff = self.cost_blue(green_to_blue_best, red_to_blue_best);
        for &delta in &DELTA_LUT[..iters] {
            for (green, red) in OFFSET {
                let green_to_blue_cur = green * delta + green_to_blue_best;
                let red_to_blue_cur = red * delta + red_to_blue_best;
                if !is_new(green_to_blue_cur, red_to_blue_cur) {
                    continue;
                }
                let cur_diff = self.cost_blue(green_to_blue_cur, red_to_blue_cur);
                if cur_diff < best_diff {
                    best_diff = cur_diff;
                    green_to_blue_best = green_to_blue_cur;
                    red_to_blue_best = red_to_blue_cur;
                }
            }
            if delta == 2 && green_to_blue_best == 0 && red_to_blue_best == 0 {
                // Further iterations would not help.
                break;
            }
        }
        (green_to_blue_best, red_to_blue_best)
    }

    fn best_transform(&self) -> Multipliers {
        let green_to_red = self.best_green_to_red();
        let (green_to_blue, red_to_blue) = self.best_green_red_to_blue();
        Multipliers {
            green_to_red: green_to_red as u8,
            green_to_blue: green_to_blue as u8,
            red_to_blue: red_to_blue as u8,
        }
    }
}

/// `VP8LColorSpaceTransform`: chooses the cross-colour multipliers of every
/// tile and applies them. Returns the image of the multipliers and its
/// sampling.
pub(super) fn color_space_transform(
    width: usize,
    height: usize,
    bits: u32,
    quality: i32,
    argb: &mut [u32],
) -> Result<(Vec<u32>, u32), EncodeError> {
    let max_tile_size = 1usize << bits;
    let tile_xsize = sub_sample_size(width, bits);
    let tile_ysize = sub_sample_size(height, bits);
    let transform_color = dsp().transform_color;
    let mut image = try_vec(tile_xsize * tile_ysize, 0)?;
    let mut accumulated_red = Accumulated::NEW;
    let mut accumulated_blue = Accumulated::NEW;
    let mut prev_x = Multipliers::default();
    let mut prev_y = Multipliers::default();
    let mut colors = TileColors::new(max_tile_size.min(width) * max_tile_size.min(height))?;
    for tile_y in 0..tile_ysize {
        for tile_x in 0..tile_xsize {
            let tile_x_offset = tile_x * max_tile_size;
            let tile_y_offset = tile_y * max_tile_size;
            let all_x_max = (tile_x_offset + max_tile_size).min(width);
            let all_y_max = (tile_y_offset + max_tile_size).min(height);
            let offset = tile_y * tile_xsize + tile_x;
            if tile_y != 0 {
                prev_y = color_code_to_multipliers(image[offset - tile_xsize]);
            }
            let tile = &argb[tile_y_offset * width + tile_x_offset..];
            let tile_width = all_x_max - tile_x_offset;
            let tile_height = all_y_max - tile_y_offset;
            let rows = tile.chunks(width).take(tile_height);
            let rows = rows.map(|row| &row[..tile_width]);
            let few_colors = colors.fill(rows, tile_width * tile_height);
            prev_x = ColorTile {
                colors: few_colors.then_some(&colors),
                argb: tile,
                stride: width,
                width: tile_width,
                height: tile_height,
                prev_x,
                prev_y,
                quality,
                accumulated_red: &accumulated_red,
                accumulated_blue: &accumulated_blue,
            }
            .best_transform();
            image[offset] = multipliers_to_color_code(&prev_x);
            for y in tile_y_offset..all_y_max {
                transform_color(
                    &prev_x,
                    &mut argb[y * width + tile_x_offset..y * width + all_x_max],
                );
            }

            // Gather accumulated histogram data.
            let (mut red_histo, mut blue_histo) = ([0; 256], [0; 256]);
            for y in tile_y_offset..all_y_max {
                for ix in y * width + tile_x_offset..y * width + all_x_max {
                    let pix = argb[ix];
                    if ix >= 2 && pix == argb[ix - 2] && pix == argb[ix - 1] {
                        continue; // repeated pixels are handled by backward references
                    }
                    if ix >= width + 2
                        && argb[ix - 2] == argb[ix - width - 2]
                        && argb[ix - 1] == argb[ix - width - 1]
                        && pix == argb[ix - width]
                    {
                        continue; // repeated pixels are handled by backward references
                    }
                    red_histo[((pix >> 16) & 0xFF) as usize] += 1;
                    blue_histo[(pix & 0xFF) as usize] += 1;
                }
            }
            accumulated_red.add(&red_histo);
            accumulated_blue.add(&blue_histo);
        }
    }
    let best_bits = optimize_sampling(&mut image, width, height, bits, MAX_TRANSFORM_BITS);
    Ok((image, best_bits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_has_the_residuals_of_its_pixels_in_turn() {
        let mut state = 1u32;
        let mut random = || {
            state = state.wrapping_mul(0x915F_77F5).wrapping_add(0x2545_F491);
            state ^ state >> 15
        };
        for width in 1..12 {
            for round in 0..20 {
                // Rows that are transparent in part or in full, or opaque.
                let mut row = || -> Vec<u32> {
                    let transparent = [0, 1, 3, 4][round % 4];
                    (0..=width)
                        .map(|_| match random() % 4 < transparent {
                            true => random() & !MASK_ALPHA,
                            false => random() | 0x0100_0000,
                        })
                        .collect()
                };
                let (upper, current) = (row(), row());
                let params = Params {
                    width,
                    height: 9,
                    max_quantization: 1,
                    exact: false,
                    used_subtract_green: false,
                };
                for mode in 0..NUM_PRED_MODES {
                    for y in [0, 4] {
                        let [whole, stepwise] = [width, 1].map(|len| {
                            let mut scratch = Scratch::new(width).unwrap();
                            scratch.upper_row.copy_from_slice(&upper);
                            scratch.current_row.copy_from_slice(&current);
                            let mut out = vec![0; width];
                            for (i, out) in out.chunks_mut(len).enumerate() {
                                get_residual(&params, &mut scratch, mode, i * len, y, out);
                            }
                            (out, scratch.current_row)
                        });
                        assert_eq!(whole, stepwise, "mode {mode}, width {width}, row {y}");
                    }
                }
            }
        }
    }

    #[test]
    fn bytes_have_the_residuals_of_their_colours() {
        let (width, height) = (150, 140);
        let mut state = 1u32;
        let mut random = |n: u32| {
            state = state.wrapping_mul(0x915F_77F5).wrapping_add(0x2545_F491);
            (state >> 8) % n
        };
        // How often there were enough bytes for the residuals, and how often
        // some had to stand for others.
        let (mut as_bytes, mut as_colors, mut stood_in) = (0, 0, 0);
        for content in 0..5 {
            let plane: Vec<u8> = (0..width * height)
                .map(|i| {
                    let (x, y) = (i % width, i / width);
                    match content {
                        0 => (x + y) as u8,
                        1 => random(256) as u8,
                        // Far from their neighbours but near to black, beside
                        // a gradient or noise.
                        2 if x / 32 % 2 == 0 => [0, 0, 0, 3][random(4) as usize],
                        2 => (x + y / 2) as u8,
                        3 if x / 32 % 2 == 0 => [0, 0, 0, 130][random(4) as usize],
                        3 => random(256) as u8,
                        _ => 0,
                    }
                })
                .collect();
            for others in [0, 0xFF00_0000] {
                for (min_bits, max_bits) in [(2, 2), (4, 4), (3, 6), (2, 9)] {
                    let mut colors = green_colors(others);
                    let mut bytes = plane.clone();
                    let mut argb: Vec<u32> = plane.iter().map(|p| p.color(&colors)).collect();
                    let expected = residual_image(
                        width, height, min_bits, max_bits, false, &mut argb, 100, true, false,
                    )
                    .unwrap();
                    let (transform, wide) =
                        residual_bytes(width, height, min_bits, max_bits, &mut bytes, &mut colors)
                            .unwrap();
                    let name = format!("{content}, {others:x}, {min_bits} to {max_bits}");
                    assert!(transform == expected, "{name}");
                    let residuals = if let Some(argb) = wide {
                        as_colors += 1;
                        argb
                    } else {
                        as_bytes += 1;
                        let green =
                            |(&byte, &pixel): (&u8, &u32)| u32::from(byte) == pixel >> 8 & 0xFF;
                        stood_in += u32::from(!bytes.iter().zip(&argb).all(green));
                        bytes.iter().map(|byte| byte.color(&colors)).collect()
                    };
                    assert!(residuals == argb, "{name}");
                }
            }
        }
        assert!(
            as_bytes > 0 && as_colors > 0 && stood_in > 0,
            "{as_bytes} {as_colors} {stood_in}"
        );
    }

    #[test]
    fn colours_of_a_tile_count_as_its_pixels() {
        let (width, height, stride) = (64, 50, 70);
        // A few colours, more of them than the table has places, and one. Every
        // second pixel is one of eight.
        for num_colors in [40, 1 << 20, 1] {
            let argb: Vec<u32> = (0..stride as u32 * height as u32)
                .map(|i| match i % 2 {
                    0 => i / 2 % 8,
                    _ => (i.wrapping_mul(i / 3) % num_colors).wrapping_mul(0x9E37_79B1),
                })
                .collect();
            let rows = argb.chunks(stride).map(|row| &row[..width]);
            let mut colors = TileColors::new(width * height).unwrap();
            // What is left of another tile does not matter.
            let size = width * height;
            colors.fill(argb.chunks(stride).map(|row| &row[stride - width..]), size);
            assert!(colors.fill(rows, size));
            let counts = &colors.counts[..colors.len];
            assert_eq!(counts.iter().sum::<u32>() as usize, width * height);
            for (first, second) in [(0, 0), (1, -1), (-128, 127), (127, -128), (37, 90)] {
                let mut red = [0; 256];
                colors.count(&colors.red, [(&colors.green, first)], &mut red);
                let mut expected = [0; 256];
                (dsp().collect_color_red)(&argb, stride, width, height, first, &mut expected);
                assert_eq!(red, expected);
                let mut blue = [0; 256];
                let others = [(&colors.green[..], first), (&colors.red[..], second)];
                colors.count(&colors.blue, others, &mut blue);
                let mut expected = [0; 256];
                (dsp().collect_color_blue)(
                    &argb,
                    stride,
                    width,
                    height,
                    first,
                    second,
                    &mut expected,
                );
                assert_eq!(blue, expected);
            }
        }
    }

    #[test]
    fn only_a_tile_with_few_colours_has_them_collected() {
        let mut colors = TileColors::new(32 * 32).unwrap();
        let mut is_worth = |color: fn(u32) -> u32| {
            let argb: Vec<u32> = (0..32 * 32).map(color).collect();
            colors.fill(argb.chunks(32), argb.len())
        };
        assert!(is_worth(|i| i % 100));
        assert!(!is_worth(|i| i));
        // The first of them are the same, which is not enough.
        assert!(!is_worth(|i| i.saturating_sub(100)));
    }
}
