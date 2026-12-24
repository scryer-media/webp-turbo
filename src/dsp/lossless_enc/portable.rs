// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_enc.c,
// src/dsp/lossless.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the kernels take slices, and
// sums that C lets overflow wrap; the combined entropy counts only what the
// first histogram adds.

//! The portable kernels, complete on their own.

use super::{
    ARGB_BLACK, BitEntropy, LOG_2_PRECISION_BITS, LosslessEncDsp, Multipliers, Streaks,
    bits_log2_floor, div_round, fast_slog2, sub_pixels, tables::LOG2_TABLE,
};

pub(super) const DSP: LosslessEncDsp = LosslessEncDsp {
    subtract_green,
    transform_color,
    collect_color_blue,
    collect_color_red,
    extra_cost,
    added_slog2,
    shannon_entropy,
    get_entropy_unrefined,
    get_combined_entropy_unrefined,
    add_vector,
    add_vector_eq,
    vector_mismatch,
    bundle_color_map,
    predictors_sub: PREDICTORS_SUB,
};

pub(super) const PREDICTORS_SUB: [super::PredictorSub; 16] = [
    predictor_sub0,
    predictor_sub1,
    predictor_sub::<2>,
    predictor_sub::<3>,
    predictor_sub::<4>,
    predictor_sub::<5>,
    predictor_sub::<6>,
    predictor_sub::<7>,
    predictor_sub::<8>,
    predictor_sub::<9>,
    predictor_sub::<10>,
    predictor_sub::<11>,
    predictor_sub::<12>,
    predictor_sub::<13>,
    predictor_sub0,
    predictor_sub0,
];

//------------------------------------------------------------------------------
// Logarithms

const APPROX_LOG_WITH_CORRECTION_MAX: u32 = 65536;
const APPROX_LOG_MAX: u32 = 4096;
/// `1 / ln(2)` in fixed point.
pub(super) const LOG_2_RECIPROCAL_FIXED: u64 = 12_102_203;
const LOG_2_RECIPROCAL_FIXED_DOUBLE: f64 = 12_102_203.161_561_486;

/// `a * b + 0.5`, rounded once or twice as the C compiler for this target
/// does: C permits fusing the two operations, and compilers do where the
/// baseline CPU has the instruction.
#[inline]
fn mul_add_half(a: f64, b: f64) -> f64 {
    if cfg!(target_arch = "aarch64") {
        a.mul_add(b, 0.5)
    } else {
        a * b + 0.5
    }
}

/// `v * log2(v)` in fixed point, for `v` of 256 or more.
pub(super) fn fast_slog2_slow(v: u32) -> u64 {
    if v < APPROX_LOG_WITH_CORRECTION_MAX {
        let orig_v = u64::from(v);
        let log_cnt = bits_log2_floor(v) - 7;
        let y = 1u64 << log_cnt;
        let v = v >> log_cnt;
        // log2(v) = log2(floor(v / y)) + log2(1 + (v % y) / v), and the last
        // term is close to (v % y) / v / ln(2).
        let correction = LOG_2_RECIPROCAL_FIXED * (orig_v & (y - 1));
        orig_v * u64::from(LOG2_TABLE[v as usize] + (log_cnt << LOG_2_PRECISION_BITS)) + correction
    } else {
        let v = f64::from(v);
        mul_add_half(LOG_2_RECIPROCAL_FIXED_DOUBLE * v, v.ln()) as u64
    }
}

/// `log2(v)` in fixed point, for `v` of 256 or more.
pub(super) fn fast_log2_slow(v: u32) -> u32 {
    if v < APPROX_LOG_WITH_CORRECTION_MAX {
        let orig_v = v;
        let log_cnt = bits_log2_floor(v) - 7;
        let y = 1u32 << log_cnt;
        let v = v >> log_cnt;
        let mut log_2 = LOG2_TABLE[v as usize] + (log_cnt << LOG_2_PRECISION_BITS);
        if orig_v >= APPROX_LOG_MAX {
            let correction = LOG_2_RECIPROCAL_FIXED * u64::from(orig_v & (y - 1));
            log_2 += div_round(correction as i64, i64::from(orig_v)) as u32;
        }
        log_2
    } else {
        mul_add_half(LOG_2_RECIPROCAL_FIXED_DOUBLE, f64::from(v).ln()) as u32
    }
}

//------------------------------------------------------------------------------
// Entropy (Shannon)

fn added_slog2(x: &[u32; 256], y: &[u32; 256], slog2_y: &[u64; 256]) -> u64 {
    let mut sum = 0u64;
    for ((&x, &y), &slog2_y) in x.iter().zip(y).zip(slog2_y) {
        if x != 0 {
            sum = sum
                .wrapping_add(fast_slog2(x))
                .wrapping_add(fast_slog2(x.wrapping_add(y)))
                .wrapping_sub(slog2_y);
        }
    }
    sum
}

fn shannon_entropy(x: &[u32]) -> u64 {
    let mut retval = 0u64;
    let mut sum_x = 0u32;
    for &x in x {
        if x != 0 {
            sum_x = sum_x.wrapping_add(x);
            retval = retval.wrapping_add(fast_slog2(x));
        }
    }
    fast_slog2(sum_x).wrapping_sub(retval)
}

/// The entropy of a histogram, with no account of runs.
pub(crate) fn bits_entropy_unrefined(array: &[u32]) -> BitEntropy {
    let mut entropy = BitEntropy::default();
    for (i, &value) in array.iter().enumerate() {
        if value != 0 {
            entropy.sum = entropy.sum.wrapping_add(value);
            entropy.nonzero_code = i as u32;
            entropy.nonzeros += 1;
            entropy.entropy = entropy.entropy.wrapping_add(fast_slog2(value));
            entropy.max_val = entropy.max_val.max(value);
        }
    }
    entropy.entropy = fast_slog2(entropy.sum).wrapping_sub(entropy.entropy);
    entropy
}

/// Accounts for the run of `val` that covers `streak` values from `i_prev`.
#[inline]
pub(super) fn add_streak(
    val: u32,
    i_prev: usize,
    streak: usize,
    bit_entropy: &mut BitEntropy,
    stats: &mut Streaks,
) {
    // Gather info for the bit entropy.
    if val != 0 {
        bit_entropy.sum = bit_entropy
            .sum
            .wrapping_add(val.wrapping_mul(streak as u32));
        bit_entropy.nonzeros += streak as i32;
        bit_entropy.nonzero_code = i_prev as u32;
        bit_entropy.entropy = bit_entropy
            .entropy
            .wrapping_add(fast_slog2(val).wrapping_mul(streak as u64));
        bit_entropy.max_val = bit_entropy.max_val.max(val);
    }
    // Gather info for the Huffman cost.
    let nonzero = usize::from(val != 0);
    let long = usize::from(streak > 3);
    stats.counts[nonzero] += long as i32;
    stats.streaks[nonzero][long] += streak as i32;
}

#[inline]
fn entropy_of_runs(
    mut values: impl Iterator<Item = u32>,
    bit_entropy: &mut BitEntropy,
    stats: &mut Streaks,
) {
    *stats = Streaks::default();
    *bit_entropy = BitEntropy::default();
    let Some(mut prev) = values.next() else {
        return;
    };
    let mut i_prev = 0;
    let mut i = 1;
    for value in values {
        if value != prev {
            add_streak(prev, i_prev, i - i_prev, bit_entropy, stats);
            prev = value;
            i_prev = i;
        }
        i += 1;
    }
    add_streak(prev, i_prev, i - i_prev, bit_entropy, stats);
    bit_entropy.entropy = fast_slog2(bit_entropy.sum).wrapping_sub(bit_entropy.entropy);
}

fn get_entropy_unrefined(x: &[u32], bit_entropy: &mut BitEntropy, stats: &mut Streaks) {
    entropy_of_runs(x.iter().copied(), bit_entropy, stats);
}

fn get_combined_entropy_unrefined(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut BitEntropy,
    stats: &mut Streaks,
) {
    entropy_of_runs(
        x.iter().zip(y).map(|(&x, &y)| x.wrapping_add(y)),
        bit_entropy,
        stats,
    );
}

/// The runs of the sums of two populations, as
/// [`get_combined_entropy_unrefined`] counts them.
#[inline]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little", not(test)),
    allow(dead_code, reason = "the twin of the NEON kernel")
)]
pub(crate) fn combined_streaks(x: &[u32], y: &[u32]) -> Streaks {
    let mut stats = Streaks::default();
    get_combined_entropy_unrefined(x, y, &mut BitEntropy::default(), &mut stats);
    stats
}

//------------------------------------------------------------------------------
// Colour transforms

pub(super) fn subtract_green(argb_data: &mut [u32]) {
    for pixel in argb_data {
        let argb = *pixel;
        let green = (argb >> 8) & 0xFF;
        let new_r = ((argb >> 16) & 0xFF).wrapping_sub(green) & 0xFF;
        let new_b = (argb & 0xFF).wrapping_sub(green) & 0xFF;
        *pixel = (argb & 0xFF00_FF00) | (new_r << 16) | new_b;
    }
}

#[inline]
fn color_transform_delta(color_pred: i8, color: i8) -> i32 {
    (i32::from(color_pred) * i32::from(color)) >> 5
}

pub(super) fn transform_color(m: &Multipliers, data: &mut [u32]) {
    for pixel in data {
        let argb = *pixel;
        let new_red = transform_color_red(m.green_to_red, argb);
        let new_blue = transform_color_blue(m.green_to_blue, m.red_to_blue, argb);
        *pixel = (argb & 0xFF00_FF00) | (u32::from(new_red) << 16) | u32::from(new_blue);
    }
}

#[inline]
fn transform_color_red(green_to_red: u8, argb: u32) -> u8 {
    let green = (argb >> 8) as i8;
    let new_red = (argb >> 16) as i32;
    (new_red - color_transform_delta(green_to_red as i8, green)) as u8
}

#[inline]
fn transform_color_blue(green_to_blue: u8, red_to_blue: u8, argb: u32) -> u8 {
    let green = (argb >> 8) as i8;
    let red = (argb >> 16) as i8;
    let new_blue = (argb & 0xFF) as i32;
    (new_blue
        - color_transform_delta(green_to_blue as i8, green)
        - color_transform_delta(red_to_blue as i8, red)) as u8
}

pub(super) fn collect_color_red(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_red: i32,
    histo: &mut [u32; 256],
) {
    for row in argb.chunks(stride).take(tile_height) {
        for &pixel in &row[..tile_width] {
            histo[usize::from(transform_color_red(green_to_red as u8, pixel))] += 1;
        }
    }
}

pub(super) fn collect_color_blue(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_blue: i32,
    red_to_blue: i32,
    histo: &mut [u32; 256],
) {
    for row in argb.chunks(stride).take(tile_height) {
        for &pixel in &row[..tile_width] {
            let blue = transform_color_blue(green_to_blue as u8, red_to_blue as u8, pixel);
            histo[usize::from(blue)] += 1;
        }
    }
}

//------------------------------------------------------------------------------

/// The position from `min_position` on whose tag has the most bytes in common
/// with `tag`, counted from the highest one on to the first that is different,
/// and that number in the four highest bits. It is the largest such position,
/// and zero if there is none.
///
/// There are as many positions as tags, and they are below `1 << 28`.
#[inline]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little", not(test)),
    allow(dead_code, reason = "the twin of the NEON kernel")
)]
pub(crate) fn closest_tag(tags: &[u32], positions: &[u32], tag: u32, min_position: u32) -> u32 {
    let mut closest = 0;
    for (&value, &position) in tags.iter().zip(positions) {
        let difference = value ^ tag;
        let equal = u32::from(difference <= 0xFF_FFFF)
            + u32::from(difference <= 0xFFFF)
            + u32::from(difference <= 0xFF)
            + u32::from(difference == 0);
        let value = equal << 28 | position;
        closest = closest.max(if position < min_position { 0 } else { value });
    }
    closest
}

/// The index of the last value for which `value ^ tag` is not above `limit`.
#[inline]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little", not(test)),
    allow(dead_code, reason = "the twin of the NEON kernel")
)]
pub(crate) fn find_last_tag(tags: &[u32], tag: u32, limit: u32) -> Option<usize> {
    let close = |&value: &u32| value ^ tag <= limit;
    let (rest, blocks) = tags.as_rchunks::<16>();
    for (i, block) in blocks.iter().enumerate().rev() {
        if block.iter().fold(false, |any, value| any | close(value)) {
            let last = block.iter().rposition(close)?;
            return Some(rest.len() + 16 * i + last);
        }
    }
    rest.iter().rposition(close)
}

/// Says that the value at an index is about to be read. The index may be past
/// the end. This one does nothing.
#[inline]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little", not(test)),
    allow(dead_code, reason = "the twin of the NEON kernel")
)]
pub(crate) fn prefetch(_values: &[u32], _index: usize) {}

pub(super) fn vector_mismatch(array1: &[u32], array2: &[u32]) -> usize {
    array1
        .iter()
        .zip(array2)
        .take_while(|(a, b)| a == b)
        .count()
}

pub(super) fn bundle_color_map(row: &[u8], xbits: u32, dst: &mut [u32]) {
    if xbits > 0 {
        let bit_depth = 1 << (3 - xbits);
        for (indices, dst) in row.chunks(1 << xbits).zip(dst) {
            let mut code = ARGB_BLACK;
            for (xsub, &index) in indices.iter().enumerate() {
                code |= u32::from(index) << (8 + bit_depth * xsub);
            }
            *dst = code;
        }
    } else {
        for (&index, dst) in row.iter().zip(dst) {
            *dst = ARGB_BLACK | (u32::from(index) << 8);
        }
    }
}

fn extra_cost(population: &[u32]) -> u32 {
    let mut cost = population[4].wrapping_add(population[5]);
    for i in 2..population.len() / 2 - 1 {
        let pair = population[2 * i + 2].wrapping_add(population[2 * i + 3]);
        cost = cost.wrapping_add((i as u32).wrapping_mul(pair));
    }
    cost
}

pub(super) fn add_vector(a: &[u32], b: &[u32], out: &mut [u32]) {
    for ((&a, &b), out) in a.iter().zip(b).zip(out) {
        *out = a.wrapping_add(b);
    }
}

pub(super) fn add_vector_eq(a: &[u32], out: &mut [u32]) {
    for (&a, out) in a.iter().zip(out) {
        *out = out.wrapping_add(a);
    }
}

//------------------------------------------------------------------------------
// Predictors

// LANE-SEAM: duplicates src/dsp/lossless/ (the predictors of lossless.c).

#[inline]
fn average2(a0: u32, a1: u32) -> u32 {
    (((a0 ^ a1) & 0xFEFE_FEFE) >> 1) + (a0 & a1)
}

/// `a`, a component of a pixel plus or minus others, held to 0..=255.
#[inline]
fn clip255(a: i32) -> u32 {
    a.clamp(0, 255) as u32
}

/// Computes each of the four components of a pixel from those of others.
#[inline]
fn per_component(f: impl Fn(u32) -> u32) -> u32 {
    (f(24) << 24) | (f(16) << 16) | (f(8) << 8) | f(0)
}

#[inline]
fn component(argb: u32, shift: u32) -> i32 {
    ((argb >> shift) & 0xFF) as i32
}

#[inline]
fn clamped_add_subtract_full(c0: u32, c1: u32, c2: u32) -> u32 {
    per_component(|s| clip255(component(c0, s) + component(c1, s) - component(c2, s)))
}

#[inline]
fn clamped_add_subtract_half(c0: u32, c1: u32, c2: u32) -> u32 {
    let ave = average2(c0, c1);
    per_component(|s| {
        let a = component(ave, s);
        clip255(a + (a - component(c2, s)) / 2)
    })
}

#[inline]
fn select(a: u32, b: u32, c: u32) -> u32 {
    let mut pa_minus_pb = 0;
    for s in [24, 16, 8, 0] {
        let pb = component(b, s) - component(c, s);
        let pa = component(a, s) - component(c, s);
        pa_minus_pb += pb.abs() - pa.abs();
    }
    if pa_minus_pb <= 0 { a } else { b }
}

/// The prediction `MODE` from the pixels to the left, above to the left,
/// above, and above to the right.
#[inline(always)]
fn predictor<const MODE: usize>(left: u32, top_left: u32, top: u32, top_right: u32) -> u32 {
    match MODE {
        1 => left,
        2 => top,
        3 => top_right,
        4 => top_left,
        5 => average2(average2(left, top_right), top),
        6 => average2(left, top_left),
        7 => average2(left, top),
        8 => average2(top_left, top),
        9 => average2(top, top_right),
        10 => average2(average2(left, top_left), average2(top, top_right)),
        11 => select(top, left, top_left),
        12 => clamped_add_subtract_full(left, top, top_left),
        13 => clamped_add_subtract_half(left, top, top_left),
        _ => ARGB_BLACK,
    }
}

/// The prediction of a mode for one pixel; the modes that do not exist
/// predict black.
#[inline]
pub(crate) fn predict(mode: usize, left: u32, top_left: u32, top: u32, top_right: u32) -> u32 {
    let predictor = match mode {
        1 => predictor::<1>,
        2 => predictor::<2>,
        3 => predictor::<3>,
        4 => predictor::<4>,
        5 => predictor::<5>,
        6 => predictor::<6>,
        7 => predictor::<7>,
        8 => predictor::<8>,
        9 => predictor::<9>,
        10 => predictor::<10>,
        11 => predictor::<11>,
        12 => predictor::<12>,
        13 => predictor::<13>,
        _ => predictor::<0>,
    };
    predictor(left, top_left, top, top_right)
}

fn predictor_sub0(input: &[u32], _upper: &[u32], out: &mut [u32]) {
    for (&pixel, out) in input[1..].iter().zip(out) {
        *out = sub_pixels(pixel, ARGB_BLACK);
    }
}

fn predictor_sub1(input: &[u32], _upper: &[u32], out: &mut [u32]) {
    for (pixels, out) in input.windows(2).zip(out) {
        *out = sub_pixels(pixels[1], pixels[0]);
    }
}

fn predictor_sub<const MODE: usize>(input: &[u32], upper: &[u32], out: &mut [u32]) {
    for ((current, above), out) in input.windows(2).zip(upper.windows(3)).zip(out) {
        let pred = predictor::<MODE>(current[0], above[0], above[1], above[2]);
        *out = sub_pixels(current[1], pred);
    }
}
