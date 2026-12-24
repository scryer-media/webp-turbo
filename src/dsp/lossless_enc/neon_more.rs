//! More kernels for AArch64 NEON, which libwebp has none for.

// Where the target always has these instructions, the compiler asks for no
// `unsafe` to call the functions that use them.
#![allow(unused_unsafe)]

use std::arch::aarch64::*;

use super::{
    BitEntropy, LosslessEncDsp, PredictorSub, Streaks, fast_slog2,
    portable::{self, add_streak},
};

/// Installs the kernels of this file.
///
/// # Safety
///
/// The CPU has NEON.
pub(super) unsafe fn init(dsp: &mut LosslessEncDsp) {
    dsp.added_slog2 = added_slog2;
    dsp.get_entropy_unrefined = get_entropy_unrefined;
    dsp.get_combined_entropy_unrefined = get_combined_entropy_unrefined;
    dsp.collect_color_blue = collect_color_blue;
    dsp.collect_color_red = collect_color_red;
    dsp.vector_mismatch = vector_mismatch;
    dsp.predictors_sub = PREDICTORS_SUB;
}

const PREDICTORS_SUB: [PredictorSub; 16] = [
    portable::PREDICTORS_SUB[0],
    portable::PREDICTORS_SUB[1],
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
    portable::PREDICTORS_SUB[14],
    portable::PREDICTORS_SUB[15],
];

fn added_slog2(x: &[u32; 256], y: &[u32; 256], slog2_y: &[u64; 256]) -> u64 {
    // SAFETY: only `init` hands this function out, and its caller promises
    // NEON.
    unsafe { added_slog2_neon(x, y, slog2_y) }
}

fn get_entropy_unrefined(x: &[u32], bit_entropy: &mut BitEntropy, stats: &mut Streaks) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // NEON.
    unsafe {
        entropy_of_runs(
            x.len(),
            |start, block| {
                let x = &x[start..];
                let len = x.len().min(64);
                block[..len].copy_from_slice(&x[..len]);
            },
            bit_entropy,
            stats,
        );
    }
}

fn get_combined_entropy_unrefined(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut BitEntropy,
    stats: &mut Streaks,
) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // NEON.
    unsafe {
        entropy_of_runs(
            x.len().min(y.len()),
            |start, block| portable::add_vector(&x[start..], &y[start..], block),
            bit_entropy,
            stats,
        );
    }
}

pub(super) fn vector_mismatch(array1: &[u32], array2: &[u32]) -> usize {
    // SAFETY: either `init` handed this function out, and its caller promises
    // NEON, or it is called directly, in a build for CPUs that all have NEON.
    unsafe { vector_mismatch_neon(array1, array2) }
}

#[target_feature(enable = "neon")]
fn vector_mismatch_neon(array1: &[u32], array2: &[u32]) -> usize {
    let (blocks1, _) = array1.as_chunks::<16>();
    let (blocks2, _) = array2.as_chunks::<16>();
    let mut len = 0;
    for (block1, block2) in blocks1.iter().zip(blocks2) {
        // SAFETY: both blocks are 64 bytes.
        let (a, b) = unsafe {
            (
                vld1q_u8_x4(block1.as_ptr().cast()),
                vld1q_u8_x4(block2.as_ptr().cast()),
            )
        };
        let same = vandq_u8(
            vandq_u8(vceqq_u8(a.0, b.0), vceqq_u8(a.1, b.1)),
            vandq_u8(vceqq_u8(a.2, b.2), vceqq_u8(a.3, b.3)),
        );
        if vminvq_u8(same) != 0xFF {
            break;
        }
        len += 16;
    }
    let (blocks1, _) = array1[len..].as_chunks::<4>();
    let (blocks2, _) = array2[len..].as_chunks::<4>();
    for (block1, block2) in blocks1.iter().zip(blocks2) {
        // SAFETY: both blocks are 16 bytes.
        let same = unsafe { vceqq_u32(vld1q_u32(block1.as_ptr()), vld1q_u32(block2.as_ptr())) };
        // 16 bits for each pixel.
        let same = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(same)));
        if same != u64::MAX {
            return len + (same.trailing_ones() / 16) as usize;
        }
        len += 4;
    }
    len + portable::vector_mismatch(&array1[len..], &array2[len..])
}

#[cfg_attr(
    not(target_feature = "neon"),
    allow(dead_code, reason = "only called where all CPUs have NEON")
)]
#[inline]
pub(crate) fn prefetch(values: &[u32], index: usize) {
    let address = values.as_ptr().wrapping_add(index);
    // SAFETY: the instruction is a hint, which any address may be given to. It
    // changes neither memory nor registers.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{address}]",
            address = in(reg) address,
            options(nostack, preserves_flags, readonly),
        );
    }
}

#[cfg_attr(
    not(target_feature = "neon"),
    allow(dead_code, reason = "only called where all CPUs have NEON")
)]
#[inline]
pub(crate) fn closest_tag(tags: &[u32], positions: &[u32], tag: u32, min_position: u32) -> u32 {
    // SAFETY: called in builds for CPUs that all have NEON only.
    unsafe { closest_tag_neon(tags, positions, tag, min_position) }
}

#[inline]
#[target_feature(enable = "neon")]
fn closest_tag_neon(tags: &[u32], positions: &[u32], tag: u32, min_position: u32) -> u32 {
    let len = tags.len().min(positions.len());
    if len < 4 {
        return portable::closest_tag(tags, positions, tag, min_position);
    }
    let tag = vdupq_n_u32(tag);
    let min_position = vdupq_n_u32(min_position);
    let equal_bytes = vdupq_n_u32(!7);
    let mut closest = vdupq_n_u32(0);
    let mut i = 0;
    loop {
        // SAFETY: `i + 4 <= len`, the length of the shorter slice.
        let (tags, positions) = unsafe {
            (
                vld1q_u32(tags.as_ptr().add(i)),
                vld1q_u32(positions.as_ptr().add(i)),
            )
        };
        let equal = vandq_u32(vclzq_u32(veorq_u32(tags, tag)), equal_bytes);
        let value = vshlq_n_u32::<25>(equal);
        let value = vorrq_u32(value, positions);
        let value = vandq_u32(value, vcgeq_u32(positions, min_position));
        closest = vmaxq_u32(closest, value);
        if i + 4 == len {
            break;
        }
        // The last block may overlap the one before.
        i = (i + 4).min(len - 4);
    }
    vmaxvq_u32(closest)
}

#[cfg_attr(
    not(target_feature = "neon"),
    allow(dead_code, reason = "only called where all CPUs have NEON")
)]
#[inline]
pub(crate) fn find_last_tag(tags: &[u32], tag: u32, limit: u32) -> Option<usize> {
    // SAFETY: called in builds for CPUs that all have NEON only.
    unsafe { find_last_tag_neon(tags, tag, limit) }
}

#[inline]
#[target_feature(enable = "neon")]
fn find_last_tag_neon(tags: &[u32], tag: u32, limit: u32) -> Option<usize> {
    let tag_v = vdupq_n_u32(tag);
    let limit_v = vdupq_n_u32(limit);
    let mut end = tags.len();
    while end >= 4 {
        // SAFETY: the four values end at `end`, which is not past the slice.
        let values = unsafe { vld1q_u32(tags.as_ptr().add(end - 4)) };
        // 16 bits for each value.
        let close = vmovn_u32(vcleq_u32(veorq_u32(values, tag_v), limit_v));
        let close = vget_lane_u64::<0>(vreinterpret_u64_u16(close));
        if close != 0 {
            return Some(end - 1 - (close.leading_zeros() / 16) as usize);
        }
        end -= 4;
    }
    tags[..end].iter().rposition(|&value| value ^ tag <= limit)
}

#[cfg_attr(
    not(target_feature = "neon"),
    allow(dead_code, reason = "only called where all CPUs have NEON")
)]
#[inline]
pub(crate) fn combined_streaks(x: &[u32], y: &[u32]) -> Streaks {
    // SAFETY: called in builds for CPUs that all have NEON only.
    unsafe { combined_streaks_neon(x, y) }
}

#[target_feature(enable = "neon")]
fn combined_streaks_neon(x: &[u32], y: &[u32]) -> Streaks {
    let len = x.len().min(y.len());
    let (x, y) = (&x[..len], &y[..len]);
    let mut runs = RunCounter::default();
    let mut last = vdupq_n_u32(0);
    let (blocks_x, rest_x) = x.as_chunks::<64>();
    let (blocks_y, rest_y) = y.as_chunks::<64>();
    for (i, (x, y)) in blocks_x.iter().zip(blocks_y).enumerate() {
        let (same, nonzero) = compare_sums(x, y, &mut last);
        // The first one has none before it.
        runs.add(if i == 0 { same & !1 } else { same }, nonzero);
    }
    if !rest_x.is_empty() {
        let (mut x, mut y) = ([0; 64], [0; 64]);
        x[..rest_x.len()].copy_from_slice(rest_x);
        y[..rest_y.len()].copy_from_slice(rest_y);
        let (same, nonzero) = compare_sums(&x, &y, &mut last);
        let first = u64::from(blocks_x.is_empty());
        let same = same & !first & ((1 << rest_x.len()) - 1);
        runs.add(same, nonzero);
    }
    runs.add(0, 0);
    let nonzeros = (runs.nonzeros + runs.long_nonzeros) as usize;
    let zeros = len - nonzeros - runs.long_zeros as usize;
    Streaks {
        counts: runs.counts.map(|count| count as i32),
        streaks: [
            [zeros as i32, runs.long_zeros as i32],
            [runs.nonzeros as i32, runs.long_nonzeros as i32],
        ],
    }
}

/// Which of 64 sums are the same as the one before them, and which are not
/// zero. `last` has the last sums of the block before.
#[inline]
#[target_feature(enable = "neon")]
fn compare_sums(x: &[u32; 64], y: &[u32; 64], last: &mut uint32x4_t) -> (u64, u64) {
    let mut same = [vdupq_n_u8(0); 4];
    let mut nonzero = [vdupq_n_u8(0); 4];
    for i in 0..4 {
        let x = x.as_chunks::<16>().0[i].as_chunks::<4>().0;
        let y = y.as_chunks::<16>().0[i].as_chunks::<4>().0;
        let a = vaddq_u32(load(&x[0]), load(&y[0]));
        let b = vaddq_u32(load(&x[1]), load(&y[1]));
        let c = vaddq_u32(load(&x[2]), load(&y[2]));
        let d = vaddq_u32(load(&x[3]), load(&y[3]));
        same[i] = narrow([
            vceqq_u32(a, vextq_u32::<3>(*last, a)),
            vceqq_u32(b, vextq_u32::<3>(a, b)),
            vceqq_u32(c, vextq_u32::<3>(b, c)),
            vceqq_u32(d, vextq_u32::<3>(c, d)),
        ]);
        nonzero[i] = narrow([
            vtstq_u32(a, a),
            vtstq_u32(b, b),
            vtstq_u32(c, c),
            vtstq_u32(d, d),
        ]);
        *last = d;
    }
    (to_bits(same), to_bits(nonzero))
}

/// Counts runs of the same value and the values in them, from bits that tell
/// which values are the same as the one before them. The runs of more than three
/// are the long ones.
#[derive(Default)]
struct RunCounter {
    /// The last block, which is counted with the next one.
    same: u64,
    nonzero: u64,
    /// Where four of the same value start, in the block before that, one place
    /// on.
    long: u64,
    /// The number of long runs of zeros, and of others.
    counts: [u32; 2],
    long_zeros: u32,
    nonzeros: u32,
    long_nonzeros: u32,
}

impl RunCounter {
    #[inline]
    fn add(&mut self, next_same: u64, next_nonzero: u64) {
        let same = self.same;
        let at = |n: u32| same >> n | next_same << (64 - n);
        let long = same & at(1) & at(2);
        let next_long = next_same & next_same >> 1 & next_same >> 2;
        // Each of those bits stands for the value before it, itself, and the two
        // after it.
        let in_long = (long >> 1 | next_long << 63)
            | long
            | (long << 1 | self.long >> 63)
            | (long << 2 | self.long >> 62);
        let first_of_long = !same & at(1) & at(2) & at(3);
        self.counts[0] += (first_of_long & !self.nonzero).count_ones();
        self.counts[1] += (first_of_long & self.nonzero).count_ones();
        self.long_zeros += (in_long & !self.nonzero).count_ones();
        self.long_nonzeros += (in_long & self.nonzero).count_ones();
        self.nonzeros += (self.nonzero & !in_long).count_ones();
        self.same = next_same;
        self.nonzero = next_nonzero;
        self.long = long;
    }
}

fn collect_color_blue(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_blue: i32,
    red_to_blue: i32,
    histo: &mut [u32; 256],
) {
    let rows = argb.chunks(stride).take(tile_height);
    let rows = rows.map(|row| &row[..tile_width]);
    // SAFETY: only `init` hands this function out, and its caller promises
    // NEON.
    unsafe {
        let green_to_blue_v = vdup_n_s8(green_to_blue as i8);
        let red_to_blue_v = vdup_n_s8(red_to_blue as i8);
        collect(
            rows,
            tile_width * tile_height,
            |[blue, green, red]| {
                let blue = vsub_u8(blue, delta(green, green_to_blue_v));
                vsub_u8(blue, delta(red, red_to_blue_v))
            },
            |rest, histo| {
                let width = rest.len();
                portable::collect_color_blue(
                    rest,
                    width,
                    width,
                    1,
                    green_to_blue,
                    red_to_blue,
                    histo,
                );
            },
            histo,
        );
    }
}

fn collect_color_red(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_red: i32,
    histo: &mut [u32; 256],
) {
    let rows = argb.chunks(stride).take(tile_height);
    let rows = rows.map(|row| &row[..tile_width]);
    // SAFETY: only `init` hands this function out, and its caller promises
    // NEON.
    unsafe {
        let green_to_red_v = vdup_n_s8(green_to_red as i8);
        collect(
            rows,
            tile_width * tile_height,
            |[_, green, red]| vsub_u8(red, delta(green, green_to_red_v)),
            |rest, histo| {
                let width = rest.len();
                portable::collect_color_red(rest, width, width, 1, green_to_red, histo);
            },
            histo,
        );
    }
}

fn predictor_sub<const MODE: usize>(input: &[u32], upper: &[u32], out: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // NEON.
    unsafe { predictor_sub_neon::<MODE>(input, upper, out) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load(values: &[u32; 4]) -> uint32x4_t {
    // SAFETY: the array holds the 16 bytes read.
    unsafe { vld1q_u32(values.as_ptr()) }
}

//------------------------------------------------------------------------------
// Entropy

/// A bit for each of 64 values, the first one the lowest. The masks have all
/// or no bits set for each value.
#[inline]
#[target_feature(enable = "neon")]
fn to_bits(masks: [uint8x16_t; 4]) -> u64 {
    let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
    let [a, b, c, d] = masks.map(|mask| {
        // SAFETY: the caller has NEON, as the target feature says.
        unsafe { vandq_u8(mask, bits) }
    });
    let sum = vpaddq_u8(vpaddq_u8(a, b), vpaddq_u8(c, d));
    vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(sum, sum)))
}

/// Narrows the masks of 16 values.
#[inline]
#[target_feature(enable = "neon")]
fn narrow(masks: [uint32x4_t; 4]) -> uint8x16_t {
    let [a, b, c, d] = masks.map(|mask| {
        // SAFETY: the caller has NEON, as the target feature says.
        unsafe { vreinterpretq_u16_u32(mask) }
    });
    let low = vreinterpretq_u8_u16(vuzp1q_u16(a, b));
    let high = vreinterpretq_u8_u16(vuzp1q_u16(c, d));
    vuzp1q_u8(low, high)
}

/// A bit for each of 64 counts, set where it is not zero.
#[inline]
#[target_feature(enable = "neon")]
fn nonzero_mask(counts: &[u32; 64]) -> u64 {
    let mut masks = [vdupq_n_u8(0); 4];
    for (mask, counts) in masks.iter_mut().zip(counts.as_chunks::<16>().0) {
        let counts = counts.as_chunks::<4>().0;
        let nonzero = |i: usize| {
            // SAFETY: the caller has NEON, as the target feature says.
            unsafe {
                let counts = load(&counts[i]);
                vtstq_u32(counts, counts)
            }
        };
        *mask = narrow([nonzero(0), nonzero(1), nonzero(2), nonzero(3)]);
    }
    to_bits(masks)
}

#[target_feature(enable = "neon")]
fn added_slog2_neon(x: &[u32; 256], y: &[u32; 256], slog2_y: &[u64; 256]) -> u64 {
    let mut sum = 0u64;
    let y = y.as_chunks::<64>().0;
    let slog2_y = slog2_y.as_chunks::<64>().0;
    for ((x, y), slog2_y) in x.as_chunks::<64>().0.iter().zip(y).zip(slog2_y) {
        let mut mask = nonzero_mask(x);
        while mask != 0 {
            let j = mask.trailing_zeros() as usize % 64;
            sum = sum
                .wrapping_add(fast_slog2(x[j]))
                .wrapping_add(fast_slog2(x[j].wrapping_add(y[j])))
                .wrapping_sub(slog2_y[j]);
            mask &= mask - 1;
        }
    }
    sum
}

/// The entropy and the runs of `len` values, which `fill` gives in blocks: it
/// writes those from a position on to a slice, up to its end or that of the
/// values.
#[inline]
#[target_feature(enable = "neon")]
fn entropy_of_runs(
    len: usize,
    fill: impl Fn(usize, &mut [u32]),
    bit_entropy: &mut BitEntropy,
    stats: &mut Streaks,
) {
    let mut entropy = BitEntropy::default();
    let mut streaks = Streaks::default();
    // Each block follows the last value of the one before.
    let mut block = [0u32; 65];
    let mut prev = 0;
    let mut i_prev = 0;
    for start in (0..len).step_by(64) {
        let size = (len - start).min(64);
        block[0] = block[64];
        fill(start, &mut block[1..]);
        if start == 0 {
            prev = block[1];
            block[0] = prev;
        }
        if size < 64 {
            // Extend the last run.
            let last = block[size];
            block[size + 1..].fill(last);
        }
        let before = block[..64].as_chunks::<4>().0;
        let values = block[1..].as_chunks::<4>().0;
        let mut masks = [vdupq_n_u8(0); 4];
        for (i, mask) in masks.iter_mut().enumerate() {
            let same = |j: usize| {
                // SAFETY: the caller has NEON, as the target feature says.
                unsafe { vceqq_u32(load(&before[4 * i + j]), load(&values[4 * i + j])) }
            };
            *mask = narrow([same(0), same(1), same(2), same(3)]);
        }
        let mut changes = !to_bits(masks);
        while changes != 0 {
            let j = changes.trailing_zeros() as usize % 64;
            let i = start + j;
            add_streak(prev, i_prev, i - i_prev, &mut entropy, &mut streaks);
            prev = block[j + 1];
            i_prev = i;
            changes &= changes - 1;
        }
    }
    if len > 0 {
        add_streak(prev, i_prev, len - i_prev, &mut entropy, &mut streaks);
        entropy.entropy = fast_slog2(entropy.sum).wrapping_sub(entropy.entropy);
    }
    *bit_entropy = entropy;
    *stats = streaks;
}

//------------------------------------------------------------------------------
// Cross-colour histograms

/// The blue, green and red of eight pixels.
#[inline]
#[target_feature(enable = "neon")]
fn planes(pixels: &[u32; 8]) -> [uint8x8_t; 3] {
    // SAFETY: the array holds the 32 bytes read.
    let planes = unsafe { vld4_u8(pixels.as_ptr().cast()) };
    [planes.0, planes.1, planes.2]
}

/// What a multiplier takes from a colour.
#[inline]
#[target_feature(enable = "neon")]
fn delta(color: uint8x8_t, multiplier: int8x8_t) -> uint8x8_t {
    let product = vmull_s8(vreinterpret_s8_u8(color), multiplier);
    vreinterpret_u8_s8(vshrn_n_s16::<5>(product))
}

/// Counts what `transform` gives for the blue, green and red of the pixels of
/// some rows, and `transform_rest` for the last few of each row.
#[inline]
#[target_feature(enable = "neon")]
fn collect<'a>(
    rows: impl Iterator<Item = &'a [u32]>,
    num_pixels: usize,
    transform: impl Fn([uint8x8_t; 3]) -> uint8x8_t,
    transform_rest: impl Fn(&[u32], &mut [u32; 256]),
    histo: &mut [u32; 256],
) {
    // Values next to each other go to separate histograms where there are
    // enough of them: an increment of a count that was just stored has to wait
    // for it.
    match num_pixels {
        ..256 => collect_in::<1>(rows, transform, transform_rest, histo),
        256..1024 => collect_in::<2>(rows, transform, transform_rest, histo),
        1024.. => collect_in::<4>(rows, transform, transform_rest, histo),
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn collect_in<'a, const PARTS: usize>(
    rows: impl Iterator<Item = &'a [u32]>,
    transform: impl Fn([uint8x8_t; 3]) -> uint8x8_t,
    transform_rest: impl Fn(&[u32], &mut [u32; 256]),
    histo: &mut [u32; 256],
) {
    let mut parts = [[0; 256]; PARTS];
    for row in rows {
        let (chunks, rest) = row.as_chunks::<8>();
        for pixels in chunks {
            let values = to_bytes(transform(planes(pixels)));
            for values in values.as_chunks::<PARTS>().0 {
                for (part, &value) in parts.iter_mut().zip(values) {
                    part[usize::from(value)] += 1;
                }
            }
        }
        if !rest.is_empty() {
            transform_rest(rest, histo);
        }
    }
    for part in &parts {
        portable::add_vector_eq(part, histo);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn to_bytes(values: uint8x8_t) -> [u8; 8] {
    vget_lane_u64::<0>(vreinterpret_u64_u8(values)).to_le_bytes()
}

//------------------------------------------------------------------------------
// Predictors

/// The prediction `MODE` of four pixels from those to the left, above to the
/// left, above, and above to the right.
#[inline]
#[target_feature(enable = "neon")]
fn predict<const MODE: usize>(
    left: uint8x16_t,
    top_left: uint8x16_t,
    top: uint8x16_t,
    top_right: uint8x16_t,
) -> uint8x16_t {
    match MODE {
        2 => top,
        3 => top_right,
        4 => top_left,
        5 => vhaddq_u8(vhaddq_u8(left, top_right), top),
        6 => vhaddq_u8(left, top_left),
        7 => vhaddq_u8(left, top),
        8 => vhaddq_u8(top_left, top),
        9 => vhaddq_u8(top, top_right),
        10 => vhaddq_u8(vhaddq_u8(left, top_left), vhaddq_u8(top, top_right)),
        11 => {
            let sum = |diff: uint8x16_t| {
                // SAFETY: the caller has NEON, as the target feature says.
                unsafe { vpaddlq_u16(vpaddlq_u8(diff)) }
            };
            let pa = sum(vabdq_u8(top, top_left));
            let pb = sum(vabdq_u8(left, top_left));
            vbslq_u8(vreinterpretq_u8_u32(vcleq_u32(pb, pa)), top, left)
        }
        12 => {
            // One of the two differences is zero.
            let up = vqaddq_u8(left, vqsubq_u8(top, top_left));
            vqsubq_u8(up, vqsubq_u8(top_left, top))
        }
        13 => {
            let average = vhaddq_u8(left, top);
            // Half the difference, rounded down, and rounded up for where it
            // is below zero, and `top_left` is not zero.
            let down = vhsubq_u8(average, top_left);
            let up = vhsubq_u8(average, vsubq_u8(top_left, vdupq_n_u8(1)));
            let half = vbslq_u8(vcgtq_u8(top_left, average), up, down);
            vsqaddq_u8(average, vreinterpretq_s8_u8(half))
        }
        _ => unreachable!(),
    }
}

#[target_feature(enable = "neon")]
fn predictor_sub_neon<const MODE: usize>(input: &[u32], upper: &[u32], out: &mut [u32]) {
    let len = out.len();
    let (left, pixels) = (&input[..len], &input[1..=len]);
    let (top_left, top, top_right) = (&upper[..len], &upper[1..=len], &upper[2..len + 2]);
    let done = len / 4 * 4;
    let (chunks, rest) = out.as_chunks_mut::<4>();
    let left = left.as_chunks::<4>().0.iter();
    let pixels = pixels.as_chunks::<4>().0;
    let tops = top.as_chunks::<4>().0.iter();
    let tops = tops.zip(top_left.as_chunks::<4>().0);
    let tops = tops.zip(top_right.as_chunks::<4>().0);
    for (((out, pixels), left), ((top, top_left), top_right)) in
        chunks.iter_mut().zip(pixels).zip(left).zip(tops)
    {
        let bytes = |values: &[u32; 4]| {
            // SAFETY: the caller has NEON, as the target feature says.
            unsafe { vreinterpretq_u8_u32(load(values)) }
        };
        let prediction =
            predict::<MODE>(bytes(left), bytes(top_left), bytes(top), bytes(top_right));
        let residual = vreinterpretq_u32_u8(vsubq_u8(bytes(pixels), prediction));
        // SAFETY: the array holds the 16 bytes written.
        unsafe { vst1q_u32(out.as_mut_ptr(), residual) }
    }
    portable::PREDICTORS_SUB[MODE](&input[done..], &upper[done..], rest);
}
