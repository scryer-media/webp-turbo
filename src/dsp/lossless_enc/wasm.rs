//! Kernels for WebAssembly's `simd128`, where its own instructions do better
//! than those of the kernels for SSE2 and SSE4.1 by way of `sse_on_wasm.rs`.

use std::arch::wasm32::*;

use super::{BitEntropy, LosslessEncDsp, Streaks, portable, sse2_more::Runs};

/// Installs the kernels of this file.
pub(super) fn init(dsp: &mut LosslessEncDsp) {
    dsp.vector_mismatch = vector_mismatch;
    dsp.closest_tag = closest_tag;
    dsp.get_combined_entropy_unrefined = get_combined_entropy_unrefined;
    dsp.predictors_sub[5] = predictor_sub::<5>;
    dsp.predictors_sub[10] = predictor_sub::<10>;
    dsp.predictors_sub[11] = predictor_sub::<11>;
    dsp.predictors_sub[13] = predictor_sub::<13>;
}

#[inline(always)]
fn load(values: &[u32; 4]) -> v128 {
    // SAFETY: the array holds the 16 bytes read, and the load needs no
    // alignment.
    unsafe { v128_load(values.as_ptr().cast()) }
}

#[inline(always)]
fn store(out: &mut [u32; 4], value: v128) {
    // SAFETY: the array holds the 16 bytes written, and the store needs no
    // alignment.
    unsafe { v128_store(out.as_mut_ptr().cast(), value) }
}

//------------------------------------------------------------------------------
// Matches

/// The index of the first of four pixels that has a bit set.
#[inline(always)]
fn first_set(pixels: v128) -> usize {
    let first = u64x2_extract_lane::<0>(pixels);
    let place = if first != 0 {
        first.trailing_zeros() / 32
    } else {
        2 + u64x2_extract_lane::<1>(pixels).trailing_zeros() / 32
    };
    place as usize
}

/// See `LosslessEncDsp::vector_mismatch`.
#[inline]
pub(super) fn vector_mismatch(array1: &[u32], array2: &[u32]) -> usize {
    let length = array1.len().min(array2.len());
    let different = |values1, values2| v128_xor(load(values1), load(values2));
    let (blocks1, rest1) = array1[..length].as_chunks::<8>();
    let (blocks2, rest2) = array2[..length].as_chunks::<8>();
    for (i, (block1, block2)) in blocks1.iter().zip(blocks2).enumerate() {
        let (block1, block2) = (block1.as_chunks::<4>().0, block2.as_chunks::<4>().0);
        let first = different(&block1[0], &block2[0]);
        let second = different(&block1[1], &block2[1]);
        if v128_any_true(v128_or(first, second)) {
            return 8 * i
                + if v128_any_true(first) {
                    first_set(first)
                } else {
                    4 + first_set(second)
                };
        }
    }
    length - rest1.len() + portable::vector_mismatch(rest1, rest2)
}

/// The highest bit, which is inverted to compare unsigned values as signed
/// ones: not every CPU has the comparison of unsigned values.
const SIGN: u32 = 1 << 31;

/// As [`portable::closest_tag`].
#[inline]
pub(crate) fn closest_tag(tags: &[u32], positions: &[u32], tag: u32, min_position: u32) -> u32 {
    let len = tags.len().min(positions.len());
    if len < 4 {
        return portable::closest_tag(tags, positions, tag, min_position);
    }
    let (tags, positions) = (&tags[..len], &positions[..len]);
    let tag = u32x4_splat(tag ^ SIGN);
    // One more than the largest differences between tags whose first, first two,
    // first three and all four bytes are the same.
    let [below1, below2, below3, below4] =
        [1 << 24, 1 << 16, 1 << 8, 1].map(|difference| u32x4_splat(difference ^ SIGN));
    // No position is above this one, and what is compared has no sign.
    let min_position = u32x4_splat(min_position.min(1 << 28));
    let value = |tags: &[u32; 4], positions: &[u32; 4]| {
        let difference = v128_xor(load(tags), tag);
        let positions = load(positions);
        // Each byte in common takes one off.
        let equal = i32x4_add(
            i32x4_add(i32x4_lt(difference, below1), i32x4_lt(difference, below2)),
            i32x4_add(i32x4_lt(difference, below3), i32x4_lt(difference, below4)),
        );
        let value = i32x4_sub(positions, i32x4_shl(equal, 28));
        v128_and(value, i32x4_ge(positions, min_position))
    };
    let mut closest = u32x4_splat(0);
    let blocks = tags.as_chunks::<4>().0.iter();
    for (tags, positions) in blocks.zip(positions.as_chunks::<4>().0) {
        closest = u32x4_max(closest, value(tags, positions));
    }
    // What is left overlaps the last block.
    if !len.is_multiple_of(4)
        && let (Some(tags), Some(positions)) = (tags.last_chunk(), positions.last_chunk())
    {
        closest = u32x4_max(closest, value(tags, positions));
    }
    let closest = u32x4_max(closest, u32x4_shuffle::<2, 3, 0, 1>(closest, closest));
    let closest = u32x4_max(closest, u32x4_shuffle::<1, 0, 3, 2>(closest, closest));
    u32x4_extract_lane::<0>(closest)
}

//------------------------------------------------------------------------------
// Entropy

/// See `LosslessEncDsp::get_combined_entropy_unrefined`.
fn get_combined_entropy_unrefined(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut BitEntropy,
    stats: &mut Streaks,
) {
    let len = x.len().min(y.len());
    let (x, y) = (&x[..len], &y[..len]);
    if len == 0 {
        *bit_entropy = BitEntropy::default();
        *stats = Streaks::default();
        return;
    }
    let mut runs = Runs::<true>::new(x, y);
    // The first value counts as the same as the one before it.
    let mut last = u32x4_splat(x[0].wrapping_add(y[0]));
    let (blocks_x, rest) = x.as_chunks::<16>();
    let blocks_y = y.as_chunks::<16>().0;
    for (i, (x, y)) in blocks_x.iter().zip(blocks_y).enumerate() {
        let (x, y) = (x.as_chunks::<4>().0, y.as_chunks::<4>().0);
        let a = i32x4_add(load(&x[0]), load(&y[0]));
        let b = i32x4_add(load(&x[1]), load(&y[1]));
        let c = i32x4_add(load(&x[2]), load(&y[2]));
        let d = i32x4_add(load(&x[3]), load(&y[3]));
        // The masks are 0 or -1, which narrowing keeps.
        let same = i8x16_narrow_i16x8(
            i16x8_narrow_i32x4(
                i32x4_eq(a, u32x4_shuffle::<3, 4, 5, 6>(last, a)),
                i32x4_eq(b, u32x4_shuffle::<3, 4, 5, 6>(a, b)),
            ),
            i16x8_narrow_i32x4(
                i32x4_eq(c, u32x4_shuffle::<3, 4, 5, 6>(b, c)),
                i32x4_eq(d, u32x4_shuffle::<3, 4, 5, 6>(c, d)),
            ),
        );
        last = d;
        if !i8x16_all_true(same) {
            runs.changes(16 * i, u64::from(!i8x16_bitmask(same)));
        }
    }
    runs.rest((len - rest.len()).max(1));
    runs.finish(bit_entropy, stats);
}

//------------------------------------------------------------------------------
// Predictors

/// The pixels less the prediction `MODE` from those to the left, above to the
/// left, above, and above to the right.
#[inline(always)]
fn residual<const MODE: usize>(src: v128, l: v128, tl: v128, t: v128, tr: v128) -> v128 {
    // `u8x16_avgr` rounds up, but between inverted values that is the inverted
    // average rounded down. A value less an inverted one is their sum and one.
    let less_inverted = |inverted| u8x16_sub(u8x16_add(src, inverted), u8x16_splat(0xFF));
    match MODE {
        5 => less_inverted(u8x16_avgr(
            u8x16_avgr(v128_not(l), v128_not(tr)),
            v128_not(t),
        )),
        10 => less_inverted(u8x16_avgr(
            u8x16_avgr(v128_not(t), v128_not(tr)),
            u8x16_avgr(v128_not(l), v128_not(tl)),
        )),
        11 => {
            // The sums of the differences of the two pairs of bytes of a pixel
            // from those of `tl`, at most 510 each.
            let distances = |v| {
                u16x8_extadd_pairwise_u8x16(v128_or(u8x16_sub_sat(v, tl), u8x16_sub_sat(tl, v)))
            };
            let farther = i32x4_extadd_pairwise_i16x8(i16x8_sub(distances(l), distances(t)));
            u8x16_sub(src, v128_bitselect(l, t, i32x4_gt(farther, i32x4_splat(0))))
        }
        13 => {
            let average = u8x16_avgr(v128_not(l), v128_not(t));
            let tl = v128_not(tl);
            // Only one of the two is not zero.
            let more = u8x16_shr(u8x16_sub_sat(average, tl), 1);
            let less = u8x16_shr(u8x16_sub_sat(tl, average), 1);
            less_inverted(u8x16_sub_sat(u8x16_add_sat(average, more), less))
        }
        _ => unreachable!("not a mode of `init`"),
    }
}

/// See [`super::PredictorSub`].
fn predictor_sub<const MODE: usize>(input: &[u32], upper: &[u32], out: &mut [u32]) {
    let num_pixels = out.len();
    let src = input[1..=num_pixels].as_chunks::<4>().0;
    let left = input[..num_pixels].as_chunks::<4>().0;
    let top_left = upper[..num_pixels].as_chunks::<4>().0;
    let top = upper[1..=num_pixels].as_chunks::<4>().0;
    let top_right = upper[2..num_pixels + 2].as_chunks::<4>().0;
    let done = src.len() * 4;
    let neighbours = left.iter().zip(top_left).zip(top.iter().zip(top_right));
    let blocks = out.as_chunks_mut::<4>().0.iter_mut().zip(src);
    for ((out, src), ((l, tl), (t, tr))) in blocks.zip(neighbours) {
        store(
            out,
            residual::<MODE>(load(src), load(l), load(tl), load(t), load(tr)),
        );
    }
    if done != num_pixels {
        portable::PREDICTORS_SUB[MODE](&input[done..], &upper[done..], &mut out[done..]);
    }
}
