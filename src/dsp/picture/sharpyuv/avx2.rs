//! The inner loops of the sharp RGB to YUV conversion for x86 AVX2, 16 values
//! a step.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{SharpYuvKernels, portable, sse2};
use crate::dsp::picture::avx2::*;

/// Only for CPUs with AVX2: `select` hands this out after checking.
pub(super) static KERNELS: SharpYuvKernels = SharpYuvKernels {
    // SAFETY: (all three) this table is private to `sharpyuv` and only
    // returned when the CPU has AVX2, the one feature these functions need.
    update_y: |reference, src, dst, bit_depth| unsafe { update_y(reference, src, dst, bit_depth) },
    // SAFETY: as above.
    update_rgb: |reference, src, dst| unsafe { update_rgb(reference, src, dst) },
    // SAFETY: as above.
    filter_row: |a, b, best_y, out, bit_depth| unsafe {
        if bit_depth <= 10 {
            filter_row_16(a, b, best_y, out, bit_depth);
        } else {
            filter_row_32(a, b, best_y, out, bit_depth);
        }
    },
};

/// Clips signed values to `0..=max`.
#[inline]
#[target_feature(enable = "avx2")]
fn clip(v: __m256i, max: __m256i) -> __m256i {
    _mm256_max_epi16(_mm256_min_epi16(v, max), _mm256_setzero_si256())
}

/// The largest sample, in every lane.
#[inline]
#[target_feature(enable = "avx2")]
fn max_sample(bit_depth: u32) -> __m256i {
    _mm256_set1_epi16(((1 << bit_depth) - 1) as i16)
}

/// Samples have at most 14 bits, so their differences fit 16 signed bits. The
/// sum has 8 lanes of 32 bits, each of which takes two differences a step:
/// enough for rows of a million samples.
#[target_feature(enable = "avx2")]
fn update_y(reference: &[u16], src: &[u16], dst: &mut [u16], bit_depth: u32) -> u64 {
    let len = dst.len();
    let max = max_sample(bit_depth);
    let one = _mm256_set1_epi16(1);
    let mut sum = _mm256_setzero_si256();
    let mut i = 0;
    while i + 16 <= len {
        let diff = _mm256_sub_epi16(load_u16x16(reference, i), load_u16x16(src, i));
        let new = _mm256_add_epi16(load_u16x16(dst, i), diff);
        store_u16x16(dst, i, clip(new, max));
        let magnitudes = _mm256_madd_epi16(_mm256_abs_epi16(diff), one);
        sum = _mm256_add_epi32(sum, magnitudes);
        i += 16;
    }
    let mut lanes = [0; 8];
    store_u32x8(&mut lanes, 0, sum);
    let diff: u64 = lanes.into_iter().map(u64::from).sum();
    diff + portable::update_y(&reference[i..], &src[i..], &mut dst[i..], bit_depth)
}

#[target_feature(enable = "avx2")]
fn update_rgb(reference: &[i16], src: &[i16], dst: &mut [i16]) {
    let len = dst.len();
    let mut i = 0;
    while i + 16 <= len {
        let diff = _mm256_sub_epi16(load_s16x16(reference, i), load_s16x16(src, i));
        let new = _mm256_add_epi16(load_s16x16(dst, i), diff);
        store_s16x16(dst, i, new);
        i += 16;
    }
    portable::update_rgb(&reference[i..], &src[i..], &mut dst[i..]);
}

/// Adds the interpolated values `v0` and `v1`, which alternate in the output,
/// to 32 samples of `best_y` and stores them clipped.
#[inline]
#[target_feature(enable = "avx2")]
fn add_and_store(
    v0: __m256i,
    v1: __m256i,
    best_y: &[u16],
    out: &mut [u16],
    at: usize,
    max: __m256i,
) {
    // Unpacking works within each lane: values 0..4 and 8..12 of both in the
    // first register, 4..8 and 12..16 in the second.
    let lo = _mm256_unpacklo_epi16(v0, v1);
    let hi = _mm256_unpackhi_epi16(v0, v1);
    let first = _mm256_permute2x128_si256::<0x20>(lo, hi);
    let second = _mm256_permute2x128_si256::<0x31>(lo, hi);
    // A sample has at most 14 bits. Where the sum saturates, it is far past
    // `max` in any case.
    let first = _mm256_adds_epi16(load_u16x16(best_y, at), first);
    let second = _mm256_adds_epi16(load_u16x16(best_y, at + 16), second);
    store_u16x16(out, at, clip(first, max));
    store_u16x16(out, at + 16, clip(second, max));
}

/// Up to 10 bits, where every sum of the SSE2 kernel's arithmetic fits 16
/// bits.
#[target_feature(enable = "avx2")]
fn filter_row_16(a: &[i16], b: &[i16], best_y: &[u16], out: &mut [u16], bit_depth: u32) {
    let len = out.len() / 2;
    let max = max_sample(bit_depth);
    let k8 = _mm256_set1_epi16(8);
    let mut i = 0;
    while i + 16 <= len {
        let a0 = load_s16x16(a, i);
        let a1 = load_s16x16(a, i + 1);
        let b0 = load_s16x16(b, i);
        let b1 = load_s16x16(b, i + 1);
        let a0b1 = _mm256_add_epi16(a0, b1);
        let a1b0 = _mm256_add_epi16(a1, b0);
        let all_8 = _mm256_add_epi16(_mm256_add_epi16(a0b1, a1b0), k8);
        // (3 * a0 + 3 * b1 + a1 + b0 + 8) >> 3, and with the pairs swapped.
        let c0 = _mm256_add_epi16(_mm256_add_epi16(a0b1, a0b1), all_8);
        let c1 = _mm256_add_epi16(_mm256_add_epi16(a1b0, a1b0), all_8);
        let c0 = _mm256_srai_epi16::<3>(c0);
        let c1 = _mm256_srai_epi16::<3>(c1);
        let v0 = _mm256_srai_epi16::<1>(_mm256_add_epi16(c1, a0));
        let v1 = _mm256_srai_epi16::<1>(_mm256_add_epi16(c0, a1));
        add_and_store(v0, v1, best_y, out, 2 * i, max);
        i += 16;
    }
    sse2::filter_row_16(
        &a[i..],
        &b[i..],
        &best_y[2 * i..],
        &mut out[2 * i..],
        bit_depth,
    );
}

/// Any depth: the weighted sums are of 32 bits. The weights add up to 16, so
/// after the shift by 4 the result is within the range of the inputs, and
/// packing it to 16 bits does not saturate.
#[target_feature(enable = "avx2")]
fn filter_row_32(a: &[i16], b: &[i16], best_y: &[u16], out: &mut [u16], bit_depth: u32) {
    let len = out.len() / 2;
    let max = max_sample(bit_depth);
    let k8 = _mm256_set1_epi32(8);
    // Two 16-bit weights in each 32-bit lane, the one for `x0` first.
    let (w9_3, w3_1) = (
        _mm256_set1_epi32(3 << 16 | 9),
        _mm256_set1_epi32(1 << 16 | 3),
    );
    let (w3_9, w1_3) = (
        _mm256_set1_epi32(9 << 16 | 3),
        _mm256_set1_epi32(3 << 16 | 1),
    );
    let weigh = |a, b, a_weights, b_weights| {
        let a = _mm256_madd_epi16(a, a_weights);
        let b = _mm256_madd_epi16(b, b_weights);
        _mm256_srai_epi32::<4>(_mm256_add_epi32(_mm256_add_epi32(a, b), k8))
    };
    let mut i = 0;
    while i + 16 <= len {
        let a0 = load_s16x16(a, i);
        let a1 = load_s16x16(a, i + 1);
        let b0 = load_s16x16(b, i);
        let b1 = load_s16x16(b, i + 1);
        let (a_lo, a_hi) = (_mm256_unpacklo_epi16(a0, a1), _mm256_unpackhi_epi16(a0, a1));
        let (b_lo, b_hi) = (_mm256_unpacklo_epi16(b0, b1), _mm256_unpackhi_epi16(b0, b1));
        // Packing undoes the order that unpacking left, lane by lane.
        // v0 = (9 * a0 + 3 * a1 + 3 * b0 + b1 + 8) >> 4
        let v0 = _mm256_packs_epi32(weigh(a_lo, b_lo, w9_3, w3_1), weigh(a_hi, b_hi, w9_3, w3_1));
        // v1 = (3 * a0 + 9 * a1 + b0 + 3 * b1 + 8) >> 4
        let v1 = _mm256_packs_epi32(weigh(a_lo, b_lo, w3_9, w1_3), weigh(a_hi, b_hi, w3_9, w1_3));
        add_and_store(v0, v1, best_y, out, 2 * i, max);
        i += 16;
    }
    sse2::filter_row_32(
        &a[i..],
        &b[i..],
        &best_y[2 * i..],
        &mut out[2 * i..],
        bit_depth,
    );
}
