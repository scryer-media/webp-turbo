//! The inner loops of the sharp RGB to YUV conversion for x86 AVX-512 (F and
//! BW), 32 values a step.
//!
//! The arithmetic is that of the AVX2 kernels, and explained there. The end of
//! a row is the same step with masked loads and stores: what is masked off is
//! zero, which adds nothing to a sum.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{
    SharpYuvKernels, avx2,
    gray_sse2::{GREEN_BLUE, RED_GREEN},
};
use crate::dsp::picture::avx512::*;

/// Only for CPUs with AVX-512: `select` hands this out after checking.
pub(super) static KERNELS: SharpYuvKernels = SharpYuvKernels {
    // SAFETY: (all six) this table is private to `sharpyuv` and only returned
    // when the CPU has AVX-512 F and BW, the features these functions need.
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
    // SAFETY: as above.
    gray: |rgb, y| unsafe { gray(rgb, y) },
    // SAFETY: as above.
    average: |rows, out| unsafe { average(rows, out) },
    // SAFETY: as above.
    subtract_gray: |rgb, dst| unsafe { subtract_gray(rgb, dst) },
    interpolate: avx2::KERNELS.interpolate,
    import_bytes: avx2::KERNELS.import_bytes,
    luma_bytes: avx2::KERNELS.luma_bytes,
    chroma_bytes: avx2::KERNELS.chroma_bytes,
};

/// Clips signed values to `0..=max`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn clip(v: __m512i, max: __m512i) -> __m512i {
    _mm512_max_epi16(_mm512_min_epi16(v, max), _mm512_setzero_si512())
}

/// The largest sample, in every lane.
#[inline]
#[target_feature(enable = "avx512f")]
fn max_sample(bit_depth: u32) -> __m512i {
    _mm512_set1_epi16(((1 << bit_depth) - 1) as i16)
}

/// The sum has 16 lanes of 32 bits, each of which takes two differences of at
/// most 14 bits a step: enough for rows of two million samples.
#[target_feature(enable = "avx512f,avx512bw")]
fn update_y(reference: &[u16], src: &[u16], dst: &mut [u16], bit_depth: u32) -> u64 {
    let max = max_sample(bit_depth);
    let one = _mm512_set1_epi16(1);
    let mut sum = _mm512_setzero_si512();
    let mut i = 0;
    while i < dst.len() {
        let n = (dst.len() - i).min(32);
        let diff = _mm512_sub_epi16(load_first_u16(reference, i, n), load_first_u16(src, i, n));
        let new = _mm512_add_epi16(load_first_u16(dst, i, n), diff);
        store_first_u16(dst, i, n, clip(new, max));
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_abs_epi16(diff), one));
        i += n;
    }
    let mut lanes = [0; 16];
    store_u32x16(&mut lanes, 0, sum);
    lanes.into_iter().map(u64::from).sum()
}

#[target_feature(enable = "avx512f,avx512bw")]
fn update_rgb(reference: &[i16], src: &[i16], dst: &mut [i16]) {
    let mut i = 0;
    while i < dst.len() {
        let n = (dst.len() - i).min(32);
        let diff = _mm512_sub_epi16(load_first_s16(reference, i, n), load_first_s16(src, i, n));
        let new = _mm512_add_epi16(load_first_s16(dst, i, n), diff);
        store_first_s16(dst, i, n, new);
        i += n;
    }
}

/// Adds the interpolated values `v0` and `v1`, which alternate in the output,
/// to `2 * n` samples of `best_y`, `n` at most 32, and stores them clipped.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn add_and_store(
    [v0, v1]: [__m512i; 2],
    best_y: &[u16],
    out: &mut [u16],
    at: usize,
    n: usize,
    max: __m512i,
) {
    // Unpacking works within each lane: lane `k` of `lo` has the outputs from
    // `16 * k` on and that of `hi` those from `16 * k + 8`. So the output takes
    // a lane of each in turn.
    let lo = _mm512_unpacklo_epi16(v0, v1);
    let hi = _mm512_unpackhi_epi16(v0, v1);
    let orders = [
        _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11),
        _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15),
    ];
    for (j, order) in orders.into_iter().enumerate() {
        let (at, len) = part(at, 2 * n, 32, j);
        let v = _mm512_permutex2var_epi64(lo, order, hi);
        // Where the sum saturates, it is far past `max` in any case.
        let sum = _mm512_adds_epi16(load_first_u16(best_y, at, len), v);
        store_first_u16(out, at, len, clip(sum, max));
    }
}

/// Up to 10 bits, where every sum fits 16 bits.
#[target_feature(enable = "avx512f,avx512bw")]
fn filter_row_16(a: &[i16], b: &[i16], best_y: &[u16], out: &mut [u16], bit_depth: u32) {
    let len = out.len() / 2;
    let max = max_sample(bit_depth);
    let k8 = _mm512_set1_epi16(8);
    let mut i = 0;
    while i < len {
        let n = (len - i).min(32);
        let [a0, a1] = each!(at in [i, i + 1] => load_first_s16(a, at, n));
        let [b0, b1] = each!(at in [i, i + 1] => load_first_s16(b, at, n));
        let a0b1 = _mm512_add_epi16(a0, b1);
        let a1b0 = _mm512_add_epi16(a1, b0);
        let all_8 = _mm512_add_epi16(_mm512_add_epi16(a0b1, a1b0), k8);
        // (3 * a0 + 3 * b1 + a1 + b0 + 8) >> 3, and with the pairs swapped.
        let c0 = _mm512_add_epi16(_mm512_add_epi16(a0b1, a0b1), all_8);
        let c1 = _mm512_add_epi16(_mm512_add_epi16(a1b0, a1b0), all_8);
        let c0 = _mm512_srai_epi16::<3>(c0);
        let c1 = _mm512_srai_epi16::<3>(c1);
        let v0 = _mm512_srai_epi16::<1>(_mm512_add_epi16(c1, a0));
        let v1 = _mm512_srai_epi16::<1>(_mm512_add_epi16(c0, a1));
        add_and_store([v0, v1], best_y, out, 2 * i, n, max);
        i += n;
    }
}

/// Any depth: the weighted sums are of 32 bits.
#[target_feature(enable = "avx512f,avx512bw")]
fn filter_row_32(a: &[i16], b: &[i16], best_y: &[u16], out: &mut [u16], bit_depth: u32) {
    let len = out.len() / 2;
    let max = max_sample(bit_depth);
    let k8 = _mm512_set1_epi32(8);
    // Two 16-bit weights in each 32-bit lane, the one for `x0` first.
    let [w9_3, w3_1] = each!(w in [(3 << 16) | 9, (1 << 16) | 3] => _mm512_set1_epi32(w));
    let [w3_9, w1_3] = each!(w in [(9 << 16) | 3, (3 << 16) | 1] => _mm512_set1_epi32(w));
    let weigh = |a, b, a_weights, b_weights| {
        let a = _mm512_madd_epi16(a, a_weights);
        let b = _mm512_madd_epi16(b, b_weights);
        _mm512_srai_epi32::<4>(_mm512_add_epi32(_mm512_add_epi32(a, b), k8))
    };
    let mut i = 0;
    while i < len {
        let n = (len - i).min(32);
        let [a0, a1] = each!(at in [i, i + 1] => load_first_s16(a, at, n));
        let [b0, b1] = each!(at in [i, i + 1] => load_first_s16(b, at, n));
        let (a_lo, a_hi) = (_mm512_unpacklo_epi16(a0, a1), _mm512_unpackhi_epi16(a0, a1));
        let (b_lo, b_hi) = (_mm512_unpacklo_epi16(b0, b1), _mm512_unpackhi_epi16(b0, b1));
        // Packing undoes the order that unpacking left, lane by lane.
        // v0 = (9 * a0 + 3 * a1 + 3 * b0 + b1 + 8) >> 4
        let v0 = _mm512_packs_epi32(weigh(a_lo, b_lo, w9_3, w3_1), weigh(a_hi, b_hi, w9_3, w3_1));
        // v1 = (3 * a0 + 9 * a1 + b0 + 3 * b1 + 8) >> 4
        let v1 = _mm512_packs_epi32(weigh(a_lo, b_lo, w3_9, w1_3), weigh(a_hi, b_hi, w3_9, w1_3));
        add_and_store([v0, v1], best_y, out, 2 * i, n, max);
        i += n;
    }
}

/// `portable::gray` of 32 pixels, whose order is kept: the packs undo what the
/// unpacks do within each lane.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn gray_32(rgb: [__m512i; 3]) -> __m512i {
    let bias = _mm512_set1_epi16(i16::MIN);
    let [r, g, b] = each!(v in [rgb[0], rgb[1], rgb[2]] => _mm512_xor_si512(v, bias));
    // The whole sum is within 65536 times -32768..=32767, and adding one half
    // of 65536 keeps it within 32 bits.
    let weigh = |rg, gb| {
        let sum = _mm512_add_epi32(
            _mm512_madd_epi16(rg, _mm512_set1_epi32(RED_GREEN)),
            _mm512_madd_epi16(gb, _mm512_set1_epi32(GREEN_BLUE)),
        );
        _mm512_srai_epi32::<16>(_mm512_add_epi32(sum, _mm512_set1_epi32(1 << 15)))
    };
    let lo = weigh(_mm512_unpacklo_epi16(r, g), _mm512_unpacklo_epi16(g, b));
    let hi = weigh(_mm512_unpackhi_epi16(r, g), _mm512_unpackhi_epi16(g, b));
    _mm512_xor_si512(_mm512_packs_epi32(lo, hi), bias)
}

#[target_feature(enable = "avx512f,avx512bw")]
fn gray(rgb: &[u16], y: &mut [u16]) {
    let w = y.len();
    let mut i = 0;
    while i < w {
        let n = (w - i).min(32);
        let v = gray_32(each!(channel in [0, w, 2 * w] => load_first_u16(rgb, channel + i, n)));
        store_first_u16(y, i, n, v);
        i += n;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn subtract_gray(rgb: &[u16], dst: &mut [i16]) {
    let w = dst.len() / 3;
    let mut i = 0;
    while i < w {
        let n = (w - i).min(32);
        let values = each!(channel in [0, w, 2 * w] => load_first_u16(rgb, channel + i, n));
        let gray = gray_32(values);
        for (c, v) in values.into_iter().enumerate() {
            store_first_s16(dst, c * w + i, n, _mm512_sub_epi16(v, gray));
        }
        i += n;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn average(rows: [&[u16]; 2], out: &mut [u16]) {
    let bias = _mm512_set1_epi16(i16::MIN);
    let one = _mm512_set1_epi16(1);
    // Each lane of the packed sums has four averages of the first half, then
    // four of the second.
    let order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    let mut i = 0;
    while i < out.len() {
        let n = (out.len() - i).min(32);
        let [lo, hi] = each!(j in [0, 1] => {
            let (at, len) = part(2 * i, 2 * n, 32, j);
            let [a, b] = each!(row in [rows[0], rows[1]] => {
                let v = _mm512_xor_si512(load_first_u16(row, at, len), bias);
                _mm512_madd_epi16(v, one)
            });
            let sum = _mm512_add_epi32(_mm512_add_epi32(a, b), _mm512_set1_epi32(2));
            _mm512_srai_epi32::<2>(sum)
        });
        let packed = _mm512_permutexvar_epi64(order, _mm512_packs_epi32(lo, hi));
        store_first_u16(out, i, n, _mm512_xor_si512(packed, bias));
        i += n;
    }
}
