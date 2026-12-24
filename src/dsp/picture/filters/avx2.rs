//! The alpha plane's prediction filters for x86 AVX2.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{
    FilterKernels,
    portable::{self, filter_plane, gradient_predictor},
    sse2::restore_gradient_16,
};
use crate::dsp::picture::avx2::*;

/// Only for CPUs with AVX2: `select` hands this out after checking.
pub(super) static KERNELS: FilterKernels = FilterKernels {
    // SAFETY: (all six) this table is private to `filters` and only returned
    // when the CPU has AVX2, the one feature these functions need.
    horizontal: |data, width, height, stride, out| {
        filter_plane(
            data,
            width,
            height,
            stride,
            out,
            |src, pred, dst| unsafe { predict_line(src, pred, dst) },
            // SAFETY: as above.
            |row, _, out| unsafe { predict_line(&row[1..], &row[..row.len() - 1], &mut out[1..]) },
        );
    },
    // SAFETY: as above.
    vertical: |data, width, height, stride, out| {
        filter_plane(
            data,
            width,
            height,
            stride,
            out,
            |src, pred, dst| unsafe { predict_line(src, pred, dst) },
            // SAFETY: as above.
            |row, prev, out| unsafe { predict_line(row, prev, out) },
        );
    },
    // SAFETY: as above.
    gradient: |data, width, height, stride, out| {
        filter_plane(
            data,
            width,
            height,
            stride,
            out,
            |src, pred, dst| unsafe { predict_line(src, pred, dst) },
            // SAFETY: as above.
            |row, prev, out| unsafe { gradient_predict_direct(row, prev, out) },
        );
    },
    // SAFETY: as above.
    horizontal_unfilter: |prev, row| unsafe { horizontal_unfilter(prev, row) },
    // SAFETY: as above.
    vertical_unfilter: |prev, row| unsafe { vertical_unfilter(prev, row) },
    // SAFETY: as above.
    gradient_unfilter: |prev, row| unsafe { gradient_unfilter(prev, row) },
};

#[target_feature(enable = "avx2")]
fn predict_line(src: &[u8], pred: &[u8], dst: &mut [u8]) {
    let mut i = 0;
    while i + 32 <= dst.len() {
        let error = _mm256_sub_epi8(load_u8x32(src, i), load_u8x32(pred, i));
        store_u8x32(dst, i, error);
        i += 32;
    }
    portable::predict_line(&src[i..], &pred[i..], &mut dst[i..]);
}

/// `left + top - top_left` as 16-bit values: samples 0 to 7 and 16 to 23, then
/// samples 8 to 15 and 24 to 31.
#[inline]
#[target_feature(enable = "avx2")]
fn gradient_words(left: __m256i, top: __m256i, top_left: __m256i) -> (__m256i, __m256i) {
    let zero = _mm256_setzero_si256();
    let low = _mm256_sub_epi16(
        _mm256_add_epi16(
            _mm256_unpacklo_epi8(left, zero),
            _mm256_unpacklo_epi8(top, zero),
        ),
        _mm256_unpacklo_epi8(top_left, zero),
    );
    let high = _mm256_sub_epi16(
        _mm256_add_epi16(
            _mm256_unpackhi_epi8(left, zero),
            _mm256_unpackhi_epi8(top, zero),
        ),
        _mm256_unpackhi_epi8(top_left, zero),
    );
    (low, high)
}

#[target_feature(enable = "avx2")]
fn gradient_predict_direct(row: &[u8], top: &[u8], out: &mut [u8]) {
    let width = out.len();
    let mut i = 1;
    while i + 32 <= width {
        let (low, high) = gradient_words(
            load_u8x32(row, i - 1),
            load_u8x32(top, i),
            load_u8x32(top, i - 1),
        );
        // Unpacking and packing both work within 128-bit lanes, so the order
        // of the samples is restored.
        let pred = _mm256_packus_epi16(low, high);
        store_u8x32(out, i, _mm256_sub_epi8(load_u8x32(row, i), pred));
        i += 32;
    }
    while i < width {
        let pred = gradient_predictor(row[i - 1], top[i], top[i - 1]);
        out[i] = row[i].wrapping_sub(pred);
        i += 1;
    }
}

/// The last byte, in every byte.
#[inline]
#[target_feature(enable = "avx2")]
fn broadcast_last(a: __m256i) -> __m256i {
    let last = _mm_srli_si128::<15>(_mm256_extracti128_si256::<1>(a));
    _mm256_broadcastb_epi8(last)
}

/// Each byte plus all those before it.
#[inline]
#[target_feature(enable = "avx2")]
fn running_sum(a: __m256i) -> __m256i {
    // By adding ever longer shifts, which stay within each 128-bit lane.
    let a = _mm256_add_epi8(a, _mm256_slli_si256::<1>(a));
    let a = _mm256_add_epi8(a, _mm256_slli_si256::<2>(a));
    let a = _mm256_add_epi8(a, _mm256_slli_si256::<4>(a));
    let a = _mm256_add_epi8(a, _mm256_slli_si256::<8>(a));
    // The high lane lacks the sum of the low one, which is its last byte.
    // 0x08 moves the low lane up and clears the low one, where the shuffle then
    // spreads a zero.
    let low = _mm256_permute2x128_si256::<0x08>(a, a);
    _mm256_add_epi8(a, _mm256_shuffle_epi8(low, _mm256_set1_epi8(15)))
}

#[target_feature(enable = "avx2")]
fn horizontal_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    row[0] = row[0].wrapping_add(prev.map_or(0, |prev| prev[0]));
    let mut last = _mm256_set1_epi8(row[0] as i8);
    let mut i = 1;
    while i + 32 <= row.len() {
        let a = _mm256_add_epi8(running_sum(load_u8x32(row, i)), last);
        store_u8x32(row, i, a);
        last = broadcast_last(a);
        i += 32;
    }
    while i < row.len() {
        row[i] = row[i].wrapping_add(row[i - 1]);
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
fn vertical_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let Some(prev) = prev else {
        return horizontal_unfilter(None, row);
    };
    let mut i = 0;
    while i + 32 <= row.len() {
        let sum = _mm256_add_epi8(load_u8x32(row, i), load_u8x32(prev, i));
        store_u8x32(row, i, sum);
        i += 32;
    }
    portable::vertical_unfilter(Some(&prev[i..]), &mut row[i..]);
}

/// As the SSE2 one, 32 samples at a time. Where a prediction is clipped, the
/// 32 samples are left to the SSE2 step, sixteen at a time.
#[target_feature(enable = "avx2")]
fn gradient_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let Some(prev) = prev else {
        return horizontal_unfilter(None, row);
    };
    row[0] = row[0].wrapping_add(prev[0]);
    // A prediction below 0 or above 255 has a bit set in its high byte.
    let out_of_range = _mm256_set1_epi16(0xff00_u16 as i16);
    // The last sample restored minus the one above it, in every byte.
    let mut diff = _mm256_set1_epi8(row[0].wrapping_sub(prev[0]) as i8);
    // The last samples restored. Only the last byte is used.
    let mut last = _mm256_set1_epi8(row[0] as i8);
    let mut i = 1;
    while i + 32 <= row.len() {
        let top = load_u8x32(prev, i);
        let top_left = load_u8x32(prev, i - 1);
        let sum = _mm256_add_epi8(diff, running_sum(load_u8x32(row, i)));
        let a = _mm256_add_epi8(top, sum);
        // The samples one place to the left. `alignr` works within lanes, so
        // it is given the lane before each lane of `a`: 0x21 puts the high lane
        // of `last` in the low one and the low lane of `a` in the high one.
        let before = _mm256_permute2x128_si256::<0x21>(last, a);
        let left = _mm256_alignr_epi8::<15>(a, before);
        let (low, high) = gradient_words(left, top, top_left);
        if _mm256_testz_si256(_mm256_or_si256(low, high), out_of_range) == 1 {
            store_u8x32(row, i, a);
            diff = broadcast_last(sum);
            last = a;
        } else {
            restore_gradient_16(prev, row, i);
            restore_gradient_16(prev, row, i + 16);
            let sample = row[i + 31];
            diff = _mm256_set1_epi8(sample.wrapping_sub(prev[i + 31]) as i8);
            last = _mm256_set1_epi8(sample as i8);
        }
        i += 32;
    }
    if i + 16 <= row.len() {
        restore_gradient_16(prev, row, i);
        i += 16;
    }
    portable::gradient_unfilter_from(prev, row, i..row.len());
}
