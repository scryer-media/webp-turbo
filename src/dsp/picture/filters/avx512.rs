//! The alpha plane's prediction filters for x86 AVX-512 (F and BW).
//!
//! The end of a row is the same step with masked loads and stores. Undoing the
//! horizontal and the gradient filter makes each sample depend on the one
//! before it, and the running sum over a register that this takes gets longer
//! with its width, so these two stay with the AVX2 kernels.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{FilterKernels, avx2, portable::filter_plane};
use crate::dsp::picture::avx512::*;

/// Only for CPUs with AVX-512: `select` hands this out after checking.
pub(super) static KERNELS: FilterKernels = FilterKernels {
    // SAFETY: (all four) this table is private to `filters` and only returned
    // when the CPU has AVX-512 F and BW, the features these functions need.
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
    horizontal_unfilter: avx2::KERNELS.horizontal_unfilter,
    // SAFETY: as above.
    vertical_unfilter: |prev, row| unsafe { vertical_unfilter(prev, row) },
    gradient_unfilter: avx2::KERNELS.gradient_unfilter,
};

#[target_feature(enable = "avx512f,avx512bw")]
fn predict_line(src: &[u8], pred: &[u8], dst: &mut [u8]) {
    let mut i = 0;
    while i < dst.len() {
        let n = (dst.len() - i).min(64);
        let error = _mm512_sub_epi8(load_first_u8(src, i, n), load_first_u8(pred, i, n));
        store_first_u8(dst, i, n, error);
        i += n;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn gradient_predict_direct(row: &[u8], top: &[u8], out: &mut [u8]) {
    let zero = _mm512_setzero_si512();
    let width = out.len();
    let mut i = 1;
    while i < width {
        let n = (width - i).min(64);
        let left = load_first_u8(row, i - 1, n);
        let above = load_first_u8(top, i, n);
        let top_left = load_first_u8(top, i - 1, n);
        let low = _mm512_sub_epi16(
            _mm512_add_epi16(
                _mm512_unpacklo_epi8(left, zero),
                _mm512_unpacklo_epi8(above, zero),
            ),
            _mm512_unpacklo_epi8(top_left, zero),
        );
        let high = _mm512_sub_epi16(
            _mm512_add_epi16(
                _mm512_unpackhi_epi8(left, zero),
                _mm512_unpackhi_epi8(above, zero),
            ),
            _mm512_unpackhi_epi8(top_left, zero),
        );
        // Unpacking and packing both work within 128-bit lanes, so the order
        // of the samples is restored. Packing clips to 0..=255.
        let pred = _mm512_packus_epi16(low, high);
        store_first_u8(out, i, n, _mm512_sub_epi8(load_first_u8(row, i, n), pred));
        i += n;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn vertical_unfilter(prev: Option<&[u8]>, row: &mut [u8]) {
    let Some(prev) = prev else {
        return (avx2::KERNELS.horizontal_unfilter)(None, row);
    };
    let mut i = 0;
    while i < row.len() {
        let n = (row.len() - i).min(64);
        let sum = _mm512_add_epi8(load_first_u8(row, i, n), load_first_u8(prev, i, n));
        store_first_u8(row, i, n, sum);
        i += n;
    }
}
