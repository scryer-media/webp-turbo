//! Alpha kernels for x86 AVX2, 8 pixels or 32 bytes a step.
//!
//! The arithmetic is that of the SSE2 kernels. Unpacking bytes to words and
//! packing them back both work within a 128-bit lane, so one undoes the other
//! and the order of the pixels is kept.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{AlphaKernels, portable, sse2};
use crate::dsp::picture::{avx2::*, x86::*};

/// Only for CPUs with AVX2: `select` hands this out after checking.
pub(super) static KERNELS: AlphaKernels = AlphaKernels {
    // SAFETY: (all eleven) this table is private to `alpha` and only returned
    // when the CPU has AVX2, the one feature these functions need.
    mult_argb_row: |row, inverse| unsafe { mult_argb_row(row, inverse) },
    // SAFETY: as above.
    mult_row: |row, alpha, inverse| unsafe { mult_row(row, alpha, inverse) },
    // SAFETY: as above.
    apply_alpha_multiply: |rgba, alpha_first, width, height, stride| unsafe {
        apply_alpha_multiply(rgba, alpha_first, width, height, stride)
    },
    apply_alpha_multiply_4444: portable::apply_alpha_multiply_4444,
    // SAFETY: as above.
    pack_rgb24: |rgb, out| unsafe { pack_rgb24(rgb, out) },
    // SAFETY: as above.
    dispatch_alpha: |alpha, alpha_stride, width, height, dst, dst_stride| unsafe {
        dispatch_alpha(alpha, alpha_stride, width, height, dst, dst_stride)
    },
    // SAFETY: as above.
    dispatch_alpha_to_green: |alpha, alpha_stride, width, height, dst, dst_stride| unsafe {
        dispatch_alpha_to_green(alpha, alpha_stride, width, height, dst, dst_stride)
    },
    // SAFETY: as above.
    extract_alpha: |argb, argb_stride, width, height, alpha, alpha_stride| unsafe {
        extract_alpha(argb, argb_stride, width, height, alpha, alpha_stride)
    },
    // SAFETY: as above.
    extract_green: |argb, alpha| unsafe { extract_green(argb, alpha) },
    // SAFETY: as above.
    has_alpha_8b: |src| unsafe { has_alpha_8b(src) },
    // SAFETY: as above.
    has_alpha_32b: |src, length| unsafe { has_alpha_32b(src, length) },
    // SAFETY: as above.
    alpha_replace: |row, color| unsafe { alpha_replace(row, color) },
};

/// Whether every byte is 0xff.
#[inline]
#[target_feature(enable = "avx2")]
fn all_ones(v: __m256i) -> bool {
    _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_set1_epi8(-1))) == -1
}

/// Whether each 32-bit value, none of them over 0xff, is 0xff.
#[inline]
#[target_feature(enable = "avx2")]
fn all_opaque(v: __m256i) -> bool {
    all_ones(_mm256_cmpeq_epi32(v, _mm256_set1_epi32(0xFF)))
}

/// Multiplies the colours of 8 pixels by their alpha, which is the first byte
/// of each or the last, and divides by 255: rounding to nearest with `ROUND`,
/// down without. Alpha keeps its value.
#[inline]
#[target_feature(enable = "avx2")]
fn premultiply<const ALPHA_FIRST: bool, const ROUND: bool>(argb: __m256i) -> __m256i {
    let zero = _mm256_setzero_si256();
    // Alpha as the words that multiply the colours, for the low two pixels of
    // each lane and the high two. The word for alpha itself is left zero here
    // and becomes 0xff, since x * 255 / 255 is x with either rounding.
    let (spread_lo, spread_hi, opaque) = if ALPHA_FIRST {
        (
            _mm_setr_epi8(-1, -1, 0, -1, 0, -1, 0, -1, -1, -1, 4, -1, 4, -1, 4, -1),
            _mm_setr_epi8(-1, -1, 8, -1, 8, -1, 8, -1, -1, -1, 12, -1, 12, -1, 12, -1),
            _mm256_set1_epi64x(0xFF),
        )
    } else {
        (
            _mm_setr_epi8(3, -1, 3, -1, 3, -1, -1, -1, 7, -1, 7, -1, 7, -1, -1, -1),
            _mm_setr_epi8(
                11, -1, 11, -1, 11, -1, -1, -1, 15, -1, 15, -1, 15, -1, -1, -1,
            ),
            _mm256_set1_epi64x(0xFF << 48),
        )
    };
    let alpha_lo = _mm256_shuffle_epi8(argb, _mm256_broadcastsi128_si256(spread_lo));
    let alpha_hi = _mm256_shuffle_epi8(argb, _mm256_broadcastsi128_si256(spread_hi));
    let lo = scale::<ROUND>(
        _mm256_unpacklo_epi8(argb, zero),
        _mm256_or_si256(alpha_lo, opaque),
    );
    let hi = scale::<ROUND>(
        _mm256_unpackhi_epi8(argb, zero),
        _mm256_or_si256(alpha_hi, opaque),
    );
    _mm256_packus_epi16(lo, hi)
}

/// `x * alpha / 255` of 16-bit values up to 255.
#[inline]
#[target_feature(enable = "avx2")]
fn scale<const ROUND: bool>(x: __m256i, alpha: __m256i) -> __m256i {
    // The product is at most 255 * 255 = 65025, so as an unsigned word it
    // fits, even with 128 added.
    let product = _mm256_mullo_epi16(x, alpha);
    if ROUND {
        let rounded = _mm256_add_epi16(product, _mm256_set1_epi16(128));
        _mm256_mulhi_epu16(rounded, _mm256_set1_epi16(0x0101))
    } else {
        let high = _mm256_mulhi_epu16(product, _mm256_set1_epi16(0x8081_u16 as i16));
        _mm256_srli_epi16::<7>(high)
    }
}

#[target_feature(enable = "avx2")]
fn mult_argb_row(row: &mut [u32], inverse: bool) {
    let mut i = 0;
    if !inverse {
        while i + 8 <= row.len() {
            let out = premultiply::<false, true>(load_u32x8(row, i));
            store_u32x8(row, i, out);
            i += 8;
        }
    }
    portable::mult_argb_row(&mut row[i..], inverse);
}

#[target_feature(enable = "avx2")]
fn mult_row(row: &mut [u8], alpha: &[u8], inverse: bool) {
    let width = row.len();
    let alpha = &alpha[..width];
    let mut i = 0;
    if !inverse {
        let zero = _mm256_setzero_si256();
        while i + 32 <= width {
            let x = load_u8x32(row, i);
            let a = load_u8x32(alpha, i);
            let lo = scale::<true>(_mm256_unpacklo_epi8(x, zero), _mm256_unpacklo_epi8(a, zero));
            let hi = scale::<true>(_mm256_unpackhi_epi8(x, zero), _mm256_unpackhi_epi8(a, zero));
            store_u8x32(row, i, _mm256_packus_epi16(lo, hi));
            i += 32;
        }
    }
    // The SSE2 kernel takes 8 at a time of what is left.
    sse2::mult_row(&mut row[i..], &alpha[i..], inverse);
}

#[target_feature(enable = "avx2")]
fn apply_alpha_multiply(
    rgba: &mut [u8],
    alpha_first: bool,
    width: usize,
    height: usize,
    stride: usize,
) {
    for row in rgba.chunks_mut(stride).take(height) {
        let row = &mut row[..4 * width];
        let mut i = 0;
        while i + 8 <= width {
            let argb = load_u8x32(row, 4 * i);
            let out = if alpha_first {
                premultiply::<true, false>(argb)
            } else {
                premultiply::<false, false>(argb)
            };
            store_u8x32(row, 4 * i, out);
            i += 8;
        }
        portable::apply_alpha_multiply_row(&mut row[4 * i..], alpha_first);
    }
}

#[target_feature(enable = "avx2")]
fn dispatch_alpha(
    alpha: &[u8],
    alpha_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u8],
    dst_stride: usize,
) -> bool {
    // The AND of all alpha values, which is 0xff only if each of them is.
    let mut mask = 0xFF;
    let mut mask8 = _mm256_set1_epi32(0xFF);
    let alpha_mask = _mm256_set1_epi32(0xFF);
    let rows = alpha.chunks(alpha_stride).zip(dst.chunks_mut(dst_stride));
    for (alpha, dst) in rows.take(height) {
        let alpha = &alpha[..width];
        let mut i = 0;
        // The three bytes after the last alpha value may be past the end of
        // `dst`, hence `<` rather than `<=`.
        while i + 8 < width {
            let a = _mm256_cvtepu8_epi32(load_u8x8(alpha, i));
            let rgb = _mm256_andnot_si256(alpha_mask, load_u8x32(dst, 4 * i));
            store_u8x32(dst, 4 * i, _mm256_or_si256(rgb, a));
            mask8 = _mm256_and_si256(mask8, a);
            i += 8;
        }
        if i < width {
            mask &= portable::dispatch_alpha_row(&alpha[i..], &mut dst[4 * i..]);
        }
    }
    mask != 0xFF || !all_opaque(mask8)
}

#[target_feature(enable = "avx2")]
fn dispatch_alpha_to_green(
    alpha: &[u8],
    alpha_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u32],
    dst_stride: usize,
) {
    let rows = alpha.chunks(alpha_stride).zip(dst.chunks_mut(dst_stride));
    for (alpha, dst) in rows.take(height) {
        let (alpha, dst) = (&alpha[..width], &mut dst[..width]);
        let mut i = 0;
        while i + 8 <= width {
            let a = _mm256_cvtepu8_epi32(load_u8x8(alpha, i));
            store_u32x8(dst, i, _mm256_slli_epi32::<8>(a));
            i += 8;
        }
        portable::dispatch_alpha_to_green_row(&alpha[i..], &mut dst[i..]);
    }
}

/// Packs 8 values of 32 bits, none of them over 0xff, to the low 8 bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn pack_8(v: __m256i) -> __m128i {
    let words = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    _mm_packus_epi16(words, words)
}

#[target_feature(enable = "avx2")]
fn extract_alpha(
    argb: &[u8],
    argb_stride: usize,
    width: usize,
    height: usize,
    alpha: &mut [u8],
    alpha_stride: usize,
) -> bool {
    let mut mask = 0xFF;
    let mut mask32 = _mm256_set1_epi8(-1);
    let mut mask8 = _mm256_set1_epi32(0xFF);
    let a_mask = _mm256_set1_epi32(0xFF);
    let rows = argb.chunks(argb_stride).zip(alpha.chunks_mut(alpha_stride));
    for (argb, alpha) in rows.take(height) {
        let alpha = &mut alpha[..width];
        let load = |at| _mm256_and_si256(load_u8x32(argb, at), a_mask);
        let mut i = 0;
        // As in `dispatch_alpha`, the last pixel may be cut short.
        while i + 32 < width {
            let at = 4 * i;
            let out = pack_32([load(at), load(at + 32), load(at + 64), load(at + 96)]);
            store_u8x32(alpha, i, out);
            mask32 = _mm256_and_si256(mask32, out);
            i += 32;
        }
        while i + 8 < width {
            let a = load(4 * i);
            store_u8x8(alpha, i, pack_8(a));
            mask8 = _mm256_and_si256(mask8, a);
            i += 8;
        }
        if i < width {
            mask &= portable::extract_alpha_row(&argb[4 * i..], &mut alpha[i..]);
        }
    }
    mask == 0xFF && all_ones(mask32) && all_opaque(mask8)
}

#[target_feature(enable = "avx2")]
fn extract_green(argb: &[u32], alpha: &mut [u8]) {
    let size = alpha.len();
    let argb = &argb[..size];
    let mask = _mm256_set1_epi32(0xFF);
    let load = |at| _mm256_and_si256(_mm256_srli_epi32::<8>(load_u32x8(argb, at)), mask);
    let mut i = 0;
    while i + 32 <= size {
        let out = pack_32([load(i), load(i + 8), load(i + 16), load(i + 24)]);
        store_u8x32(alpha, i, out);
        i += 32;
    }
    while i + 8 <= size {
        store_u8x8(alpha, i, pack_8(load(i)));
        i += 8;
    }
    portable::extract_green(&argb[i..], &mut alpha[i..]);
}

/// The AND of four registers.
#[inline]
#[target_feature(enable = "avx2")]
fn and_4([a, b, c, d]: [__m256i; 4]) -> __m256i {
    _mm256_and_si256(_mm256_and_si256(a, b), _mm256_and_si256(c, d))
}

#[target_feature(enable = "avx2")]
fn has_alpha_8b(src: &[u8]) -> bool {
    let mut i = 0;
    while i + 128 <= src.len() {
        let v = and_4(each!(at in [0, 32, 64, 96] => load_u8x32(src, i + at)));
        if !all_ones(v) {
            return true;
        }
        i += 128;
    }
    while i + 32 <= src.len() {
        if !all_ones(load_u8x32(src, i)) {
            return true;
        }
        i += 32;
    }
    portable::has_alpha_8b(&src[i..])
}

#[target_feature(enable = "avx2")]
fn has_alpha_32b(src: &[u8], length: usize) -> bool {
    // Hides the bytes that are not alpha.
    let others = _mm256_set1_epi32(!0xFF);
    let mut i = 0;
    // The three bytes after the last alpha value may be past the end of `src`,
    // hence `<` rather than `<=`.
    while i + 32 < length {
        let v = and_4(each!(at in [0, 32, 64, 96] => load_u8x32(src, 4 * i + at)));
        if !all_ones(_mm256_or_si256(v, others)) {
            return true;
        }
        i += 32;
    }
    while i + 8 < length {
        if !all_ones(_mm256_or_si256(load_u8x32(src, 4 * i), others)) {
            return true;
        }
        i += 8;
    }
    i < length && portable::has_alpha_32b(&src[4 * i..], length - i)
}

#[target_feature(enable = "avx2")]
fn alpha_replace(row: &mut [u32], color: u32) {
    let colors = _mm256_set1_epi32(color as i32);
    let zero = _mm256_setzero_si256();
    let mut i = 0;
    while i + 8 <= row.len() {
        let argb = load_u32x8(row, i);
        let transparent = _mm256_cmpeq_epi32(_mm256_srli_epi32::<24>(argb), zero);
        store_u32x8(row, i, _mm256_blendv_epi8(argb, colors, transparent));
        i += 8;
    }
    portable::alpha_replace(&mut row[i..], color);
}

#[target_feature(enable = "avx2")]
fn pack_rgb24(rgb: &[u8], out: &mut [u32]) {
    let width = out.len();
    let rgb = &rgb[..3 * width];
    // Four pixels take 12 bytes. Those for the high lane are read from 8, not
    // 12, so as to end with the last pixel: they start 4 bytes into the lane.
    // In memory a result is B, G, R, A.
    let order = _mm256_setr_epi8(
        2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1, //
        6, 5, 4, -1, 9, 8, 7, -1, 12, 11, 10, -1, 15, 14, 13, -1,
    );
    let opaque = _mm256_set1_epi32(0xFF00_0000_u32 as i32);
    let mut i = 0;
    while i + 8 <= width {
        let lo = load_u8x16(rgb, 3 * i);
        let hi = load_u8x16(rgb, 3 * i + 8);
        let pixels = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
        let argb = _mm256_or_si256(_mm256_shuffle_epi8(pixels, order), opaque);
        store_u32x8(out, i, argb);
        i += 8;
    }
    portable::pack_rgb24(&rgb[3 * i..], &mut out[i..]);
}
