//! Alpha kernels for x86 AVX-512 (F, BW, DQ and VL), 16 pixels or 64 bytes a
//! step.
//!
//! The arithmetic is that of the SSE2 kernels. The end of a row is the same
//! step with masked loads and stores, which do not touch what is masked off.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{AlphaKernels, portable};
use crate::dsp::picture::{avx512::*, x86::*};

/// Only for CPUs with AVX-512: `select` hands this out after checking.
pub(super) static KERNELS: AlphaKernels = AlphaKernels {
    // SAFETY: (all eleven) this table is private to `alpha` and only returned
    // when the CPU has AVX-512 F and BW, the features these functions need.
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

/// The first byte of each pixel.
const FIRST_BYTES: __mmask64 = 0x1111_1111_1111_1111;

/// How many bytes of `n` pixels reach up to the first byte of the last one.
/// The three bytes after it may be past the end of a slice.
#[inline(always)]
fn up_to_last_alpha(n: usize) -> usize {
    4 * n - 3
}

/// Multiplies the colours of 16 pixels by their alpha, which is the first byte
/// of each or the last, and divides by 255: rounding to nearest with `ROUND`,
/// down without. Alpha keeps its value.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn premultiply<const ALPHA_FIRST: bool, const ROUND: bool>(argb: __m512i) -> __m512i {
    let zero = _mm512_setzero_si512();
    // Alpha as the words that multiply the colours, for the low two pixels of
    // each lane and the high two. The word for alpha itself is left zero here
    // and becomes 0xff, since x * 255 / 255 is x with either rounding.
    let (spread_lo, spread_hi, opaque) = if ALPHA_FIRST {
        (
            _mm_setr_epi8(-1, -1, 0, -1, 0, -1, 0, -1, -1, -1, 4, -1, 4, -1, 4, -1),
            _mm_setr_epi8(-1, -1, 8, -1, 8, -1, 8, -1, -1, -1, 12, -1, 12, -1, 12, -1),
            _mm512_set1_epi64(0xFF),
        )
    } else {
        (
            _mm_setr_epi8(3, -1, 3, -1, 3, -1, -1, -1, 7, -1, 7, -1, 7, -1, -1, -1),
            _mm_setr_epi8(
                11, -1, 11, -1, 11, -1, -1, -1, 15, -1, 15, -1, 15, -1, -1, -1,
            ),
            _mm512_set1_epi64(0xFF << 48),
        )
    };
    let alpha_lo = _mm512_shuffle_epi8(argb, _mm512_broadcast_i32x4(spread_lo));
    let alpha_hi = _mm512_shuffle_epi8(argb, _mm512_broadcast_i32x4(spread_hi));
    let lo = scale::<ROUND>(
        _mm512_unpacklo_epi8(argb, zero),
        _mm512_or_si512(alpha_lo, opaque),
    );
    let hi = scale::<ROUND>(
        _mm512_unpackhi_epi8(argb, zero),
        _mm512_or_si512(alpha_hi, opaque),
    );
    _mm512_packus_epi16(lo, hi)
}

/// `x * alpha / 255` of 16-bit values up to 255.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn scale<const ROUND: bool>(x: __m512i, alpha: __m512i) -> __m512i {
    // The product is at most 255 * 255 = 65025, so as an unsigned word it
    // fits, even with 128 added.
    let product = _mm512_mullo_epi16(x, alpha);
    if ROUND {
        let rounded = _mm512_add_epi16(product, _mm512_set1_epi16(128));
        _mm512_mulhi_epu16(rounded, _mm512_set1_epi16(0x0101))
    } else {
        let high = _mm512_mulhi_epu16(product, _mm512_set1_epi16(0x8081_u16 as i16));
        _mm512_srli_epi16::<7>(high)
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn mult_argb_row(row: &mut [u32], inverse: bool) {
    if inverse {
        return portable::mult_argb_row(row, inverse);
    }
    let width = row.len();
    let mut i = 0;
    while i + 16 <= width {
        let out = premultiply::<false, true>(load_u32x16(row, i));
        store_u32x16(row, i, out);
        i += 16;
    }
    if i < width {
        let n = width - i;
        let out = premultiply::<false, true>(load_first_u32(row, i, n));
        store_first_u32(row, i, n, out);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn mult_64(x: __m512i, a: __m512i) -> __m512i {
    let zero = _mm512_setzero_si512();
    let lo = scale::<true>(_mm512_unpacklo_epi8(x, zero), _mm512_unpacklo_epi8(a, zero));
    let hi = scale::<true>(_mm512_unpackhi_epi8(x, zero), _mm512_unpackhi_epi8(a, zero));
    _mm512_packus_epi16(lo, hi)
}

#[target_feature(enable = "avx512f,avx512bw")]
fn mult_row(row: &mut [u8], alpha: &[u8], inverse: bool) {
    if inverse {
        return portable::mult_row(row, alpha, inverse);
    }
    let width = row.len();
    let alpha = &alpha[..width];
    let mut i = 0;
    while i + 64 <= width {
        let out = mult_64(load_u8x64(row, i), load_u8x64(alpha, i));
        store_u8x64(row, i, out);
        i += 64;
    }
    if i < width {
        let n = width - i;
        let out = mult_64(load_first_u8(row, i, n), load_first_u8(alpha, i, n));
        store_first_u8(row, i, n, out);
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn apply_alpha_multiply(
    rgba: &mut [u8],
    alpha_first: bool,
    width: usize,
    height: usize,
    stride: usize,
) {
    let multiply = |argb| {
        if alpha_first {
            premultiply::<true, false>(argb)
        } else {
            premultiply::<false, false>(argb)
        }
    };
    for row in rgba.chunks_mut(stride).take(height) {
        let row = &mut row[..4 * width];
        let mut at = 0;
        while at + 64 <= row.len() {
            let out = multiply(load_u8x64(row, at));
            store_u8x64(row, at, out);
            at += 64;
        }
        if at < row.len() {
            let n = row.len() - at;
            let out = multiply(load_first_u8(row, at, n));
            store_first_u8(row, at, n, out);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn dispatch_alpha(
    alpha: &[u8],
    alpha_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u8],
    dst_stride: usize,
) -> bool {
    let opaque = _mm512_set1_epi32(0xFF);
    // The AND of the alpha values of all full steps, and which ones of the
    // last steps are not opaque.
    let mut all = opaque;
    let mut translucent = 0;
    let rows = alpha.chunks(alpha_stride).zip(dst.chunks_mut(dst_stride));
    for (alpha, dst) in rows.take(height) {
        let alpha = &alpha[..width];
        let mut i = 0;
        // The three bytes after the last alpha value may be past the end of
        // `dst`, so the last pixels are left for the masked store.
        while i + 16 < width {
            let a = _mm512_cvtepu8_epi32(load_u8x16(alpha, i));
            let old = load_u8x64(dst, 4 * i);
            store_u8x64(dst, 4 * i, _mm512_mask_blend_epi8(FIRST_BYTES, old, a));
            all = _mm512_and_si512(all, a);
            i += 16;
        }
        if i < width {
            let n = width - i;
            let a = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(load_first_u8(alpha, i, n)));
            store_masked_u8(dst, 4 * i, up_to_last_alpha(n), FIRST_BYTES, a);
            translucent |= _mm512_mask_cmpneq_epi32_mask(first(n) as __mmask16, a, opaque);
        }
    }
    translucent != 0 || _mm512_cmpneq_epi32_mask(all, opaque) != 0
}

#[target_feature(enable = "avx512f,avx512bw")]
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
        while i + 16 <= width {
            let a = _mm512_cvtepu8_epi32(load_u8x16(alpha, i));
            store_u32x16(dst, i, _mm512_slli_epi32::<8>(a));
            i += 16;
        }
        if i < width {
            let n = width - i;
            let a = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(load_first_u8(alpha, i, n)));
            store_first_u32(dst, i, n, _mm512_slli_epi32::<8>(a));
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn extract_alpha(
    argb: &[u8],
    argb_stride: usize,
    width: usize,
    height: usize,
    alpha: &mut [u8],
    alpha_stride: usize,
) -> bool {
    let opaque = _mm512_set1_epi32(0xFF);
    let ones = _mm512_set1_epi8(-1);
    // The AND of the alpha values of all full steps, and which ones of the
    // last steps are not opaque.
    let mut all = ones;
    let mut translucent = 0;
    let rows = argb.chunks(argb_stride).zip(alpha.chunks_mut(alpha_stride));
    for (argb, alpha) in rows.take(height) {
        let alpha = &mut alpha[..width];
        let load = |at| _mm512_and_si512(load_u8x64(argb, at), opaque);
        let mut i = 0;
        // As in `dispatch_alpha`, the last pixel may be cut short.
        while i + 64 < width {
            let at = 4 * i;
            let out = pack_64([load(at), load(at + 64), load(at + 128), load(at + 192)]);
            store_u8x64(alpha, i, out);
            all = _mm512_and_si512(all, out);
            i += 64;
        }
        while i < width {
            let n = (width - i).min(16);
            let pixels = load_first_u8(argb, 4 * i, up_to_last_alpha(n));
            let a = _mm512_and_si512(pixels, opaque);
            let out = _mm512_castsi128_si512(_mm512_cvtepi32_epi8(a));
            store_first_u8(alpha, i, n, out);
            translucent |= _mm512_mask_cmpneq_epi32_mask(first(n) as __mmask16, a, opaque);
            i += n;
        }
    }
    translucent == 0 && _mm512_cmpneq_epi8_mask(all, ones) == 0
}

#[target_feature(enable = "avx512f,avx512bw")]
fn extract_green(argb: &[u32], alpha: &mut [u8]) {
    let size = alpha.len();
    let argb = &argb[..size];
    let mask = _mm512_set1_epi32(0xFF);
    let load = |at| _mm512_and_si512(_mm512_srli_epi32::<8>(load_u32x16(argb, at)), mask);
    let mut i = 0;
    while i + 64 <= size {
        let out = pack_64([load(i), load(i + 16), load(i + 32), load(i + 48)]);
        store_u8x64(alpha, i, out);
        i += 64;
    }
    while i < size {
        let n = (size - i).min(16);
        // Narrowing keeps the low byte of each value.
        let green = _mm512_srli_epi32::<8>(load_first_u32(argb, i, n));
        let out = _mm512_castsi128_si512(_mm512_cvtepi32_epi8(green));
        store_first_u8(alpha, i, n, out);
        i += n;
    }
}

/// The AND of four registers.
#[inline]
#[target_feature(enable = "avx512f")]
fn and_4([a, b, c, d]: [__m512i; 4]) -> __m512i {
    _mm512_and_si512(_mm512_and_si512(a, b), _mm512_and_si512(c, d))
}

#[target_feature(enable = "avx512f,avx512bw")]
fn has_alpha_8b(src: &[u8]) -> bool {
    let ones = _mm512_set1_epi8(-1);
    let mut i = 0;
    while i + 256 <= src.len() {
        let v = and_4(each!(at in [0, 64, 128, 192] => load_u8x64(src, i + at)));
        if _mm512_cmpneq_epi8_mask(v, ones) != 0 {
            return true;
        }
        i += 256;
    }
    while i < src.len() {
        let n = (src.len() - i).min(64);
        let v = load_first_u8(src, i, n);
        if _mm512_mask_cmpneq_epi8_mask(first(n), v, ones) != 0 {
            return true;
        }
        i += n;
    }
    false
}

#[target_feature(enable = "avx512f,avx512bw")]
fn has_alpha_32b(src: &[u8], length: usize) -> bool {
    let ones = _mm512_set1_epi8(-1);
    let mut i = 0;
    // The three bytes after the last alpha value may be past the end of `src`,
    // so the last pixels are left for the masked load.
    while i + 64 < length {
        let v = and_4(each!(at in [0, 64, 128, 192] => load_u8x64(src, 4 * i + at)));
        if _mm512_mask_cmpneq_epi8_mask(FIRST_BYTES, v, ones) != 0 {
            return true;
        }
        i += 64;
    }
    while i < length {
        let n = (length - i).min(16);
        let bytes = up_to_last_alpha(n);
        let v = load_first_u8(src, 4 * i, bytes);
        if _mm512_mask_cmpneq_epi8_mask(FIRST_BYTES & first(bytes), v, ones) != 0 {
            return true;
        }
        i += n;
    }
    false
}

#[target_feature(enable = "avx512f,avx512bw")]
fn alpha_replace(row: &mut [u32], color: u32) {
    let colors = _mm512_set1_epi32(color as i32);
    let alpha = _mm512_set1_epi32(0xFF00_0000_u32 as i32);
    let replace = |argb| {
        let transparent = _mm512_testn_epi32_mask(argb, alpha);
        _mm512_mask_mov_epi32(argb, transparent, colors)
    };
    let width = row.len();
    let mut i = 0;
    while i + 16 <= width {
        let out = replace(load_u32x16(row, i));
        store_u32x16(row, i, out);
        i += 16;
    }
    if i < width {
        let n = width - i;
        let out = replace(load_first_u32(row, i, n));
        store_first_u32(row, i, n, out);
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn pack_rgb24(rgb: &[u8], out: &mut [u32]) {
    let width = out.len();
    let rgb = &rgb[..3 * width];
    // Gives each lane the 12 bytes of its four pixels.
    let lanes = _mm512_setr_epi32(0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11);
    // In memory a result is B, G, R, A.
    let order = _mm512_broadcast_i32x4(_mm_setr_epi8(
        2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1,
    ));
    let opaque = _mm512_set1_epi32(0xFF00_0000_u32 as i32);
    let mut i = 0;
    while i < width {
        // 16 pixels are 48 bytes, and no more than those are read.
        let n = (width - i).min(16);
        let pixels = _mm512_permutexvar_epi32(lanes, load_first_u8(rgb, 3 * i, 3 * n));
        let argb = _mm512_or_si512(_mm512_shuffle_epi8(pixels, order), opaque);
        store_first_u32(out, i, n, argb);
        i += n;
    }
}
