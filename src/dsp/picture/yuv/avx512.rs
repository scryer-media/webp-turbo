//! RGB to YUV conversion for x86 AVX-512 (F, BW, DQ and VL), 64 pixels a step.
//!
//! The arithmetic is that of the AVX2 kernels. Luma ends a row with masked
//! loads and stores; chroma, where the last pixel of an odd row counts twice,
//! with a block on the stack.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::YuvKernels;
use super::avx2::{
    U_BGRX, U_RGBX, UV_ROUNDER, V_BGRX, V_RGBX, Y_BLUE, Y_GREEN, Y_RED, Y_ROUNDER, four, pair,
};
use crate::dsp::picture::{
    avx2::{load_u8x32, store_u8x32},
    avx512::*,
};

/// Only for CPUs with AVX-512: `select` hands this out after checking.
pub(super) static KERNELS: YuvKernels = YuvKernels {
    // SAFETY: (all seven) this table is private to `yuv` and only returned when
    // the CPU has AVX-512 F and BW, the features these functions need.
    rgb24_to_y: |rgb, y| unsafe { rgb24_to_y::<false>(rgb, y) },
    // SAFETY: as above.
    bgr24_to_y: |bgr, y| unsafe { rgb24_to_y::<true>(bgr, y) },
    // SAFETY: as above.
    argb_to_y: |argb, y| unsafe { argb_to_y(argb, y) },
    // SAFETY: as above.
    argb_to_uv: |argb, u, v, do_store| unsafe { argb_to_uv(argb, u, v, do_store) },
    // SAFETY: as above.
    rgba32_to_uv: |rgba, u, v| unsafe { rgba32_to_uv(rgba, u, v) },
    // SAFETY: as above, and such a CPU has SSE4.1.
    accumulate_rgba: |rows, channels, gamma, sums| unsafe {
        super::alpha_x86::accumulate_rgba_sse41(rows, channels, gamma, sums)
    },
    // SAFETY: as above.
    convert_rows: |rows, bytes, gamma, y, u, v| unsafe {
        super::rows_avx512::convert_rows(rows, bytes, gamma, y, u, v)
    },
};

//------------------------------------------------------------------------------
// Luma

/// The luma of 16 pixels, as 32-bit values. `outer` has the first and the
/// third channel of each as 16-bit values, `green` the second one twice.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) fn luma_16<const BGR: bool>(outer: __m512i, green: __m512i) -> __m512i {
    let factors = if BGR {
        [Y_BLUE, Y_RED]
    } else {
        [Y_RED, Y_BLUE]
    };
    let outer = _mm512_madd_epi16(outer, _mm512_set1_epi32(pair(factors)));
    let green = _mm512_madd_epi16(green, _mm512_set1_epi32(pair(Y_GREEN)));
    let sum = _mm512_add_epi32(outer, green);
    let rounded = _mm512_add_epi32(sum, _mm512_set1_epi32(Y_ROUNDER));
    // The sum is positive, and the result in 16..=235.
    _mm512_srli_epi32::<16>(rounded)
}

#[target_feature(enable = "avx512f,avx512bw")]
fn rgb24_to_y<const BGR: bool>(rgb: &[u8], y: &mut [u8]) {
    let width = y.len();
    let rgb = &rgb[..3 * width];
    // Gives each lane the 12 bytes of its four pixels.
    let lanes = _mm512_setr_epi32(0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11);
    let outer = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, -1, 2, -1, 3, -1, 5, -1, 6, -1, 8, -1, 9, -1, 11, -1,
    ));
    let green = _mm512_broadcast_i32x4(_mm_setr_epi8(
        1, -1, 1, -1, 4, -1, 4, -1, 7, -1, 7, -1, 10, -1, 10, -1,
    ));
    let mut i = 0;
    while i < width {
        let n = (width - i).min(64);
        let out = pack_64(each!(j in [0, 1, 2, 3] => {
            // 16 pixels are 48 bytes, and no more than those are read.
            let (at, len) = part(3 * i, 3 * n, 48, j);
            let pixels = _mm512_permutexvar_epi32(lanes, load_first_u8(rgb, at, len));
            luma_16::<BGR>(
                _mm512_shuffle_epi8(pixels, outer),
                _mm512_shuffle_epi8(pixels, green),
            )
        }));
        if n == 64 {
            store_u8x64(y, i, out);
        } else {
            store_first_u8(y, i, n, out);
        }
        i += n;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn argb_to_y(argb: &[u32], y: &mut [u8]) {
    let width = y.len();
    let argb = &argb[..width];
    // In memory a pixel is B, G, R, A.
    let green = _mm512_broadcast_i32x4(_mm_setr_epi8(
        1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1,
    ));
    let outer = _mm512_set1_epi32(0x00FF_00FF);
    let mut i = 0;
    while i < width {
        let n = (width - i).min(64);
        let out = pack_64(each!(j in [0, 1, 2, 3] => {
            let (at, len) = part(i, n, 16, j);
            let pixels = load_first_u32(argb, at, len);
            luma_16::<true>(
                _mm512_and_si512(pixels, outer),
                _mm512_shuffle_epi8(pixels, green),
            )
        }));
        if n == 64 {
            store_u8x64(y, i, out);
        } else {
            store_first_u8(y, i, n, out);
        }
        i += n;
    }
}

//------------------------------------------------------------------------------
// Chroma

/// `(dot product with factors + rounder) >> 18` of 32 samples, each held as
/// four 16-bit values. With `s = 2 * i`, the 16-bit results in lane `i` are
/// those of samples `s, s + 8, s + 1, s + 9, s + 16, s + 24, s + 17, s + 25`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn chroma_32([a, b, c, d]: [__m512i; 4], factors: [i16; 4]) -> __m512i {
    let factors = _mm512_set1_epi64(four(factors));
    let rounder = _mm512_set1_epi32(UV_ROUNDER);
    // `madd` leaves two parts for each sample, the halves of a 64-bit value.
    // The sums go to the low half for `x` and the high half for `y`.
    let add_parts = |x, y| {
        let x = _mm512_madd_epi16(x, factors);
        let y = _mm512_madd_epi16(y, factors);
        let x = _mm512_add_epi32(x, _mm512_srli_epi64::<32>(x));
        let y = _mm512_add_epi32(y, _mm512_slli_epi64::<32>(y));
        let sums = _mm512_mask_blend_epi32(0xAAAA, x, y);
        _mm512_srai_epi32::<18>(_mm512_add_epi32(sums, rounder))
    };
    _mm512_packs_epi32(add_parts(a, b), add_parts(c, d))
}

/// Puts two bytes from place `8 * lane + k` in place `4 * k + lane` of the
/// first half, for `k` below 4, and from `8 * lane + 4 + k` in that of the
/// second. Places count 16-bit values.
const GATHER_UV: [u16; 32] = {
    let mut order = [0; 32];
    let mut to = 0;
    while to < 32 {
        let (channel, k, lane) = (to / 16, to % 16 / 4, to % 4);
        order[to] = (8 * lane + 4 * channel + k) as u16;
        to += 1;
    }
    order
};

/// The U and V of 32 samples, clipped to bytes.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn uv_32(sums: [__m512i; 4], u: [i16; 4], v: [i16; 4]) -> (__m256i, __m256i) {
    let uv = _mm512_packus_epi16(chroma_32(sums, u), chroma_32(sums, v));
    // Lane `i` now has 8 bytes of U and 8 of V, in the order `chroma_32`
    // names. This makes them the pairs `s, s + 1` for `s` of 2 * i, 2 * i + 8,
    // 2 * i + 16 and 2 * i + 24, which are then put in order across lanes.
    let pairs = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15,
    ));
    let uv = _mm512_shuffle_epi8(uv, pairs);
    let uv = _mm512_permutexvar_epi16(load_u16x32(&GATHER_UV, 0), uv);
    (
        _mm512_castsi512_si256(uv),
        _mm512_extracti64x4_epi64::<1>(uv),
    )
}

/// The chroma of the 64 pixels at `at`, stored to the 32 bytes at `at / 2`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn argb_chroma_64(argb: &[u32], u: &mut [u8], v: &mut [u8], at: usize, do_store: bool) {
    // As in the AVX2 kernel: 2 * (B0 + B1), 2 * (G0 + G1), 2 * (R0 + R1), 0,
    // with sums up to 1020, which do not saturate.
    let pairs = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 4, 1, 5, 2, 6, -1, -1, 8, 12, 9, 13, 10, 14, -1, -1,
    ));
    let sums = each!(offset in [0, 16, 32, 48] => {
        let pixels = _mm512_shuffle_epi8(load_u32x16(argb, at + offset), pairs);
        _mm512_maddubs_epi16(pixels, _mm512_set1_epi8(2))
    });
    let (mut new_u, mut new_v) = uv_32(sums, U_BGRX, V_BGRX);
    let at = at / 2;
    if !do_store {
        new_u = _mm256_avg_epu8(new_u, load_u8x32(u, at));
        new_v = _mm256_avg_epu8(new_v, load_u8x32(v, at));
    }
    store_u8x32(u, at, new_u);
    store_u8x32(v, at, new_v);
}

#[target_feature(enable = "avx512f,avx512bw")]
fn argb_to_uv(argb: &[u32], u: &mut [u8], v: &mut [u8], do_store: bool) {
    let width = argb.len();
    let uv_width = width.div_ceil(2);
    let (u, v) = (&mut u[..uv_width], &mut v[..uv_width]);
    let mut i = 0;
    while i + 64 <= width {
        argb_chroma_64(argb, u, v, i, do_store);
        i += 64;
    }
    if i < width {
        let (argb, u, v) = (&argb[i..], &mut u[i / 2..], &mut v[i / 2..]);
        let mut block = [0; 64];
        block[..argb.len()].copy_from_slice(argb);
        if argb.len() % 2 == 1 {
            // The last pixel of an odd row counts twice.
            block[argb.len()] = argb[argb.len() - 1];
        }
        let (mut out_u, mut out_v) = ([0; 32], [0; 32]);
        out_u[..u.len()].copy_from_slice(u);
        out_v[..v.len()].copy_from_slice(v);
        argb_chroma_64(&block, &mut out_u, &mut out_v, 0, do_store);
        u.copy_from_slice(&out_u[..u.len()]);
        v.copy_from_slice(&out_v[..v.len()]);
    }
}

/// The values are sums of four bytes, 0..=1020, as in the SSE2 kernel. From
/// 32768 on, `madd` would take them as negative.
#[target_feature(enable = "avx512f,avx512bw")]
fn rgba32_to_uv(rgba: &[u16], u: &mut [u8], v: &mut [u8]) {
    let width = u.len();
    let rgba = &rgba[..4 * width];
    let v = &mut v[..width];
    let mut i = 0;
    while i < width {
        let n = (width - i).min(32);
        let sums = each!(j in [0, 1, 2, 3] => {
            let (at, len) = part(4 * i, 4 * n, 32, j);
            load_first_u16(rgba, at, len)
        });
        let (new_u, new_v) = uv_32(sums, U_RGBX, V_RGBX);
        if n == 32 {
            store_u8x32(u, i, new_u);
            store_u8x32(v, i, new_v);
        } else {
            store_first_u8(u, i, n, _mm512_castsi256_si512(new_u));
            store_first_u8(v, i, n, _mm512_castsi256_si512(new_v));
        }
        i += n;
    }
}
