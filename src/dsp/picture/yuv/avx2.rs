//! RGB to YUV conversion for x86 AVX2, 32 pixels a step.
//!
//! The channels are not separated first, as the SSE kernels do. A shuffle or a
//! mask puts the two or three channels of a pixel side by side as 16-bit
//! values, and `madd` multiplies and adds them in place. The end of a row goes
//! through a block on the stack of the size of a full step.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{YUV_FIX, YUV_HALF, YuvKernels};
use crate::dsp::picture::{avx2::*, x86::*};

/// Only for CPUs with AVX2: `select` hands this out after checking.
pub(super) static KERNELS: YuvKernels = YuvKernels {
    // SAFETY: (all seven) this table is private to `yuv` and only returned when
    // the CPU has AVX2, the one feature these functions need.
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
        super::rows_avx2::convert_rows(rows, bytes, gamma, y, u, v)
    },
};

/// The factors of R, G and B in luma. That of G is over 32767, so `madd` gets
/// it in two parts.
pub(super) const Y_RED: i16 = 16839;
pub(super) const Y_GREEN: [i16; 2] = [16384, (33059 - 16384) as i16];
pub(super) const Y_BLUE: i16 = 6420;
/// The factors of R, G and B in chroma, and zero for the fourth channel.
pub(super) const U_RGBX: [i16; 4] = [-9719, -19081, 28800, 0];
pub(super) const V_RGBX: [i16; 4] = [28800, -24116, -4684, 0];
/// The same for pixels that start with blue.
pub(super) const U_BGRX: [i16; 4] = [U_RGBX[2], U_RGBX[1], U_RGBX[0], 0];
pub(super) const V_BGRX: [i16; 4] = [V_RGBX[2], V_RGBX[1], V_RGBX[0], 0];
/// The offset of luma and one half, before the shift by 16.
pub(super) const Y_ROUNDER: i32 = (16 << YUV_FIX) + YUV_HALF;
/// The offset of chroma and one half, before the shift by 18.
pub(super) const UV_ROUNDER: i32 = ((128 << YUV_FIX) + YUV_HALF) << 2;

/// Two 16-bit values as one of 32, `a` first in memory.
#[inline(always)]
pub(super) fn pair([a, b]: [i16; 2]) -> i32 {
    (i32::from(b) << 16) | i32::from(a as u16)
}

/// Four 16-bit values as one of 64, in memory order.
#[inline(always)]
pub(super) fn four([a, b, c, d]: [i16; 4]) -> i64 {
    (i64::from(pair([c, d])) << 32) | i64::from(pair([a, b]) as u32)
}

//------------------------------------------------------------------------------
// Luma

/// The luma of 8 pixels, as 32-bit values. `outer` has the first and the third
/// channel of each as 16-bit values, `green` the second one twice.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn luma_8<const BGR: bool>(outer: __m256i, green: __m256i) -> __m256i {
    let factors = if BGR {
        [Y_BLUE, Y_RED]
    } else {
        [Y_RED, Y_BLUE]
    };
    let outer = _mm256_madd_epi16(outer, _mm256_set1_epi32(pair(factors)));
    let green = _mm256_madd_epi16(green, _mm256_set1_epi32(pair(Y_GREEN)));
    let sum = _mm256_add_epi32(outer, green);
    let rounded = _mm256_add_epi32(sum, _mm256_set1_epi32(Y_ROUNDER));
    // The sum is positive, and the result in 16..=235.
    _mm256_srli_epi32::<16>(rounded)
}

/// The luma of the 8 packed 3-byte pixels at `at`. Reads just their 24 bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn rgb24_luma_8<const BGR: bool>(rgb: &[u8], at: usize) -> __m256i {
    // Four pixels take 12 bytes. Those for the high lane are read from 8, not
    // 12, so as to end with the last pixel: they start 4 bytes into the lane.
    let lo = load_u8x16(rgb, at);
    let hi = load_u8x16(rgb, at + 8);
    let pixels = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
    let outer = _mm256_setr_epi8(
        0, -1, 2, -1, 3, -1, 5, -1, 6, -1, 8, -1, 9, -1, 11, -1, //
        4, -1, 6, -1, 7, -1, 9, -1, 10, -1, 12, -1, 13, -1, 15, -1,
    );
    let green = _mm256_setr_epi8(
        1, -1, 1, -1, 4, -1, 4, -1, 7, -1, 7, -1, 10, -1, 10, -1, //
        5, -1, 5, -1, 8, -1, 8, -1, 11, -1, 11, -1, 14, -1, 14, -1,
    );
    luma_8::<BGR>(
        _mm256_shuffle_epi8(pixels, outer),
        _mm256_shuffle_epi8(pixels, green),
    )
}

/// The luma of 32 packed 3-byte pixels, which are 96 bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn rgb24_luma_32<const BGR: bool>(rgb: &[u8], at: usize) -> __m256i {
    pack_32(each!(offset in [0, 24, 48, 72] => rgb24_luma_8::<BGR>(rgb, at + offset)))
}

#[target_feature(enable = "avx2")]
fn rgb24_to_y<const BGR: bool>(rgb: &[u8], y: &mut [u8]) {
    let width = y.len();
    let rgb = &rgb[..3 * width];
    let mut i = 0;
    while i + 32 <= width {
        store_u8x32(y, i, rgb24_luma_32::<BGR>(rgb, 3 * i));
        i += 32;
    }
    if i < width {
        let (rgb, y) = (&rgb[3 * i..], &mut y[i..]);
        let mut block = [0; 96];
        block[..rgb.len()].copy_from_slice(rgb);
        let mut out = [0; 32];
        store_u8x32(&mut out, 0, rgb24_luma_32::<BGR>(&block, 0));
        y.copy_from_slice(&out[..y.len()]);
    }
}

/// The luma of the 32 pixels at `at`.
#[inline]
#[target_feature(enable = "avx2")]
fn argb_luma_32(argb: &[u32], at: usize) -> __m256i {
    // In memory a pixel is B, G, R, A.
    let green = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1,
    ));
    let outer = _mm256_set1_epi32(0x00FF_00FF);
    pack_32(each!(offset in [0, 8, 16, 24] => {
        let pixels = load_u32x8(argb, at + offset);
        luma_8::<true>(
            _mm256_and_si256(pixels, outer),
            _mm256_shuffle_epi8(pixels, green),
        )
    }))
}

#[target_feature(enable = "avx2")]
fn argb_to_y(argb: &[u32], y: &mut [u8]) {
    let width = y.len();
    let argb = &argb[..width];
    let mut i = 0;
    while i + 32 <= width {
        store_u8x32(y, i, argb_luma_32(argb, i));
        i += 32;
    }
    if i < width {
        let (argb, y) = (&argb[i..], &mut y[i..]);
        let mut block = [0; 32];
        block[..argb.len()].copy_from_slice(argb);
        let mut out = [0; 32];
        store_u8x32(&mut out, 0, argb_luma_32(&block, 0));
        y.copy_from_slice(&out[..y.len()]);
    }
}

//------------------------------------------------------------------------------
// Chroma

/// `(dot product with factors + rounder) >> 18` of 16 samples, each held as
/// four 16-bit values. The order of the 16-bit results is, within each lane,
/// 0 1 4 5 8 9 12 13 and 2 3 6 7 10 11 14 15.
#[inline]
#[target_feature(enable = "avx2")]
fn chroma_16(sums: [__m256i; 4], factors: [i16; 4]) -> __m256i {
    let factors = _mm256_set1_epi64x(four(factors));
    let rounder = _mm256_set1_epi32(UV_ROUNDER);
    // `madd` leaves two parts for each sample, and `hadd` adds them.
    let [a, b, c, d] =
        each!(sums in [sums[0], sums[1], sums[2], sums[3]] => _mm256_madd_epi16(sums, factors));
    let ab = _mm256_add_epi32(_mm256_hadd_epi32(a, b), rounder);
    let cd = _mm256_add_epi32(_mm256_hadd_epi32(c, d), rounder);
    _mm256_packs_epi32(_mm256_srai_epi32::<18>(ab), _mm256_srai_epi32::<18>(cd))
}

/// The U and V of 16 samples, clipped to bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn uv_16(sums: [__m256i; 4], u: [i16; 4], v: [i16; 4]) -> (__m128i, __m128i) {
    // Lane by lane: U of the low samples, V of the low ones, U of the high
    // ones, V of the high ones.
    let uv = _mm256_packus_epi16(chroma_16(sums, u), chroma_16(sums, v));
    let uv = _mm256_permute4x64_epi64::<0b11_01_10_00>(uv);
    // Now each lane is one channel: 01 45 89 CD, then 23 67 AB EF.
    let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
    ));
    let uv = _mm256_shuffle_epi8(uv, order);
    (
        _mm256_castsi256_si128(uv),
        _mm256_extracti128_si256::<1>(uv),
    )
}

/// The chroma of the 32 pixels at `at`, stored to the 16 bytes at `at / 2`.
#[inline]
#[target_feature(enable = "avx2")]
fn argb_chroma_32(argb: &[u32], u: &mut [u8], v: &mut [u8], at: usize, do_store: bool) {
    // Puts the same channel of two pixels side by side, so that `maddubs` with
    // 2 gives 2 * (B0 + B1), 2 * (G0 + G1), 2 * (R0 + R1), 0. The pixels are
    // its unsigned operand, and a sum is at most 1020, which does not saturate.
    let pairs = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 4, 1, 5, 2, 6, -1, -1, 8, 12, 9, 13, 10, 14, -1, -1,
    ));
    let sums = each!(offset in [0, 8, 16, 24] => {
        let pixels = _mm256_shuffle_epi8(load_u32x8(argb, at + offset), pairs);
        _mm256_maddubs_epi16(pixels, _mm256_set1_epi8(2))
    });
    let (mut new_u, mut new_v) = uv_16(sums, U_BGRX, V_BGRX);
    let at = at / 2;
    if !do_store {
        new_u = _mm_avg_epu8(new_u, load_u8x16(u, at));
        new_v = _mm_avg_epu8(new_v, load_u8x16(v, at));
    }
    store_u8x16(u, at, new_u);
    store_u8x16(v, at, new_v);
}

#[target_feature(enable = "avx2")]
fn argb_to_uv(argb: &[u32], u: &mut [u8], v: &mut [u8], do_store: bool) {
    let width = argb.len();
    let uv_width = width.div_ceil(2);
    let (u, v) = (&mut u[..uv_width], &mut v[..uv_width]);
    let mut i = 0;
    while i + 32 <= width {
        argb_chroma_32(argb, u, v, i, do_store);
        i += 32;
    }
    if i < width {
        let (argb, u, v) = (&argb[i..], &mut u[i / 2..], &mut v[i / 2..]);
        let mut block = [0; 32];
        block[..argb.len()].copy_from_slice(argb);
        if argb.len() % 2 == 1 {
            // The last pixel of an odd row counts twice.
            block[argb.len()] = argb[argb.len() - 1];
        }
        let (mut out_u, mut out_v) = ([0; 16], [0; 16]);
        out_u[..u.len()].copy_from_slice(u);
        out_v[..v.len()].copy_from_slice(v);
        argb_chroma_32(&block, &mut out_u, &mut out_v, 0, do_store);
        u.copy_from_slice(&out_u[..u.len()]);
        v.copy_from_slice(&out_v[..v.len()]);
    }
}

/// The chroma of the 16 pixels at `at`, held as 64 values.
#[inline]
#[target_feature(enable = "avx2")]
fn rgba32_chroma_16(rgba: &[u16], at: usize) -> (__m128i, __m128i) {
    let sums = each!(offset in [0, 16, 32, 48] => load_u16x16(rgba, at + offset));
    uv_16(sums, U_RGBX, V_RGBX)
}

/// The values are sums of four bytes, 0..=1020, as in the SSE2 kernel. From
/// 32768 on, `madd` would take them as negative.
#[target_feature(enable = "avx2")]
fn rgba32_to_uv(rgba: &[u16], u: &mut [u8], v: &mut [u8]) {
    let width = u.len();
    let rgba = &rgba[..4 * width];
    let v = &mut v[..width];
    let mut i = 0;
    while i + 16 <= width {
        let (new_u, new_v) = rgba32_chroma_16(rgba, 4 * i);
        store_u8x16(u, i, new_u);
        store_u8x16(v, i, new_v);
        i += 16;
    }
    if i < width {
        let (rgba, u, v) = (&rgba[4 * i..], &mut u[i..], &mut v[i..]);
        let mut block = [0; 64];
        block[..rgba.len()].copy_from_slice(rgba);
        let (new_u, new_v) = rgba32_chroma_16(&block, 0);
        let (mut out_u, mut out_v) = ([0; 16], [0; 16]);
        store_u8x16(&mut out_u, 0, new_u);
        store_u8x16(&mut out_v, 0, new_v);
        u.copy_from_slice(&out_u[..u.len()]);
        v.copy_from_slice(&out_v[..v.len()]);
    }
}
