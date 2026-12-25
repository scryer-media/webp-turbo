// Ported from libwebp 1.6.0 (4fa2191): src/dsp/rescaler_sse2.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices.

use crate::dsp::sse::*;

use super::{Rescaler, RescalerKernels, portable};
use crate::dsp::picture::x86::*;

/// Only for CPUs with SSE2: `select` hands this out after checking.
pub(super) static KERNELS: RescalerKernels = RescalerKernels {
    // SAFETY: (all four) this table is private to `rescaler` and only returned
    // when the CPU has SSE2, the one feature these functions need.
    import_row_expand: |wrk, src| unsafe { import_row_expand(wrk, src) },
    // SAFETY: as above.
    import_row_shrink: |wrk, src| unsafe { import_row_shrink(wrk, src) },
    // SAFETY: as above.
    export_row_expand: |wrk, dst| unsafe { export_row_expand(wrk, dst) },
    // SAFETY: as above.
    export_row_shrink: |wrk, dst| unsafe { export_row_shrink(wrk, dst) },
};

/// Loads bytes ABCDEFGH as A0E0B0F0C0G0D0H0.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn load_two_pixels(src: &[u8], at: usize) -> __m128i {
    let b = load_eight_pixels(src, at); // A0B0C0D0E0F0G0H0
    let c = _mm_srli_si128::<8>(b); // E0F0G0H0
    _mm_unpacklo_epi16(b, c)
}

/// Loads bytes ABCDEFGH as A0B0C0D0E0F0G0H0.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn load_eight_pixels(src: &[u8], at: usize) -> __m128i {
    _mm_unpacklo_epi8(load_u8x8(src, at), _mm_setzero_si128())
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn import_row_expand(wrk: &mut Rescaler, src: &[u8]) {
    let x_add = wrk.x_add;
    let mut accum = x_add;
    // The products are of signed 16-bit values.
    if wrk.src_width < 8 || accum >= (1 << 15) {
        return portable::import_row_expand(wrk, src);
    }

    let frow_end = wrk.dst_width * wrk.num_channels;
    let mut frow = 0;
    let mut at = 0;
    if wrk.num_channels == 4 {
        let mut cur_pixels = load_two_pixels(src, at);
        at += 4;
        loop {
            let mult = _mm_set1_epi32(((x_add - accum) << 16) | accum);
            store_u32x4(&mut wrk.frow, frow, _mm_madd_epi16(cur_pixels, mult));
            frow += 4;
            if frow >= frow_end {
                break;
            }
            accum -= wrk.x_sub;
            if accum < 0 {
                cur_pixels = load_two_pixels(src, at);
                at += 4;
                accum += x_add;
            }
        }
    } else {
        let src_limit = wrk.src_width - 8;
        let mut cur_pixels = load_eight_pixels(src, at);
        at += 7;
        let mut left = 7;
        loop {
            let mult = _mm_cvtsi32_si128(((x_add - accum) << 16) | accum);
            let out = _mm_madd_epi16(cur_pixels, mult);
            wrk.frow[frow] = _mm_cvtsi128_si32(out) as u32;
            frow += 1;
            if frow >= frow_end {
                break;
            }
            accum -= wrk.x_sub;
            if accum < 0 {
                left -= 1;
                if left != 0 {
                    cur_pixels = _mm_srli_si128::<2>(cur_pixels);
                } else if at <= src_limit {
                    cur_pixels = load_eight_pixels(src, at);
                    at += 7;
                    left = 7;
                } else {
                    // The tail.
                    cur_pixels = _mm_srli_si128::<2>(cur_pixels);
                    cur_pixels = _mm_insert_epi16::<1>(cur_pixels, src[at + 1].into());
                    at += 1;
                    left = 1;
                }
                accum += x_add;
            }
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn import_row_shrink(wrk: &mut Rescaler, src: &[u8]) {
    let x_sub = wrk.x_sub;
    // To avoid an overflow, base * x_add / x_sub must be under 32768, which
    // limits the reduction to 128 times.
    if wrk.num_channels != 4 || i64::from(wrk.x_add) > i64::from(x_sub) << 7 {
        return portable::import_row_shrink(wrk, src);
    }

    let zero = _mm_setzero_si128();
    let mult0 = _mm_set1_epi16(x_sub as i16);
    let mult1 = _mm_set1_epi32(wrk.fx_scale as i32);
    let rounder = rounder();
    let mut sum = zero;
    let mut accum = 0;
    let mut pixels = src.chunks_exact(4);
    for frow in (0..4 * wrk.dst_width).step_by(4) {
        let mut base = zero;
        accum += wrk.x_add;
        while accum > 0 {
            let pixel = pixels
                .next()
                .map_or(0, |p| i32::from_le_bytes([p[0], p[1], p[2], p[3]]));
            base = _mm_unpacklo_epi8(_mm_cvtsi32_si128(pixel), zero);
            sum = _mm_add_epi16(sum, base);
            accum -= x_sub;
        }
        // Emit the next horizontal pixel.
        let mult = _mm_set1_epi16((-accum) as i16);
        let frac0 = _mm_mullo_epi16(base, mult); // 16b x 16b -> 32b
        let frac1 = _mm_mulhi_epu16(base, mult);
        let frac = _mm_unpacklo_epi16(frac0, frac1); // frac is 32b
        let a0 = _mm_mullo_epi16(sum, mult0);
        let a1 = _mm_mulhi_epu16(sum, mult0);
        let b0 = _mm_unpacklo_epi16(a0, a1); // sum * x_sub
        let frow_out = _mm_sub_epi32(b0, frac); // sum * x_sub - frac
        let d0 = _mm_srli_epi64::<32>(frac);
        let d1 = _mm_mul_epu32(frac, mult1); // 32b x 16b -> 64b
        let d2 = _mm_mul_epu32(d0, mult1);
        let e1 = _mm_add_epi64(d1, rounder);
        let e2 = _mm_add_epi64(d2, rounder);
        let f1 = _mm_shuffle_epi32::<{ 1 | (3 << 2) }>(e1);
        let f2 = _mm_shuffle_epi32::<{ 1 | (3 << 2) }>(e2);
        let g = _mm_unpacklo_epi32(f1, f2);
        sum = _mm_packs_epi32(g, zero);
        store_u32x4(&mut wrk.frow, frow, frow_out);
    }
}

/// One half in each 64-bit lane.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn rounder() -> __m128i {
    pair(1 << 31)
}

/// `value` in the low half of each 64-bit lane.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn pair(value: u32) -> __m128i {
    _mm_set_epi32(0, value as i32, 0, value as i32)
}

/// Loads 8 values as 64-bit lanes: 0 and 2, 4 and 6, 1 and 3, 5 and 7. The
/// high halves of the first two registers are not cleared.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn load_dispatch(src: &[u32], at: usize) -> [__m128i; 4] {
    let a0 = load_u32x4(src, at);
    let a1 = load_u32x4(src, at + 4);
    let a2 = _mm_srli_epi64::<32>(a0);
    let a3 = _mm_srli_epi64::<32>(a1);
    [a0, a1, a2, a3]
}

/// `load_dispatch`, then multiplied by `mult`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn load_dispatch_and_mult(src: &[u32], at: usize, mult: __m128i) -> [__m128i; 4] {
    let [a0, a1, a2, a3] = load_dispatch(src, at);
    [
        _mm_mul_epu32(a0, mult),
        _mm_mul_epu32(a1, mult),
        _mm_mul_epu32(a2, mult),
        _mm_mul_epu32(a3, mult),
    ]
}

/// Scales 8 values by `mult` and stores them as bytes.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn process_row([a0, a1, a2, a3]: [__m128i; 4], mult: __m128i, dst: &mut [u8], at: usize) {
    let rounder = rounder();
    let mask = _mm_set_epi32(-1, 0, -1, 0);
    let c0 = _mm_add_epi64(_mm_mul_epu32(a0, mult), rounder);
    let c1 = _mm_add_epi64(_mm_mul_epu32(a1, mult), rounder);
    let c2 = _mm_add_epi64(_mm_mul_epu32(a2, mult), rounder);
    let c3 = _mm_add_epi64(_mm_mul_epu32(a3, mult), rounder);
    let d0 = _mm_srli_epi64::<32>(c0);
    let d1 = _mm_srli_epi64::<32>(c1);
    let d2 = _mm_and_si128(c2, mask);
    let d3 = _mm_and_si128(c3, mask);
    let e0 = _mm_or_si128(d0, d2);
    let e1 = _mm_or_si128(d1, d3);
    let f = _mm_packs_epi32(e0, e1);
    store_u8x8(dst, at, _mm_packus_epi16(f, f));
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn export_row_expand(wrk: &mut Rescaler, dst: &mut [u8]) {
    let mult = pair(wrk.fy_scale);
    let mut x = 0;
    if wrk.y_accum == 0 {
        while x + 8 <= dst.len() {
            process_row(load_dispatch(&wrk.frow, x), mult, dst, x);
            x += 8;
        }
    } else {
        let (a, b) = portable::vertical_weights(wrk);
        let (m_a, m_b) = (pair(a), pair(b));
        let rounder = rounder();
        while x + 8 <= dst.len() {
            let mut e = load_dispatch_and_mult(&wrk.frow, x, m_a);
            let b = load_dispatch_and_mult(&wrk.irow, x, m_b);
            for (e, b) in e.iter_mut().zip(b) {
                let d = _mm_add_epi64(_mm_add_epi64(*e, b), rounder);
                *e = _mm_srli_epi64::<32>(d);
            }
            process_row(e, mult, dst, x);
            x += 8;
        }
    }
    portable::export_row_expand_from(wrk, dst, x);
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn export_row_shrink(wrk: &mut Rescaler, dst: &mut [u8]) {
    let yscale = portable::vertical_remainder(wrk);
    let mult_xy = pair(wrk.fxy_scale);
    let mut x = 0;
    if yscale != 0 {
        let mult_y = pair(yscale);
        while x + 8 <= dst.len() {
            let mut e = load_dispatch(&wrk.irow, x);
            let mut d = load_dispatch_and_mult(&wrk.frow, x, mult_y);
            for (e, d) in e.iter_mut().zip(&mut d) {
                *d = _mm_srli_epi64::<32>(*d); // The new fractional start.
                *e = _mm_sub_epi64(*e, *d);
            }
            let g0 = _mm_or_si128(d[0], _mm_slli_epi64::<32>(d[2]));
            let g1 = _mm_or_si128(d[1], _mm_slli_epi64::<32>(d[3]));
            store_u32x4(&mut wrk.irow, x, g0);
            store_u32x4(&mut wrk.irow, x + 4, g1);
            process_row(e, mult_xy, dst, x);
            x += 8;
        }
    } else {
        let zero = _mm_setzero_si128();
        while x + 8 <= dst.len() {
            let a = load_dispatch(&wrk.irow, x);
            store_u32x4(&mut wrk.irow, x, zero);
            store_u32x4(&mut wrk.irow, x + 4, zero);
            process_row(a, mult_xy, dst, x);
            x += 8;
        }
    }
    portable::export_row_shrink_from(wrk, dst, x);
}
