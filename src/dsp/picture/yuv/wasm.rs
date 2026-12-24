// Ported from libwebp 1.6.0 (4fa2191): src/dsp/yuv_sse2.c, src/dsp/yuv_neon.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// Copyright 2017 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust and to the instructions of
// WebAssembly; two rows in one pass, with their chroma; the luma from products of
// bytes, and pixels unpacked by shuffles, are new.

//! Conversion of two rows to luma and gamma-corrected chroma in one pass, for
//! WebAssembly's `simd128`. The other kernels are those for SSE4.1, by way of
//! `sse_on_wasm.rs`.
//!
//! The lookups to linear light stay scalar: one of 256 entries takes sixteen
//! shuffles, which is no better.

use std::arch::wasm32::*;

use super::{GammaTables, PixelBytes, YuvKernels, rows_sse41::FromLinear, sse41};
use crate::dsp::picture::x86::*;

pub(super) static KERNELS: YuvKernels = YuvKernels {
    convert_rows,
    ..sse41::KERNELS
};

/// Pixels a step converts in each row.
const STEP_PIXELS: usize = 16;

/// See `YuvKernels::convert_rows`.
fn convert_rows(
    rows: [&[u8]; 2],
    bytes: PixelBytes,
    gamma: &GammaTables,
    y: [&mut [u8]; 2],
    u: &mut [u8],
    v: &mut [u8],
) -> usize {
    match bytes {
        PixelBytes::Rgb => convert::<3, false>(rows, gamma, y, u, v),
        PixelBytes::Bgr => convert::<3, true>(rows, gamma, y, u, v),
        PixelBytes::Rgbx => convert::<4, false>(rows, gamma, y, u, v),
        PixelBytes::Bgrx => convert::<4, true>(rows, gamma, y, u, v),
    }
}

fn convert<const STEP: usize, const BGR: bool>(
    rows: [&[u8]; 2],
    gamma: &GammaTables,
    [y0, y1]: [&mut [u8]; 2],
    u: &mut [u8],
    v: &mut [u8],
) -> usize {
    let end = y0.len() / STEP_PIXELS * STEP_PIXELS;
    let [row0, row1] = rows.map(|row| &row[..STEP * end]);
    let (y0, y1) = (&mut y0[..end], &mut y1[..end]);
    let (u, v) = (&mut u[..end / 2], &mut v[..end / 2]);
    let from_linear = FromLinear::new(gamma);
    let rows = row0.chunks_exact(STEP * STEP_PIXELS);
    let rows = rows.zip(row1.chunks_exact(STEP * STEP_PIXELS));
    let y = y0.chunks_exact_mut(STEP_PIXELS);
    let y = y.zip(y1.chunks_exact_mut(STEP_PIXELS));
    let uv = u.chunks_exact_mut(STEP_PIXELS / 2);
    let uv = uv.zip(v.chunks_exact_mut(STEP_PIXELS / 2));
    for (((row0, row1), (y0, y1)), (u, v)) in rows.zip(y).zip(uv) {
        store_u8x16(y0, 0, luma::<BGR>(planes::<STEP>(row0)));
        store_u8x16(y1, 0, luma::<BGR>(planes::<STEP>(row1)));

        let mut sums = [[0; STEP_PIXELS / 2]; 3];
        let blocks = row0.chunks_exact(2 * STEP).zip(row1.chunks_exact(2 * STEP));
        for (k, (p0, p1)) in blocks.enumerate() {
            for (c, sums) in sums.iter_mut().enumerate() {
                sums[k] = gamma.linear_sum_4([p0[c], p0[STEP + c], p1[c], p1[STEP + c]]);
            }
        }
        let uv = chroma::<BGR>(sums.map(|sums| from_linear.convert(load_u16x8(&sums, 0))));
        store_u8x8(u, 0, uv);
        store_u8x8(v, 0, i64x2_shuffle::<1, 1>(uv, uv));
    }
    end
}

/// Unpacks 16 pixels to a register for each channel, in the order of memory.
#[inline(always)]
fn planes<const STEP: usize>(row: &[u8]) -> [v128; 3] {
    let row = &row[..STEP * STEP_PIXELS];
    let (a, b, c) = (load_u8x16(row, 0), load_u8x16(row, 16), load_u8x16(row, 32));
    if STEP == 3 {
        // What the first two registers have of a channel, then the rest.
        #[rustfmt::skip]
        let (c0, c1, c2) = (
            i8x16_shuffle::<0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0, 0, 0, 0, 0>(a, b),
            i8x16_shuffle::<1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 0, 0, 0, 0, 0>(a, b),
            i8x16_shuffle::<2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0, 0, 0, 0, 0, 0>(a, b),
        );
        #[rustfmt::skip]
        return [
            i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 20, 23, 26, 29>(c0, c),
            i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18, 21, 24, 27, 30>(c1, c),
            i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 19, 22, 25, 28, 31>(c2, c),
        ];
    }
    let d = load_u8x16(row, 48);
    let (even_ab, even_cd) = (even(a, b), even(c, d));
    [
        even(even_ab, even_cd),
        even(odd(a, b), odd(c, d)),
        odd(even_ab, even_cd),
    ]
}

/// The bytes at even places.
#[inline(always)]
fn even(a: v128, b: v128) -> v128 {
    i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(a, b)
}

/// The bytes at odd places.
#[inline(always)]
fn odd(a: v128, b: v128) -> v128 {
    i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(a, b)
}

/// The luma of 16 pixels.
#[inline(always)]
fn luma<const BGR: bool>([c0, c1, c2]: [v128; 3]) -> v128 {
    let (r, g, b) = if BGR { (c2, c1, c0) } else { (c0, c1, c2) };
    // The factors of `rgb_to_y`, their high and low bytes apart. Neither sum is
    // over 16 bits.
    let k = |factor: u32| u8x16_splat(factor as u8);
    let half = |mul: fn(v128, v128) -> v128| {
        let sum = |shift: u32| {
            u16x8_add(
                u16x8_add(mul(r, k(16839 >> shift)), mul(g, k(33059 >> shift))),
                mul(b, k(6420 >> shift)),
            )
        };
        let rounding = u16x8_splat((16 << 8) + (1 << 7));
        u16x8_add(u16x8_add(sum(8), rounding), u16x8_shr(sum(0), 8))
    };
    odd(
        half(|v, k| u16x8_extmul_low_u8x16(v, k)),
        half(|v, k| u16x8_extmul_high_u8x16(v, k)),
    )
}

/// The chroma of 8 blocks, of which the sums of four pixels are given: U, then V.
#[inline(always)]
fn chroma<const BGR: bool>([c0, c1, c2]: [v128; 3]) -> v128 {
    let (r, g, b) = if BGR { (c2, c1, c0) } else { (c0, c1, c2) };
    // Next to each B, what makes the product with 16448 the offset and the
    // rounding: ((128 << 16) + (1 << 15)) << 2.
    let one = i16x8_splat(2048);
    let low = |a: v128, b: v128| i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b);
    let high = |a: v128, b: v128| i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b);
    let (rg, b1) = ([low(r, g), high(r, g)], [low(b, one), high(b, one)]);
    let sums = |kr: i16, kg: i16, kb: i16| {
        let k_rg = i16x8(kr, kg, kr, kg, kr, kg, kr, kg);
        let k_b = i16x8(kb, 16448, kb, 16448, kb, 16448, kb, 16448);
        let half = |i: usize| {
            let sum = i32x4_add(i32x4_dot_i16x8(rg[i], k_rg), i32x4_dot_i16x8(b1[i], k_b));
            i32x4_shr(sum, 18)
        };
        i16x8_narrow_i32x4(half(0), half(1))
    };
    u8x16_narrow_i16x8(sums(-9719, -19081, 28800), sums(28800, -24116, -4684))
}
