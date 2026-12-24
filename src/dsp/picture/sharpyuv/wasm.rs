// Ported from libwebp 1.6.0 (4fa2191): sharpyuv/sharpyuv_sse2.c
//
// Copyright 2022 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust, on slices, and to the
// instructions of WebAssembly; only `update_y` comes from there, the other
// kernels are new.

//! Kernels for WebAssembly's `simd128`. Those that are not here are the ones for
//! SSE2, by way of `sse_on_wasm.rs`.

use std::arch::wasm32::*;

use super::{SharpYuvKernels, portable, sse2};
use crate::dsp::picture::x86::*;

pub(super) static KERNELS: SharpYuvKernels = SharpYuvKernels {
    update_y,
    gray,
    average,
    subtract_gray,
    interpolate,
    import_bytes,
    ..sse2::KERNELS
};

/// See `SharpYuvKernels::update_y`.
fn update_y(reference: &[u16], src: &[u16], dst: &mut [u16], bit_depth: u32) -> u64 {
    let len = dst.len();
    let zero = i16x8_splat(0);
    let max = i16x8_splat(((1 << bit_depth) - 1) as i16);
    let mut sum = zero;
    let mut i = 0;
    while i + 8 <= len {
        let difference = i16x8_sub(load_u16x8(reference, i), load_u16x8(src, i));
        let value = i16x8_add(load_u16x8(dst, i), difference);
        store_u16x8(dst, i, i16x8_max(i16x8_min(value, max), zero));
        sum = i32x4_add(sum, u32x4_extadd_pairwise_u16x8(i16x8_abs(difference)));
        i += 8;
    }
    let mut lanes = [0; 4];
    store_u32x4(&mut lanes, 0, sum);
    let diff: u64 = lanes.into_iter().map(u64::from).sum();
    diff + portable::update_y(&reference[i..], &src[i..], &mut dst[i..], bit_depth)
}

/// `portable::gray` of 8 pixels.
#[inline(always)]
fn gray_8([r, g, b]: [v128; 3]) -> v128 {
    let [red, green, blue] = [13933, 46871, 4732].map(|weight| u16x8_splat(weight));
    let half = u32x4_splat(1 << 15);
    // The weights add up to 65536, so 32 bits are enough.
    let lo = u32x4_add(u32x4_extmul_low_u16x8(r, red), half);
    let lo = u32x4_add(lo, u32x4_extmul_low_u16x8(g, green));
    let lo = u32x4_add(lo, u32x4_extmul_low_u16x8(b, blue));
    let hi = u32x4_add(u32x4_extmul_high_u16x8(r, red), half);
    let hi = u32x4_add(hi, u32x4_extmul_high_u16x8(g, green));
    let hi = u32x4_add(hi, u32x4_extmul_high_u16x8(b, blue));
    // The upper half of each sum.
    i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(lo, hi)
}

/// See `SharpYuvKernels::gray`.
fn gray(rgb: &[u16], y: &mut [u16]) {
    let w = y.len();
    let mut i = 0;
    while i + 8 <= w {
        let v = gray_8([0, w, 2 * w].map(|channel| load_u16x8(rgb, channel + i)));
        store_u16x8(y, i, v);
        i += 8;
    }
    portable::gray_from(rgb, y, i);
}

/// See `SharpYuvKernels::subtract_gray`.
fn subtract_gray(rgb: &[u16], dst: &mut [i16]) {
    let w = dst.len() / 3;
    let mut i = 0;
    while i + 8 <= w {
        let values = [0, w, 2 * w].map(|channel| load_u16x8(rgb, channel + i));
        let gray = gray_8(values);
        for (c, v) in values.into_iter().enumerate() {
            store_s16x8(dst, c * w + i, i16x8_sub(v, gray));
        }
        i += 8;
    }
    portable::subtract_gray_from(rgb, dst, i);
}

/// See `SharpYuvKernels::average`.
fn average(rows: [&[u16]; 2], out: &mut [u16]) {
    let len = out.len();
    let two = u32x4_splat(2);
    let mut i = 0;
    while i + 8 <= len {
        let [lo, hi] = [2 * i, 2 * i + 8].map(|at| {
            let [a, b] = rows.map(|row| u32x4_extadd_pairwise_u16x8(load_u16x8(row, at)));
            u32x4_shr(u32x4_add(u32x4_add(a, b), two), 2)
        });
        store_u16x8(out, i, u16x8_narrow_i32x4(lo, hi));
        i += 8;
    }
    portable::average([&rows[0][2 * i..], &rows[1][2 * i..]], &mut out[i..]);
}

/// See `SharpYuvKernels::interpolate`. The entries are looked up one by one, and
/// the arithmetic is for four at once.
fn interpolate(table: &[u32; 512], values: &mut [u16]) {
    let (blocks, rest) = values.as_chunks_mut::<8>();
    let entry = |v: u16| table[usize::from(v >> 7)];
    for block in blocks {
        let [a, b, c, d, e, f, g, h] = *block;
        let x = v128_and(load_u16x8(block, 0), u16x8_splat(127));
        let lo = u32x4(entry(a), entry(b), entry(c), entry(d));
        let hi = u32x4(entry(e), entry(f), entry(g), entry(h));
        let interpolate_4 = |entries, x| {
            let step = v128_and(entries, u32x4_splat(0xFF));
            u32x4_shr(u32x4_add(u32x4_shr(entries, 8), i32x4_mul(step, x)), 7)
        };
        let lo = interpolate_4(lo, u32x4_extend_low_u16x8(x));
        let hi = interpolate_4(hi, u32x4_extend_high_u16x8(x));
        store_u16x8(block, 0, i16x8_narrow_i32x4(lo, hi));
    }
    portable::interpolate(table, rest);
}

/// Samples a step of `import_bytes` reads.
const LANES: usize = 16;

/// See `SharpYuvKernels::import_bytes`.
fn import_bytes(src: &[u8], step: usize, dst: &mut [u16], shift: u32) {
    let done = match step {
        3 => import(src, step, dst, |src| {
            let [a, b, c] = [0, 16, 32].map(|at| load_u8x16(src, at));
            // Every third byte, in the lower half of a lane.
            let lo = i8x16_shuffle::<0, 0, 3, 3, 6, 6, 9, 9, 12, 12, 15, 15, 18, 18, 21, 21>(a, b);
            let hi =
                i8x16_shuffle::<8, 8, 11, 11, 14, 14, 17, 17, 20, 20, 23, 23, 26, 26, 29, 29>(b, c);
            [lo, hi].map(|v| u16x8_shl(v128_and(v, u16x8_splat(0xFF)), shift))
        }),
        4 => import(src, step, dst, |src| {
            let [a, b, c, d] =
                [0, 16, 32, 48].map(|at| v128_and(load_u8x16(src, at), u32x4_splat(0xFF)));
            [i16x8_narrow_i32x4(a, b), i16x8_narrow_i32x4(c, d)].map(|v| u16x8_shl(v, shift))
        }),
        _ => 0,
    };
    if done < dst.len() {
        portable::import_bytes(&src[done * step..], step, &mut dst[done..], shift);
    }
}

/// Reads as many blocks of [`LANES`] samples as `src` has all bytes of, and
/// returns how many samples those are.
#[inline(always)]
fn import(src: &[u8], step: usize, dst: &mut [u16], block: impl Fn(&[u8]) -> [v128; 2]) -> usize {
    let src = src.chunks_exact(step * LANES);
    let dst = dst.chunks_exact_mut(LANES);
    let blocks = src.len().min(dst.len());
    for (src, dst) in src.zip(dst) {
        let [lo, hi] = block(src);
        store_u16x8(dst, 0, lo);
        store_u16x8(dst, 8, hi);
    }
    blocks * LANES
}
