// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless_enc_neon.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the green bytes are
// spread by one 16-byte table lookup.

//! The kernels for AArch64 NEON.

// Where the target always has these instructions, the compiler asks for no
// `unsafe` to call the functions that use them.
#![allow(unused_unsafe)]

use std::arch::aarch64::*;

use super::{LosslessEncDsp, Multipliers, portable};

/// Installs the kernels of this file.
///
/// # Safety
///
/// The CPU has NEON.
pub(super) unsafe fn init(dsp: &mut LosslessEncDsp) {
    dsp.subtract_green = subtract_green;
    dsp.transform_color = transform_color;
}

fn subtract_green(argb_data: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // NEON.
    unsafe { subtract_green_neon(argb_data) }
}

fn transform_color(m: &Multipliers, argb_data: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // NEON.
    unsafe { transform_color_neon(m, argb_data) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load(pixels: &[u32; 4]) -> uint8x16_t {
    // SAFETY: the array holds the 16 bytes read.
    vreinterpretq_u8_u32(unsafe { vld1q_u32(pixels.as_ptr()) })
}

#[inline]
#[target_feature(enable = "neon")]
fn store(pixels: &mut [u32; 4], value: uint8x16_t) {
    // SAFETY: the array holds the 16 bytes written.
    unsafe { vst1q_u32(pixels.as_mut_ptr(), vreinterpretq_u32_u8(value)) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_shuffle(shuffle: &[u8; 16]) -> uint8x16_t {
    // SAFETY: the array holds the 16 bytes read.
    unsafe { vld1q_u8(shuffle.as_ptr()) }
}

//------------------------------------------------------------------------------
// Subtract-Green Transform

/// Where each byte comes from; 255 means the byte will be zeroed.
const GREEN_SHUFFLE: [u8; 16] = [
    1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
];

#[target_feature(enable = "neon")]
fn subtract_green_neon(argb_data: &mut [u32]) {
    let shuffle = load_shuffle(&GREEN_SHUFFLE);
    let (chunks, rest) = argb_data.as_chunks_mut::<4>();
    for pixels in chunks {
        let argb = load(pixels);
        let greens = vqtbl1q_u8(argb, shuffle);
        store(pixels, vsubq_u8(argb, greens));
    }
    portable::subtract_green(rest);
}

//------------------------------------------------------------------------------
// Color Transform

/// Where each byte comes from; 255 means the byte will be zeroed.
const HIGH_GREEN_SHUFFLE: [u8; 16] = [
    255, 1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13,
];

/// A sign-extended multiplying constant, pre-shifted by 6.
#[inline]
fn cst(x: u8) -> i16 {
    i16::from(x as i8) << 2
}

/// Repeats a pair of 16-bit values.
#[inline]
#[target_feature(enable = "neon")]
fn pairs(high: i16, low: i16) -> int16x8_t {
    vreinterpretq_s16_u32(vdupq_n_u32(
        (u32::from(high as u16) << 16) | u32::from(low as u16),
    ))
}

#[target_feature(enable = "neon")]
fn transform_color_neon(m: &Multipliers, argb_data: &mut [u32]) {
    let mults_rb = pairs(cst(m.green_to_red), cst(m.green_to_blue));
    let mults_b2 = pairs(cst(m.red_to_blue), 0);
    let shuffle = load_shuffle(&HIGH_GREEN_SHUFFLE);
    let mask_rb = vdupq_n_u32(0x00FF_00FF); // red-blue masks
    let (chunks, rest) = argb_data.as_chunks_mut::<4>();
    for pixels in chunks {
        let input = load(pixels);
        // 0 g 0 g
        let greens = vqtbl1q_u8(input, shuffle);
        // x dr  x db1
        let a = vqdmulhq_s16(vreinterpretq_s16_u8(greens), mults_rb);
        // r 0   b   0
        let b = vshlq_n_s16::<8>(vreinterpretq_s16_u8(input));
        // x db2 0   0
        let c = vqdmulhq_s16(b, mults_b2);
        // 0 0   x db2
        let d = vshrq_n_u32::<16>(vreinterpretq_u32_s16(c));
        // x dr  x  db
        let e = vaddq_u8(vreinterpretq_u8_u32(d), vreinterpretq_u8_s16(a));
        // 0 dr  0  db
        let f = vandq_u32(vreinterpretq_u32_u8(e), mask_rb);
        store(pixels, vsubq_u8(input, vreinterpretq_u8_u32(f)));
    }
    portable::transform_color(m, rest);
}
