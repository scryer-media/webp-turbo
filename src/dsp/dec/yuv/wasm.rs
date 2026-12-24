// Ported from libwebp 1.6.0 (4fa2191): src/dsp/upsampling_neon.c,
// src/dsp/upsampling_sse2.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust and to the instructions of
// WebAssembly; the output format is a type parameter instead of a macro argument,
// and is never of 16 bits; the products round and the samples are offset so that they
// come out as if cut off; the point sampler uses the same conversion.

//! The upsampler and the sampler for WebAssembly's `simd128`.

use std::arch::wasm32::*;

use super::portable::{self, first_pixels, last_block};
use super::{ChromaRows, RowPair, YuvDsp};

/// An output pixel layout that sixteen pixels at a time can be stored in.
trait Format: portable::Format {
    /// Stores sixteen pixels.
    ///
    /// # Safety
    ///
    /// `16 * STEP` bytes are writable at `dst`.
    unsafe fn store(dst: *mut u8, r: v128, g: v128, b: v128);
}

impl Format for portable::Rgb {
    #[inline(always)]
    unsafe fn store(dst: *mut u8, r: v128, g: v128, b: v128) {
        // SAFETY: the caller guarantees the 48 bytes.
        unsafe { store_3(dst, r, g, b) }
    }
}

impl Format for portable::Rgba {
    #[inline(always)]
    unsafe fn store(dst: *mut u8, r: v128, g: v128, b: v128) {
        // SAFETY: the caller guarantees the 64 bytes.
        unsafe { store_4(dst, r, g, b, u8x16_splat(255)) }
    }
}

impl Format for portable::Bgr {
    #[inline(always)]
    unsafe fn store(dst: *mut u8, r: v128, g: v128, b: v128) {
        // SAFETY: the caller guarantees the 48 bytes.
        unsafe { store_3(dst, b, g, r) }
    }
}

impl Format for portable::Bgra {
    #[inline(always)]
    unsafe fn store(dst: *mut u8, r: v128, g: v128, b: v128) {
        // SAFETY: the caller guarantees the 64 bytes.
        unsafe { store_4(dst, b, g, r, u8x16_splat(255)) }
    }
}

impl Format for portable::Argb {
    #[inline(always)]
    unsafe fn store(dst: *mut u8, r: v128, g: v128, b: v128) {
        // SAFETY: the caller guarantees the 64 bytes.
        unsafe { store_4(dst, u8x16_splat(255), r, g, b) }
    }
}

/// Interleaves the low halves, and the high halves.
#[inline(always)]
fn zip(a: v128, b: v128) -> (v128, v128) {
    (
        i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b),
        i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(a, b),
    )
}

/// Stores sixteen pixels of three channels.
///
/// # Safety
///
/// 48 bytes are writable at `dst`.
#[inline(always)]
unsafe fn store_3(dst: *mut u8, c0: v128, c1: v128, c2: v128) {
    // Each output takes every third byte from each channel, and each lane of a
    // channel goes to one output, so that one shuffle of the channel is enough.
    let c0 = i8x16_shuffle::<0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15, 10, 5>(c0, c0);
    let c1 = i8x16_shuffle::<5, 0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15, 10>(c1, c1);
    let c2 = i8x16_shuffle::<10, 5, 0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15>(c2, c2);
    let first = u8x16(255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255);
    let second = u8x16(0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0);
    let pick = |a, b, c| v128_bitselect(a, v128_bitselect(b, c, second), first);
    // SAFETY: the caller guarantees three times sixteen bytes.
    unsafe {
        v128_store(dst.cast(), pick(c0, c1, c2));
        v128_store(dst.add(16).cast(), pick(c1, c2, c0));
        v128_store(dst.add(32).cast(), pick(c2, c0, c1));
    }
}

/// Stores sixteen pixels of four channels.
///
/// # Safety
///
/// 64 bytes are writable at `dst`.
#[inline(always)]
unsafe fn store_4(dst: *mut u8, c0: v128, c1: v128, c2: v128, c3: v128) {
    let (lo01, hi01) = zip(c0, c1);
    let (lo23, hi23) = zip(c2, c3);
    for (i, (c01, c23)) in [(lo01, lo23), (hi01, hi23)].into_iter().enumerate() {
        // SAFETY: the caller guarantees 64 bytes, and each round stores 32.
        unsafe {
            let dst = dst.add(32 * i);
            v128_store(
                dst.cast(),
                i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(c01, c23),
            );
            v128_store(
                dst.add(16).cast(),
                i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(c01, c23),
            );
        }
    }
}

/// An average that was rounded up, rounded down: less the lowest bit of `odd`, which
/// is set where there was something to round.
#[inline(always)]
fn less_odd(up: v128, odd: v128) -> v128 {
    u8x16_sub(up, v128_and(odd, u8x16_splat(1)))
}

/// Loads 17 samples each from rows `r1` and `r2` and interpolates twice 16 for the
/// row near `r1` and for the one near `r2`. The comment in `sse2.rs` has the
/// formulas.
///
/// # Safety
///
/// Seventeen bytes are readable at `r1` and at `r2`.
#[inline(always)]
unsafe fn upsample_32_pixels(r1: *const u8, r2: *const u8) -> [(v128, v128); 2] {
    // SAFETY: bytes 0 to 16 of both rows are read, which the caller guarantees.
    let (a, b, c, d) = unsafe {
        (
            v128_load(r1.cast()),
            v128_load(r1.add(1).cast()),
            v128_load(r2.cast()),
            v128_load(r2.add(1).cast()),
        )
    };
    let (s, t) = (u8x16_avgr(a, d), u8x16_avgr(b, c));
    let (ad, bc, st) = (v128_xor(a, d), v128_xor(b, c), v128_xor(s, t));
    // (a + b + c + d) / 4
    let k = less_odd(u8x16_avgr(s, t), v128_or(v128_or(ad, bc), st));
    // (a + 3 * b + 3 * c + d) / 8 and (3 * a + b + c + 3 * d) / 8
    let diagonal = |x, differ| {
        let odd = v128_or(v128_and(differ, st), v128_xor(k, x));
        less_odd(u8x16_avgr(k, x), odd)
    };
    let (diag1, diag2) = (diagonal(t, bc), diagonal(s, ad));
    [
        zip(u8x16_avgr(a, diag1), u8x16_avgr(b, diag2)),
        zip(u8x16_avgr(c, diag2), u8x16_avgr(d, diag1)),
    ]
}

/// A factor of the conversion, for `(x * factor) >> 8`.
///
/// The one product of WebAssembly that keeps high halves rounds. Of the samples
/// times 128 with the right offset, it is `(x * factor) >> 8` and a constant, for
/// every byte `x`.
#[derive(Clone, Copy)]
struct Factor {
    factor: i16,
    /// What the product has more than it should.
    excess: i16,
}

impl Factor {
    /// The factor for samples with this offset.
    ///
    /// # Panics
    ///
    /// If the product would not be exact for some sample.
    const fn new(factor: i16, offset: i16) -> Factor {
        let excess = rounded_product(0, offset, factor);
        let mut x = 0;
        while x < 256 {
            assert!(rounded_product(x, offset, factor) - excess == (x * factor as i32) >> 8);
            x += 1;
        }
        Factor {
            factor,
            excess: excess as i16,
        }
    }

    #[inline(always)]
    fn times(self, samples: v128) -> v128 {
        i16x8_q15mulr_sat(samples, i16x8_splat(self.factor))
    }
}

/// What `i16x8_q15mulr_sat` makes of a sample.
const fn rounded_product(sample: i32, offset: i16, factor: i16) -> i32 {
    ((sample * 128 + offset as i32) * factor as i32 + 0x4000) >> 15
}

// The offsets were searched for: they have to do for both factors of U and of V.
const Y_OFFSET: i16 = -73;
const U_OFFSET: i16 = -5868;
const V_OFFSET: i16 = -12176;
const Y: Factor = Factor::new(19077, Y_OFFSET);
const V_TO_R: Factor = Factor::new(26149, V_OFFSET);
const U_TO_G: Factor = Factor::new(6419, U_OFFSET);
const V_TO_G: Factor = Factor::new(13320, V_OFFSET);
/// 33050 less 32768, which is for the samples times 128.
const U_TO_B: Factor = Factor::new(282, U_OFFSET);

/// Converts eight pixels, given as samples times 128 with their offsets, to 16-bit
/// values to clip.
#[inline(always)]
fn convert_8(y: v128, u: v128, v: v128) -> [v128; 3] {
    const R: i16 = -14234 - Y.excess - V_TO_R.excess;
    const G: i16 = 8708 - Y.excess + U_TO_G.excess + V_TO_G.excess;
    const B: i16 = -17685 - Y.excess - U_TO_B.excess - U_OFFSET;
    let luma = Y.times(y);
    // Sums that pass 16 bits on the way come back, but for the last one of blue. That
    // one can be more than there is room for, and then is clipped to 255 all the same.
    let r = i16x8_add(i16x8_add(luma, i16x8_splat(R)), V_TO_R.times(v));
    let g = i16x8_sub(
        i16x8_add(luma, i16x8_splat(G)),
        i16x8_add(U_TO_G.times(u), V_TO_G.times(v)),
    );
    let b = i16x8_add(i16x8_add(luma, i16x8_splat(B)), U_TO_B.times(u));
    let b = i16x8_add_sat(b, u);
    [i16x8_shr(r, 6), i16x8_shr(g, 6), i16x8_shr(b, 6)]
}

/// Sixteen pixels of a row from sixteen samples of U and V.
///
/// # Safety
///
/// Sixteen bytes are readable at `y`, and sixteen pixels are writable at `dst`.
#[inline(always)]
unsafe fn convert_16<F: Format>(y: *const u8, u: v128, v: v128, dst: *mut u8) {
    // SAFETY: the caller guarantees the sixteen bytes.
    let y = unsafe { v128_load(y.cast()) };
    let k128 = u8x16_splat(128);
    let low = |x, offset| i16x8_add(u16x8_extmul_low_u8x16(x, k128), i16x8_splat(offset));
    let high = |x, offset| i16x8_add(u16x8_extmul_high_u8x16(x, k128), i16x8_splat(offset));
    let [r_lo, g_lo, b_lo] = convert_8(low(y, Y_OFFSET), low(u, U_OFFSET), low(v, V_OFFSET));
    let [r_hi, g_hi, b_hi] = convert_8(high(y, Y_OFFSET), high(u, U_OFFSET), high(v, V_OFFSET));
    // SAFETY: the caller guarantees the sixteen pixels.
    unsafe {
        F::store(
            dst,
            u8x16_narrow_i16x8(r_lo, r_hi),
            u8x16_narrow_i16x8(g_lo, g_hi),
            u8x16_narrow_i16x8(b_lo, b_hi),
        );
    }
}

/// Converts the last pixels of a row, `start` to `len`, at most 32.
#[inline(always)]
fn convert_rest<F: Format>(
    row: RowPair<'_>,
    u: (v128, v128),
    v: (v128, v128),
    start: usize,
    len: usize,
) {
    let (mut y, mut pixels) = ([0u8; 32], [0u8; 4 * 32]);
    let count = len - start;
    y[..count].copy_from_slice(&row.y[start..len]);
    // SAFETY: the arrays of luma and pixels hold 32 pixels.
    unsafe {
        convert_16::<F>(y.as_ptr(), u.0, v.0, pixels.as_mut_ptr());
        if count > 16 {
            let dst = pixels.as_mut_ptr().add(16 * F::STEP);
            convert_16::<F>(y.as_ptr().add(16), u.1, v.1, dst);
        }
    }
    row.dst[start * F::STEP..len * F::STEP].copy_from_slice(&pixels[..count * F::STEP]);
}

/// # Safety
///
/// As [`super::UpsampleFn`].
#[inline(always)]
unsafe fn upsample_line_pair<F: Format>(
    mut top: RowPair<'_>,
    mut bottom: Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
    len: usize,
) {
    first_pixels::<F>(&mut top, &mut bottom, uv);

    let (mut pos, mut uv_pos) = (1, 0);
    while pos + 32 < len {
        // SAFETY: `pos` is `2 * uv_pos + 1` and `pos + 33 <= len`, so the chroma rows
        // have `uv_pos + 17` samples or more and the luma and output rows hold pixels
        // `pos` to `pos + 31`.
        unsafe {
            let [top_u, cur_u] =
                upsample_32_pixels(uv.top_u.as_ptr().add(uv_pos), uv.cur_u.as_ptr().add(uv_pos));
            let [top_v, cur_v] =
                upsample_32_pixels(uv.top_v.as_ptr().add(uv_pos), uv.cur_v.as_ptr().add(uv_pos));
            let y = top.y.as_ptr().add(pos);
            let dst = top.dst.as_mut_ptr().add(pos * F::STEP);
            convert_16::<F>(y, top_u.0, top_v.0, dst);
            convert_16::<F>(y.add(16), top_u.1, top_v.1, dst.add(16 * F::STEP));
            if let Some(bottom) = &mut bottom {
                let y = bottom.y.as_ptr().add(pos);
                let dst = bottom.dst.as_mut_ptr().add(pos * F::STEP);
                convert_16::<F>(y, cur_u.0, cur_v.0, dst);
                convert_16::<F>(y.add(16), cur_u.1, cur_v.1, dst.add(16 * F::STEP));
            }
        }
        pos += 32;
        uv_pos += 16;
    }

    if len > 1 {
        let uv_len = len.div_ceil(2);
        let last = |samples: &[u8]| last_block(&samples[uv_pos..uv_len]);
        // SAFETY: `last_block` gives arrays of seventeen samples.
        let ([top_u, cur_u], [top_v, cur_v]) = unsafe {
            (
                upsample_32_pixels(last(uv.top_u).as_ptr(), last(uv.cur_u).as_ptr()),
                upsample_32_pixels(last(uv.top_v).as_ptr(), last(uv.cur_v).as_ptr()),
            )
        };
        convert_rest::<F>(top, top_u, top_v, pos, len);
        if let Some(bottom) = bottom {
            convert_rest::<F>(bottom, cur_u, cur_v, pos, len);
        }
    }
}

/// # Safety
///
/// As [`super::SampleFn`].
#[inline(always)]
unsafe fn sample_row<F: Format>(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], len: usize) {
    let blocks = len / 16;
    for block in 0..blocks {
        // SAFETY: sixteen pixels and eight chroma samples per block are inside rows of
        // `len` pixels.
        unsafe {
            let u = v128_load64_zero(u.as_ptr().add(8 * block).cast());
            let v = v128_load64_zero(v.as_ptr().add(8 * block).cast());
            convert_16::<F>(
                y.as_ptr().add(16 * block),
                zip(u, u).0,
                zip(v, v).0,
                dst.as_mut_ptr().add(16 * block * F::STEP),
            );
        }
    }
    let (x, uv) = (16 * blocks, 8 * blocks);
    portable::sample_row::<F>(
        &y[x..],
        &u[uv..],
        &v[uv..],
        &mut dst[x * F::STEP..],
        len - x,
    );
}

kernels! {
    "simd128";
    upsample_rgb, sample_rgb: portable::Rgb;
    upsample_rgba, sample_rgba: portable::Rgba;
    upsample_bgr, sample_bgr: portable::Bgr;
    upsample_bgra, sample_bgra: portable::Bgra;
    upsample_argb, sample_argb: portable::Argb;
}
