// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless.c,
// src/dsp/lossless_common.h and WebPExtractGreen's C version from
// src/dsp/alpha_processing.c.
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; only the kernels the decoder
// calls are here; `look_up_rgb` and `look_up_rgba` are new.

//! The portable kernels. Every one is complete on its own, and the vector
//! versions fall back to them for the pixels left over at the end of a row.
//!
//! They take pointers because the source, the row above and the destination
//! are ranges of one buffer and may be the same range.

use std::slice;

use super::{Colors, Multipliers};

/// Opaque black, the prediction for the first pixel of an image.
pub(super) const ARGB_BLACK: u32 = 0xff00_0000;

/// Sum of each component, mod 256.
#[inline(always)]
pub(super) fn add_pixels(a: u32, b: u32) -> u32 {
    let alpha_and_green = (a & 0xff00_ff00).wrapping_add(b & 0xff00_ff00);
    let red_and_blue = (a & 0x00ff_00ff).wrapping_add(b & 0x00ff_00ff);
    (alpha_and_green & 0xff00_ff00) | (red_and_blue & 0x00ff_00ff)
}

#[inline(always)]
pub(crate) fn average2(a0: u32, a1: u32) -> u32 {
    (((a0 ^ a1) & 0xfefe_fefe) >> 1) + (a0 & a1)
}

#[inline(always)]
pub(crate) fn average3(a0: u32, a1: u32, a2: u32) -> u32 {
    average2(average2(a0, a2), a1)
}

#[inline(always)]
pub(crate) fn average4(a0: u32, a1: u32, a2: u32, a3: u32) -> u32 {
    average2(average2(a0, a1), average2(a2, a3))
}

/// The four components, alpha first.
#[inline(always)]
fn components(argb: u32) -> [i32; 4] {
    argb.to_be_bytes().map(i32::from)
}

#[inline(always)]
fn clamped(a: i32, r: i32, g: i32, b: i32) -> u32 {
    let clip = |v: i32| v.clamp(0, 255) as u32;
    (clip(a) << 24) | (clip(r) << 16) | (clip(g) << 8) | clip(b)
}

#[inline(always)]
pub(crate) fn clamped_add_subtract_full(c0: u32, c1: u32, c2: u32) -> u32 {
    let (c0, c1, c2) = (components(c0), components(c1), components(c2));
    let full = |i: usize| c0[i] + c1[i] - c2[i];
    clamped(full(0), full(1), full(2), full(3))
}

#[inline(always)]
pub(crate) fn clamped_add_subtract_half(c0: u32, c1: u32, c2: u32) -> u32 {
    let (ave, c2) = (components(average2(c0, c1)), components(c2));
    let half = |i: usize| ave[i] + (ave[i] - c2[i]) / 2;
    clamped(half(0), half(1), half(2), half(3))
}

#[inline(always)]
pub(crate) fn select(a: u32, b: u32, c: u32) -> u32 {
    let (ca, cb, cc) = (components(a), components(b), components(c));
    let sub3 = |i: usize| (cb[i] - cc[i]).abs() - (ca[i] - cc[i]).abs();
    let pa_minus_pb = sub3(0) + sub3(1) + sub3(2) + sub3(3);
    if pa_minus_pb <= 0 { a } else { b }
}

/// Defines a `PredictorAdd` that predicts each pixel from the one to its left
/// and the row above, then adds the residual.
macro_rules! generate_predictor_add {
    ($($name:ident: |$left:ident, $top:ident| $prediction:expr;)*) => {$(
        /// # Safety
        ///
        /// As for [`super::PredictorAdd`].
        pub(super) unsafe fn $name(
            input: *const u32,
            upper: *const u32,
            num_pixels: usize,
            out: *mut u32,
        ) {
            for x in 0..num_pixels {
                // SAFETY: the caller makes `out[-1..num_pixels]`,
                // `upper[-1..=num_pixels]` and `input[..num_pixels]` readable
                // and `out[..num_pixels]` writable; `x < num_pixels`.
                unsafe {
                    let $left = out.add(x).sub(1);
                    let $top = upper.add(x);
                    let prediction = $prediction;
                    *out.add(x) = add_pixels(*input.add(x), prediction);
                }
            }
        }
    )*};
}

generate_predictor_add! {
    predictor_add2: |_left, top| *top;
    predictor_add3: |_left, top| *top.add(1);
    predictor_add4: |_left, top| *top.sub(1);
    predictor_add5: |left, top| average3(*left, *top, *top.add(1));
    predictor_add6: |left, top| average2(*left, *top.sub(1));
    predictor_add7: |left, top| average2(*left, *top);
    predictor_add8: |_left, top| average2(*top.sub(1), *top);
    predictor_add9: |_left, top| average2(*top, *top.add(1));
    predictor_add10: |left, top| average4(*left, *top.sub(1), *top, *top.add(1));
    predictor_add11: |left, top| select(*top, *left, *top.sub(1));
    predictor_add12: |left, top| clamped_add_subtract_full(*left, *top, *top.sub(1));
    predictor_add13: |left, top| clamped_add_subtract_half(*left, *top, *top.sub(1));
}

/// # Safety
///
/// `input[..num_pixels]` is readable and `out[..num_pixels]` writable. `upper`
/// is not read.
pub(super) unsafe fn predictor_add0(
    input: *const u32,
    _upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    for x in 0..num_pixels {
        // SAFETY: `x < num_pixels`, which the caller vouches for.
        unsafe { *out.add(x) = add_pixels(*input.add(x), ARGB_BLACK) };
    }
}

/// # Safety
///
/// `input[..num_pixels]` and `out[-1]` are readable and `out[..num_pixels]`
/// writable. `upper` is not read.
pub(super) unsafe fn predictor_add1(
    input: *const u32,
    _upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    // SAFETY: the caller makes `out[-1]` readable.
    let mut left = unsafe { *out.sub(1) };
    for x in 0..num_pixels {
        // SAFETY: `x < num_pixels`, which the caller vouches for.
        unsafe {
            left = add_pixels(*input.add(x), left);
            *out.add(x) = left;
        }
    }
}

/// Adds green to the blue and red channels: the inverse of "subtract green".
///
/// # Safety
///
/// `src[..num_pixels]` is readable and `dst[..num_pixels]` writable. They may
/// be the same range.
pub(super) unsafe fn add_green_to_blue_and_red(src: *const u32, num_pixels: usize, dst: *mut u32) {
    for i in 0..num_pixels {
        // SAFETY: `i < num_pixels`, which the caller vouches for.
        unsafe {
            let argb = *src.add(i);
            let green = (argb >> 8) & 0xff;
            let red_blue = (argb & 0x00ff_00ff).wrapping_add((green << 16) | green);
            *dst.add(i) = (argb & 0xff00_ff00) | (red_blue & 0x00ff_00ff);
        }
    }
}

#[inline(always)]
fn color_transform_delta(color_pred: i8, color: i8) -> i32 {
    (i32::from(color_pred) * i32::from(color)) >> 5
}

/// # Safety
///
/// `src[..num_pixels]` is readable and `dst[..num_pixels]` writable. They may
/// be the same range.
pub(super) unsafe fn transform_color_inverse(
    m: Multipliers,
    src: *const u32,
    num_pixels: usize,
    dst: *mut u32,
) {
    for i in 0..num_pixels {
        // SAFETY: `i < num_pixels`, which the caller vouches for.
        unsafe {
            let argb = *src.add(i);
            let green = (argb >> 8) as i8;
            let mut new_red = ((argb >> 16) & 0xff) as i32;
            let mut new_blue = (argb & 0xff) as i32;
            new_red += color_transform_delta(m.green_to_red, green);
            new_red &= 0xff;
            new_blue += color_transform_delta(m.green_to_blue, green);
            new_blue += color_transform_delta(m.red_to_blue, new_red as i8);
            new_blue &= 0xff;
            *dst.add(i) = (argb & 0xff00_ff00) | ((new_red as u32) << 16) | new_blue as u32;
        }
    }
}

/// # Safety
///
/// `src[..num_pixels]` is readable, `dst[..3 * num_pixels]` writable, and the
/// two do not overlap.
pub(super) unsafe fn convert_bgra_to_rgb(src: *const u32, num_pixels: usize, dst: *mut u8) {
    for i in 0..num_pixels {
        // SAFETY: `i < num_pixels`, which the caller vouches for.
        unsafe {
            let [_, r, g, b] = (*src.add(i)).to_be_bytes();
            dst.add(3 * i).cast::<[u8; 3]>().write([r, g, b]);
        }
    }
}

/// # Safety
///
/// `src[..num_pixels]` is readable, `dst[..4 * num_pixels]` writable, and the
/// two do not overlap.
pub(super) unsafe fn convert_bgra_to_rgba(src: *const u32, num_pixels: usize, dst: *mut u8) {
    for i in 0..num_pixels {
        // SAFETY: `i < num_pixels`, which the caller vouches for.
        unsafe {
            let [a, r, g, b] = (*src.add(i)).to_be_bytes();
            dst.add(4 * i).cast::<[u8; 4]>().write([r, g, b, a]);
        }
    }
}

/// # Safety
///
/// As for [`super::LookUp`], with three bytes per pixel.
pub(super) unsafe fn look_up_rgb(colors: &Colors, src: *const u8, num_pixels: usize, dst: *mut u8) {
    // SAFETY: the caller vouches for both ranges, and that they do not overlap.
    let (src, dst) = unsafe {
        (
            slice::from_raw_parts(src, num_pixels),
            slice::from_raw_parts_mut(dst, 3 * num_pixels),
        )
    };
    let color = |index: u8| colors.colors[usize::from(index)];
    let (src, src_rest) = src.as_chunks::<4>();
    let (dst, dst_rest) = dst.as_chunks_mut::<12>();
    for (pixels, &indices) in dst.iter_mut().zip(src) {
        let [a, b, c, d] = indices.map(color);
        let (first, last) = pixels.split_at_mut(8);
        let start = u64::from(a) | (u64::from(b) << 24) | (u64::from(c) << 48);
        first.copy_from_slice(&start.to_le_bytes());
        last.copy_from_slice(&((c >> 16) | (d << 8)).to_le_bytes());
    }
    for (pixel, &index) in dst_rest.chunks_exact_mut(3).zip(src_rest) {
        pixel.copy_from_slice(&color(index).to_le_bytes()[..3]);
    }
}

/// # Safety
///
/// As for [`super::LookUp`], with four bytes per pixel.
pub(super) unsafe fn look_up_rgba(
    colors: &Colors,
    src: *const u8,
    num_pixels: usize,
    dst: *mut u8,
) {
    // SAFETY: the caller vouches for both ranges, and that they do not overlap.
    let (src, dst) = unsafe {
        (
            slice::from_raw_parts(src, num_pixels),
            slice::from_raw_parts_mut(dst, 4 * num_pixels),
        )
    };
    for (pixel, &index) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
        *pixel = colors.colors[usize::from(index)].to_le_bytes();
    }
}
