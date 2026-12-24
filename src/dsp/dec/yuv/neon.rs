// Ported from libwebp 1.6.0 (4fa2191): src/dsp/upsampling_neon.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the output format is a type
// parameter instead of a macro argument, and is RGB, RGBA or BGRA only; the
// point sampler uses the same conversion, where libwebp has no NEON sampler.

//! The upsampler and the sampler for AArch64 NEON.

use std::arch::aarch64::*;

use super::portable;
use super::{ChromaRows, RowPair, YuvDsp};

/// Puts every kernel of this file into `dsp`.
pub(super) fn init(dsp: &mut YuvDsp) {
    dsp.upsample_rgb = upsample_rgb;
    dsp.upsample_rgba = upsample_rgba;
    dsp.upsample_bgra = upsample_bgra;
    dsp.sample_rgb = sample_rgb;
    dsp.sample_rgba = sample_rgba;
    dsp.sample_bgra = sample_bgra;
}

/// An output pixel layout that eight pixels at a time can be stored in.
trait Format: portable::Format {
    /// Stores eight pixels.
    ///
    /// # Safety
    ///
    /// The CPU has NEON, and `8 * STEP` bytes are writable at `dst`.
    unsafe fn store(dst: *mut u8, r: uint8x8_t, g: uint8x8_t, b: uint8x8_t);
}

impl Format for portable::Rgb {
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store(dst: *mut u8, r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) {
        // SAFETY: the caller guarantees the 24 bytes.
        unsafe { vst3_u8(dst, uint8x8x3_t(r, g, b)) }
    }
}

impl Format for portable::Rgba {
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store(dst: *mut u8, r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) {
        // SAFETY: the caller guarantees the 32 bytes.
        unsafe { vst4_u8(dst, uint8x8x4_t(r, g, b, vdup_n_u8(255))) }
    }
}

impl Format for portable::Bgra {
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store(dst: *mut u8, r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) {
        // SAFETY: the caller guarantees the 32 bytes.
        unsafe { vst4_u8(dst, uint8x8x4_t(b, g, r, vdup_n_u8(255))) }
    }
}

/// Loads 9 samples each from `r1` and `r2` and interpolates 16 for the row
/// near `r1` and 16 for the one near `r2`.
///
/// # Safety
///
/// Nine bytes are readable at `r1` and at `r2`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn upsample_16_pixels(r1: *const u8, r2: *const u8) -> (uint8x8x2_t, uint8x8x2_t) {
    // SAFETY: bytes 0 to 8 of both rows are read, which the caller guarantees.
    let (a, b, c, d) = unsafe {
        (
            vld1_u8(r1),
            vld1_u8(r1.add(1)),
            vld1_u8(r2),
            vld1_u8(r2.add(1)),
        )
    };
    // a + b + c + d
    let ad = vaddl_u8(a, d);
    let bc = vaddl_u8(b, c);
    let abcd = vaddq_u16(ad, bc);
    // 3a +  b +  c + 3d
    let al = vaddq_u16(abcd, vshlq_n_u16::<1>(ad));
    //  a + 3b + 3c +  d
    let bl = vaddq_u16(abcd, vshlq_n_u16::<1>(bc));

    let diag2 = vshrn_n_u16::<3>(al);
    let diag1 = vshrn_n_u16::<3>(bl);
    (
        vzip_u8(vrhadd_u8(a, diag1), vrhadd_u8(b, diag2)),
        vzip_u8(vrhadd_u8(c, diag2), vrhadd_u8(d, diag1)),
    )
}

/// Converts eight pixels.
///
/// # Safety
///
/// Eight bytes are readable at `y`, and eight pixels are writable at `dst`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn convert_8<F: Format>(y: *const u8, u: uint8x8_t, v: uint8x8_t, dst: *mut u8) {
    // SAFETY: the caller guarantees the eight bytes.
    let y = unsafe { vld1_u8(y) };
    let y0 = vreinterpretq_s16_u16(vshll_n_u8::<7>(y));
    let u0 = vreinterpretq_s16_u16(vshll_n_u8::<7>(u));
    let v0 = vreinterpretq_s16_u16(vshll_n_u8::<7>(v));
    let y1 = vqdmulhq_n_s16(y0, 19077);
    let r0 = vqdmulhq_n_s16(v0, 26149);
    let g0 = vqdmulhq_n_s16(u0, 6419);
    let g1 = vqdmulhq_n_s16(v0, 13320);
    // The constant 33050 is represented as 32768 + 282.
    let b0 = vqdmulhq_n_s16(u0, 282);
    let r1 = vqaddq_s16(y1, vdupq_n_s16(-14234));
    let g2 = vqaddq_s16(y1, vdupq_n_s16(8708));
    let b1 = vqaddq_s16(y1, vdupq_n_s16(-17685));
    let r2 = vqaddq_s16(r0, r1);
    let g3 = vqaddq_s16(g0, g1);
    let b2 = vqaddq_s16(b0, b1);
    let g4 = vqsubq_s16(g2, g3);
    let b3 = vqaddq_s16(b2, u0);
    let r = vqshrun_n_s16::<6>(r2);
    let g = vqshrun_n_s16::<6>(g4);
    let b = vqshrun_n_s16::<6>(b3);
    // SAFETY: the caller guarantees the eight pixels.
    unsafe { F::store(dst, r, g, b) }
}

/// Sixteen pixels of a row from sixteen samples of U and V.
///
/// # Safety
///
/// Sixteen bytes are readable at `y`, and sixteen pixels are writable at
/// `dst`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn convert_16<F: Format>(y: *const u8, u: uint8x8x2_t, v: uint8x8x2_t, dst: *mut u8) {
    // SAFETY: the two halves of what the caller guarantees.
    unsafe {
        convert_8::<F>(y, u.0, v.0, dst);
        convert_8::<F>(y.add(8), u.1, v.1, dst.add(8 * F::STEP));
    }
}

/// The last block's samples, with the last one repeated up to nine.
#[inline]
fn last_block(samples: &[u8]) -> [u8; 9] {
    let last = samples.last().copied().unwrap_or(0);
    let mut block = [last; 9];
    for (out, &sample) in block.iter_mut().zip(samples) {
        *out = sample;
    }
    block
}

/// # Safety
///
/// As [`super::UpsampleFn`].
#[inline]
#[target_feature(enable = "neon")]
unsafe fn upsample_line_pair<F: Format>(
    top: RowPair<'_>,
    mut bottom: Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
    len: usize,
) {
    let uv_len = len.div_ceil(2);
    // Nine samples are read for each block.
    let num_blocks = (uv_len - 1) >> 3;
    let last_uv = 8 * num_blocks;
    let last_pos = 1 + 16 * num_blocks;

    // The first pixel is done in the regular way.
    let diag = |a: u8, b: u8| ((u32::from(a) + u32::from(b)) >> 1) + 1;
    let near = |a: u8, diag: u32| ((u32::from(a) + diag) >> 1) as u8;
    let u_diag = diag(uv.top_u[0], uv.cur_u[0]);
    let v_diag = diag(uv.top_v[0], uv.cur_v[0]);
    let (u0, v0) = (near(uv.top_u[0], u_diag), near(uv.top_v[0], v_diag));
    F::put(top.y[0], u0, v0, top.dst);
    if let Some(bottom) = &mut bottom {
        let (u0, v0) = (near(uv.cur_u[0], u_diag), near(uv.cur_v[0], v_diag));
        F::put(bottom.y[0], u0, v0, bottom.dst);
    }

    for block in 0..num_blocks {
        let x = 1 + 16 * block;
        // SAFETY: `8 * num_blocks < uv_len`, so each block has nine samples in
        // every chroma row. The last pixel converted is `16 * num_blocks`,
        // which is at most `2 * (uv_len - 1)` and so below `len`: the luma and
        // output rows hold it.
        unsafe {
            let (top_u, cur_u) = upsample_16_pixels(
                uv.top_u.as_ptr().add(8 * block),
                uv.cur_u.as_ptr().add(8 * block),
            );
            let (top_v, cur_v) = upsample_16_pixels(
                uv.top_v.as_ptr().add(8 * block),
                uv.cur_v.as_ptr().add(8 * block),
            );
            convert_16::<F>(
                top.y.as_ptr().add(x),
                top_u,
                top_v,
                top.dst.as_mut_ptr().add(x * F::STEP),
            );
            if let Some(bottom) = &mut bottom {
                convert_16::<F>(
                    bottom.y.as_ptr().add(x),
                    cur_u,
                    cur_v,
                    bottom.dst.as_mut_ptr().add(x * F::STEP),
                );
            }
        }
    }

    // SAFETY: `last_block` gives arrays of nine samples.
    let ((top_u, cur_u), (top_v, cur_v)) = unsafe {
        (
            upsample_16_pixels(
                last_block(&uv.top_u[last_uv..uv_len]).as_ptr(),
                last_block(&uv.cur_u[last_uv..uv_len]).as_ptr(),
            ),
            upsample_16_pixels(
                last_block(&uv.top_v[last_uv..uv_len]).as_ptr(),
                last_block(&uv.cur_v[last_uv..uv_len]).as_ptr(),
            ),
        )
    };
    convert_rest::<F>(top, top_u, top_v, last_pos, len);
    if let Some(bottom) = bottom {
        convert_rest::<F>(bottom, cur_u, cur_v, last_pos, len);
    }
}

/// Converts the pixels from `start` to `len`, at most sixteen.
#[inline]
#[target_feature(enable = "neon")]
fn convert_rest<F: Format>(
    row: RowPair<'_>,
    u: uint8x8x2_t,
    v: uint8x8x2_t,
    start: usize,
    len: usize,
) {
    let (mut us, mut vs) = ([0u8; 16], [0u8; 16]);
    // SAFETY: both arrays have the sixteen bytes stored.
    unsafe {
        vst1q_u8(us.as_mut_ptr(), vcombine_u8(u.0, u.1));
        vst1q_u8(vs.as_mut_ptr(), vcombine_u8(v.0, v.1));
    }
    let y = &row.y[start..len];
    let dst = row.dst[start * F::STEP..len * F::STEP].chunks_exact_mut(F::STEP);
    for ((&y, dst), (&u, &v)) in y.iter().zip(dst).zip(us.iter().zip(&vs)) {
        F::put(y, u, v, dst);
    }
}

#[target_feature(enable = "neon")]
unsafe fn upsample_rgb(
    top: RowPair<'_>,
    bottom: Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
    len: usize,
) {
    // SAFETY: the promise of `UpsampleFn`.
    unsafe { upsample_line_pair::<portable::Rgb>(top, bottom, uv, len) }
}

#[target_feature(enable = "neon")]
unsafe fn upsample_rgba(
    top: RowPair<'_>,
    bottom: Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
    len: usize,
) {
    // SAFETY: the promise of `UpsampleFn`.
    unsafe { upsample_line_pair::<portable::Rgba>(top, bottom, uv, len) }
}

#[target_feature(enable = "neon")]
unsafe fn upsample_bgra(
    top: RowPair<'_>,
    bottom: Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
    len: usize,
) {
    // SAFETY: the promise of `UpsampleFn`.
    unsafe { upsample_line_pair::<portable::Bgra>(top, bottom, uv, len) }
}

/// # Safety
///
/// As [`super::SampleFn`].
#[inline]
#[target_feature(enable = "neon")]
unsafe fn sample_row<F: Format>(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], len: usize) {
    let blocks = len / 16;
    for block in 0..blocks {
        // SAFETY: sixteen pixels and eight chroma samples per block are inside
        // rows of `len` pixels.
        unsafe {
            let u = vld1_u8(u.as_ptr().add(8 * block));
            let v = vld1_u8(v.as_ptr().add(8 * block));
            convert_16::<F>(
                y.as_ptr().add(16 * block),
                vzip_u8(u, u),
                vzip_u8(v, v),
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

#[target_feature(enable = "neon")]
unsafe fn sample_rgb(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], len: usize) {
    // SAFETY: the promise of `SampleFn`.
    unsafe { sample_row::<portable::Rgb>(y, u, v, dst, len) }
}

#[target_feature(enable = "neon")]
unsafe fn sample_rgba(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], len: usize) {
    // SAFETY: the promise of `SampleFn`.
    unsafe { sample_row::<portable::Rgba>(y, u, v, dst, len) }
}

#[target_feature(enable = "neon")]
unsafe fn sample_bgra(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], len: usize) {
    // SAFETY: the promise of `SampleFn`.
    unsafe { sample_row::<portable::Bgra>(y, u, v, dst, len) }
}
