// Ported from libwebp 1.6.0 (4fa2191): src/dsp/dec.c, src/dsp/dsp.h
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the global function pointers
// are a table built once; the kernels are reached through bounds-checking
// functions; coefficients the vector transforms cannot hold go to the portable
// one; the blocks of a macroblock can be reconstructed in one call.

//! Kernels of the lossy decoder: inverse transforms, intra predictors, loop
//! filters, and the YUV to RGB upsamplers.

use std::sync::OnceLock;

use crate::dsp::cpu::{self, CpuFeatures};

pub(crate) mod blocks;
mod portable;
pub(crate) mod scalar;
pub(crate) mod yuv;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse2;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse41;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

#[cfg(test)]
mod tests;

/// Bytes between rows of the macroblock work area the transforms and
/// predictors run in.
pub(crate) const BPS: usize = 32;

/// The longest stride a loop filter is given. The row cache of the widest
/// image is 16384 bytes wide.
const MAX_STRIDE: usize = 1 << 16;

/// The largest coefficient, either way, that the 16-bit transforms take.
///
/// A pass gives at most `3 + (20091 + 35468) / 65536`, about 3.85, times its
/// largest input. From 2200 that is 8466 after the first pass and 32580 after
/// the second, rounding included, so nothing passes 16 bits on the way. A block
/// of pixels gives coefficients up to about 2040, and quantisation can round
/// them up a little.
const MAX_COEFF_16: u16 = 2200;

/// Whether the 16-bit transforms are exact for these coefficients. Only a
/// damaged stream, or one made for it, has others.
#[inline(always)]
fn fits_16_bit_transform(coeffs: &[i16]) -> bool {
    let largest = coeffs.iter().fold(0, |m: u16, c| m.max(c.unsigned_abs()));
    largest <= MAX_COEFF_16
}

/// Adds the inverse transform of a 4x4 block to the prediction at the offset.
///
/// The vector kernels for `transform_one` and `transform_two` work in 16 bits
/// and equal the portable ones for coefficients within [`MAX_COEFF_16`] only.
/// Every other kernel does for all coefficients.
///
/// # Safety
///
/// The CPU has the instructions the kernel was compiled for, and three rows of
/// [`BPS`] bytes and four more bytes follow the offset.
type TransformFn = unsafe fn(&[i16; 16], &mut [u8], usize);

/// As [`TransformFn`], for two blocks side by side.
///
/// # Safety
///
/// As for [`TransformFn`], with eight bytes after the three rows.
type TransformTwoFn = unsafe fn(&[i16; 32], &mut [u8], usize);

/// The inverse Walsh-Hadamard transform, writing every sixteenth coefficient.
///
/// # Safety
///
/// The CPU has the instructions the kernel was compiled for.
type TransformWhtFn = unsafe fn(&[i16; 16], &mut [i16; 256]);

/// Predicts the block at the offset from the row above it and the column to
/// its left.
///
/// # Safety
///
/// The CPU has the instructions the kernel was compiled for. A row of [`BPS`]
/// bytes and one more byte precede the offset. For a block of `n` rows,
/// `n - 1` rows and `max(n, 8)` more bytes follow it.
type PredictFn = unsafe fn(&mut [u8], usize);

/// Filters across the edge that starts at the offset: the simple filter, with
/// a stride and a threshold.
///
/// # Safety
///
/// The CPU has the instructions the kernel was compiled for. A filter of the
/// top edge has four rows of sixteen bytes on each side of the offset. A
/// filter of the left edge has four bytes before the offset and sixteen rows
/// of sixteen bytes from it. A filter of the inner edges has sixteen rows of
/// sixteen bytes from the offset. A row's bytes need only be inside the
/// buffer; those the filter does not change keep their values.
type SimpleFilterFn = unsafe fn(&mut [u8], usize, usize, i32);

/// Filters a luma edge with the complex filter, given a stride, the edge
/// limit, the interior limit and the high edge variance threshold.
///
/// # Safety
///
/// As for [`SimpleFilterFn`].
type LumaFilterFn = unsafe fn(&mut [u8], usize, usize, i32, i32, i32);

/// Filters the same edge in both chroma planes.
///
/// # Safety
///
/// The CPU has the instructions the kernel was compiled for. Eight rows of
/// eight bytes start at the offset in each plane. Four rows precede it for a
/// filter of the top edge, and four bytes for one of the left edge.
type ChromaFilterFn = unsafe fn(&mut [u8], &mut [u8], usize, usize, i32, i32, i32);

/// The kernels for one CPU. The order of the predictors is that of libwebp's
/// mode numbers.
#[derive(Clone, Copy)]
pub(crate) struct DecDsp {
    transform_one: TransformFn,
    transform_two: TransformTwoFn,
    transform_ac3: TransformFn,
    transform_dc: TransformFn,
    transform_wht: TransformWhtFn,

    /// DC, TM, VE, HE, RD, VR, LD, VL, HD, HU.
    pred_luma4: [PredictFn; 10],
    /// DC, TM, VE, HE, then DC with no top, no left and neither.
    pred_luma16: [PredictFn; 7],
    /// As `pred_luma16`.
    pred_chroma8: [PredictFn; 7],

    v_filter16: LumaFilterFn,
    h_filter16: LumaFilterFn,
    v_filter16i: LumaFilterFn,
    h_filter16i: LumaFilterFn,
    v_filter8: ChromaFilterFn,
    h_filter8: ChromaFilterFn,
    v_filter8i: ChromaFilterFn,
    h_filter8i: ChromaFilterFn,
    simple_v_filter16: SimpleFilterFn,
    simple_h_filter16: SimpleFilterFn,
    simple_v_filter16i: SimpleFilterFn,
    simple_h_filter16i: SimpleFilterFn,

    /// `h_filter16` and `h_filter16i` in one, where there is such a kernel.
    h_filters16: Option<LumaFilterFn>,
    /// `h_filter8` and `h_filter8i` in one, likewise.
    h_filters8: Option<ChromaFilterFn>,

    /// The kernels for whole macroblocks, where there are any.
    blocks: Option<blocks::Kernels>,

    /// Whether scalar code can use BMI1, BMI2 and LZCNT.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    bmi2: bool,
}

/// Panics unless `before` bytes precede `off` and `after` follow it.
#[inline(always)]
fn check_span(buf: &[u8], off: usize, before: usize, after: usize) {
    assert!(off >= before && off <= buf.len() && buf.len() - off >= after);
}

/// Panics unless the pixels an edge filter touches are inside `buf`: `before`
/// bytes ahead of `off`, and `rows` rows of `width` pixels from it.
#[inline(always)]
fn check_edge(buf: &[u8], off: usize, stride: usize, before: usize, rows: usize, width: usize) {
    assert!(stride <= MAX_STRIDE);
    check_span(buf, off, before, (rows - 1) * stride + width);
}

macro_rules! luma_filters {
    ($($(#[$doc:meta])* $name:ident, $before:expr, $rows:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Panics
        ///
        /// If the pixels the filter reads are not all inside `buf`.
        #[inline]
        pub(crate) fn $name(
            &self,
            buf: &mut [u8],
            off: usize,
            stride: usize,
            thresh: i32,
            ithresh: i32,
            hev_thresh: i32,
        ) {
            check_edge(buf, off, stride, $before(stride), $rows, 16);
            // SAFETY: the table was built for this CPU's features, and the
            // check above covers the rows and columns the filter touches.
            unsafe { (self.$name)(buf, off, stride, thresh, ithresh, hev_thresh) }
        }
    )*};
}

macro_rules! chroma_filters {
    ($($(#[$doc:meta])* $name:ident, $before:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Panics
        ///
        /// If the pixels the filter reads are not all inside `u` and `v`.
        #[allow(clippy::too_many_arguments)]
        #[inline]
        pub(crate) fn $name(
            &self,
            u: &mut [u8],
            v: &mut [u8],
            off: usize,
            stride: usize,
            thresh: i32,
            ithresh: i32,
            hev_thresh: i32,
        ) {
            check_edge(u, off, stride, $before(stride), 8, 8);
            check_edge(v, off, stride, $before(stride), 8, 8);
            // SAFETY: the table was built for this CPU's features, and the
            // checks above cover the rows and columns the filter touches.
            unsafe { (self.$name)(u, v, off, stride, thresh, ithresh, hev_thresh) }
        }
    )*};
}

macro_rules! simple_filters {
    ($($(#[$doc:meta])* $name:ident, $before:expr, $rows:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Panics
        ///
        /// If the pixels the filter reads are not all inside `buf`.
        #[inline]
        pub(crate) fn $name(&self, buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
            check_edge(buf, off, stride, $before(stride), $rows, 16);
            // SAFETY: the table was built for this CPU's features, and the
            // check above covers the rows and columns the filter touches.
            unsafe { (self.$name)(buf, off, stride, thresh) }
        }
    )*};
}

/// Bytes a filter reads ahead of a horizontal edge.
#[inline(always)]
const fn four_rows(stride: usize) -> usize {
    4 * stride
}

/// Bytes a filter reads ahead of a vertical edge.
#[inline(always)]
const fn four_columns(_stride: usize) -> usize {
    4
}

/// Bytes a filter of inner edges reads ahead of the block.
#[inline(always)]
const fn nothing(_stride: usize) -> usize {
    0
}

impl DecDsp {
    /// The kernels to use in this process.
    pub(crate) fn get() -> &'static DecDsp {
        static DSP: OnceLock<DecDsp> = OnceLock::new();
        DSP.get_or_init(|| DecDsp::for_features(cpu::features()))
    }

    /// The portable kernels, with the loop filters made for `vectors` or those
    /// made for targets without.
    pub(in crate::dsp) fn portable(vectors: bool) -> DecDsp {
        let mut dsp = DecDsp {
            transform_one: portable::transform_one,
            transform_two: portable::transform_two,
            transform_ac3: portable::transform_ac3,
            transform_dc: portable::transform_dc,
            transform_wht: portable::transform_wht,
            pred_luma4: [
                portable::dc4,
                portable::tm4,
                portable::ve4,
                portable::he4,
                portable::rd4,
                portable::vr4,
                portable::ld4,
                portable::vl4,
                portable::hd4,
                portable::hu4,
            ],
            pred_luma16: [
                portable::dc16,
                portable::tm16,
                portable::ve16,
                portable::he16,
                portable::dc16_no_top,
                portable::dc16_no_left,
                portable::dc16_no_top_left,
            ],
            pred_chroma8: [
                portable::dc8uv,
                portable::tm8uv,
                portable::ve8uv,
                portable::he8uv,
                portable::dc8uv_no_top,
                portable::dc8uv_no_left,
                portable::dc8uv_no_top_left,
            ],
            v_filter16: portable::v_filter16,
            h_filter16: portable::h_filter16,
            v_filter16i: portable::v_filter16i,
            h_filter16i: portable::h_filter16i,
            v_filter8: portable::v_filter8,
            h_filter8: portable::h_filter8,
            v_filter8i: portable::v_filter8i,
            h_filter8i: portable::h_filter8i,
            simple_v_filter16: portable::simple_v_filter16,
            simple_h_filter16: portable::simple_h_filter16,
            simple_v_filter16i: portable::simple_v_filter16i,
            simple_h_filter16i: portable::simple_h_filter16i,
            h_filters16: None,
            h_filters8: None,
            blocks: None,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            bmi2: false,
        };
        if vectors {
            portable::filters::init(&mut dsp);
        }
        dsp
    }

    /// The fastest kernels for a CPU with `features`, which the running CPU
    /// must have.
    fn for_features(features: CpuFeatures) -> DecDsp {
        #[allow(unused_mut)]
        let mut dsp = DecDsp::portable(cpu::VECTORS);
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if features.neon {
            neon::init(&mut dsp);
            dsp.blocks = Some(blocks::neon::KERNELS);
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if features.sse2 {
                sse2::init(&mut dsp);
            }
            if features.sse41 {
                sse41::init(&mut dsp);
                dsp.blocks = Some(blocks::sse41::KERNELS);
            }
            if features.avx2 {
                avx2::init(&mut dsp);
                dsp.blocks = Some(blocks::sse41::KERNELS_AVX2);
                // They came with AVX2, but are extensions of their own.
                dsp.bmi2 = scalar::has_bmi2();
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if features.simd128 {
            sse2::init(&mut dsp);
            sse41::init(&mut dsp);
            wasm::init(&mut dsp);
            dsp.blocks = Some(blocks::wasm::KERNELS);
        }
        let _ = features;
        dsp
    }

    /// Adds the inverse transform of `coeffs` to the 4x4 block at `off`. As
    /// libwebp's C code does, for any coefficients.
    ///
    /// # Panics
    ///
    /// If three rows and four bytes do not follow `off`. The other transforms
    /// panic likewise.
    #[inline]
    pub(crate) fn transform_one(&self, coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
        check_span(dst, off, 0, 3 * BPS + 4);
        if !fits_16_bit_transform(coeffs) {
            return portable::transform_one(coeffs, dst, off);
        }
        // SAFETY: the table was built for this CPU's features, and the check
        // above is the space the kernel asks for.
        unsafe { (self.transform_one)(coeffs, dst, off) }
    }

    /// As [`DecDsp::transform_one`], for a block with only coefficients 0, 1
    /// and 4 non-zero.
    #[inline]
    pub(crate) fn transform_ac3(&self, coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
        check_span(dst, off, 0, 3 * BPS + 4);
        // SAFETY: as in `transform_one`.
        unsafe { (self.transform_ac3)(coeffs, dst, off) }
    }

    /// As [`DecDsp::transform_one`], for a block with only the first
    /// coefficient non-zero.
    #[inline]
    pub(crate) fn transform_dc(&self, coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
        check_span(dst, off, 0, 3 * BPS + 4);
        // SAFETY: as in `transform_one`.
        unsafe { (self.transform_dc)(coeffs, dst, off) }
    }

    /// Adds the inverse transforms of the four blocks of an 8x8 chroma plane.
    #[inline]
    pub(crate) fn transform_uv(&self, coeffs: &[i16; 64], dst: &mut [u8], off: usize) {
        check_span(dst, off, 0, 7 * BPS + 8);
        let (pairs, _) = coeffs.as_chunks::<32>();
        if !fits_16_bit_transform(coeffs) {
            portable::transform_two(&pairs[0], dst, off);
            return portable::transform_two(&pairs[1], dst, off + 4 * BPS);
        }
        // SAFETY: the table was built for this CPU's features, and the check
        // above leaves three rows and eight bytes after both offsets.
        unsafe {
            (self.transform_two)(&pairs[0], dst, off);
            (self.transform_two)(&pairs[1], dst, off + 4 * BPS);
        }
    }

    /// As [`DecDsp::transform_uv`], when only the first coefficient of each
    /// block can be non-zero.
    #[inline]
    pub(crate) fn transform_dc_uv(&self, coeffs: &[i16; 64], dst: &mut [u8], off: usize) {
        let (blocks, _) = coeffs.as_chunks::<16>();
        for (block, delta) in blocks.iter().zip([0, 4, 4 * BPS, 4 * BPS + 4]) {
            if block[0] != 0 {
                self.transform_dc(block, dst, off + delta);
            }
        }
    }

    /// Spreads the second-order luma block over the first coefficients of the
    /// sixteen luma blocks.
    #[inline]
    pub(crate) fn transform_wht(&self, coeffs: &[i16; 16], out: &mut [i16; 256]) {
        // SAFETY: the table was built for this CPU's features.
        unsafe { (self.transform_wht)(coeffs, out) }
    }

    /// Predicts the 4x4 luma block at `off`.
    ///
    /// # Panics
    ///
    /// If `mode` is not below 10, or the row above, the column to the left or
    /// the block is outside `buf`. The other predictors panic likewise.
    #[inline]
    pub(crate) fn pred_luma4(&self, mode: usize, buf: &mut [u8], off: usize) {
        check_span(buf, off, BPS + 1, 3 * BPS + 8);
        // SAFETY: the table was built for this CPU's features, and the check
        // above is the space the kernel asks for.
        unsafe { self.pred_luma4[mode](buf, off) }
    }

    /// Predicts the 16x16 luma block at `off`. `mode` is below 7.
    #[inline]
    pub(crate) fn pred_luma16(&self, mode: usize, buf: &mut [u8], off: usize) {
        check_span(buf, off, BPS + 1, 15 * BPS + 16);
        // SAFETY: as in `pred_luma4`.
        unsafe { self.pred_luma16[mode](buf, off) }
    }

    /// Predicts the 8x8 chroma block at `off`. `mode` is below 7.
    #[inline]
    pub(crate) fn pred_chroma8(&self, mode: usize, buf: &mut [u8], off: usize) {
        check_span(buf, off, BPS + 1, 7 * BPS + 8);
        // SAFETY: as in `pred_luma4`.
        unsafe { self.pred_chroma8[mode](buf, off) }
    }

    luma_filters! {
        /// Filters the top edge of a luma macroblock.
        v_filter16, four_rows, 4;
        /// Filters the left edge of a luma macroblock.
        h_filter16, four_columns, 16;
        /// Filters the three horizontal edges inside a luma macroblock.
        v_filter16i, nothing, 16;
        /// Filters the three vertical edges inside a luma macroblock.
        h_filter16i, nothing, 16;
    }

    chroma_filters! {
        /// Filters the top edge of both chroma blocks.
        v_filter8, four_rows;
        /// Filters the left edge of both chroma blocks.
        h_filter8, four_columns;
        /// Filters the horizontal edge inside both chroma blocks.
        v_filter8i, nothing;
        /// Filters the vertical edge inside both chroma blocks.
        h_filter8i, nothing;
    }

    /// Filters the left edge of a luma macroblock, with a limit that is higher by
    /// four, and then the vertical edges inside it.
    ///
    /// # Panics
    ///
    /// As [`DecDsp::h_filter16`].
    #[inline]
    pub(crate) fn h_filters16(
        &self,
        buf: &mut [u8],
        off: usize,
        stride: usize,
        thresh: i32,
        ithresh: i32,
        hev_thresh: i32,
    ) {
        if let Some(kernel) = self.h_filters16 {
            check_edge(buf, off, stride, 4, 16, 16);
            // SAFETY: the table was built for this CPU's features, and the check
            // above covers the rows and columns of both filters.
            unsafe { kernel(buf, off, stride, thresh, ithresh, hev_thresh) }
        } else {
            self.h_filter16(buf, off, stride, thresh + 4, ithresh, hev_thresh);
            self.h_filter16i(buf, off, stride, thresh, ithresh, hev_thresh);
        }
    }

    /// As [`DecDsp::h_filters16`], for both chroma blocks.
    ///
    /// # Panics
    ///
    /// As [`DecDsp::h_filter8`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn h_filters8(
        &self,
        u: &mut [u8],
        v: &mut [u8],
        off: usize,
        stride: usize,
        thresh: i32,
        ithresh: i32,
        hev_thresh: i32,
    ) {
        if let Some(kernel) = self.h_filters8 {
            check_edge(u, off, stride, 4, 8, 8);
            check_edge(v, off, stride, 4, 8, 8);
            // SAFETY: as in `h_filters16`, for both planes.
            unsafe { kernel(u, v, off, stride, thresh, ithresh, hev_thresh) }
        } else {
            self.h_filter8(u, v, off, stride, thresh + 4, ithresh, hev_thresh);
            self.h_filter8i(u, v, off, stride, thresh, ithresh, hev_thresh);
        }
    }

    simple_filters! {
        /// Filters the top edge of a luma macroblock with the simple filter.
        simple_v_filter16, four_rows, 4;
        /// Filters the left edge of a luma macroblock with the simple filter.
        simple_h_filter16, four_columns, 16;
        /// Filters the three horizontal edges inside a luma macroblock with
        /// the simple filter.
        simple_v_filter16i, nothing, 16;
        /// Filters the three vertical edges inside a luma macroblock with the
        /// simple filter.
        simple_h_filter16i, nothing, 16;
    }
}
