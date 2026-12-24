// Ported from libwebp 1.6.0 (4fa2191): src/dsp/yuv.h, src/dsp/yuv.c,
// src/dsp/upsampling.c
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the output formats are RGB,
// RGBA and BGRA only; the kernels are reached through bounds-checking functions.

//! Turning rows of YUV 4:2:0 pixels into RGB, RGBA or BGRA.
//!
//! The fancy upsampler interpolates chroma between two rows and two columns;
//! the sampler repeats it. Both follow libwebp bit for bit:
//!
//! ```text
//!  R = (19077 . y             + 26149 . v - 14234) >> 6
//!  G = (19077 . y -  6419 . u - 13320 . v +  8708) >> 6
//!  B = (19077 . y + 33050 . u             - 17685) >> 6
//! ```
//!
//! where `a . b` is `((a << 8) * b) >> 16`.

use std::sync::OnceLock;

use crate::dsp::cpu::{self, CpuFeatures};

mod portable;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512;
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

#[cfg(test)]
mod tests;

/// Fixed-point precision for YUV->RGB.
const YUV_FIX2: i32 = 6;

/// How the pixels written are laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PixelFormat {
    /// Red, green, blue.
    Rgb,
    /// Red, green, blue and an alpha of 255.
    Rgba,
    /// Blue, green, red and an alpha of 255: `0xAARRGGBB` in little-endian
    /// order.
    Bgra,
}

impl PixelFormat {
    /// Bytes per pixel.
    pub(crate) const fn bytes(self) -> usize {
        match self {
            PixelFormat::Rgb => 3,
            PixelFormat::Rgba | PixelFormat::Bgra => 4,
        }
    }
}

/// Two rows of chroma: the one above the pixels being made and the one below.
#[derive(Clone, Copy)]
pub(crate) struct ChromaRows<'a> {
    pub(crate) top_u: &'a [u8],
    pub(crate) top_v: &'a [u8],
    pub(crate) cur_u: &'a [u8],
    pub(crate) cur_v: &'a [u8],
}

/// A row of luma and the row of pixels it becomes.
pub(crate) struct RowPair<'a> {
    pub(crate) y: &'a [u8],
    pub(crate) dst: &'a mut [u8],
}

/// Makes a row of `len` pixels, or two of them, from two rows of chroma.
///
/// # Safety
///
/// The CPU has the instructions the kernel was compiled for. With
/// `half = len.div_ceil(2)`, `len` is at least 1, every luma row has `len`
/// bytes, every chroma row has `half` and every output row has `len` pixels.
type UpsampleFn = unsafe fn(RowPair<'_>, Option<RowPair<'_>>, ChromaRows<'_>, usize);

/// Makes a row of `len` pixels from one row of chroma. Luma, U, V, output and
/// `len`.
///
/// # Safety
///
/// As for [`UpsampleFn`].
type SampleFn = unsafe fn(&[u8], &[u8], &[u8], &mut [u8], usize);

/// The kernels for one CPU.
#[derive(Clone, Copy)]
pub(crate) struct YuvDsp {
    upsample_rgb: UpsampleFn,
    upsample_rgba: UpsampleFn,
    upsample_bgra: UpsampleFn,
    sample_rgb: SampleFn,
    sample_rgba: SampleFn,
    sample_bgra: SampleFn,
}

impl YuvDsp {
    /// The kernels to use in this process.
    pub(crate) fn get() -> &'static YuvDsp {
        static DSP: OnceLock<YuvDsp> = OnceLock::new();
        DSP.get_or_init(|| YuvDsp::for_features(cpu::features()))
    }

    /// The fastest kernels for a CPU with `features`, which the running CPU
    /// must have.
    fn for_features(features: CpuFeatures) -> YuvDsp {
        #[allow(unused_mut)]
        let mut dsp = YuvDsp {
            upsample_rgb: portable::upsample_line_pair::<portable::Rgb>,
            upsample_rgba: portable::upsample_line_pair::<portable::Rgba>,
            upsample_bgra: portable::upsample_line_pair::<portable::Bgra>,
            sample_rgb: portable::sample_row::<portable::Rgb>,
            sample_rgba: portable::sample_row::<portable::Rgba>,
            sample_bgra: portable::sample_row::<portable::Bgra>,
        };
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if features.neon {
            neon::init(&mut dsp);
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if features.sse2 {
                sse2::init(&mut dsp);
            }
            if features.sse41 {
                sse41::init(&mut dsp);
            }
            if features.avx2 {
                avx2::init(&mut dsp);
            }
            if features.avx512 {
                avx512::init(&mut dsp);
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if features.simd128 {
            sse2::init(&mut dsp);
            sse41::init(&mut dsp);
        }
        let _ = features;
        dsp
    }

    /// Makes the row `top`, and the row `bottom` when there is one, from the
    /// chroma rows around them, interpolating chroma.
    ///
    /// # Panics
    ///
    /// If `len` is zero or a slice is shorter than `len` pixels.
    #[inline]
    pub(crate) fn upsample_line_pair(
        &self,
        format: PixelFormat,
        top: RowPair<'_>,
        bottom: Option<RowPair<'_>>,
        uv: ChromaRows<'_>,
        len: usize,
    ) {
        let half = len.div_ceil(2);
        // `len` is bounded by a slice first, so the products cannot overflow.
        assert!(len > 0 && top.y.len() >= len);
        assert!(top.dst.len() / format.bytes() >= len);
        if let Some(bottom) = &bottom {
            assert!(bottom.y.len() >= len && bottom.dst.len() / format.bytes() >= len);
        }
        assert!(uv.top_u.len() >= half && uv.top_v.len() >= half);
        assert!(uv.cur_u.len() >= half && uv.cur_v.len() >= half);
        let kernel = match format {
            PixelFormat::Rgb => self.upsample_rgb,
            PixelFormat::Rgba => self.upsample_rgba,
            PixelFormat::Bgra => self.upsample_bgra,
        };
        // SAFETY: the table was built for this CPU's features, and the
        // asserts above are the lengths the kernel asks for.
        unsafe { kernel(top, bottom, uv, len) }
    }

    /// Makes a row of `len` pixels, repeating each chroma sample twice.
    ///
    /// # Panics
    ///
    /// If a slice is shorter than `len` pixels.
    #[inline]
    pub(crate) fn sample_row(
        &self,
        format: PixelFormat,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        dst: &mut [u8],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let half = len.div_ceil(2);
        assert!(y.len() >= len && u.len() >= half && v.len() >= half);
        assert!(dst.len() / format.bytes() >= len);
        let kernel = match format {
            PixelFormat::Rgb => self.sample_rgb,
            PixelFormat::Rgba => self.sample_rgba,
            PixelFormat::Bgra => self.sample_bgra,
        };
        // SAFETY: the table was built for this CPU's features, and the
        // asserts above are the lengths the kernel asks for.
        unsafe { kernel(y, u, v, dst, len) }
    }
}
