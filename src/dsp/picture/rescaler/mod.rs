// Ported from libwebp 1.6.0 (4fa2191): src/utils/rescaler_utils.c,
// src/utils/rescaler_utils.h, src/dsp/rescaler.c
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the rescaler owns its work
// rows, and output goes to a slice given with each call.

//! Rescaling of 8-bit samples, one row at a time: area averaging where a
//! direction shrinks and bilinear interpolation where it grows.

use std::{mem, sync::OnceLock};

use crate::dsp::cpu::{self, CpuFeatures};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
mod portable;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse2;

/// Fixed-point precision of the scaling factors.
const RFIX: u32 = 32;
const ONE: u64 = 1 << RFIX;
const ROUNDER: u64 = ONE >> 1;

/// `x / y` in fixed point, modulo one.
fn frac(x: u64, y: u64) -> u32 {
    ((x << RFIX) / y) as u32
}

/// A rescaling in progress.
pub(crate) struct Rescaler {
    /// Whether the width grows.
    x_expand: bool,
    /// Whether the height grows.
    y_expand: bool,
    /// Samples from one pixel to the next.
    num_channels: usize,
    fx_scale: u32,
    fy_scale: u32,
    fxy_scale: u32,
    /// Vertical accumulator: a row is ready when it is not positive.
    y_accum: i32,
    y_add: i32,
    y_sub: i32,
    x_add: i32,
    x_sub: i32,
    src_width: usize,
    dst_width: usize,
    dst_height: usize,
    /// Rows taken so far.
    src_y: usize,
    /// Rows produced so far.
    dst_y: usize,
    /// The rows being accumulated, `dst_width * num_channels` values each.
    irow: Vec<u32>,
    frow: Vec<u32>,
}

/// The rescaling kernels for one instruction set.
struct RescalerKernels {
    /// Scales one row of input horizontally into `frow`.
    import_row_expand: fn(&mut Rescaler, src: &[u8]),
    import_row_shrink: fn(&mut Rescaler, src: &[u8]),
    /// Produces one row of output from `irow` and `frow`.
    export_row_expand: fn(&mut Rescaler, dst: &mut [u8]),
    export_row_shrink: fn(&mut Rescaler, dst: &mut [u8]),
}

/// The kernels for the running CPU.
fn kernels() -> &'static RescalerKernels {
    static KERNELS: OnceLock<&'static RescalerKernels> = OnceLock::new();
    KERNELS.get_or_init(|| select(cpu::features()))
}

fn select(features: CpuFeatures) -> &'static RescalerKernels {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if features.neon {
        return &neon::KERNELS;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if features.avx512 {
            return &avx512::KERNELS;
        }
        if features.avx2 {
            return &avx2::KERNELS;
        }
        if features.sse2 {
            return &sse2::KERNELS;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if features.simd128 {
        return &sse2::KERNELS;
    }
    let _ = features;
    &portable::KERNELS
}

impl Rescaler {
    /// A rescaler for an image of `num_channels` (1 or 4) interleaved
    /// channels. `None` if a dimension is zero or too large, or if the work
    /// rows cannot be allocated.
    pub(crate) fn new(
        (src_width, src_height): (usize, usize),
        (dst_width, dst_height): (usize, usize),
        num_channels: usize,
    ) -> Option<Rescaler> {
        debug_assert!(num_channels == 1 || num_channels == 4);
        if src_width == 0 || src_height == 0 || dst_width == 0 || dst_height == 0 {
            return None;
        }
        let x_expand = src_width < dst_width;
        let y_expand = src_height < dst_height;
        let (x_add, x_sub) = (
            i32::try_from(src_width).ok()?,
            i32::try_from(dst_width).ok()?,
        );
        let (y_add, y_sub) = (
            i32::try_from(src_height).ok()?,
            i32::try_from(dst_height).ok()?,
        );
        // Growing directions interpolate between pixel centres.
        let (x_add, x_sub) = if x_expand {
            (x_sub - 1, x_add - 1)
        } else {
            (x_add, x_sub)
        };
        let (y_add, y_sub) = if y_expand {
            (y_add - 1, y_sub - 1)
        } else {
            (y_add, y_sub)
        };
        let fx_scale = if x_expand { 0 } else { frac(1, x_sub as u64) };
        let (fy_scale, fxy_scale) = if y_expand {
            (frac(1, x_add as u64), 0)
        } else {
            // This is at most one. One itself cannot be represented, and zero
            // stands for it: it means that no scaling is left to do.
            let ratio = (dst_height as u64 * ONE) / (x_add as u64 * y_add as u64);
            let fxy_scale = u32::try_from(ratio).unwrap_or(0);
            (frac(1, y_sub as u64), fxy_scale)
        };

        let row_len = dst_width.checked_mul(num_channels)?;
        let row = || {
            let mut row = Vec::new();
            row.try_reserve_exact(row_len).ok()?;
            row.resize(row_len, 0);
            Some(row)
        };
        Some(Rescaler {
            x_expand,
            y_expand,
            num_channels,
            fx_scale,
            fy_scale,
            fxy_scale,
            y_accum: if y_expand { y_sub } else { y_add },
            y_add,
            y_sub,
            x_add,
            x_sub,
            src_width,
            dst_width,
            dst_height,
            src_y: 0,
            dst_y: 0,
            irow: row()?,
            frow: row()?,
        })
    }

    /// Whether every row of output has been produced.
    pub(crate) fn output_done(&self) -> bool {
        self.dst_y >= self.dst_height
    }

    /// Whether a row of output is ready for [`Rescaler::export`].
    pub(crate) fn has_pending_output(&self) -> bool {
        !self.output_done() && self.y_accum <= 0
    }

    /// How many more rows of input the next row of output needs, at most
    /// `max_num_lines`.
    pub(crate) fn needed_lines(&self, max_num_lines: usize) -> usize {
        let num_lines = (self.y_accum + self.y_sub - 1) / self.y_sub;
        max_num_lines.min(num_lines.max(0) as usize)
    }

    /// Takes rows from `src` until `num_lines` are used or a row of output is
    /// ready. Returns how many were used.
    pub(crate) fn import(&mut self, num_lines: usize, src: &[u8], src_stride: usize) -> usize {
        self.import_with(kernels(), num_lines, src, src_stride)
    }

    fn import_with(
        &mut self,
        kernels: &RescalerKernels,
        num_lines: usize,
        src: &[u8],
        src_stride: usize,
    ) -> usize {
        let row_len = self.src_width * self.num_channels;
        let mut total_imported = 0;
        while total_imported < num_lines && !self.has_pending_output() {
            let src = &src[total_imported * src_stride..][..row_len];
            if self.y_expand {
                mem::swap(&mut self.irow, &mut self.frow);
            }
            if self.x_expand {
                (kernels.import_row_expand)(self, src);
            } else {
                (kernels.import_row_shrink)(self, src);
            }
            if !self.y_expand {
                // Accumulate the contribution of the new row.
                for (irow, &frow) in self.irow.iter_mut().zip(&self.frow) {
                    *irow = irow.wrapping_add(frow);
                }
            }
            self.src_y += 1;
            total_imported += 1;
            self.y_accum -= self.y_sub;
        }
        total_imported
    }

    /// Writes every row that is ready to its place in `dst`, which holds the
    /// whole output. Returns how many there were.
    pub(crate) fn export(&mut self, dst: &mut [u8], dst_stride: usize) -> usize {
        self.export_with(kernels(), dst, dst_stride)
    }

    fn export_with(
        &mut self,
        kernels: &RescalerKernels,
        dst: &mut [u8],
        dst_stride: usize,
    ) -> usize {
        let row_len = self.dst_width * self.num_channels;
        let mut total_exported = 0;
        while self.has_pending_output() {
            let dst = &mut dst[self.dst_y * dst_stride..][..row_len];
            if self.y_expand {
                (kernels.export_row_expand)(self, dst);
            } else if self.fxy_scale != 0 {
                (kernels.export_row_shrink)(self, dst);
            } else {
                // One column of source pixels and no change of height.
                for (dst, irow) in dst.iter_mut().zip(&mut self.irow) {
                    *dst = *irow as u8;
                    *irow = 0;
                }
            }
            self.y_accum += self.y_add;
            self.dst_y += 1;
            total_exported += 1;
        }
        total_exported
    }
}

/// Fills in a dimension given as zero so that the image keeps its proportions.
/// `None` if the result has no pixels or is too large.
pub(crate) fn scaled_dimensions(
    (src_width, src_height): (usize, usize),
    (mut width, mut height): (usize, usize),
) -> Option<(usize, usize)> {
    const MAX_SIZE: u64 = i32::MAX as u64 / 2;
    let scale = |src: usize, dst_other: usize, src_other: usize| -> Option<usize> {
        let product = (src as u64).checked_mul(dst_other as u64)?;
        let scaled = product.checked_add(src_other as u64 - 1)? / src_other as u64;
        usize::try_from(scaled).ok()
    };
    if width == 0 && src_height > 0 {
        width = scale(src_width, height, src_height)?;
    }
    if height == 0 && src_width > 0 {
        height = scale(src_height, width, src_width)?;
    }
    let valid = |size: usize| size > 0 && size as u64 <= MAX_SIZE;
    (valid(width) && valid(height)).then_some((width, height))
}

#[cfg(test)]
mod tests {
    #[cfg(not(target_family = "wasm"))]
    use libwebp_oracle::picture as oracle;
    #[cfg(target_family = "wasm")]
    mod oracle;

    use super::*;
    use crate::dsp::picture::test_util::{Random, WIDTHS};

    /// Every table the CPU can run, the portable one included.
    fn tables() -> [&'static RescalerKernels; 4] {
        let features = cpu::features();
        [
            &portable::KERNELS,
            select(CpuFeatures {
                avx2: false,
                avx512: false,
                ..features
            }),
            select(CpuFeatures {
                avx512: false,
                ..features
            }),
            select(features),
        ]
    }

    fn rescale(
        kernels: &RescalerKernels,
        src: &[u8],
        (src_width, src_height): (usize, usize),
        (dst_width, dst_height): (usize, usize),
        num_channels: usize,
    ) -> Vec<u8> {
        let mut rescaler = Rescaler::new(
            (src_width, src_height),
            (dst_width, dst_height),
            num_channels,
        )
        .unwrap();
        let src_stride = src_width * num_channels;
        let dst_stride = dst_width * num_channels;
        let mut dst = vec![0; dst_stride * dst_height];
        let mut y = 0;
        while y < src_height {
            y += rescaler.import_with(kernels, src_height - y, &src[y * src_stride..], src_stride);
            rescaler.export_with(kernels, &mut dst, dst_stride);
        }
        assert!(rescaler.output_done());
        dst
    }

    #[test]
    fn rescaling_matches_libwebp() {
        const SIZES: &[(usize, usize)] = &[
            (1, 1),
            (1, 7),
            (2, 1),
            (3, 5),
            (8, 8),
            (9, 4),
            (17, 13),
            (31, 2),
            (64, 33),
            (130, 9),
            // Wide enough that each output sample is the sum of a long run, of
            // up to 1000, which some kernels treat apart.
            (1000, 3),
        ];
        let mut random = Random::new(1);
        for num_channels in [1, 4] {
            for &src_size in SIZES {
                let src = random.bytes(src_size.0 * src_size.1 * num_channels);
                for &dst_size in SIZES {
                    let expected = oracle::rescale(&src, src_size, dst_size, num_channels);
                    for table in tables() {
                        let out = rescale(table, &src, src_size, dst_size, num_channels);
                        assert!(
                            out == expected,
                            "{src_size:?} to {dst_size:?}, {num_channels} channels"
                        );
                    }
                }
            }
        }
    }

    /// Each sample is the sum of a few others, whose number changes along the
    /// row. The last ones end with the row.
    #[test]
    fn rows_shrink_by_small_ratios_as_in_the_reference() {
        let mut random = Random::new(3);
        for &width in WIDTHS {
            for ratio in 1..=9 {
                let src_width = ratio * width + random.below(width as u32) as usize;
                let src = random.bytes(src_width);
                let import = |table: &RescalerKernels| {
                    let mut wrk = Rescaler::new((src_width, 2), (width, 2), 1).unwrap();
                    (table.import_row_shrink)(&mut wrk, &src);
                    wrk.frow
                };
                let expected = import(&portable::KERNELS);
                for table in tables() {
                    assert_eq!(import(table), expected, "{src_width} to {width}");
                }
            }
        }
    }

    /// The AVX2 and AVX-512 kernels promise the portable result for any values in the work
    /// rows and any scale, not only those that a rescaling leads to.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn wide_exports_take_any_values() {
        let features = cpu::features();
        if !features.avx2 {
            return;
        }
        let avx2 = select(CpuFeatures {
            avx512: false,
            ..features
        });
        let mut random = Random::new(2);
        for &width in WIDTHS {
            // One height grows and the other shrinks.
            for heights in [(5, 9), (9, 5)] {
                for y_accum in [0, -1, -3] {
                    let mut wrk = Rescaler::new((width, heights.0), (width, heights.1), 1).unwrap();
                    wrk.y_accum = y_accum;
                    wrk.fy_scale = random.next() as u32;
                    wrk.fxy_scale = random.next() as u32;
                    // Often small enough that the result is not clipped.
                    let shift = random.below(32);
                    for v in wrk.irow.iter_mut().chain(&mut wrk.frow) {
                        *v = random.next() as u32 >> shift;
                    }
                    let run = |table: &RescalerKernels, wrk: &mut Rescaler| {
                        let mut dst = vec![0; width];
                        if wrk.y_expand {
                            (table.export_row_expand)(wrk, &mut dst);
                        } else {
                            (table.export_row_shrink)(wrk, &mut dst);
                        }
                        (dst, wrk.irow.clone())
                    };
                    let (irow, frow) = (wrk.irow.clone(), wrk.frow.clone());
                    let expected = run(&portable::KERNELS, &mut wrk);
                    for table in [avx2, select(features)] {
                        (wrk.irow, wrk.frow) = (irow.clone(), frow.clone());
                        let out = run(table, &mut wrk);
                        assert_eq!(out, expected, "width {width}, {heights:?}, {y_accum}");
                    }
                }
            }
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_missing_dimension_keeps_the_proportions() {
        for src in [(1, 1), (640, 480), (3, 1000), (16383, 1)] {
            for dst in [(0, 0), (100, 0), (0, 77), (5, 9), (0, 1 << 30)] {
                assert_eq!(
                    scaled_dimensions(src, dst),
                    oracle::scaled_dimensions(src, dst),
                    "{src:?} to {dst:?}"
                );
            }
        }
    }

    /// Results known without libwebp: a size that does not change keeps every
    /// sample, and a flat image stays flat.
    #[test]
    fn the_portable_kernels_keep_what_they_should() {
        let table = &portable::KERNELS;
        let mut random = Random::new(2);
        for num_channels in [1, 4] {
            let src = random.bytes(7 * 5 * num_channels);
            assert_eq!(rescale(table, &src, (7, 5), (7, 5), num_channels), src);
            let flat = vec![100; 7 * 5 * num_channels];
            for size in [(3, 2), (3, 9), (12, 2), (12, 9), (1, 1)] {
                let out = rescale(table, &flat, (7, 5), size, num_channels);
                assert!(out.iter().all(|&p| p.abs_diff(100) <= 1), "{size:?}");
            }
        }
    }
}
