// Ported from libwebp 1.6.0 (4fa2191): src/dec/io_dec.c, src/dsp/yuv.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the output is RGB, RGBA or
// the planes of a `Frame`; no cropping or scaling.

//! Where the decoded rows go: into the caller's pixels, or into planes.

use crate::decoder::UpsamplingMethod;
use crate::dsp::dec::yuv::{ChromaRows, PixelFormat, RowPair, YuvDsp};

/// Finished rows of samples. The strides are multiples of the width of a
/// macroblock, and `top` is even.
pub(super) struct Rows<'a> {
    /// The first row's position in the picture.
    pub(super) top: usize,
    /// How many rows of luma there are. The last ones can be below the bottom
    /// of the picture.
    pub(super) height: usize,
    pub(super) y: &'a [u8],
    pub(super) u: &'a [u8],
    pub(super) v: &'a [u8],
    pub(super) y_stride: usize,
    pub(super) uv_stride: usize,
}

impl<'a> Rows<'a> {
    /// The luma of the row at `y` in the picture.
    fn luma(&self, y: usize) -> &'a [u8] {
        &self.y[(y - self.top) * self.y_stride..][..self.y_stride]
    }

    /// The chroma of the row at `y` in the picture and of its neighbour.
    fn chroma(&self, y: usize) -> (&'a [u8], &'a [u8]) {
        let start = (y - self.top) / 2 * self.uv_stride;
        (
            &self.u[start..][..self.uv_stride],
            &self.v[start..][..self.uv_stride],
        )
    }
}

/// Takes the rows of a picture, from top to bottom.
pub(super) trait RowSink {
    fn put(&mut self, rows: &Rows<'_>);
}

/// The samples a call leaves for the next one.
struct Unfinished {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

/// Writes interleaved pixels.
pub(super) struct PixelSink<'a> {
    dsp: &'static YuvDsp,
    format: PixelFormat,
    method: UpsamplingMethod,
    width: usize,
    height: usize,
    stride: usize,
    dst: &'a mut [u8],
    tmp: Unfinished,
}

impl<'a> PixelSink<'a> {
    /// `dst` holds `width * height` pixels; neither is zero.
    ///
    /// # Panics
    ///
    /// When rows are put, if `dst` is shorter.
    pub(super) fn new(
        width: usize,
        height: usize,
        format: PixelFormat,
        method: UpsamplingMethod,
        dst: &'a mut [u8],
    ) -> PixelSink<'a> {
        PixelSink {
            dsp: YuvDsp::get(),
            format,
            method,
            width,
            height,
            stride: width * format.bytes(),
            dst,
            tmp: Unfinished {
                y: vec![0; width],
                u: vec![0; width.div_ceil(2)],
                v: vec![0; width.div_ceil(2)],
            },
        }
    }

    /// Point-sampling U/V sampler.
    fn emit_sampled(&mut self, rows: &Rows<'_>, y_end: usize) {
        for y in rows.top..y_end {
            let (u, v) = rows.chroma(y);
            let dst = &mut self.dst[y * self.stride..][..self.stride];
            self.dsp
                .sample_row(self.format, rows.luma(y), u, v, dst, self.width);
        }
    }

    /// Fancy upsampling.
    fn emit_fancy(&mut self, rows: &Rows<'_>, y_end: usize) {
        let (dsp, format, width, stride) = (self.dsp, self.format, self.width, self.stride);
        let mut y = rows.top;
        let (mut cur_u, mut cur_v) = rows.chroma(y);
        if y == 0 {
            // First line is special cased. We mirror the u/v samples at boundary.
            let top = RowPair {
                y: rows.luma(0),
                dst: &mut self.dst[..stride],
            };
            let uv = ChromaRows {
                top_u: cur_u,
                top_v: cur_v,
                cur_u,
                cur_v,
            };
            dsp.upsample_line_pair(format, top, None, uv, width);
        } else {
            // We can finish the left-over line from previous call.
            let (above, below) = self.dst[(y - 1) * stride..].split_at_mut(stride);
            let top = RowPair {
                y: &self.tmp.y,
                dst: above,
            };
            let bottom = RowPair {
                y: rows.luma(y),
                dst: &mut below[..stride],
            };
            let uv = ChromaRows {
                top_u: &self.tmp.u,
                top_v: &self.tmp.v,
                cur_u,
                cur_v,
            };
            dsp.upsample_line_pair(format, top, Some(bottom), uv, width);
        }
        // Loop over each output pairs of row.
        while y + 2 < y_end {
            y += 2;
            let (top_u, top_v) = (cur_u, cur_v);
            (cur_u, cur_v) = rows.chroma(y);
            let (above, below) = self.dst[(y - 1) * stride..].split_at_mut(stride);
            let top = RowPair {
                y: rows.luma(y - 1),
                dst: above,
            };
            let bottom = RowPair {
                y: rows.luma(y),
                dst: &mut below[..stride],
            };
            let uv = ChromaRows {
                top_u,
                top_v,
                cur_u,
                cur_v,
            };
            dsp.upsample_line_pair(format, top, Some(bottom), uv, width);
        }
        // move to last row
        if y_end < self.height {
            // Save the unfinished samples for next call (as we're not done yet).
            let half = width.div_ceil(2);
            self.tmp.y.copy_from_slice(&rows.luma(y_end - 1)[..width]);
            self.tmp.u.copy_from_slice(&cur_u[..half]);
            self.tmp.v.copy_from_slice(&cur_v[..half]);
        } else if y_end.is_multiple_of(2) {
            // Process the very last row of even-sized picture
            let top = RowPair {
                y: rows.luma(y_end - 1),
                dst: &mut self.dst[(y_end - 1) * stride..][..stride],
            };
            let uv = ChromaRows {
                top_u: cur_u,
                top_v: cur_v,
                cur_u,
                cur_v,
            };
            dsp.upsample_line_pair(format, top, None, uv, width);
        }
    }
}

impl RowSink for PixelSink<'_> {
    fn put(&mut self, rows: &Rows<'_>) {
        // make sure we don't overflow on last row.
        let y_end = (rows.top + rows.height).min(self.height);
        if rows.top >= y_end {
            return;
        }
        match self.method {
            UpsamplingMethod::Bilinear => self.emit_fancy(rows, y_end),
            UpsamplingMethod::Simple => self.emit_sampled(rows, y_end),
        }
    }
}

/// Collects whole planes, up to the last row and column of macroblocks.
#[derive(Default)]
pub(super) struct PlaneSink {
    pub(super) y: Vec<u8>,
    pub(super) u: Vec<u8>,
    pub(super) v: Vec<u8>,
}

impl RowSink for PlaneSink {
    fn put(&mut self, rows: &Rows<'_>) {
        let y_size = rows.height * rows.y_stride;
        let uv_size = rows.height / 2 * rows.uv_stride;
        self.y.extend_from_slice(&rows.y[..y_size]);
        self.u.extend_from_slice(&rows.u[..uv_size]);
        self.v.extend_from_slice(&rows.v[..uv_size]);
    }
}
