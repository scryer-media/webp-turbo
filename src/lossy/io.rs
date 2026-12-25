// Ported from libwebp 1.6.0 (4fa2191): src/dec/io_dec.c, src/dsp/yuv.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the output is packed pixels, all
// of them or a few rows at a time, or the rows as they are; no scaling; what takes the rows
// can fail.

//! Where the decoded rows go: into pixels, or on as they are.

use crate::decode::Upsampling;
use crate::decode::format::{Band, Output, TakeBand, Window};
use crate::decode::memory::zeros;
use crate::dsp::dec::yuv::{ChromaRows, PixelFormat, RowPair, YuvDsp};
use crate::error::DecodeError;

/// Finished rows of samples. The strides are multiples of the width of a
/// macroblock, and `top` is even.
pub(crate) struct Rows<'a> {
    /// The first row's position in the picture.
    pub(crate) top: usize,
    /// How many rows of luma there are. The last ones can be below the bottom
    /// of the picture.
    pub(crate) height: usize,
    pub(crate) y: &'a [u8],
    pub(crate) u: &'a [u8],
    pub(crate) v: &'a [u8],
    pub(crate) y_stride: usize,
    pub(crate) uv_stride: usize,
}

impl<'a> Rows<'a> {
    /// The luma from the row at `y` in the picture on.
    fn luma(&self, y: usize) -> &'a [u8] {
        &self.y[(y - self.top) * self.y_stride..]
    }

    /// The chroma from the row at `y` in the picture and its neighbour on.
    fn chroma(&self, y: usize) -> (&'a [u8], &'a [u8]) {
        let start = (y - self.top) / 2 * self.uv_stride;
        (&self.u[start..], &self.v[start..])
    }

    /// The rows that are in a window, as rows of a picture that is just that.
    /// Its first row and column are even. `None` if there are none.
    fn cropped(&self, window: &Window) -> Option<Rows<'a>> {
        let (above, height) = window.clip_rows(self.top, self.height);
        if height == 0 {
            return None;
        }
        let first = self.top + above;
        let uv_left = window.left / 2;
        let (u, v) = self.chroma(first);
        Some(Rows {
            top: first - window.top,
            height,
            y: &self.luma(first)[window.left..],
            u: &u[uv_left..],
            v: &v[uv_left..],
            ..*self
        })
    }
}

/// Takes the rows of a picture, from top to bottom.
pub(super) trait RowSink {
    /// An error ends the decoding, and is what comes out of it.
    fn put(&mut self, rows: &Rows<'_>) -> Result<(), DecodeError>;
}

/// The samples a call leaves for the next one.
struct Unfinished {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

/// Writes interleaved pixels, of the part of the picture that is in a window.
///
/// The colours between two samples are worked out from the window alone: those
/// past its borders do not count, as in the original.
pub(super) struct PixelWriter {
    dsp: &'static YuvDsp,
    format: PixelFormat,
    upsampling: Upsampling,
    window: Window,
    width: usize,
    height: usize,
    /// The bytes in a row, and from one to the next.
    row_len: usize,
    stride: usize,
    tmp: Unfinished,
    /// How many rows are written.
    num_final: usize,
}

/// The most rows that are finished by one call: those of a row of macroblocks, 8 that the
/// loop filter held back, and one that waited for its neighbour's colours.
pub(crate) const MAX_ROWS: usize = 16 + 8 + 1;

/// A [`PixelWriter`] with the pixels it writes: those of its window.
///
/// Panics when rows are put, if there are not enough.
pub(super) struct PixelSink<'a> {
    pub(super) writer: &'a mut PixelWriter,
    pub(super) dst: &'a mut [u8],
}

impl PixelWriter {
    /// The first row and column of the output are even.
    pub(super) fn new(output: &Output, upsampling: Upsampling) -> Result<Self, DecodeError> {
        let window = output.window;
        let Window { width, height, .. } = window;
        Ok(PixelWriter {
            dsp: YuvDsp::get(),
            format: output.layout.format,
            upsampling,
            window,
            width,
            height,
            row_len: output.row_len(),
            stride: output.stride,
            tmp: Unfinished {
                y: zeros(width)?,
                u: zeros(width.div_ceil(2))?,
                v: zeros(width.div_ceil(2))?,
            },
            num_final: 0,
        })
    }

    /// How many rows of the window have their colors.
    pub(super) const fn num_final(&self) -> usize {
        self.num_final
    }

    /// Point-sampling U/V sampler.
    fn emit_sampled(&mut self, rows: &Rows<'_>, dst: &mut [u8], first_row: usize) {
        let y_end = rows.top + rows.height;
        for y in rows.top..y_end {
            let (u, v) = rows.chroma(y);
            let dst = &mut dst[(y - first_row) * self.stride..][..self.row_len];
            self.dsp
                .sample_row(self.format, rows.luma(y), u, v, dst, self.width);
        }
        self.num_final = y_end;
    }

    /// Fancy upsampling.
    fn emit_fancy(&mut self, rows: &Rows<'_>, dst: &mut [u8], first_row: usize) {
        let y_end = rows.top + rows.height;
        let (dsp, format, width) = (self.dsp, self.format, self.width);
        let (row_len, stride) = (self.row_len, self.stride);
        let mut y = rows.top;
        let (mut cur_u, mut cur_v) = rows.chroma(y);
        if y == 0 {
            // First line is special cased. We mirror the u/v samples at boundary.
            let top = RowPair {
                y: rows.luma(0),
                dst: &mut dst[..row_len],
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
            let (above, below) = dst[(y - 1 - first_row) * stride..].split_at_mut(stride);
            let top = RowPair {
                y: &self.tmp.y,
                dst: &mut above[..row_len],
            };
            let bottom = RowPair {
                y: rows.luma(y),
                dst: &mut below[..row_len],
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
            let (above, below) = dst[(y - 1 - first_row) * stride..].split_at_mut(stride);
            let top = RowPair {
                y: rows.luma(y - 1),
                dst: &mut above[..row_len],
            };
            let bottom = RowPair {
                y: rows.luma(y),
                dst: &mut below[..row_len],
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
        self.num_final = y_end;
        if y_end < self.height {
            self.num_final = y_end - 1;
            // Save the unfinished samples for next call (as we're not done yet).
            let half = width.div_ceil(2);
            self.tmp.y.copy_from_slice(&rows.luma(y_end - 1)[..width]);
            self.tmp.u.copy_from_slice(&cur_u[..half]);
            self.tmp.v.copy_from_slice(&cur_v[..half]);
        } else if y_end.is_multiple_of(2) {
            // Process the very last row of even-sized picture
            let top = RowPair {
                y: rows.luma(y_end - 1),
                dst: &mut dst[(y_end - 1 - first_row) * stride..][..row_len],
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

impl PixelWriter {
    /// Writes the pixels that `rows` finish. `band` has room for them, and starts with
    /// the first that is not finished yet or before.
    fn write(&mut self, rows: &Rows<'_>, band: Band<'_>) {
        // This leaves out what is below the last row, too.
        let Some(rows) = rows.cropped(&self.window) else {
            return;
        };
        let Band { first_row, pixels } = band;
        match self.upsampling {
            Upsampling::Fancy => self.emit_fancy(&rows, pixels, first_row),
            Upsampling::Nearest => self.emit_sampled(&rows, pixels, first_row),
        }
    }
}

impl RowSink for PixelSink<'_> {
    fn put(&mut self, rows: &Rows<'_>) -> Result<(), DecodeError> {
        self.writer.write(rows, Band::whole(self.dst));
        Ok(())
    }
}

/// A [`PixelWriter`] whose pixels are passed on, a few rows at a time.
///
/// `room` has the length of [`MAX_ROWS`] rows of the output, or of all if there are fewer.
pub(super) struct BandSink<'a, 'b> {
    pub(super) writer: &'a mut PixelWriter,
    pub(super) room: &'a mut [u8],
    pub(super) take: &'a mut TakeBand<'b>,
}

impl RowSink for BandSink<'_, '_> {
    fn put(&mut self, rows: &Rows<'_>) -> Result<(), DecodeError> {
        let first_row = self.writer.num_final;
        let pixels = &mut *self.room;
        self.writer.write(rows, Band { first_row, pixels });
        let num_rows = self.writer.num_final - first_row;
        let Some(others) = num_rows.checked_sub(1) else {
            return Ok(());
        };
        let len = others * self.writer.stride + self.writer.row_len;
        (self.take)(Band {
            first_row,
            pixels: &mut self.room[..len],
        })
    }
}

/// Passes the rows on as they are.
pub(super) struct SampleSink<'a>(
    pub(super) &'a mut dyn FnMut(&Rows<'_>) -> Result<(), DecodeError>,
);

impl RowSink for SampleSink<'_> {
    fn put(&mut self, rows: &Rows<'_>) -> Result<(), DecodeError> {
        (self.0)(rows)
    }
}

/// Collects whole planes, up to the last row and column of macroblocks.
#[cfg(all(test, not(target_family = "wasm")))]
#[derive(Default)]
pub(super) struct PlaneSink {
    pub(super) y: Vec<u8>,
    pub(super) u: Vec<u8>,
    pub(super) v: Vec<u8>,
}

#[cfg(all(test, not(target_family = "wasm")))]
impl RowSink for PlaneSink {
    fn put(&mut self, rows: &Rows<'_>) -> Result<(), DecodeError> {
        let y_size = rows.height * rows.y_stride;
        let uv_size = rows.height / 2 * rows.uv_stride;
        self.y.extend_from_slice(&rows.y[..y_size]);
        self.u.extend_from_slice(&rows.u[..uv_size]);
        self.v.extend_from_slice(&rows.v[..uv_size]);
        Ok(())
    }
}
