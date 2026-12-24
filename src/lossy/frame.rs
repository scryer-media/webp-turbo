// Ported from libwebp 1.6.0 (4fa2191): src/dec/frame_dec.c
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; one macroblock row of cache, for a
// single thread; no dithering or alpha; the cache of each plane is
// an allocation of its own; the blocks of a macroblock are reconstructed in one
// call, and its vertical edges filtered in one, where there are kernels for it.

//! Frame-reconstruction functions: prediction and transforms, one macroblock at
//! a time, and the loop filter, one row of them at a time.

use crate::dsp::dec::blocks::Residual;
use crate::dsp::dec::{BPS, DecDsp};

use crate::decode::format::Window;
use crate::decode::memory::{filled, zeros};
use crate::error::DecodeError;

use super::common::MAX_SEGMENTS;
use super::io::{RowSink, Rows};
use super::tree::DC_PRED;
use super::vp8::{Coeffs, FilterHeader, FilterType, MbData, SegmentHeader};

// YUV-cache parameters. Constraint is: a macroblock and the samples above and
// to the left of it are next to each other, `BPS` bytes between rows.
//
//  The original samples are:
//     y    0..16 of rows 1 to 16, after a row of samples from above
//     u, v 0..8 of rows 18 to 25, side by side, likewise
const YUV_SIZE: usize = BPS * 17 + BPS * 9;
const Y_OFF: usize = BPS + 8;
const U_OFF: usize = Y_OFF + BPS * 16 + BPS;
const V_OFF: usize = U_OFF + 16;

/// The offset of each 4x4 luma block in the work area.
const SCAN: [usize; 16] = [
    0,
    4,
    8,
    12,
    4 * BPS,
    4 + 4 * BPS,
    8 + 4 * BPS,
    12 + 4 * BPS,
    8 * BPS,
    4 + 8 * BPS,
    8 + 8 * BPS,
    12 + 8 * BPS,
    12 * BPS,
    4 + 12 * BPS,
    8 + 12 * BPS,
    12 + 12 * BPS,
];

/// The bottom row of samples of a macroblock.
#[derive(Clone, Copy)]
struct TopSamples {
    y: [u8; 16],
    u: [u8; 8],
    v: [u8; 8],
}

/// Filter specs.
#[derive(Clone, Copy, Default)]
struct FInfo {
    /// Filter limit in [3..189], or 0 if no filtering.
    limit: u8,
    /// Inner limit in [1..63].
    ilevel: u8,
    /// Do inner filtering?
    inner: bool,
    /// High edge variance threshold in [0..2].
    hev_thresh: u8,
}

/// Rows of a plane: those of the macroblocks in hand, after some of the
/// previous ones.
struct Cache {
    data: Vec<u8>,
    stride: usize,
    /// Where the first sample of the macroblock row is.
    start: usize,
}

impl Cache {
    /// `size` is the width and height of a macroblock in this plane.
    fn new(mb_w: usize, size: usize, rows_before: usize) -> Result<Cache, DecodeError> {
        let stride = size * mb_w;
        Ok(Cache {
            data: zeros((rows_before + size) * stride)?,
            stride,
            start: rows_before * stride,
        })
    }

    /// Copies a block from the work area.
    #[inline]
    fn store<const N: usize>(&mut self, mb_x: usize, yuv_b: &[u8; YUV_SIZE], src: usize) {
        let rows = self.data[self.start + mb_x * N..].chunks_mut(self.stride);
        for (dst, src) in rows.take(N).zip(yuv_b[src..].chunks(BPS)) {
            dst[..N].copy_from_slice(&src[..N]);
        }
    }

    /// The samples from `rows_before` rows before the macroblocks.
    fn rows(&self, rows_before: usize) -> &[u8] {
        &self.data[self.start - rows_before * self.stride..]
    }

    /// Keeps the last `rows` rows for when the next macroblocks are there.
    fn rotate(&mut self, rows: usize) {
        let len = rows * self.stride;
        let end = self.data.len();
        self.data.copy_within(end - len.., self.start - len);
    }
}

/// The macroblocks that a part of the picture takes: `VP8EnterCritical`.
#[derive(Clone, Copy)]
struct Limits {
    /// The first ones to filter.
    first_x: usize,
    first_y: usize,
    /// The first ones not to filter. The rows from there on are not decoded.
    end_x: usize,
    end_y: usize,
}

impl Limits {
    fn new(filter_type: FilterType, window: &Window, mb_w: usize, mb_h: usize) -> Self {
        let extra_pixels = filter_extra_rows(filter_type);
        // For the complex filter, all of the picture before the window counts:
        // the samples it changes depend on those changed before.
        let first = |start: usize| match filter_type {
            FilterType::Complex => 0,
            _ => start.saturating_sub(extra_pixels) >> 4,
        };
        // We need some 'extra' pixels on the right/bottom.
        let end = |end: usize| (end + 15 + extra_pixels) >> 4;
        Self {
            first_x: first(window.left),
            first_y: first(window.top),
            end_x: end(window.right()).min(mb_w),
            end_y: end(window.bottom()).min(mb_h),
        }
    }
}

pub(super) struct FrameBuffers {
    limits: Limits,
    filter_type: FilterType,
    /// Precalculated filtering strengths per segment and i4x4/i16x16 mode.
    fstrengths: [[FInfo; 2]; MAX_SEGMENTS],
    /// Filter strength info of the row.
    f_info: Vec<FInfo>,
    /// Top y/u/v samples.
    yuv_t: Vec<TopSamples>,
    /// Main block for y/u/v.
    yuv_b: [u8; YUV_SIZE],
    cache_y: Cache,
    cache_u: Cache,
    cache_v: Cache,
}

fn check_mode(mb_x: usize, mb_y: usize, mode: u8) -> usize {
    // DC prediction without the top samples, the left ones, or both.
    match (mode, mb_x, mb_y) {
        (DC_PRED, 0, 0) => 6,
        (DC_PRED, 0, _) => 5,
        (DC_PRED, _, 0) => 4,
        _ => usize::from(mode),
    }
}

/// How many extra lines are needed on the MB boundary
/// for caching, given a filtering level.
/// Simple filter:  up to 2 luma samples are read and 1 is written.
/// Complex filter: up to 4 luma samples are read and 3 are written. Same for
///                 U/V, so it's 8 samples total (because of the 2x upsampling).
const fn filter_extra_rows(filter_type: FilterType) -> usize {
    match filter_type {
        FilterType::Off => 0,
        FilterType::Simple => 2,
        FilterType::Complex => 8,
    }
}

/// Precompute the filtering strength for each segment and each i4x4/i16x16
/// mode.
fn precompute_filter_strengths(
    segment_hdr: &SegmentHeader,
    hdr: &FilterHeader,
) -> [[FInfo; 2]; MAX_SEGMENTS] {
    segment_hdr.filter_strength.map(|strength| {
        // First, compute the initial level
        let base_level = if !segment_hdr.use_segment {
            hdr.level
        } else if segment_hdr.absolute_delta {
            strength
        } else {
            strength + hdr.level
        };
        [false, true].map(|i4x4| {
            let mut level = base_level;
            if hdr.use_lf_delta {
                level += hdr.ref_lf_delta[0];
                if i4x4 {
                    level += hdr.mode_lf_delta[0];
                }
            }
            let level = level.clamp(0, 63);
            if level == 0 {
                // no filtering
                return FInfo {
                    inner: i4x4,
                    ..FInfo::default()
                };
            }
            let mut ilevel = level;
            if hdr.sharpness > 0 {
                if hdr.sharpness > 4 {
                    ilevel >>= 2;
                } else {
                    ilevel >>= 1;
                }
                ilevel = ilevel.min(9 - hdr.sharpness);
            }
            let ilevel = ilevel.max(1);
            FInfo {
                ilevel: ilevel as u8,
                limit: (2 * level + ilevel) as u8,
                hev_thresh: if level >= 40 {
                    2
                } else if level >= 15 {
                    1
                } else {
                    0
                },
                inner: i4x4,
            }
        })
    })
}

#[inline]
fn do_transform(dsp: &DecDsp, bits: u32, src: &[i16; 16], dst: &mut [u8], off: usize) {
    match bits >> 30 {
        3 => dsp.transform_one(src, dst, off),
        2 => dsp.transform_ac3(src, dst, off),
        1 => dsp.transform_dc(src, dst, off),
        _ => {}
    }
}

/// What the blocks have in common that `bits` has two bits each for.
#[inline]
fn residual(bits: u32) -> Residual {
    if bits == 0 {
        Residual::Zero
    } else if bits & 0xaaaa_aaaa == 0 {
        Residual::Dc
    } else {
        Residual::Full
    }
}

fn do_uv_transform(dsp: &DecDsp, bits: u32, src: &[i16; 64], dst: &mut [u8], off: usize) {
    // any non-zero coeff at all?
    if bits & 0xff != 0 {
        // any non-zero AC coefficient?
        if bits & 0xaa != 0 {
            dsp.transform_uv(src, dst, off); // note we don't use the AC3 variant for U/V
        } else {
            dsp.transform_dc_uv(src, dst, off);
        }
    }
}

impl FrameBuffers {
    /// Everything allocated here is a few rows of macroblocks.
    pub(super) fn new(
        segment_hdr: &SegmentHeader,
        filter_hdr: &FilterHeader,
        window: &Window,
        mb_w: usize,
        mb_h: usize,
    ) -> Result<FrameBuffers, DecodeError> {
        let filter_type = filter_hdr.filter_type();
        let extra_rows = filter_extra_rows(filter_type);
        // The kernels are given four rows above an edge, even those that use
        // two.
        let y_rows_before = match filter_type {
            FilterType::Off => 0,
            FilterType::Simple | FilterType::Complex => extra_rows.max(4),
        };
        Ok(FrameBuffers {
            limits: Limits::new(filter_type, window, mb_w, mb_h),
            filter_type,
            fstrengths: precompute_filter_strengths(segment_hdr, filter_hdr),
            f_info: filled(FInfo::default(), mb_w)?,
            yuv_t: filled(
                TopSamples {
                    y: [0; 16],
                    u: [0; 8],
                    v: [0; 8],
                },
                mb_w,
            )?,
            yuv_b: [0; YUV_SIZE],
            cache_y: Cache::new(mb_w, 16, y_rows_before)?,
            cache_u: Cache::new(mb_w, 8, extra_rows / 2)?,
            cache_v: Cache::new(mb_w, 8, extra_rows / 2)?,
        })
    }

    /// The first row of macroblocks that is not needed.
    pub(super) const fn end_mb_y(&self) -> usize {
        self.limits.end_y
    }

    /// Notes how to filter a macroblock. `skip` says that it has no
    /// coefficients.
    #[inline]
    pub(super) fn store_filter_info(&mut self, mb_x: usize, block: &MbData, skip: bool) {
        let segment = usize::from(block.segment & 3);
        let mut finfo = self.fstrengths[segment][usize::from(block.is_i4x4)];
        finfo.inner |= !skip;
        self.f_info[mb_x] = finfo;
    }

    /// Has to be called before the first macroblock of a row is reconstructed.
    pub(super) fn start_row(&mut self, mb_y: usize) {
        let yuv_b = &mut self.yuv_b;

        // Initialize left-most block.
        for j in 0..16 {
            yuv_b[Y_OFF + j * BPS - 1] = 129;
        }
        for j in 0..8 {
            yuv_b[U_OFF + j * BPS - 1] = 129;
            yuv_b[V_OFF + j * BPS - 1] = 129;
        }

        // Init top-left sample on left column too.
        if mb_y > 0 {
            yuv_b[Y_OFF - 1 - BPS] = 129;
            yuv_b[U_OFF - 1 - BPS] = 129;
            yuv_b[V_OFF - 1 - BPS] = 129;
        } else {
            // we only need to do this init once at block (0,0).
            // Afterward, it remains valid for the whole topmost row.
            yuv_b[Y_OFF - BPS - 1..][..16 + 4 + 1].fill(127);
            yuv_b[U_OFF - BPS - 1..][..8 + 1].fill(127);
            yuv_b[V_OFF - BPS - 1..][..8 + 1].fill(127);
        }
    }

    /// Reconstructs a macroblock. Those of a row have to come in turn.
    pub(super) fn reconstruct(
        &mut self,
        dsp: &DecDsp,
        mb_x: usize,
        mb_y: usize,
        block: &MbData,
        coeffs: &Coeffs,
    ) {
        let yuv_b = &mut self.yuv_b;

        // Rotate in the left samples from previously decoded block. We move four
        // pixels at a time for alignment reason, and because of in-loop filter.
        if mb_x > 0 {
            for row in 0..17 {
                let src = Y_OFF - BPS + row * BPS + 12;
                yuv_b.copy_within(src..src + 4, src - 16);
            }
            for row in 0..9 {
                for off in [U_OFF, V_OFF] {
                    let src = off - BPS + row * BPS + 4;
                    yuv_b.copy_within(src..src + 4, src - 8);
                }
            }
        }

        // bring top samples into the cache
        if mb_y > 0 {
            let top_yuv = &self.yuv_t[mb_x];
            yuv_b[Y_OFF - BPS..][..16].copy_from_slice(&top_yuv.y);
            yuv_b[U_OFF - BPS..][..8].copy_from_slice(&top_yuv.u);
            yuv_b[V_OFF - BPS..][..8].copy_from_slice(&top_yuv.v);
        }

        // predict and add residuals
        let (y_coeffs, _) = coeffs.y.as_chunks::<16>();
        let mut bits = block.non_zero_y;
        let blocks = dsp.luma_blocks(&coeffs.y, residual(bits));
        if block.is_i4x4 {
            // 4x4
            const TOP_RIGHT: usize = Y_OFF - BPS + 16;
            if mb_y > 0 {
                let top_right = match self.yuv_t.get(mb_x + 1) {
                    Some(next) => [next.y[0], next.y[1], next.y[2], next.y[3]],
                    // on rightmost border
                    None => [self.yuv_t[mb_x].y[15]; 4],
                };
                yuv_b[TOP_RIGHT..][..4].copy_from_slice(&top_right);
            }
            if let Some(blocks) = &blocks {
                blocks.predict_and_add(&block.imodes, yuv_b, Y_OFF);
            } else {
                // replicate the top-right pixels below
                for row in [4, 8, 12] {
                    yuv_b.copy_within(TOP_RIGHT..TOP_RIGHT + 4, TOP_RIGHT + row * BPS);
                }

                // predict and add residuals for all 4x4 blocks in turn.
                for ((&mode, src), scan) in block.imodes.iter().zip(y_coeffs).zip(SCAN) {
                    let dst = Y_OFF + scan;
                    dsp.pred_luma4(usize::from(mode), yuv_b, dst);
                    do_transform(dsp, bits, src, yuv_b, dst);
                    bits <<= 2;
                }
            }
        } else {
            // 16x16
            dsp.pred_luma16(check_mode(mb_x, mb_y, block.imodes[0]), yuv_b, Y_OFF);
            if bits == 0 {
                // nothing to add
            } else if let Some(blocks) = &blocks {
                blocks.add(yuv_b, Y_OFF);
            } else {
                for (src, scan) in y_coeffs.iter().zip(SCAN) {
                    do_transform(dsp, bits, src, yuv_b, Y_OFF + scan);
                    bits <<= 2;
                }
            }
        }

        // Chroma
        let bits_uv = block.non_zero_uv;
        let pred_func = check_mode(mb_x, mb_y, block.uvmode);
        dsp.pred_chroma8(pred_func, yuv_b, U_OFF);
        dsp.pred_chroma8(pred_func, yuv_b, V_OFF);
        if bits_uv == 0 {
            // nothing to add
        } else if let Some(blocks) = dsp.chroma_blocks(&coeffs.uv, residual(bits_uv)) {
            blocks.add(yuv_b, U_OFF);
        } else {
            do_uv_transform(dsp, bits_uv, &coeffs.uv[0], yuv_b, U_OFF);
            do_uv_transform(dsp, bits_uv >> 8, &coeffs.uv[1], yuv_b, V_OFF);
        }

        // stash away top samples for next block
        if mb_y + 1 < self.limits.end_y {
            let top_yuv = &mut self.yuv_t[mb_x];
            top_yuv.y.copy_from_slice(&yuv_b[Y_OFF + 15 * BPS..][..16]);
            top_yuv.u.copy_from_slice(&yuv_b[U_OFF + 7 * BPS..][..8]);
            top_yuv.v.copy_from_slice(&yuv_b[V_OFF + 7 * BPS..][..8]);
        }

        // Transfer reconstructed samples from yuv_b cache to final destination.
        self.cache_y.store::<16>(mb_x, yuv_b, Y_OFF);
        self.cache_u.store::<8>(mb_x, yuv_b, U_OFF);
        self.cache_v.store::<8>(mb_x, yuv_b, V_OFF);
    }

    //--------------------------------------------------------------------------
    // Filtering

    fn do_filter(&mut self, dsp: &DecDsp, mb_x: usize, mb_y: usize) {
        let f_info = self.f_info[mb_x];
        let ilevel = i32::from(f_info.ilevel);
        let limit = i32::from(f_info.limit);
        if limit == 0 {
            return;
        }
        let y_bps = self.cache_y.stride;
        let y_dst = self.cache_y.start + mb_x * 16;
        let y = &mut self.cache_y.data[..];
        if self.filter_type == FilterType::Simple {
            if mb_x > 0 {
                dsp.simple_h_filter16(y, y_dst, y_bps, limit + 4);
            }
            if f_info.inner {
                dsp.simple_h_filter16i(y, y_dst, y_bps, limit);
            }
            if mb_y > 0 {
                dsp.simple_v_filter16(y, y_dst, y_bps, limit + 4);
            }
            if f_info.inner {
                dsp.simple_v_filter16i(y, y_dst, y_bps, limit);
            }
        } else {
            let uv_bps = self.cache_u.stride;
            let uv_dst = self.cache_u.start + mb_x * 8;
            let u = &mut self.cache_u.data[..];
            let v = &mut self.cache_v.data[..];
            let hev_thresh = i32::from(f_info.hev_thresh);
            if mb_x > 0 && f_info.inner {
                dsp.h_filters16(y, y_dst, y_bps, limit, ilevel, hev_thresh);
                dsp.h_filters8(u, v, uv_dst, uv_bps, limit, ilevel, hev_thresh);
            } else if mb_x > 0 {
                dsp.h_filter16(y, y_dst, y_bps, limit + 4, ilevel, hev_thresh);
                dsp.h_filter8(u, v, uv_dst, uv_bps, limit + 4, ilevel, hev_thresh);
            } else if f_info.inner {
                dsp.h_filter16i(y, y_dst, y_bps, limit, ilevel, hev_thresh);
                dsp.h_filter8i(u, v, uv_dst, uv_bps, limit, ilevel, hev_thresh);
            }
            if mb_y > 0 {
                dsp.v_filter16(y, y_dst, y_bps, limit + 4, ilevel, hev_thresh);
                dsp.v_filter8(u, v, uv_dst, uv_bps, limit + 4, ilevel, hev_thresh);
            }
            if f_info.inner {
                dsp.v_filter16i(y, y_dst, y_bps, limit, ilevel, hev_thresh);
                dsp.v_filter8i(u, v, uv_dst, uv_bps, limit, ilevel, hev_thresh);
            }
        }
    }

    /// This function is called after a row of macroblocks is finished decoding.
    /// It also takes into account the following restriction: in case of in-loop
    /// filtering, we must hold off sending some of the bottom pixels as they
    /// are yet unfiltered. They will be when the next macroblock row is
    /// decoded. Meanwhile, we must preserve them by rotating them in the cache
    /// area. This doesn't hold for the very bottom row of the picture of
    /// course.
    pub(super) fn finish_row(
        &mut self,
        dsp: &DecDsp,
        mb_y: usize,
        sink: &mut dyn RowSink,
    ) -> Result<(), DecodeError> {
        let extra_y_rows = filter_extra_rows(self.filter_type);
        let is_last_row = mb_y + 1 >= self.limits.end_y;

        if self.filter_type != FilterType::Off && mb_y >= self.limits.first_y {
            for mb_x in self.limits.first_x..self.limits.end_x {
                self.do_filter(dsp, mb_x, mb_y);
            }
        }

        // The rows held back last time come first.
        let rows_before = if mb_y == 0 { 0 } else { extra_y_rows };
        let held_back = if is_last_row { 0 } else { extra_y_rows };
        sink.put(&Rows {
            top: mb_y * 16 - rows_before,
            height: rows_before + 16 - held_back,
            y: self.cache_y.rows(rows_before),
            u: self.cache_u.rows(rows_before / 2),
            v: self.cache_v.rows(rows_before / 2),
            y_stride: self.cache_y.stride,
            uv_stride: self.cache_u.stride,
        })?;

        // rotate top samples if needed
        if !is_last_row && extra_y_rows > 0 {
            self.cache_y.rotate(extra_y_rows);
            self.cache_u.rotate(extra_y_rows / 2);
            self.cache_v.rotate(extra_y_rows / 2);
        }
        Ok(())
    }
}
