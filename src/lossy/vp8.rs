// Ported from libwebp 1.6.0 (4fa2191): src/dec/vp8_dec.c, src/dec/vp8i_dec.h
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the header is parsed
// before the decoder is made; only keyframes are decoded, on one thread;
// a colour space other than 0 is refused; a macroblock is reconstructed as soon
// as its coefficients are read, instead of a row at a time; the parsing is
// compiled twice, for `DecDsp::run_scalar`; incremental decoding goes on after
// the last macroblock, before the reader comes to the last bytes there are, and
// does not try a macroblock again at every byte.

//! The main loop: frame header, residuals and the walk over macroblocks.

use std::ops::Range;

use crate::decode::format::Window;
use crate::decode::memory::{Budget, filled};
#[cfg(test)]
use crate::decode::work;
use crate::dsp::dec::DecDsp;
use crate::dsp::dec::scalar::ScalarWork;
use crate::error::{DecodeError, Malformed, Unsupported, Vp8Error};
use crate::lossless::ChunkData;

use super::bit_reader::{BitReader, ReaderState};
use super::common::{MAX_SEGMENTS, ZIGZAG};
use super::frame::FrameBuffers;
use super::io::RowSink;
use super::quant::{QuantMatrix, parse_quant};
use super::tree::{
    B_DC_PRED, BandProbas, IntraContext, ParseIntraModeRow, Proba, TokenProbas, parse_proba,
};

/// The most token partitions a frame can have.
const MAX_NUM_PARTITIONS: usize = 8;

/// Segment features (Section 9.3).
pub(super) struct SegmentHeader {
    pub(super) use_segment: bool,
    /// Whether to update the segment map or not.
    update_map: bool,
    /// Absolute or delta values for quantizer and filter.
    pub(super) absolute_delta: bool,
    /// Quantization changes.
    pub(super) quantizer: [i32; MAX_SEGMENTS],
    /// Filter strength for segments.
    pub(super) filter_strength: [i32; MAX_SEGMENTS],
    /// The probabilities of the segment numbers.
    probas: [u8; 3],
}

/// Filter parameters (Section 9.4).
#[derive(Default)]
pub(super) struct FilterHeader {
    /// Whether the simple filter is used instead of the complex one.
    pub(super) simple: bool,
    /// [0..63]
    pub(super) level: i32,
    /// [0..7]
    pub(super) sharpness: i32,
    pub(super) use_lf_delta: bool,
    pub(super) ref_lf_delta: [i32; 4],
    pub(super) mode_lf_delta: [i32; 4],
}

/// Which loop filter a frame uses.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FilterType {
    Off,
    Simple,
    Complex,
}

impl FilterHeader {
    pub(super) const fn filter_type(&self) -> FilterType {
        if self.level == 0 {
            FilterType::Off
        } else if self.simple {
            FilterType::Simple
        } else {
            FilterType::Complex
        }
    }
}

/// What the headers say of the macroblocks.
pub(super) struct Params {
    pub(super) width: u16,
    pub(super) height: u16,
    segment_hdr: SegmentHeader,
    filter_hdr: FilterHeader,
    dqm: [QuantMatrix; MAX_SEGMENTS],
    proba: Proba,
}

/// Everything that precedes the macroblocks, and where to read these.
pub(super) struct Headers<'a> {
    pub(super) params: Params,
    pub(super) br: BitReader<'a>,
    parts: Partitions,
}

/// Where the token partitions are in the data.
struct Partitions {
    ranges: [Range<usize>; MAX_NUM_PARTITIONS],
    num_minus_one: usize,
}

impl Partitions {
    /// The one with the coefficients of a row of macroblocks.
    const fn of_row(&self, mb_y: usize) -> usize {
        mb_y & self.num_minus_one
    }

    /// Whether data of this length has all of them, and the last one is not
    /// empty.
    fn are_in(&self, len: usize) -> bool {
        self.ranges[self.num_minus_one].start < len
    }
}

/// The data is shorter than it says.
fn too_short() -> DecodeError {
    Vp8Error::TooShort.into()
}

// Paragraph 9.3
fn parse_segment_header(br: &mut BitReader<'_>) -> SegmentHeader {
    let mut hdr = SegmentHeader {
        use_segment: br.get(),
        update_map: false,
        absolute_delta: true,
        quantizer: [0; MAX_SEGMENTS],
        filter_strength: [0; MAX_SEGMENTS],
        probas: [255; 3],
    };
    if hdr.use_segment {
        hdr.update_map = br.get();
        if br.get() {
            // update data
            hdr.absolute_delta = br.get();
            for quantizer in &mut hdr.quantizer {
                *quantizer = br.get_optional_signed_value(7);
            }
            for strength in &mut hdr.filter_strength {
                *strength = br.get_optional_signed_value(6);
            }
        }
        if hdr.update_map {
            for proba in &mut hdr.probas {
                *proba = if br.get() { br.get_proba() } else { 255 };
            }
        }
    }
    hdr
}

// Paragraph 9.4
fn parse_filter_header(br: &mut BitReader<'_>) -> FilterHeader {
    let mut hdr = FilterHeader {
        simple: br.get(),
        level: br.get_value(6),
        sharpness: br.get_value(3),
        use_lf_delta: br.get(),
        ..FilterHeader::default()
    };
    if hdr.use_lf_delta && br.get() {
        // update lf-delta?
        for delta in &mut hdr.ref_lf_delta {
            *delta = br.get_optional_signed_value(6);
        }
        for delta in &mut hdr.mode_lf_delta {
            *delta = br.get_optional_signed_value(6);
        }
    }
    hdr
}

/// Finds the token partitions (Section 9.5) in what follows the first one, which
/// ends at `start` of data of `len` bytes.
fn parse_partitions(
    br: &mut BitReader<'_>,
    data: &[u8],
    start: usize,
    len: usize,
) -> Result<Partitions, DecodeError> {
    let num_minus_one = (1_usize << br.get_value(2)) - 1;
    let sizes = data
        .get(start..start + 3 * num_minus_one)
        .ok_or_else(too_short)?;
    let mut ranges = [const { 0..0 }; MAX_NUM_PARTITIONS];
    let mut start = start + sizes.len();
    for (range, sz) in ranges.iter_mut().zip(sizes.chunks_exact(3)) {
        let psize = usize::from(sz[0]) | (usize::from(sz[1]) << 8) | (usize::from(sz[2]) << 16);
        *range = start..start + psize;
        start += psize;
    }
    ranges[num_minus_one] = start..len.max(start);
    let parts = Partitions {
        ranges,
        num_minus_one,
    };
    if !parts.are_in(len) {
        return Err(too_short());
    }
    Ok(parts)
}

/// Reads what is in front of the first partition. Gives the width, the height
/// and where the partition is.
pub(super) fn get_size(data: &[u8]) -> Result<(u16, u16, Range<usize>), DecodeError> {
    // Paragraph 9.1
    let (tag, buf) = data.split_first_chunk::<3>().ok_or_else(too_short)?;
    let bits = u32::from_le_bytes([tag[0], tag[1], tag[2], 0]);
    if bits & 1 != 0 {
        return Err(Unsupported::InterFrame.into());
    }
    let profile = ((bits >> 1) & 7) as u8;
    if profile > 3 {
        return Err(Vp8Error::Profile.into());
    }
    if (bits >> 4) & 1 == 0 {
        return Err(Unsupported::HiddenFrame.into());
    }
    let partition_length = (bits >> 5) as usize;

    // Paragraph 9.2
    let (signature, buf) = buf.split_first_chunk::<3>().ok_or_else(too_short)?;
    if *signature != [0x9d, 0x01, 0x2a] {
        return Err(Vp8Error::Signature.into());
    }
    let (size, buf) = buf.split_first_chunk::<4>().ok_or_else(too_short)?;
    let width = u16::from_le_bytes([size[0], size[1]]) & 0x3fff;
    let height = u16::from_le_bytes([size[2], size[3]]) & 0x3fff;
    if width == 0 || height == 0 {
        return Err(Malformed::ZeroSize.into());
    }

    let start = data.len() - buf.len();
    Ok((width, height, start..start + partition_length))
}

/// Parses the header of a frame of `len` bytes, of which `data` has the first.
///
/// Fails as if the frame was cut off if `data` ends before the first partition,
/// or the sizes of the others.
pub(super) fn get_headers(data: &[u8], len: usize) -> Result<Headers<'_>, DecodeError> {
    let (width, height, first) = get_size(data)?;
    let first_end = first.end;

    // Check if we have all the partition #0 available, and initialize br
    // to read this partition (and this partition only).
    let mut br = BitReader::new(data.get(first).ok_or_else(too_short)?);

    let colorspace = br.get();
    // The clamping type: values are always clamped.
    let _ = br.get();
    if colorspace {
        return Err(Vp8Error::ColorSpace.into());
    }
    let segment_hdr = parse_segment_header(&mut br);
    if br.eof() {
        return Err(Vp8Error::Header.into());
    }
    // Filter specs
    let filter_hdr = parse_filter_header(&mut br);
    if br.eof() {
        return Err(Vp8Error::Header.into());
    }
    let parts = parse_partitions(&mut br, data, first_end, len)?;

    // quantizer change
    let dqm = parse_quant(&mut br, &segment_hdr);

    br.get(); // ignore the value of 'update_proba'

    let proba = parse_proba(&mut br);
    if br.eof() {
        return Err(Vp8Error::Header.into());
    }

    Ok(Headers {
        params: Params {
            width,
            height,
            segment_hdr,
            filter_hdr,
            dqm,
            proba,
        },
        br,
        parts,
    })
}

/// What the entropy decoder remembers of a macroblock.
#[derive(Clone, Copy, Default)]
struct Mb {
    /// Non-zero AC/DC coeffs (4bit for luma + 4bit for chroma).
    nz: u8,
    /// Non-zero DC coeff (1bit).
    nz_dc: u8,
}

/// The dequantized coefficients of a macroblock.
pub(super) struct Coeffs {
    /// Sixteen blocks of sixteen luma coefficients.
    pub(super) y: [i16; 256],
    /// Four blocks of sixteen coefficients, for U and for V.
    pub(super) uv: [[i16; 64]; 2],
}

/// How a macroblock is predicted, and what coefficients it has.
#[derive(Clone)]
pub(super) struct MbData {
    /// True if intra4x4.
    pub(super) is_i4x4: bool,
    /// One 16x16 mode (#0) or sixteen 4x4 modes.
    pub(super) imodes: [u8; 16],
    /// Chroma prediction mode.
    pub(super) uvmode: u8,
    /// Bit-wise info about the content of each sub-4x4 blocks (in decoding
    /// order). Each of the 4x4 blocks for y/u/v is associated with a 2b code
    /// according to:
    ///   code=0 -> no coefficient
    ///   code=1 -> only DC
    ///   code=2 -> first three coefficients are non-zero
    ///   code=3 -> more than three coefficients are non-zero
    /// This allows to call specialized transform functions.
    pub(super) non_zero_y: u32,
    pub(super) non_zero_uv: u32,
    pub(super) skip: bool,
    pub(super) segment: u8,
}

impl MbData {
    const EMPTY: MbData = MbData {
        is_i4x4: false,
        imodes: [0; 16],
        uvmode: 0,
        non_zero_y: 0,
        non_zero_uv: 0,
        skip: false,
        segment: 0,
    };
}

//------------------------------------------------------------------------------
// Residual decoding (Paragraph 13.2 / 13.3)

const CAT3: [u8; 3] = [173, 148, 140];
const CAT4: [u8; 4] = [176, 155, 140, 135];
const CAT5: [u8; 5] = [180, 157, 141, 134, 130];
const CAT6: [u8; 11] = [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];
const CAT3456: [&[u8]; 4] = [&CAT3, &CAT4, &CAT5, &CAT6];

/// See section 13-2 of RFC 6386.
#[inline(always)]
fn get_large_value(br: &mut BitReader<'_>, p: &TokenProbas) -> i32 {
    if !br.get_bit(p[3]) {
        if !br.get_bit(p[4]) {
            2
        } else {
            3 + i32::from(br.get_bit_value(p[5]))
        }
    } else if !br.get_bit(p[6]) {
        if !br.get_bit(p[7]) {
            5 + i32::from(br.get_bit_value(159))
        } else {
            let v = 7 + 2 * i32::from(br.get_bit_value(165));
            v + i32::from(br.get_bit_value(145))
        }
    } else {
        let bit1 = usize::from(br.get_bit(p[8]));
        let bit0 = usize::from(br.get_bit(p[9 + bit1]));
        let cat = 2 * bit1 + bit0;
        let mut v = 0;
        #[allow(
            clippy::misrefactored_assign_op,
            reason = "the value is doubled, then the bit is added, as libwebp writes it"
        )]
        for &proba in CAT3456[cat] {
            v += v + i32::from(br.get_bit_value(proba));
        }
        v + 3 + (8 << cat)
    }
}

/// Returns the position of the last non-zero coeff plus one.
#[inline(always)]
fn get_coeffs(
    br: &mut BitReader<'_>,
    prob: &[BandProbas; 16 + 1],
    ctx: usize,
    dq: [i32; 2],
    mut n: usize,
    out: &mut [i16; 16],
) -> usize {
    let mut p = &prob[n][ctx & 3];
    while n < 16 {
        if !br.get_bit(p[0]) {
            break; // previous coeff was last non-zero coeff
        }
        while !br.get_bit(p[1]) {
            // sequence of zero coeffs
            n += 1;
            p = &prob[n][0];
            if n == 16 {
                return 16;
            }
        }
        // non zero coeff
        let p_ctx = &prob[n + 1];
        let v = if !br.get_bit(p[2]) {
            p = &p_ctx[1];
            1
        } else {
            let v = get_large_value(br, p);
            p = &p_ctx[2];
            v
        };
        // The products can pass 16 bits when a stream is made for it; as in
        // the original, what does not fit is dropped.
        out[usize::from(ZIGZAG[n] & 15)] = (br.get_signed(v) * dq[usize::from(n > 0)]) as i16;
        n += 1;
    }
    n
}

#[inline]
fn nz_code_bits(nz_coeffs: u32, nz: usize, dc_nz: bool) -> u32 {
    let code = if nz > 3 {
        3
    } else if nz > 1 {
        2
    } else {
        u32::from(dc_nz)
    };
    (nz_coeffs << 2) | code
}

/// Reads the coefficients of a macroblock. True if there are none.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "the caller lends separate parts of the decoder"
)]
fn parse_residuals(
    dsp: &DecDsp,
    proba: &Proba,
    q: &QuantMatrix,
    mb: &mut Mb,
    left_mb: &mut Mb,
    block: &mut MbData,
    coeffs: &mut Coeffs,
    token_br: &mut BitReader<'_>,
) -> bool {
    let bands = &proba.bands;
    // A copy, so that it can stay in registers.
    let mut reader = *token_br;
    let br = &mut reader;
    coeffs.y = [0; 256];
    coeffs.uv = [[0; 64]; 2];

    let (first, ac_proba) = if !block.is_i4x4 {
        // parse DC
        let mut dc = [0_i16; 16];
        let ctx = usize::from(mb.nz_dc + left_mb.nz_dc);
        let nz = get_coeffs(br, &bands[1], ctx, q.y2_mat, 0, &mut dc);
        mb.nz_dc = u8::from(nz > 0);
        left_mb.nz_dc = mb.nz_dc;
        if nz > 1 {
            // more than just the DC -> perform the full transform
            dsp.transform_wht(&dc, &mut coeffs.y);
        } else {
            // only DC is non-zero -> inlined simplified transform
            let dc0 = ((i32::from(dc[0]) + 3) >> 3) as i16;
            for dst in coeffs.y.as_chunks_mut::<16>().0 {
                dst[0] = dc0;
            }
        }
        (1, &bands[0])
    } else {
        (0, &bands[3])
    };

    let mut non_zero_y = 0;
    let mut tnz = mb.nz & 0x0f;
    let mut lnz = left_mb.nz & 0x0f;
    for row in coeffs.y.as_chunks_mut::<64>().0 {
        let mut l = lnz & 1;
        let mut nz_coeffs = 0;
        for dst in row.as_chunks_mut::<16>().0 {
            let ctx = usize::from(l + (tnz & 1));
            let nz = get_coeffs(br, ac_proba, ctx, q.y1_mat, first, dst);
            l = u8::from(nz > first);
            tnz = (tnz >> 1) | (l << 7);
            nz_coeffs = nz_code_bits(nz_coeffs, nz, dst[0] != 0);
        }
        tnz >>= 4;
        lnz = (lnz >> 1) | (l << 7);
        non_zero_y = (non_zero_y << 8) | nz_coeffs;
    }
    let mut out_t_nz = tnz;
    let mut out_l_nz = lnz >> 4;

    let mut non_zero_uv = 0;
    for (ch, plane) in [0, 2].into_iter().zip(&mut coeffs.uv) {
        let mut nz_coeffs = 0;
        let mut tnz = mb.nz >> (4 + ch);
        let mut lnz = left_mb.nz >> (4 + ch);
        for row in plane.as_chunks_mut::<32>().0 {
            let mut l = lnz & 1;
            for dst in row.as_chunks_mut::<16>().0 {
                let ctx = usize::from(l + (tnz & 1));
                let nz = get_coeffs(br, &bands[2], ctx, q.uv_mat, 0, dst);
                l = u8::from(nz > 0);
                tnz = (tnz >> 1) | (l << 3);
                nz_coeffs = nz_code_bits(nz_coeffs, nz, dst[0] != 0);
            }
            tnz >>= 2;
            lnz = (lnz >> 1) | (l << 5);
        }
        // Note: we don't really need the per-4x4 details for U/V blocks.
        non_zero_uv |= nz_coeffs << (4 * ch);
        out_t_nz |= (tnz << 4) << ch;
        out_l_nz |= (lnz & 0xf0) << ch;
    }
    *token_br = reader;
    mb.nz = out_t_nz;
    left_mb.nz = out_l_nz;

    block.non_zero_y = non_zero_y;
    block.non_zero_uv = non_zero_uv;

    (non_zero_y | non_zero_uv) == 0 // will be used for further optimization
}

//------------------------------------------------------------------------------
// Main loop

/// Reads the coefficients of a macroblock, if it has any. Gives whether it has
/// none.
struct DecodeMb<'a, 'data> {
    dsp: &'a DecDsp,
    params: &'a Params,
    mb: &'a mut Mb,
    left: &'a mut Mb,
    block: &'a mut MbData,
    coeffs: &'a mut Coeffs,
    token_br: &'a mut BitReader<'data>,
}

impl ScalarWork for DecodeMb<'_, '_> {
    type Output = bool;

    #[inline(always)]
    fn run(self) -> bool {
        let DecodeMb {
            dsp,
            params,
            mb,
            left,
            block,
            coeffs,
            token_br,
        } = self;
        if !block.skip {
            // The segment number is made of two bits.
            let q = &params.dqm[usize::from(block.segment & 3)];
            parse_residuals(dsp, &params.proba, q, mb, left, block, coeffs, token_br)
        } else {
            left.nz = 0;
            mb.nz = 0;
            if !block.is_i4x4 {
                left.nz_dc = 0;
                mb.nz_dc = 0;
            }
            block.non_zero_y = 0;
            block.non_zero_uv = 0;
            true
        }
    }
}

/// Decodes the macroblocks, a row at a time.
pub(super) struct FrameDecoder {
    dsp: &'static DecDsp,
    params: Params,
    context: IntraContext,
    mb_info: Vec<Mb>,
    mb_data: Vec<MbData>,
    coeffs: Coeffs,
    buffers: FrameBuffers,
    mb_y: usize,
    /// The next macroblock in the row, whose modes were read if this is not the
    /// first or `has_modes` is set.
    mb_x: usize,
    has_modes: bool,
    /// The macroblock to the left of it.
    left: Mb,
}

impl FrameDecoder {
    /// Everything allocated here is a few rows of macroblocks. No row below
    /// `window` will be decoded, except those that change what is in it.
    pub(super) fn new(params: Params, window: &Window) -> Result<Self, DecodeError> {
        let mb_w = usize::from(params.width).div_ceil(16);
        let mb_h = usize::from(params.height).div_ceil(16);
        let segments = &params.segment_hdr;
        Ok(Self {
            dsp: DecDsp::get(),
            context: IntraContext {
                segments: segments.update_map.then_some(segments.probas),
                intra_t: filled([B_DC_PRED; 4], mb_w)?,
                intra_l: [B_DC_PRED; 4],
            },
            mb_info: filled(Mb::default(), mb_w)?,
            mb_data: filled(MbData::EMPTY, mb_w)?,
            coeffs: Coeffs {
                y: [0; 256],
                uv: [[0; 64]; 2],
            },
            buffers: FrameBuffers::new(segments, &params.filter_hdr, window, mb_w, mb_h)?,
            params,
            mb_y: 0,
            mb_x: 0,
            has_modes: false,
            left: Mb::default(),
        })
    }

    /// Whether there are no more rows to decode.
    pub(super) const fn is_done(&self) -> bool {
        self.mb_y >= self.buffers.end_mb_y()
    }

    /// The rows of macroblocks that are not finished.
    const fn rows_left(&self) -> Range<usize> {
        self.mb_y..self.buffers.end_mb_y()
    }

    /// Decodes the next row of macroblocks, or the rest of it, with the modes
    /// from `br` and the coefficients from `token_br`, and hands the rows of
    /// samples that are finished to `sink`.
    ///
    /// With `may_suspend`, there will be more data for `token_br`. Returns
    /// whether that has to be there first. `token_br` is after the last
    /// macroblock that was decoded then.
    pub(super) fn decode_row(
        &mut self,
        br: &mut BitReader<'_>,
        token_br: &mut BitReader<'_>,
        may_suspend: bool,
        sink: &mut dyn RowSink,
    ) -> Result<bool, DecodeError> {
        let (dsp, mb_y) = (self.dsp, self.mb_y);
        if !self.has_modes {
            // Parse bitstream for this row.
            self.context.intra_l = [B_DC_PRED; 4];
            let modes = ParseIntraModeRow {
                br,
                proba: &self.params.proba,
                context: &mut self.context,
                mb_data: &mut self.mb_data,
            };
            if !dsp.run_scalar(modes) {
                return Err(Vp8Error::Data.into());
            }
            self.has_modes = true;
            self.left = Mb::default();
            self.buffers.start_row(mb_y);
        }
        let mut left = self.left;
        let blocks = self.mb_data.iter_mut().zip(&mut self.mb_info);
        for (mb_x, (block, mb)) in blocks.enumerate().skip(self.mb_x) {
            let before = may_suspend.then_some((*token_br, *mb, left));
            let skip = dsp.run_scalar(DecodeMb {
                dsp,
                params: &self.params,
                mb,
                left: &mut left,
                block,
                coeffs: &mut self.coeffs,
                token_br,
            });
            #[cfg(test)]
            if let Some((reader, ..)) = before {
                work::add_bytes(reader.unread().len() - token_br.unread().len());
            }
            if let Some(before) = before
                && !token_br.is_far_from_end()
            {
                (*token_br, *mb, self.left) = before;
                self.mb_x = mb_x;
                return Ok(true);
            }
            if token_br.eof() {
                return Err(Vp8Error::Data.into());
            }
            self.buffers.store_filter_info(mb_x, block, skip);
            self.buffers
                .reconstruct(dsp, mb_x, mb_y, block, &self.coeffs);
        }

        // Filter and emit the row.
        self.buffers.finish_row(dsp, mb_y, sink)?;
        self.mb_y += 1;
        self.mb_x = 0;
        self.has_modes = false;
        Ok(false)
    }
}

/// Decodes the macroblocks that `window` takes from `data`, the frame that has
/// these headers, and hands the rows to `sink` as they are finished.
pub(super) fn parse_frame(
    headers: Headers<'_>,
    data: &[u8],
    window: &Window,
    sink: &mut dyn RowSink,
) -> Result<(), DecodeError> {
    let Headers {
        params,
        mut br,
        parts,
    } = headers;
    let mut readers = [BitReader::new(&[]); MAX_NUM_PARTITIONS];
    for (reader, range) in readers.iter_mut().zip(&parts.ranges) {
        *reader = BitReader::new(&data[range.clone()]);
    }
    // Partition 0 and the token partitions are read in turn.
    let mut decoder = FrameDecoder::new(params, window)?;
    while !decoder.is_done() {
        let token_br = &mut readers[parts.of_row(decoder.mb_y)];
        decoder.decode_row(&mut br, token_br, false, sink)?;
    }
    Ok(())
}

/// A frame that is decoded as far as there is data.
pub(super) struct PartialFrame {
    decoder: FrameDecoder,
    /// What the headers left of the first partition, where to go on in it, and
    /// its reader.
    first: Vec<u8>,
    first_start: usize,
    first_state: ReaderState,
    parts: Partitions,
    /// Where the unread data of each partition starts, and the reader if there
    /// was enough for one.
    states: [(usize, Option<ReaderState>); MAX_NUM_PARTITIONS],
    /// How much unread data the next macroblock's partition has to have before the
    /// macroblock is tried again. 0 if it was not tried.
    needed: usize,
}

impl PartialFrame {
    /// The copy of the first partition, whose length is what the frame says, comes out
    /// of `memory`. What [`FrameDecoder::new`] allocates was counted before.
    pub(super) fn new(
        headers: Headers<'_>,
        window: &Window,
        memory: &mut Budget,
    ) -> Result<Self, DecodeError> {
        let Headers { params, br, parts } = headers;
        let states = std::array::from_fn(|i| (parts.ranges[i].start, None));
        Ok(Self {
            decoder: FrameDecoder::new(params, window)?,
            first: memory.copied(br.unread())?,
            first_start: 0,
            first_state: br.state(),
            parts,
            states,
            needed: 0,
        })
    }

    /// The first byte of the frame that is still needed.
    pub(super) fn first_byte(&self) -> usize {
        // A partition that no row uses any more may have bytes left.
        let rows = self.decoder.rows_left().take(self.parts.num_minus_one + 1);
        let starts = rows.map(|mb_y| self.states[self.parts.of_row(mb_y)].0);
        starts.min().unwrap_or(0)
    }

    /// Decodes what there is in `data`, which starts at `first_byte` or before.
    /// `is_complete` says that there will not be more.
    pub(super) fn decode(
        &mut self,
        data: &ChunkData<'_>,
        is_complete: bool,
        sink: &mut dyn RowSink,
    ) -> Result<(), DecodeError> {
        if is_complete && !self.parts.are_in(data.end()) {
            return Err(too_short());
        }
        while !self.decoder.is_done() {
            let part = self.parts.of_row(self.decoder.mb_y);
            let Range { end, .. } = self.parts.ranges[part];
            let may_grow = !is_complete && data.end() < end;
            let (start, state) = &mut self.states[part];
            let bytes = data.range(*start, end);
            let mut token_br = match *state {
                _ if may_grow && bytes.len() < self.needed => break,
                Some(state) => BitReader::resume(state, bytes),
                None if may_grow && bytes.len() < 8 => break,
                None => BitReader::new(bytes),
            };
            let first = &self.first[self.first_start..];
            let mut br = BitReader::resume(self.first_state, first);
            let is_suspended = self
                .decoder
                .decode_row(&mut br, &mut token_br, may_grow, sink)?;
            self.first_start += first.len() - br.unread().len();
            self.first_state = br.state();
            *start += bytes.len() - token_br.unread().len();
            *state = Some(token_br.state());
            self.needed = 0;
            if is_suspended {
                // An eighth more for each new try, so that all of them together
                // take a time proportional to the data of the macroblock.
                let have = token_br.unread().len();
                self.needed = have + (have / 8).max(1);
                break;
            }
        }
        Ok(())
    }
}
