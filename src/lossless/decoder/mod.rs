// Ported from libwebp 1.6.0 (4fa2191): src/dec/vp8l_dec.c.
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; incremental decoding,
// cropping, scaling and YUV output are left out; failures are errors at the
// point they are found instead of a status; groups of codes that the data is too
// short for are refused before they are read; storage for the codes grows if it
// has to; alpha comes out unfiltered; the pixels are decoded in a window
// sized by the longest distance that the image has a code for, not a whole
// image, or right where the RGBA output goes; an image with only a palette is
// decoded to indices at the end of the output, and those to RGB or RGBA; the
// loop over them is split into runs of literals and what ends them; all but the end of the
// data is read with a `Lookahead`, a tile's row at a time, where a table gives
// green and red together, or the whole colour; pixels wait for the colour cache
// only after a copy; what is allocated is counted.

//! Decoding of lossless WebP images
//!
//! [Lossless spec](https://developers.google.com/speed/webp/docs/webp_lossless_bitstream_specification)

mod bit_reader;
mod color_cache;
mod huffman;
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;

use std::hint::select_unpredictable;

use super::{CODE_LENGTH_CODE_ORDER, CODE_LENGTH_CODES};
use crate::decoder::DecodingError;
use crate::decoder::memory::Budget;
use crate::dsp::lossless::{self as dsp, Source, Transform, TransformType};
use crate::dsp::picture::alpha;
use bit_reader::{BitReader, Lookahead};
use color_cache::{Cache, ColorCache, GreenCache, MAX_CACHE_BITS, NoCache};
use huffman::{
    ALPHA, BLUE, CodeReader, DIST, GREEN, HTreeGroup, HUFFMAN_CODES_PER_META_CODE,
    HUFFMAN_PACKED_BITS, HuffmanTables, LengthsTable, NUM_LITERAL_CODES, PackedSymbol, PixelEntry,
    PixelTable, RED, RootTable, root_entry,
};

/// Rows transformed and output at a time.
const NUM_ARGB_CACHE_ROWS: usize = 16;

const NUM_LENGTH_CODES: usize = 24;
const NUM_DISTANCE_CODES: usize = 40;
/// Green symbols from here on are entries of the colour cache.
const LEN_CODE_LIMIT: usize = NUM_LITERAL_CODES + NUM_LENGTH_CODES;

const ALPHABET_SIZE: [usize; HUFFMAN_CODES_PER_META_CODE] = [
    LEN_CODE_LIMIT,
    NUM_LITERAL_CODES,
    NUM_LITERAL_CODES,
    NUM_LITERAL_CODES,
    NUM_DISTANCE_CODES,
];

const CODE_LENGTH_LITERALS: usize = 16;
const CODE_LENGTH_REPEAT_CODE: usize = 16;
const DEFAULT_CODE_LENGTH: u8 = 8;

const MIN_HUFFMAN_BITS: u32 = 2;
const NUM_HUFFMAN_BITS: u32 = 3;
const MIN_TRANSFORM_BITS: u32 = 2;
const NUM_TRANSFORM_BITS: u32 = 3;

const MAGIC_BYTE: u32 = 0x2f;
const FRAME_HEADER_SIZE: usize = 5;
const IMAGE_SIZE_BITS: u32 = 14;
const VERSION_BITS: u32 = 3;
const MAX_DIMENSION: u32 = 1 << IMAGE_SIZE_BITS;

/// No image gets more tables that give several channels.
const MAX_PIXEL_TABLES: usize = 8;
/// How many pixels make up for the time to build one.
const MIN_PIXELS_PER_PIXEL_TABLE: usize = 1 << 14;

/// Row (high four bits) and column (8 minus the low four) distance of the
/// pixel each short distance code stands for.
#[rustfmt::skip]
const CODE_TO_PLANE: [u8; 120] = [
    0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a,
    0x26, 0x2a, 0x38, 0x05, 0x37, 0x39, 0x15, 0x1b, 0x36, 0x3a,
    0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b,
    0x46, 0x4a, 0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03,
    0x57, 0x59, 0x13, 0x1d, 0x56, 0x5a, 0x23, 0x2d, 0x44, 0x4c,
    0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e,
    0x66, 0x6a, 0x22, 0x2e, 0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b,
    0x32, 0x3e, 0x78, 0x01, 0x77, 0x79, 0x53, 0x5d, 0x11, 0x1f,
    0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b,
    0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e, 0x00, 0x74, 0x7c, 0x41,
    0x4f, 0x10, 0x20, 0x62, 0x6e, 0x30, 0x73, 0x7d, 0x51, 0x5f,
    0x40, 0x72, 0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70,
];

//------------------------------------------------------------------------------
// Entry points

/// Decodes lossless WebP images
#[derive(Debug)]
pub(crate) struct LosslessDecoder<'a> {
    data: &'a [u8],
    memory: Budget,
}

impl<'a> LosslessDecoder<'a> {
    /// Creates a decoder for the contents of a chunk.
    ///
    /// It fails with [`DecodingError::MemoryLimitExceeded`] instead of
    /// allocating more than `memory`. That happens before any pixels are written.
    pub(crate) const fn new(data: &'a [u8], memory: Budget) -> Self {
        Self { data, memory }
    }

    /// Decodes a frame to RGBA.
    ///
    /// In an alpha chunk the width and height are not included in the header, so they should be
    /// provided by setting the `implicit_dimensions` argument. Only the green byte of each pixel
    /// is then meaningful. Otherwise that argument should be `false`, and the VP8L header has to
    /// agree with the frame's dimensions.
    pub(crate) fn decode_frame(
        &mut self,
        width: u32,
        height: u32,
        implicit_dimensions: bool,
        buf: &mut [u8],
    ) -> Result<(), DecodingError> {
        if implicit_dimensions {
            let buf = output_rows(buf, num_pixels(width, height)?, 4)?;
            self.decode_alpha(width, height, &mut |first_row, rows| {
                let out = &mut buf[first_row * width as usize * 4..];
                for (pixel, &mut alpha) in out.chunks_exact_mut(4).zip(rows) {
                    pixel.copy_from_slice(&[0, alpha, 0, 0xff]);
                }
            })
        } else {
            let buf = output_rows(buf, num_pixels(width, height)?, 4)?;
            let Some(mut dec) = self.decode_indexed::<4>(width, height, buf, |_, _| {})? else {
                return Ok(());
            };
            let (width, height) = (width as usize, height as usize);
            if dec.can_be_in_place(width, height) {
                // Unless the buffer is not aligned.
                if let Some(pixels) = dsp::as_pixels(buf) {
                    return dec.decode_in_place(width, height, pixels);
                }
            }
            let kernels = dsp::kernels();
            dec.decode_rows(width, height, &mut |first_row, rows| {
                let out = &mut buf[first_row * width * 4..];
                dsp::convert_bgra_to_rgba(kernels, rows, out);
            })
        }
    }

    /// Decodes a frame to RGB, dropping its alpha.
    pub(crate) fn decode_frame_rgb(
        &mut self,
        width: u32,
        height: u32,
        buf: &mut [u8],
    ) -> Result<(), DecodingError> {
        self.decode_rgb(width, height, buf, |_| {})
    }

    /// Decodes a frame to RGB. Returns whether all of it is opaque, whatever its
    /// header says.
    pub(crate) fn decode_opaque_frame(
        &mut self,
        width: u32,
        height: u32,
        buf: &mut [u8],
    ) -> Result<bool, DecodingError> {
        let mut opaque = true;
        self.decode_rgb(width, height, buf, |rows| {
            opaque &= match rows {
                Rows::Pixels(argb) => argb.iter().fold(u32::MAX, |a, b| a & b) >> 24 == 0xff,
                Rows::Indices(palette, packed) => palette.is_opaque(packed),
            };
        })?;
        Ok(opaque)
    }

    /// `inspect` gets all the pixels.
    fn decode_rgb(
        &mut self,
        width: u32,
        height: u32,
        buf: &mut [u8],
        mut inspect: impl FnMut(Rows<'_>),
    ) -> Result<(), DecodingError> {
        let buf = output_rows(buf, num_pixels(width, height)?, 3)?;
        let Some(mut dec) = self.decode_indexed(width, height, buf, |palette, packed| {
            inspect(Rows::Indices(palette, packed));
        })?
        else {
            return Ok(());
        };
        let (width, height) = (width as usize, height as usize);
        let kernels = dsp::kernels();
        dec.decode_rows(width, height, &mut |first_row, rows| {
            let out = &mut buf[first_row * width * 3..];
            dsp::convert_bgra_to_rgb(kernels, rows, out);
            inspect(Rows::Pixels(rows));
        })
    }

    /// Decodes a frame that has a palette and no other transform to pixels of
    /// `BYTES` bytes. For any other, gives a decoder that has read its headers.
    ///
    /// `inspect` gets all that the pixels are packed in.
    fn decode_indexed<const BYTES: usize>(
        &self,
        width: u32,
        height: u32,
        buf: &mut [u8],
        inspect: impl FnMut(&dsp::Palette<BYTES>, &[u8]),
    ) -> Result<Option<Decoder<'a>>, DecodingError> {
        let mut dec = self.read_headers(width, height)?;
        if !dec.hdr.has_only_green() {
            return Ok(Some(dec));
        }
        let Some(palette) = dsp::Palette::new(&dec.transforms) else {
            return Ok(Some(dec));
        };
        let (final_width, rows) = (width as usize, height as usize);
        // A colour can be read from the cache that was never put there, which is
        // not one of the indices. Then the image is decoded again as whole
        // pixels, and there has to be memory for that before any is written.
        let can_miss = dec.hdr.color_cache.as_ref().is_some_and(|c| c.rest != 0);
        if can_miss && !dec.has_memory_for_pixels(final_width, rows, buf) {
            return Ok(Some(dec));
        }
        match dec.decode_indices(rows, &palette, buf, inspect) {
            Err(DecodingError::BitStreamError) if can_miss => {
                drop(dec);
                self.read_headers(width, height).map(Some)
            }
            result => result.map(|()| None),
        }
    }

    /// Decodes the data of an alpha chunk, one byte per pixel and with its
    /// filter still applied: `VP8LDecodeAlphaHeader` and
    /// `VP8LDecodeAlphaImageStream`.
    ///
    /// `emit` gets the number of the first of a few rows, and the rows, which
    /// it may change.
    pub(crate) fn decode_alpha(
        &mut self,
        width: u32,
        height: u32,
        emit: &mut dyn FnMut(usize, &mut [u8]),
    ) -> Result<(), DecodingError> {
        num_pixels(width, height)?;
        let (width, height) = (width as usize, height as usize);

        let mut dec = Decoder::new(self.data, self.memory);
        dec.read_header(width, height)?;
        dec.hdr.may_end_late = true;
        let mut alpha = dec.memory.zeros(width * NUM_ARGB_CACHE_ROWS.min(height))?;
        // Paletted alpha with no colour cache, a frequent case, needs only the
        // green symbols and one byte per pixel: `DecodeAlphaData` with
        // `ExtractPalettedAlphaRows`.
        if let [transform] = &dec.transforms[..]
            && transform.kind == TransformType::ColorIndexing
            && dec.hdr.is_8b_optimizable()
        {
            let unpacker = dsp::AlphaUnpacker::new(transform);
            let num_pixels = dec.width * height;
            let mut pixels = dec
                .memory
                .zeros::<u8>(dec.hdr.window_len(dec.width, height))?;
            decode_image_data(
                &mut dec.br,
                &mut dec.hdr,
                &mut pixels,
                dec.width,
                num_pixels,
                0,
                &mut |first_row, packed| {
                    let rows = packed.len() / dec.width;
                    let alpha = &mut alpha[..rows * width];
                    unpacker.unpack(rows, packed, alpha);
                    emit(first_row, alpha);
                },
            )
        } else {
            // Alpha is stored in the green channel.
            let extract_green = alpha::kernels().extract_green;
            dec.decode_rows(width, height, &mut |first_row, rows| {
                let alpha = &mut alpha[..rows.len()];
                extract_green(rows, alpha);
                emit(first_row, alpha);
            })
        }
    }

    /// `VP8LDecodeHeader`.
    fn read_headers(&self, width: u32, height: u32) -> Result<Decoder<'a>, DecodingError> {
        if self.data.len() < FRAME_HEADER_SIZE {
            return Err(DecodingError::BitStreamError);
        }
        let mut dec = Decoder::new(self.data, self.memory);
        dec.read_image_info(width, height)?;
        dec.read_header(width as usize, height as usize)?;
        Ok(dec)
    }
}

/// Some rows of an image that is decoded to RGB.
enum Rows<'a> {
    Pixels(&'a [u32]),
    /// What the pixels are packed in.
    Indices(&'a dsp::Palette<3>, &'a [u8]),
}

/// The size of an image whose sides the format allows.
fn num_pixels(width: u32, height: u32) -> Result<usize, DecodingError> {
    if width == 0 || height == 0 {
        return Err(DecodingError::InconsistentImageSizes);
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(DecodingError::ImageTooLarge);
    }
    Ok(width as usize * height as usize)
}

/// The part of `buf` an image takes.
fn output_rows(
    buf: &mut [u8],
    num_pixels: usize,
    bytes_per_pixel: usize,
) -> Result<&mut [u8], DecodingError> {
    num_pixels
        .checked_mul(bytes_per_pixel)
        .and_then(|size| buf.get_mut(..size))
        .ok_or(DecodingError::ImageTooLarge)
}

//------------------------------------------------------------------------------
// Headers

/// What is needed to decode one entropy-coded image: `VP8LMetadata`.
#[derive(Debug)]
struct Metadata {
    color_cache: Option<ColorCache>,
    /// A column with none of these bits is the first of a tile.
    huffman_mask: usize,
    huffman_subsample_bits: u32,
    huffman_xsize: usize,
    /// The index in `htree_groups` for each tile. Empty with one group.
    huffman_image: Vec<u32>,
    htree_groups: Vec<HTreeGroup>,
    huffman_tables: HuffmanTables,
    /// The highest distance symbol that has a code.
    last_dist_symbol: usize,
    /// Whether the last pixels may take more bits than there are, if they are
    /// bytes.
    may_end_late: bool,
}

impl Metadata {
    const EMPTY: Metadata = Metadata {
        color_cache: None,
        huffman_mask: usize::MAX,
        huffman_subsample_bits: 0,
        huffman_xsize: 0,
        huffman_image: Vec::new(),
        htree_groups: Vec::new(),
        huffman_tables: HuffmanTables::new(),
        last_dist_symbol: 0,
        may_end_late: false,
    };

    /// The codes for a pixel: `GetHtreeGroupForPos`. There always are some
    /// for a pixel of the image.
    #[inline(always)]
    fn htree_group_for_pos(&self, x: usize, y: usize) -> Result<&HTreeGroup, DecodingError> {
        let bits = self.huffman_subsample_bits;
        let meta_index = if bits == 0 {
            Some(0)
        } else {
            let tile = self.huffman_xsize * (y >> bits) + (x >> bits);
            self.huffman_image.get(tile).map(|&group| group as usize)
        };
        meta_index
            .and_then(|index| self.htree_groups.get(index))
            .ok_or(DecodingError::HuffmanError)
    }

    /// The longest distance that a copy can have in an image of this width.
    fn longest_distance(&self, width: usize) -> usize {
        let extra_bits = (self.last_dist_symbol.max(2) - 2) >> 1;
        let last_code = if self.last_dist_symbol < 4 {
            self.last_dist_symbol + 1
        } else {
            (3 + (self.last_dist_symbol & 1)) << extra_bits
        };
        let distance = |code| plane_code_to_distance(width, code);
        // The codes for near pixels are not in order.
        let near = (1..=last_code.min(CODE_TO_PLANE.len())).map(distance).max();
        near.unwrap_or(1).max(distance(last_code))
    }

    /// How many pixels are still needed when decoding goes on: those that can be
    /// copied, and rows that were not processed yet.
    fn num_kept(&self, width: usize) -> usize {
        self.longest_distance(width)
            .max(NUM_ARGB_CACHE_ROWS * width)
    }

    /// The length of the buffer [`decode_image_data`] needs for an image. Often
    /// it is not that of the image, and the decoder moves the pixels to keep to
    /// its start each time it is full.
    fn window_len(&self, width: usize, height: usize) -> usize {
        let num_kept = self.num_kept(width);
        let room = num_kept.max(SMALL_WINDOW.min(3 * num_kept));
        (num_kept + room + width + MAX_LENGTH).min(width * height)
    }

    /// Whether only the green symbols take any bits: `Is8bOptimizable`.
    fn is_8b_optimizable(&self) -> bool {
        self.color_cache.is_none() && self.htree_groups.iter().all(|g| g.is_trivial_literal)
    }

    /// Whether only the green symbols take any bits, and those of the colour
    /// cache stand for pixels that differ only in green. Has the cache use that.
    fn has_only_green(&mut self) -> bool {
        let Some(cache) = &mut self.color_cache else {
            return self.is_8b_optimizable();
        };
        // One without bits has its green there too.
        let rest = |group: &HTreeGroup| group.literal_arb & 0xffff_00ff;
        cache.rest = self.htree_groups.first().map_or(0, rest);
        let is_same = |g: &HTreeGroup| g.is_trivial_literal && rest(g) == cache.rest;
        self.htree_groups.iter().all(is_same)
    }
}

/// `VP8LDecoder`.
struct Decoder<'a> {
    br: BitReader<'a>,
    /// In the order read, which is the opposite of the order to undo them in.
    transforms: Vec<Transform>,
    /// Width of the entropy-coded image, less than the final one when colour
    /// indexing packs pixels together.
    width: usize,
    hdr: Metadata,
    /// What is left of it.
    memory: Budget,
}

impl<'a> Decoder<'a> {
    fn new(data: &'a [u8], memory: Budget) -> Self {
        Self {
            br: BitReader::new(data),
            transforms: Vec::new(),
            width: 0,
            hdr: Metadata::EMPTY,
            memory,
        }
    }

    /// `ReadImageInfo`, and that the image has the size expected.
    fn read_image_info(&mut self, width: u32, height: u32) -> Result<(), DecodingError> {
        let signature = self.br.read_bits(8);
        if signature != MAGIC_BYTE {
            return Err(DecodingError::LosslessSignatureInvalid(signature as u8));
        }
        let image_width = self.br.read_bits(IMAGE_SIZE_BITS) + 1;
        let image_height = self.br.read_bits(IMAGE_SIZE_BITS) + 1;
        if image_width != width || image_height != height {
            return Err(DecodingError::InconsistentImageSizes);
        }
        let _has_alpha = self.br.read_flag();
        let version = self.br.read_bits(VERSION_BITS);
        if version != 0 {
            return Err(DecodingError::VersionNumberInvalid(version as u8));
        }
        Ok(())
    }

    /// Reads everything before the pixels: `DecodeImageStream` at level 0.
    fn read_header(&mut self, width: usize, height: usize) -> Result<(), DecodingError> {
        self.width = width;
        while self.br.read_flag() {
            self.read_transform(height)?;
        }
        self.hdr = read_metadata(&mut self.br, &mut self.memory, self.width, height, true)?;
        Ok(())
    }

    /// `ReadTransform`.
    fn read_transform(&mut self, ysize: usize) -> Result<(), DecodingError> {
        let (br, memory) = (&mut self.br, &mut self.memory);
        let kind = match br.read_bits(2) {
            0 => TransformType::Predictor,
            1 => TransformType::CrossColor,
            2 => TransformType::SubtractGreen,
            _ => TransformType::ColorIndexing,
        };
        // Each transform can only be present once.
        if self.transforms.iter().any(|t| t.kind == kind) {
            return Err(DecodingError::TransformError);
        }
        let xsize = self.width;
        let (bits, data) = match kind {
            TransformType::Predictor | TransformType::CrossColor => {
                let bits = MIN_TRANSFORM_BITS + br.read_bits(NUM_TRANSFORM_BITS);
                let data = decode_sub_image(
                    br,
                    memory,
                    dsp::sub_sample_size(xsize, bits),
                    dsp::sub_sample_size(ysize, bits),
                )?;
                (bits, data)
            }
            TransformType::ColorIndexing => {
                let num_colors = br.read_bits(8) as usize + 1;
                let bits = match num_colors {
                    17.. => 0,
                    5.. => 1,
                    3.. => 2,
                    _ => 3,
                };
                self.width = dsp::sub_sample_size(xsize, bits);
                let colors = decode_sub_image(br, memory, num_colors, 1)?;
                (bits, expand_color_map(colors, bits, memory)?)
            }
            TransformType::SubtractGreen => (0, Vec::new()),
        };
        memory.reserve(&mut self.transforms, 1)?;
        self.transforms.push(Transform {
            kind,
            bits,
            xsize,
            ysize,
            data,
        });
        Ok(())
    }

    /// Whether [`Self::decode_in_place`] can be used.
    fn can_be_in_place(&self, final_width: usize, height: usize) -> bool {
        self.width == final_width || self.width * height <= MAX_DISTANCE
    }

    /// Whether what [`Self::decode_in_place`] or [`Self::decode_rows`] allocates
    /// for this output, with some transform, is within the limit.
    fn has_memory_for_pixels(&self, final_width: usize, height: usize, out: &mut [u8]) -> bool {
        let is_rgba = out.len() == 4 * final_width * height;
        let is_in_place =
            is_rgba && self.can_be_in_place(final_width, height) && dsp::as_pixels(out).is_some();
        let window_len = if is_in_place {
            0
        } else {
            self.hdr.window_len(self.width, height)
        };
        let mut memory = self.memory;
        memory.take::<u32>(window_len).is_ok()
            && memory
                .take::<u32>(argb_cache_len(final_width, height))
                .is_ok()
    }

    /// Decodes the pixels, gives them back their transforms and passes them to
    /// `emit` a few rows at a time, with the number of the first.
    fn decode_rows(
        &mut self,
        final_width: usize,
        height: usize,
        emit: &mut dyn FnMut(usize, &[u32]),
    ) -> Result<(), DecodingError> {
        let width = self.width;
        let window_len = self.hdr.window_len(width, height);
        let mut pixels = self.memory.zeros::<u32>(window_len)?;
        let mut argb_cache = if self.transforms.is_empty() {
            Vec::new()
        } else {
            argb_cache(&mut self.memory, final_width, height)?
        };
        let transforms = &self.transforms;
        decode_image_data(
            &mut self.br,
            &mut self.hdr,
            &mut pixels,
            width,
            width * height,
            0,
            &mut |first_row, pixels| {
                if transforms.is_empty() {
                    return emit(first_row, pixels);
                }
                let rows = pixels.len() / width;
                let cache = &mut argb_cache;
                undo_transforms(transforms, first_row, rows, pixels, cache, final_width);
                emit(first_row, &cache[final_width..][..final_width * rows]);
            },
        )
    }

    /// Decodes an image where [`Metadata::has_only_green`] to `out`, which is as
    /// large as the pixels of `palette` are.
    ///
    /// The indices, or bytes with several, go to the end of `out` first. The
    /// pixels are put in from the start, and never reach the indices that were
    /// not used yet.
    fn decode_indices<const BYTES: usize>(
        &mut self,
        height: usize,
        palette: &dsp::Palette<BYTES>,
        out: &mut [u8],
        mut inspect: impl FnMut(&dsp::Palette<BYTES>, &[u8]),
    ) -> Result<(), DecodingError> {
        let width = self.width;
        let mut batch = self
            .memory
            .zeros::<u8>(width * NUM_ARGB_CACHE_ROWS.min(height))?;
        let num_packed = width * height;
        let start = out.len() - num_packed;
        decode_image_data(
            &mut self.br,
            &mut self.hdr,
            &mut out[start..],
            width,
            num_packed,
            0,
            &mut |_, _| {},
        )?;
        let row_len = out.len() / height;
        for first_row in (0..height).step_by(NUM_ARGB_CACHE_ROWS) {
            let rows = NUM_ARGB_CACHE_ROWS.min(height - first_row);
            let packed = &mut batch[..rows * width];
            packed.copy_from_slice(&out[start + first_row * width..][..rows * width]);
            palette.unpack(packed, &mut out[first_row * row_len..]);
            inspect(palette, packed);
        }
        Ok(())
    }

    /// Decodes the pixels to where they end up as RGBA, `out`, which is as large
    /// as the image. Rows get their final values once no copy reaches them.
    ///
    /// Packed pixels take less room than there is. There can be no more of them
    /// than [`MAX_DISTANCE`].
    fn decode_in_place(
        &mut self,
        final_width: usize,
        height: usize,
        out: &mut [u32],
    ) -> Result<(), DecodingError> {
        let width = self.width;
        let longest_distance = self.hdr.longest_distance(width);
        let mut argb_cache = argb_cache(&mut self.memory, final_width, height)?;
        let kernels = dsp::kernels();
        let transforms = &self.transforms;
        let num_packed = width * height;
        let is_packed = num_packed < out.len();
        decode_image_data(
            &mut self.br,
            &mut self.hdr,
            &mut out[..num_packed],
            width,
            num_packed,
            longest_distance,
            &mut |first_row, pixels| {
                if !is_packed {
                    let rows = pixels.len() / width;
                    let cache = &mut argb_cache;
                    undo_transforms(transforms, first_row, rows, pixels, cache, final_width);
                    dsp::convert_bgra_to_rgba_pixels(kernels, &cache[final_width..], pixels);
                }
            },
        )?;
        if is_packed {
            // From the end of the buffer, the packed rows stay ahead of the
            // output.
            let start = out.len() - num_packed;
            out.copy_within(..num_packed, start);
            for first_row in (0..height).step_by(NUM_ARGB_CACHE_ROWS) {
                let rows = NUM_ARGB_CACHE_ROWS.min(height - first_row);
                let packed = &out[start + first_row * width..][..rows * width];
                let cache = &mut argb_cache;
                undo_transforms(transforms, first_row, rows, packed, cache, final_width);
                let out = &mut out[first_row * final_width..][..rows * final_width];
                dsp::convert_bgra_to_rgba_pixels(kernels, &cache[final_width..], out);
            }
        }
        Ok(())
    }
}

/// Room for the rows being transformed, after one that holds the last of the
/// batch before them for the predictor transform.
fn argb_cache(memory: &mut Budget, width: usize, height: usize) -> Result<Vec<u32>, DecodingError> {
    memory.zeros(argb_cache_len(width, height))
}

fn argb_cache_len(width: usize, height: usize) -> usize {
    width * (1 + NUM_ARGB_CACHE_ROWS.min(height))
}

/// Gives rows of `pixels`, from `first_row` on, back their transforms. The
/// result goes to `argb_cache` after its first row.
fn undo_transforms(
    transforms: &[Transform],
    first_row: usize,
    rows: usize,
    pixels: &[u32],
    argb_cache: &mut [u32],
    width: usize,
) {
    if transforms.is_empty() {
        argb_cache[width..][..pixels.len()].copy_from_slice(pixels);
        return;
    }
    let kernels = dsp::kernels();
    let mut source = Source::Rows(pixels);
    for transform in transforms.iter().rev() {
        dsp::inverse_transform(
            kernels,
            transform,
            first_row,
            first_row + rows,
            source,
            argb_cache,
            width,
        );
        source = Source::InPlace;
    }
}

/// Undoes the difference coding of a colour map and extends it with
/// transparent black to every value a packed index can have:
/// `ExpandColorMap`.
fn expand_color_map(
    mut colors: Vec<u32>,
    bits: u32,
    memory: &mut Budget,
) -> Result<Vec<u32>, DecodingError> {
    let num_colors = colors.len();
    let mut previous = [0u8; 4];
    for color in &mut colors {
        let delta = color.to_le_bytes();
        for (sum, delta) in previous.iter_mut().zip(delta) {
            *sum = sum.wrapping_add(delta);
        }
        *color = u32::from_le_bytes(previous);
    }
    // There can be no more colours than that already.
    let len = 1usize << (8 >> bits);
    memory.reserve(&mut colors, len.saturating_sub(num_colors))?;
    colors.resize(len, 0);
    Ok(colors)
}

/// Reads an image that has no transforms or groups of codes of its own:
/// `DecodeImageStream` below level 0.
fn decode_sub_image(
    br: &mut BitReader<'_>,
    memory: &mut Budget,
    xsize: usize,
    ysize: usize,
) -> Result<Vec<u32>, DecodingError> {
    // All but the pixels is freed at the end.
    let mut inner = *memory;
    let mut hdr = read_metadata(br, &mut inner, xsize, ysize, false)?;
    let num_pixels = xsize * ysize;
    let mut data = inner.zeros::<u32>(num_pixels)?;
    decode_image_data(
        br,
        &mut hdr,
        &mut data,
        xsize,
        num_pixels,
        0,
        &mut |_, _| {},
    )?;
    memory.take::<u32>(num_pixels)?;
    Ok(data)
}

/// Reads the size of the colour cache and the Huffman codes. Only the main
/// image can have more than one group of codes.
fn read_metadata(
    br: &mut BitReader<'_>,
    memory: &mut Budget,
    xsize: usize,
    ysize: usize,
    is_level0: bool,
) -> Result<Metadata, DecodingError> {
    let mut color_cache = None;
    if br.read_flag() {
        let bits = br.read_bits(4);
        if !(1..=MAX_CACHE_BITS).contains(&bits) {
            return Err(DecodingError::InvalidColorCacheBits(bits as u8));
        }
        color_cache = Some(ColorCache::new(bits, memory)?);
    }
    let mut hdr = Metadata {
        color_cache,
        ..Metadata::EMPTY
    };
    read_huffman_codes(br, memory, &mut hdr, xsize, ysize, is_level0)?;
    // Only for tables that are used often and stay in the first-level cache.
    // With a colour cache, most pixels are in that and have no red to read.
    let num_groups = hdr.htree_groups.len();
    if hdr.color_cache.is_none()
        && num_groups <= MAX_PIXEL_TABLES
        && xsize * ysize >= num_groups * MIN_PIXELS_PER_PIXEL_TABLE
    {
        for group in &mut hdr.htree_groups {
            group.build_pixel_table(&hdr.huffman_tables, memory)?;
        }
    }
    Ok(hdr)
}

/// Marks a group of codes that no tile uses.
const UNMAPPED: u32 = u32::MAX;

/// The fewest bits of a group: five codes with a symbol of one bit.
const MIN_GROUP_BITS: u64 = 5 * 4;

/// `ReadHuffmanCodes`.
fn read_huffman_codes(
    br: &mut BitReader<'_>,
    memory: &mut Budget,
    hdr: &mut Metadata,
    xsize: usize,
    ysize: usize,
    allow_recursion: bool,
) -> Result<(), DecodingError> {
    let mut num_htree_groups_max = 1;
    let mut num_stored = 1;
    // The place each group is stored at, when not its own number.
    let mut mapping: Option<Vec<u32>> = None;

    if allow_recursion && br.read_flag() {
        let bits = MIN_HUFFMAN_BITS + br.read_bits(NUM_HUFFMAN_BITS);
        hdr.huffman_subsample_bits = bits;
        hdr.huffman_mask = (1 << bits) - 1;
        hdr.huffman_xsize = dsp::sub_sample_size(xsize, bits);
        let mut huffman_image = decode_sub_image(
            br,
            memory,
            hdr.huffman_xsize,
            dsp::sub_sample_size(ysize, bits),
        )?;
        for group in &mut huffman_image {
            // The group is in the red and green bytes.
            *group = (*group >> 8) & 0xffff;
            num_htree_groups_max = num_htree_groups_max.max(*group as usize + 1);
        }
        // With more groups than seems right, store only those in use, so that
        // a few high numbers do not take much memory.
        num_stored = num_htree_groups_max;
        if num_htree_groups_max > 1000 || num_htree_groups_max > xsize * ysize {
            memory.take::<u32>(num_htree_groups_max)?;
            let mut places = vec![UNMAPPED; num_htree_groups_max];
            let mut num_htree_groups = 0;
            for group in &mut huffman_image {
                let place = &mut places[*group as usize];
                if *place == UNMAPPED {
                    *place = num_htree_groups;
                    num_htree_groups += 1;
                }
                *group = *place;
            }
            num_stored = num_htree_groups as usize;
            mapping = Some(places);
        }
        hdr.huffman_image = huffman_image;
    }

    // Nothing is allocated for groups that the data is too short for.
    if br.eos() || br.num_bits_left() < num_htree_groups_max as u64 * MIN_GROUP_BITS {
        return Err(DecodingError::BitStreamError);
    }

    let color_cache_size = hdr.color_cache.as_ref().map_or(0, ColorCache::size);
    let mut code = CodeReader::new(ALPHABET_SIZE[GREEN] + color_cache_size, memory)?;
    if mapping.is_some() {
        memory.reserve_with_room(&mut hdr.htree_groups, num_stored, num_stored)?;
        hdr.htree_groups.resize(num_stored, HTreeGroup::EMPTY);
    }
    let color_cache_bits = color_cache_size.checked_ilog2().unwrap_or(0);
    hdr.huffman_tables
        .expect_groups(num_stored, color_cache_bits);
    for i in 0..num_htree_groups_max {
        match &mapping {
            None => {
                let group = read_htree_group(br, memory, &mut hdr.huffman_tables, &mut code)?;
                let room = num_stored.min(2 * hdr.htree_groups.len());
                memory.reserve_with_room(&mut hdr.htree_groups, 1, room)?;
                hdr.last_dist_symbol = hdr.last_dist_symbol.max(code.last_symbol());
                hdr.htree_groups.push(group);
            }
            Some(places) if places[i] != UNMAPPED => {
                let group = read_htree_group(br, memory, &mut hdr.huffman_tables, &mut code)?;
                hdr.htree_groups[places[i] as usize] = group;
                hdr.last_dist_symbol = hdr.last_dist_symbol.max(code.last_symbol());
            }
            Some(_) => {
                // Not used. The codes still have to be valid.
                for j in 0..HUFFMAN_CODES_PER_META_CODE {
                    read_huffman_code(br, j, &mut code)?;
                }
            }
        }
    }
    code.free(memory);
    if let Some(places) = mapping {
        memory.give_back::<u32>(places.len());
    }
    Ok(())
}

/// Reads the five codes of a group and builds their tables.
fn read_htree_group(
    br: &mut BitReader<'_>,
    memory: &mut Budget,
    tables: &mut HuffmanTables,
    code: &mut CodeReader,
) -> Result<HTreeGroup, DecodingError> {
    tables.reserve_group(memory)?;
    let mut group = HTreeGroup::EMPTY;
    let mut max_bits = 0;
    for (j, htree) in group.htrees.iter_mut().enumerate() {
        read_huffman_code(br, j, code)?;
        *htree = tables.build(code, memory)?;
        if j <= ALPHA {
            max_bits += code.max_length();
        }
    }

    let first = |tree: usize| tables.get(group.htrees[tree] as usize);
    let (green, red, blue, alpha) = (first(GREEN), first(RED), first(BLUE), first(ALPHA));
    let distance = first(DIST);
    group.is_trivial_literal = red.bits() == 0 && blue.bits() == 0 && alpha.bits() == 0;
    if group.is_trivial_literal {
        group.literal_arb =
            ((alpha.value() as u32) << 24) | ((red.value() as u32) << 16) | blue.value() as u32;
        if green.bits() == 0 && distance.bits() == 0 && green.value() < NUM_LITERAL_CODES {
            group.is_trivial_code = true;
            group.literal_arb |= (green.value() as u32) << 8;
        }
    }
    group.use_packed_table = !group.is_trivial_code && max_bits < HUFFMAN_PACKED_BITS;
    if group.use_packed_table {
        group.build_packed_table(tables);
    }
    Ok(group)
}

/// Reads code `j` of a group: `ReadHuffmanCode`. The size of the green
/// alphabet, the largest, depends on the colour cache.
fn read_huffman_code(
    br: &mut BitReader<'_>,
    j: usize,
    code: &mut CodeReader,
) -> Result<(), DecodingError> {
    let alphabet_size = match j {
        GREEN => code.max_symbols(),
        _ => ALPHABET_SIZE[j],
    };
    let simple_code = br.read_flag();
    let valid = if simple_code {
        // One or two symbols, given directly. In the distance alphabet they
        // can be ones it does not have, and those are ignored.
        let num_symbols = br.read_bits(1) + 1;
        let first_symbol_len_code = br.read_bits(1);
        let first = br.read_bits(if first_symbol_len_code == 0 { 1 } else { 8 });
        let second = (num_symbols == 2).then(|| br.read_bits(8));
        let known = |symbol: &u32| (*symbol as usize) < alphabet_size;
        code.set_symbols(
            Some(first).filter(known).map(|symbol| symbol as u16),
            second.filter(known).map(|symbol| symbol as u16),
        )
    } else {
        // The lengths are themselves coded.
        let mut code_length_code_lengths = [0; CODE_LENGTH_CODES];
        let num_codes = br.read_bits(4) as usize + 4;
        for &symbol in &CODE_LENGTH_CODE_ORDER[..num_codes] {
            code_length_code_lengths[symbol] = br.read_bits(3) as u8;
        }
        code.set_lengths(alphabet_size, |lengths| {
            read_huffman_code_lengths(br, &code_length_code_lengths, lengths)
        })?
    };
    if br.eos() {
        return Err(DecodingError::BitStreamError);
    }
    valid.ok_or(DecodingError::HuffmanError)
}

/// `ReadHuffmanCodeLengths`. `code_lengths` starts out all zero.
fn read_huffman_code_lengths(
    br: &mut BitReader<'_>,
    code_length_code_lengths: &[u8; CODE_LENGTH_CODES],
    code_lengths: &mut [u8],
) -> Result<(), DecodingError> {
    let num_symbols = code_lengths.len();
    let table = LengthsTable::new(code_length_code_lengths).ok_or(DecodingError::HuffmanError)?;

    let mut max_symbol = num_symbols;
    if br.read_flag() {
        let length_nbits = 2 + 2 * br.read_bits(3);
        max_symbol = 2 + br.read_bits(length_nbits) as usize;
        if max_symbol > num_symbols {
            return Err(DecodingError::BitStreamError);
        }
    }

    let mut prev_code_len = DEFAULT_CODE_LENGTH;
    let mut symbol = 0;
    // `max_symbol` counts the lengths and repeats read, not the symbols.
    for _ in 0..max_symbol {
        if symbol >= num_symbols {
            break;
        }
        br.fill_bit_window();
        let code = table.get(br.prefetch_bits());
        br.skip_bits(code.bits());
        if code.value() < CODE_LENGTH_LITERALS {
            let code_len = code.value() as u8;
            code_lengths[symbol] = code_len;
            symbol += 1;
            if code_len != 0 {
                prev_code_len = code_len;
            }
        } else {
            let (extra_bits, repeat_offset) = match code.value() {
                16 => (2, 3),
                17 => (3, 3),
                _ => (7, 11),
            };
            let repeat = br.read_bits(extra_bits) as usize + repeat_offset;
            let length = if code.value() == CODE_LENGTH_REPEAT_CODE {
                prev_code_len
            } else {
                0
            };
            code_lengths
                .get_mut(symbol..symbol + repeat)
                .ok_or(DecodingError::BitStreamError)?
                .fill(length);
            symbol += repeat;
        }
    }
    Ok(())
}

//------------------------------------------------------------------------------
// Pixels

/// `GetCopyDistance`, which is also `GetCopyLength`: the two are coded the
/// same way. `distance_symbol` is below [`NUM_DISTANCE_CODES`].
#[inline(always)]
fn get_copy_distance(distance_symbol: usize, br: &mut BitReader<'_>) -> usize {
    if distance_symbol < 4 {
        return distance_symbol + 1;
    }
    let extra_bits = ((distance_symbol - 2) >> 1) as u32;
    let offset = (2 + (distance_symbol & 1)) << extra_bits;
    offset + br.read_bits(extra_bits) as usize + 1
}

/// [`get_copy_distance`] without a branch, which would be hard to predict.
#[inline(always)]
fn get_copy_distance_ahead(distance_symbol: usize, ahead: &mut Lookahead<'_>) -> usize {
    let extra_bits = (distance_symbol.saturating_sub(2) >> 1) as u32;
    let offset = if distance_symbol < 2 {
        distance_symbol
    } else {
        (2 + (distance_symbol & 1)) << extra_bits
    };
    offset + ahead.read_bits(extra_bits) as usize + 1
}

/// `PlaneCodeToDistance`. `plane_code` is 1 or more.
#[inline(always)]
fn plane_code_to_distance(xsize: usize, plane_code: usize) -> usize {
    // Without a branch, which would be hard to predict.
    let near = plane_code <= CODE_TO_PLANE.len();
    let dist_code = CODE_TO_PLANE[(plane_code - 1).min(CODE_TO_PLANE.len() - 1)];
    let yoffset = usize::from(dist_code >> 4);
    let xoffset = usize::from(dist_code & 0xf);
    // Below 1 only in very narrow images.
    let near_dist = (yoffset * xsize + 8).saturating_sub(xoffset).max(1);
    let far_dist = plane_code.wrapping_sub(CODE_TO_PLANE.len());
    select_unpredictable(near, near_dist, far_dist)
}

/// Copies `length` elements to `pos` from `dist` before it, repeating the
/// pattern when the two overlap: `CopyBlock32b` and `CopyBlock8b`. Can also
/// write to some of the elements after them.
///
/// `1 <= dist <= pos` and `pos + length <= data.len()`.
#[inline(always)]
fn copy_block<T: Copy>(data: &mut [T], pos: usize, dist: usize, length: usize) {
    /// Copied at a time, which is less work than a call for a short copy.
    const STEP: usize = 8;
    let src = pos - dist;
    if dist >= STEP && length <= 8 * STEP && data.len() - pos >= length + STEP {
        for i in (0..length).step_by(STEP) {
            data.copy_within(src + i..src + i + STEP, pos + i);
        }
    } else if dist >= length {
        data.copy_within(src..src + length, pos);
    } else if dist == 1 {
        let value = data[src];
        data[pos..pos + length].fill(value);
    } else {
        // Each copy doubles the length of the pattern before `pos`.
        let mut copied = 0;
        while copied < length {
            let n = (dist + copied).min(length - copied);
            data.copy_within(src..src + n, pos + copied);
            copied += n;
        }
    }
}

/// No copy reaches further back: the largest distance symbol comes with 18
/// extra bits.
const MAX_DISTANCE: usize = 1 << 20;
/// Up to this many pixels, a window has room for more than twice those it has to
/// keep, so that they are moved less often.
const SMALL_WINDOW: usize = 1 << 17;
/// No copy is longer.
const MAX_LENGTH: usize = 1 << 12;

/// A pixel being decoded.
trait Pixel: Copy {
    /// Decodes up to the end of `run` or near the end of the data.
    fn decode_ahead(
        run: Run<'_, Self>,
        group: &HTreeGroup,
        tables: &HuffmanTables,
        ahead: &mut Lookahead<'_>,
    ) -> Result<usize, DecodingError>;

    /// Reads pixels for `out` until it is full or there is a green symbol that
    /// is not a literal. Gives the number of pixels and that symbol. Can also
    /// stop at the end of the data.
    fn read_literals(
        group: &HTreeGroup,
        tables: &HuffmanTables,
        br: &mut BitReader<'_>,
        out: &mut [Self],
    ) -> (usize, Option<usize>);

    fn insert_all(cache: &mut ColorCache, pixels: &[Self]);

    fn lookup(cache: &mut ColorCache, key: usize) -> Option<Self>;
}

/// All four channels.
impl Pixel for u32 {
    fn decode_ahead(
        run: Run<'_, u32>,
        group: &HTreeGroup,
        tables: &HuffmanTables,
        ahead: &mut Lookahead<'_>,
    ) -> Result<usize, DecodingError> {
        if group.is_trivial_code {
            run.data[run.pos..run.run_end].fill(group.literal_arb);
            if let Some(mut cache) = run.color_cache.and_then(ColorCache::as_small) {
                cache.expect(group.literal_arb);
            }
            return Ok(run.run_end);
        }
        if group.use_packed_table {
            return run.decode(group, tables, ahead, Packed(group));
        }
        let codes = Codes::new(group, tables).ok_or(DecodingError::HuffmanError)?;
        // Most images are opaque, and their alpha takes no bits.
        let alpha = codes.alpha[0];
        let opaque = alpha.bits() == 0;
        let only_alpha = (alpha.value() as u32) << 24;
        // An image with a colour cache has no pixel tables.
        if let Some(table) = &group.pixel_table {
            let first = Pairs { codes, table };
            return if group.is_trivial_literal {
                let literals = Green(OnlyPairs(first), group.literal_arb);
                run.decode_with(&mut NoCache, group, tables, ahead, literals)
            } else if opaque && table.has_blue() {
                let literals = Whole(first, only_alpha);
                run.decode_with(&mut NoCache, group, tables, ahead, literals)
            } else if opaque {
                let literals = Opaque(first, codes, only_alpha);
                run.decode_with(&mut NoCache, group, tables, ahead, literals)
            } else {
                let literals = Full(first, codes);
                run.decode_with(&mut NoCache, group, tables, ahead, literals)
            };
        }
        if group.is_trivial_literal {
            run.decode(group, tables, ahead, Green(codes, group.literal_arb))
        } else if opaque {
            run.decode(group, tables, ahead, Opaque(codes, codes, only_alpha))
        } else {
            run.decode(group, tables, ahead, Full(codes, codes))
        }
    }

    #[inline(always)]
    fn read_literals(
        group: &HTreeGroup,
        tables: &HuffmanTables,
        br: &mut BitReader<'_>,
        out: &mut [u32],
    ) -> (usize, Option<usize>) {
        // Past the end of the data this goes on with zeros, and the caller
        // finds out from the reader.
        if group.is_trivial_code {
            out.fill(group.literal_arb);
        } else if group.use_packed_table {
            for (i, pixel) in out.iter_mut().enumerate() {
                br.fill_bit_window();
                match group.read_packed_symbols(br) {
                    PackedSymbol::Literal(argb) => *pixel = argb,
                    PackedSymbol::NonLiteral(code) => return (i, Some(code)),
                }
            }
        } else if group.is_trivial_literal {
            for (i, pixel) in out.iter_mut().enumerate() {
                br.fill_bit_window();
                let code = tables.read_symbol(group.htrees[GREEN], br);
                if code >= NUM_LITERAL_CODES {
                    return (i, Some(code));
                }
                *pixel = group.literal_arb | ((code as u32) << 8);
            }
        } else {
            for (i, pixel) in out.iter_mut().enumerate() {
                br.fill_bit_window();
                let code = tables.read_symbol(group.htrees[GREEN], br);
                if code >= NUM_LITERAL_CODES {
                    return (i, Some(code));
                }
                let red = tables.read_symbol(group.htrees[RED], br);
                br.fill_bit_window();
                let blue = tables.read_symbol(group.htrees[BLUE], br);
                let alpha = tables.read_symbol(group.htrees[ALPHA], br);
                *pixel = ((alpha as u32) << 24)
                    | ((red as u32) << 16)
                    | ((code as u32) << 8)
                    | (blue as u32);
            }
        }
        (out.len(), None)
    }

    fn insert_all(cache: &mut ColorCache, pixels: &[u32]) {
        // These can be literals that a small cache was not told about.
        if let Some(mut small) = cache.as_small() {
            pixels.iter().for_each(|&pixel| small.insert(pixel));
        } else {
            cache.insert_all(pixels.iter().copied());
        }
    }

    fn lookup(cache: &mut ColorCache, key: usize) -> Option<u32> {
        cache.get(key)
    }
}

/// The rest of a tile's row, with what [`Pixel::decode_ahead`] needs to know
/// about the image.
struct Run<'a, P> {
    data: &'a mut [P],
    /// Places in `data`: the next pixel, the end of the run and the end of the
    /// image.
    pos: usize,
    run_end: usize,
    end: usize,
    width: usize,
    color_cache: Option<&'a mut ColorCache>,
    /// Pixels from here on are not in the colour cache yet.
    last_cached: &'a mut usize,
}

/// How to read the literals of a group.
trait Literals<P> {
    /// Reads a pixel, or gives a green symbol that is not a literal back as an
    /// error.
    ///
    /// There are 12 bits or more, and `ahead` can be refilled twice. There have
    /// to be as many bits left after a literal; for another symbol there can
    /// have been one refill, and only that symbol read since.
    fn read(&self, ahead: &mut Lookahead<'_>) -> Result<P, usize>;
}

impl Run<'_, u32> {
    /// [`Self::decode_with`] the colour cache there is, if any.
    #[inline(always)]
    fn decode(
        mut self,
        group: &HTreeGroup,
        tables: &HuffmanTables,
        ahead: &mut Lookahead<'_>,
        literals: impl Literals<u32>,
    ) -> Result<usize, DecodingError> {
        match self.color_cache.take() {
            Some(cache) => match cache.as_small() {
                Some(mut small) => self.decode_with(&mut small, group, tables, ahead, literals),
                None => self.decode_with(cache, group, tables, ahead, literals),
            },
            None => self.decode_with(&mut NoCache, group, tables, ahead, literals),
        }
    }
}

impl<P: Pixel> Run<'_, P> {
    /// Decodes literals, and what is between them. Gives the place after the
    /// last pixel, which is past the end of the run if a copy goes over it, and
    /// before it only near the end of the data.
    ///
    /// Out of line, so that each kind of literal gets a loop with the registers
    /// to itself.
    #[inline(never)]
    fn decode_with<C: Cache<P>>(
        self,
        cache: &mut C,
        group: &HTreeGroup,
        tables: &HuffmanTables,
        ahead: &mut Lookahead<'_>,
        literals: impl Literals<P>,
    ) -> Result<usize, DecodingError> {
        let Run {
            data,
            mut pos,
            run_end,
            end,
            width,
            last_cached,
            ..
        } = self;
        let distances = tables
            .root(group.htrees[DIST])
            .ok_or(DecodingError::HuffmanError)?;
        while pos < run_end {
            let mut other = None;
            let mut num_pixels = 0;
            // Whether the cache has all pixels so far.
            let is_cached = !C::KEEPS_COLORS || *last_cached == pos;
            for pixel in &mut data[pos..run_end] {
                if !ahead.can_refill() {
                    if C::KEEPS_COLORS && is_cached {
                        *last_cached += num_pixels;
                    }
                    return Ok(pos + num_pixels);
                }
                *pixel = match literals.read(ahead) {
                    Ok(value) => {
                        if is_cached {
                            cache.insert(value);
                        } else {
                            cache.expect(value);
                        }
                        value
                    }
                    Err(code) if is_cached && code >= LEN_CODE_LIMIT => {
                        // Not `ok_or`: dropping its error for every colour is
                        // slow.
                        let Some(value) = cache.get(code - LEN_CODE_LIMIT) else {
                            return Err(DecodingError::BitStreamError);
                        };
                        cache.insert(value);
                        value
                    }
                    Err(code) => {
                        other = Some(code);
                        break;
                    }
                };
                num_pixels += 1;
            }
            pos += num_pixels;
            if C::KEEPS_COLORS && is_cached {
                *last_cached = pos;
            }
            let Some(code) = other else {
                break;
            };
            if code >= LEN_CODE_LIMIT {
                // The first cached colour after a copy.
                cache.insert_all(data[*last_cached..pos].iter().copied());
                let Some(value) = cache.get(code - LEN_CODE_LIMIT) else {
                    return Err(DecodingError::BitStreamError);
                };
                cache.insert(value);
                data[pos] = value;
                pos += 1;
                *last_cached = pos;
                continue;
            }
            let length_symbol = code - NUM_LITERAL_CODES;

            // A copy of earlier pixels. The length takes at most 10 bits and
            // the distance's symbol 15, after 15 for green.
            let length = get_copy_distance_ahead(length_symbol, ahead);
            let entry = root_entry(distances, ahead);
            let dist_symbol = tables.finish_symbol(group.htrees[DIST], entry, ahead);
            ahead.refill();
            let dist_code = get_copy_distance_ahead(dist_symbol, ahead);
            let dist = plane_code_to_distance(width, dist_code);
            if pos < dist || end - pos < length {
                return Err(DecodingError::BitStreamError);
            }
            copy_block(data, pos, dist, length);
            pos += length;
        }
        Ok(pos)
    }
}

/// The first levels of a group's tables.
#[derive(Clone, Copy)]
struct Codes<'a> {
    htrees: [u32; HUFFMAN_CODES_PER_META_CODE],
    tables: &'a HuffmanTables,
    green: &'a RootTable,
    red: &'a RootTable,
    blue: &'a RootTable,
    alpha: &'a RootTable,
}

impl<'a> Codes<'a> {
    #[inline(always)]
    fn new(group: &HTreeGroup, tables: &'a HuffmanTables) -> Option<Self> {
        Some(Self {
            htrees: group.htrees,
            tables,
            green: tables.root(group.htrees[GREEN])?,
            red: tables.root(group.htrees[RED])?,
            blue: tables.root(group.htrees[BLUE])?,
            alpha: tables.root(group.htrees[ALPHA])?,
        })
    }

    #[inline(always)]
    fn read_blue(&self, ahead: &mut Lookahead<'_>) -> u32 {
        let entry = root_entry(self.blue, ahead);
        self.tables.finish_symbol(self.htrees[BLUE], entry, ahead) as u32
    }

    #[inline(always)]
    fn read_alpha(&self, ahead: &mut Lookahead<'_>) -> u32 {
        let entry = root_entry(self.alpha, ahead);
        (self.tables.finish_symbol(self.htrees[ALPHA], entry, ahead) as u32) << 24
    }
}

/// Reads the start of a pixel. Each function refills once, after loading an
/// entry, and gives a green symbol that is not a literal back as an error.
trait First {
    /// Green, in its place in the pixel. If red takes no bits, it can be there
    /// too.
    fn green(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize>;

    /// Green and red, in their places.
    fn green_and_red(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize>;
}

/// One after the other.
impl First for Codes<'_> {
    #[inline(always)]
    fn green(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize> {
        let entry = root_entry(self.green, ahead);
        ahead.refill();
        let code = self.tables.finish_symbol(self.htrees[GREEN], entry, ahead);
        if code >= NUM_LITERAL_CODES {
            return Err(code);
        }
        Ok((code as u32) << 8)
    }

    #[inline(always)]
    fn green_and_red(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize> {
        let green = self.green(ahead)?;
        let entry = root_entry(self.red, ahead);
        let red = self.tables.finish_symbol(self.htrees[RED], entry, ahead) as u32;
        Ok((red << 16) | green)
    }
}

/// Both from one entry, if they are short enough.
#[derive(Clone, Copy)]
struct Pairs<'a> {
    codes: Codes<'a>,
    table: &'a PixelTable,
}

impl First for Pairs<'_> {
    #[inline(always)]
    fn green(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize> {
        self.green_and_red(ahead)
    }

    #[inline(always)]
    fn green_and_red(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize> {
        let entry = self.table.get(ahead.bits());
        if entry.is_literal() {
            ahead.refill();
            ahead.skip_bits(entry.bits());
            return Ok(entry.pixel());
        }
        self.other(entry, ahead)
    }
}

/// Green from one entry of a table that has only that.
#[derive(Clone, Copy)]
struct OnlyPairs<'a>(Pairs<'a>);

impl First for OnlyPairs<'_> {
    #[inline(always)]
    fn green(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize> {
        let entry = self.0.table.get_green(ahead.bits());
        if entry.is_literal() {
            ahead.refill();
            ahead.skip_bits(entry.bits());
            return Ok(entry.pixel());
        }
        self.0.other(entry, ahead)
    }

    #[inline(always)]
    fn green_and_red(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize> {
        self.green(ahead)
    }
}

impl Pairs<'_> {
    /// Reads what an entry that is not a literal stands for.
    #[inline(always)]
    fn other(&self, entry: PixelEntry, ahead: &mut Lookahead<'_>) -> Result<u32, usize> {
        if let Some(code) = entry.non_literal() {
            ahead.refill();
            ahead.skip_bits(entry.bits());
            return Err(code);
        }
        let pixel = self.codes.green_and_red(ahead)?;
        ahead.refill();
        Ok(pixel)
    }
}

/// Pixels where alpha takes no bits, with that alpha in its place, from one
/// entry if they are short enough.
struct Whole<'a>(Pairs<'a>, u32);

impl Literals<u32> for Whole<'_> {
    #[inline(always)]
    fn read(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize> {
        let Self(pairs, alpha) = self;
        let entry = pairs.table.get(ahead.bits());
        if entry.has_blue() {
            ahead.refill();
            ahead.skip_bits(entry.bits());
            return Ok(entry.pixel() | alpha);
        }
        let pixel = if entry.is_literal() {
            ahead.refill();
            ahead.skip_bits(entry.bits());
            entry.pixel()
        } else {
            pairs.other(entry, ahead)?
        };
        Ok(pixel | pairs.codes.read_blue(ahead) | alpha)
    }
}

/// Whole pixels from one table: [`HTreeGroup::use_packed_table`].
struct Packed<'a>(&'a HTreeGroup);

impl Literals<u32> for Packed<'_> {
    #[inline(always)]
    fn read(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize> {
        ahead.refill();
        let (symbol, bits) = self.0.packed_symbol(ahead.bits() as u32);
        ahead.skip_bits(bits);
        match symbol {
            PackedSymbol::Literal(argb) => Ok(argb),
            PackedSymbol::NonLiteral(code) => Err(code),
        }
    }
}

/// Pixels where only green takes bits, with the rest of them.
struct Green<F>(F, u32);

impl<F: First> Literals<u32> for Green<F> {
    #[inline(always)]
    fn read(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize> {
        Ok(self.0.green(ahead)? | self.1)
    }
}

/// The same, without the rest.
struct OnlyGreen<F>(F);

impl<F: First> Literals<u8> for OnlyGreen<F> {
    #[inline(always)]
    fn read(&self, ahead: &mut Lookahead<'_>) -> Result<u8, usize> {
        Ok((self.0.green(ahead)? >> 8) as u8)
    }
}

/// Pixels where alpha takes no bits, with that alpha in its place.
struct Opaque<'a, F>(F, Codes<'a>, u32);

impl<F: First> Literals<u32> for Opaque<'_, F> {
    #[inline(always)]
    fn read(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize> {
        let pixel = self.0.green_and_red(ahead)?;
        Ok(pixel | self.1.read_blue(ahead) | self.2)
    }
}

/// Pixels with a code for each channel.
struct Full<'a, F>(F, Codes<'a>);

impl<F: First> Literals<u32> for Full<'_, F> {
    #[inline(always)]
    fn read(&self, ahead: &mut Lookahead<'_>) -> Result<u32, usize> {
        let pixel = self.0.green_and_red(ahead)?;
        ahead.refill();
        Ok(pixel | self.1.read_blue(ahead) | self.1.read_alpha(ahead))
    }
}

/// Only green, for images where [`Metadata::is_8b_optimizable`] or
/// [`Metadata::has_only_green`].
impl Pixel for u8 {
    fn decode_ahead(
        mut run: Run<'_, u8>,
        group: &HTreeGroup,
        tables: &HuffmanTables,
        ahead: &mut Lookahead<'_>,
    ) -> Result<usize, DecodingError> {
        let codes = Codes::new(group, tables).ok_or(DecodingError::HuffmanError)?;
        if let Some(table) = &group.pixel_table {
            let literals = OnlyGreen(OnlyPairs(Pairs { codes, table }));
            return run.decode_with(&mut NoCache, group, tables, ahead, literals);
        }
        let literals = OnlyGreen(codes);
        let Some(cache) = run.color_cache.take() else {
            return run.decode_with(&mut NoCache, group, tables, ahead, literals);
        };
        let rest = cache.rest;
        if let Some(mut small) = cache.as_small() {
            let mut cache = GreenCache(&mut small, rest);
            run.decode_with(&mut cache, group, tables, ahead, literals)
        } else {
            let mut cache = GreenCache(cache, rest);
            run.decode_with(&mut cache, group, tables, ahead, literals)
        }
    }

    #[inline(always)]
    fn read_literals(
        group: &HTreeGroup,
        tables: &HuffmanTables,
        br: &mut BitReader<'_>,
        out: &mut [u8],
    ) -> (usize, Option<usize>) {
        for (i, pixel) in out.iter_mut().enumerate() {
            // What was read past the end matters only to the pixels after it.
            if br.is_end_of_stream() {
                return (i, None);
            }
            br.fill_bit_window();
            let code = tables.read_symbol(group.htrees[GREEN], br);
            if code >= NUM_LITERAL_CODES {
                return (i, Some(code));
            }
            *pixel = code as u8;
        }
        (out.len(), None)
    }

    fn insert_all(cache: &mut ColorCache, pixels: &[u8]) {
        let rest = cache.rest;
        // These can be literals that a small cache was not told about.
        if let Some(mut small) = cache.as_small() {
            let mut cache = GreenCache(&mut small, rest);
            pixels.iter().for_each(|&pixel| cache.insert(pixel));
        } else {
            GreenCache(cache, rest).insert_all(pixels.iter().copied());
        }
    }

    fn lookup(cache: &mut ColorCache, key: usize) -> Option<u8> {
        let rest = cache.rest;
        GreenCache(cache, rest).get(key)
    }
}

/// Decodes an entropy-coded image of `num_pixels` pixels in rows of `width`:
/// `DecodeImageData`.
///
/// `data` has room for the whole image, or [`Metadata::window_len`] pixels.
/// `process_rows` gets the number of the first of up to
/// [`NUM_ARGB_CACHE_ROWS`] rows and their pixels, from the first row to the
/// last. It may change them, and gets them once no copy can reach them if `keep`
/// is [`Metadata::longest_distance`]. That needs room for the whole image. With 0 it gets them
/// as soon as they are there.
fn decode_image_data<P: Pixel>(
    br: &mut BitReader<'_>,
    hdr: &mut Metadata,
    data: &mut [P],
    width: usize,
    num_pixels: usize,
    keep: usize,
    process_rows: &mut dyn FnMut(usize, &mut [P]),
) -> Result<(), DecodingError> {
    let mut color_cache = hdr.color_cache.take();
    let hdr = &*hdr;
    // Not for whole pixels, as in libwebp.
    let may_end_late = hdr.may_end_late && size_of::<P>() == 1;
    let num_kept = hdr.num_kept(width);
    let tables = &hdr.huffman_tables;
    let mask = hdr.huffman_mask;
    let mut row = 0;
    let mut col = 0;
    // These are places in `data`, and `end` is past it when the rest of the
    // image does not fit.
    let mut pos = 0;
    let mut end = num_pixels;
    // Where the rows not processed yet start.
    let mut unprocessed = 0;
    // Pixels from here on are not in the colour cache yet. After a copy they
    // are put there when it is read, as in libwebp, which may be never.
    let mut last_cached = 0;
    // A copy, so that it can stay in registers.
    let mut reader = *br;

    let mut first_row = 0;
    let mut process = |data: &mut [P], unprocessed: &mut usize, end_row: usize| {
        while first_row < end_row {
            let rows = NUM_ARGB_CACHE_ROWS.min(end_row - first_row);
            let pixels = &mut data[*unprocessed..][..rows * width];
            process_rows(first_row, pixels);
            *unprocessed += pixels.len();
            first_row += rows;
        }
    };

    while pos < end {
        let htree_group = hdr.htree_group_for_pos(col, row)?;
        // To the end of the tile or of the row.
        let run_end = pos + (col | mask).min(width - 1) - col + 1;
        let start = pos;
        if let Some(mut ahead) = Lookahead::new(&reader) {
            let run = Run {
                data,
                pos,
                run_end,
                end,
                width,
                color_cache: color_cache.as_mut(),
                last_cached: &mut last_cached,
            };
            pos = P::decode_ahead(run, htree_group, tables, &mut ahead)?;
            ahead.finish(&mut reader);
        }
        if pos < run_end {
            // Close to the end of the data, up to the next symbol that is not
            // a literal.
            let out = &mut data[pos..run_end];
            let (num_literals, code) = P::read_literals(htree_group, tables, &mut reader, out);
            pos += num_literals;
            if num_literals > 0
                && let Some(color_cache) = &mut color_cache
            {
                P::insert_all(color_cache, &data[last_cached..pos]);
                last_cached = pos;
            }
            if let Some(code) = code {
                if code < LEN_CODE_LIMIT {
                    // A copy of earlier pixels.
                    let length = get_copy_distance(code - NUM_LITERAL_CODES, &mut reader);
                    let dist_symbol = tables.read_symbol(htree_group.htrees[DIST], &mut reader);
                    reader.fill_bit_window();
                    let dist_code = get_copy_distance(dist_symbol, &mut reader);
                    let dist = plane_code_to_distance(width, dist_code);
                    if pos < dist || end - pos < length {
                        return Err(DecodingError::BitStreamError);
                    }
                    copy_block(data, pos, dist, length);
                    pos += length;
                } else {
                    if let Some(color_cache) = &mut color_cache {
                        P::insert_all(color_cache, &data[last_cached..pos]);
                        last_cached = pos;
                    }
                    data[pos] = color_cache
                        .as_mut()
                        .and_then(|cache| P::lookup(cache, code - LEN_CODE_LIMIT))
                        .ok_or(DecodingError::BitStreamError)?;
                    pos += 1;
                }
            }
            if reader.is_end_of_stream() && (pos < end || !may_end_late) {
                return Err(DecodingError::BitStreamError);
            }
        }
        col += pos - start;

        while col >= width {
            col -= width;
            row += 1;
            if row % NUM_ARGB_CACHE_ROWS == 0 {
                let mut end_row = row;
                if keep > 0 {
                    let rows = pos.saturating_sub(keep) / width;
                    end_row = rows - rows % NUM_ARGB_CACHE_ROWS;
                    if last_cached < end_row * width
                        && let Some(color_cache) = &mut color_cache
                    {
                        P::insert_all(color_cache, &data[last_cached..pos]);
                        last_cached = pos;
                    }
                }
                process(data, &mut unprocessed, end_row);
            }
        }

        // Make room for a row of literals and a copy.
        if end > data.len() && data.len() - pos < width + MAX_LENGTH {
            if let Some(color_cache) = &mut color_cache {
                P::insert_all(color_cache, &data[last_cached..pos]);
            }
            let start = pos - num_kept;
            data.copy_within(start..pos, 0);
            pos -= start;
            end -= start;
            unprocessed -= start;
            last_cached = pos;
        }
    }

    *br = reader;
    // The rows after the last multiple.
    process(data, &mut unprocessed, row);
    Ok(())
}
