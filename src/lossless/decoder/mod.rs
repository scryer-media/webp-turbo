// Ported from libwebp 1.6.0 (4fa2191): src/dec/vp8l_dec.c.
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; incremental decoding,
// cropping, scaling and YUV output are left out; failures are errors at the
// point they are found instead of a status; storage for Huffman codes grows as
// they are read; alpha comes out unfiltered.

//! Decoding of lossless WebP images
//!
//! [Lossless spec](https://developers.google.com/speed/webp/docs/webp_lossless_bitstream_specification)

mod bit_reader;
mod color_cache;
mod huffman;
#[cfg(test)]
mod tests;

use std::io::Read;

use super::{CODE_LENGTH_CODE_ORDER, CODE_LENGTH_CODES};
use crate::decoder::DecodingError;
use crate::dsp::lossless::{self as dsp, Kernels, Source, Transform, TransformType};
use crate::dsp::picture::alpha;
use bit_reader::BitReader;
use color_cache::{ColorCache, MAX_CACHE_BITS};
use huffman::{
    ALPHA, BLUE, DIST, GREEN, HTreeGroup, HUFFMAN_CODES_PER_META_CODE, HUFFMAN_PACKED_BITS,
    HUFFMAN_TABLE_BITS, HuffmanTables, LENGTHS_TABLE_BITS, NUM_LITERAL_CODES, PackedSymbol, RED,
    huffman_table_size,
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

const CODE_LENGTH_LITERALS: u16 = 16;
const CODE_LENGTH_REPEAT_CODE: u16 = 16;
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
pub(crate) struct LosslessDecoder<R> {
    reader: R,
}

impl<R: Read> LosslessDecoder<R> {
    /// Creates a decoder for the data `r` gives, all of which it reads.
    pub(crate) const fn new(r: R) -> Self {
        Self { reader: r }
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
            let num_pixels = num_pixels(width, height)?;
            let buf = output_rows(buf, num_pixels, 4)?;
            self.decode_alpha(width, height, &mut buf[..num_pixels])?;
            // Spread the bytes out from the last, which never overtakes the
            // ones still to move.
            for i in (0..num_pixels).rev() {
                let alpha = buf[i];
                buf[4 * i..4 * i + 4].copy_from_slice(&[0, alpha, 0, 0xff]);
            }
            Ok(())
        } else {
            self.decode_image(width, height, buf, 4, dsp::convert_bgra_to_rgba)
        }
    }

    /// Decodes a frame to RGB, dropping its alpha.
    pub(crate) fn decode_frame_rgb(
        &mut self,
        width: u32,
        height: u32,
        buf: &mut [u8],
    ) -> Result<(), DecodingError> {
        self.decode_image(width, height, buf, 3, dsp::convert_bgra_to_rgb)
    }

    /// Decodes the data of an alpha chunk, one byte per pixel and with its
    /// filter still applied: `VP8LDecodeAlphaHeader` and
    /// `VP8LDecodeAlphaImageStream`.
    pub(crate) fn decode_alpha(
        &mut self,
        width: u32,
        height: u32,
        alpha: &mut [u8],
    ) -> Result<(), DecodingError> {
        let alpha = output_rows(alpha, num_pixels(width, height)?, 1)?;
        let (width, height) = (width as usize, height as usize);
        let mut data = Vec::new();
        self.reader.read_to_end(&mut data)?;

        let mut dec = Decoder::new(&data);
        dec.read_header(width, height)?;
        // Paletted alpha with no colour cache, a frequent case, needs only the
        // green symbols and one byte per pixel.
        if let [transform] = &dec.transforms[..]
            && transform.kind == TransformType::ColorIndexing
            && dec.hdr.is_8b_optimizable()
        {
            decode_paletted_alpha(&mut dec.br, &dec.hdr, transform, dec.width, height, alpha)
        } else {
            // Alpha is stored in the green channel.
            let extract_green = alpha::kernels().extract_green;
            dec.decode_rows(width, height, &mut |first_row, rows| {
                let out = &mut alpha[first_row * width..][..rows.len()];
                extract_green(rows, out);
            })
        }
    }

    /// `VP8LDecodeHeader` and `VP8LDecodeImage`.
    fn decode_image(
        &mut self,
        width: u32,
        height: u32,
        buf: &mut [u8],
        bytes_per_pixel: usize,
        convert: fn(&Kernels, &[u32], &mut [u8]),
    ) -> Result<(), DecodingError> {
        let buf = output_rows(buf, num_pixels(width, height)?, bytes_per_pixel)?;
        let mut data = Vec::new();
        self.reader.read_to_end(&mut data)?;

        let mut dec = Decoder::new(&data);
        if data.len() < FRAME_HEADER_SIZE {
            return Err(DecodingError::BitStreamError);
        }
        dec.read_image_info(width, height)?;
        let (width, height) = (width as usize, height as usize);
        dec.read_header(width, height)?;
        let kernels = dsp::kernels();
        dec.decode_rows(width, height, &mut |first_row, rows| {
            let out = &mut buf[first_row * width * bytes_per_pixel..];
            convert(kernels, rows, out);
        })
    }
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

    /// Whether only the green symbols take any bits: `Is8bOptimizable`.
    fn is_8b_optimizable(&self) -> bool {
        self.color_cache.is_none() && self.htree_groups.iter().all(|g| g.is_trivial_literal)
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
}

impl<'a> Decoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            br: BitReader::new(data),
            transforms: Vec::new(),
            width: 0,
            hdr: Metadata::EMPTY,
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
        self.hdr = read_metadata(&mut self.br, self.width, height, true)?;
        Ok(())
    }

    /// `ReadTransform`.
    fn read_transform(&mut self, ysize: usize) -> Result<(), DecodingError> {
        let br = &mut self.br;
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
                let colors = decode_sub_image(br, num_colors, 1)?;
                (bits, expand_color_map(colors, bits))
            }
            TransformType::SubtractGreen => (0, Vec::new()),
        };
        self.transforms.push(Transform {
            kind,
            bits,
            xsize,
            ysize,
            data,
        });
        Ok(())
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
        let mut pixels = vec![0u32; width * height];
        // The rows being transformed, after one that holds the last of the
        // batch before them for the predictor transform.
        let mut argb_cache = if self.transforms.is_empty() {
            Vec::new()
        } else {
            vec![0u32; final_width * (1 + NUM_ARGB_CACHE_ROWS)]
        };
        let kernels = dsp::kernels();
        let transforms = &self.transforms;
        let mut last_row = 0;
        decode_image_data(
            &mut self.br,
            &mut self.hdr,
            &mut pixels,
            width,
            &mut |pixels, row| {
                if row <= last_row {
                    return;
                }
                let mut source = Source::Rows(&pixels[width * last_row..width * row]);
                for transform in transforms.iter().rev() {
                    dsp::inverse_transform(
                        kernels,
                        transform,
                        last_row,
                        row,
                        source,
                        &mut argb_cache,
                        final_width,
                    );
                    source = Source::InPlace;
                }
                match source {
                    Source::Rows(rows) => emit(last_row, rows),
                    Source::InPlace => {
                        let rows = &argb_cache[final_width..][..final_width * (row - last_row)];
                        emit(last_row, rows);
                    }
                }
                last_row = row;
            },
        )
    }
}

/// Undoes the difference coding of a colour map and extends it with
/// transparent black to every value a packed index can have:
/// `ExpandColorMap`.
fn expand_color_map(mut colors: Vec<u32>, bits: u32) -> Vec<u32> {
    let mut previous = [0u8; 4];
    for color in &mut colors {
        let delta = color.to_le_bytes();
        for (sum, delta) in previous.iter_mut().zip(delta) {
            *sum = sum.wrapping_add(delta);
        }
        *color = u32::from_le_bytes(previous);
    }
    colors.resize(1 << (8 >> bits), 0);
    colors
}

/// Reads an image that has no transforms or groups of codes of its own:
/// `DecodeImageStream` below level 0.
fn decode_sub_image(
    br: &mut BitReader<'_>,
    xsize: usize,
    ysize: usize,
) -> Result<Vec<u32>, DecodingError> {
    let mut hdr = read_metadata(br, xsize, ysize, false)?;
    let mut data = vec![0; xsize * ysize];
    decode_image_data(br, &mut hdr, &mut data, xsize, &mut |_, _| {})?;
    Ok(data)
}

/// Reads the size of the colour cache and the Huffman codes. Only the main
/// image can have more than one group of codes.
fn read_metadata(
    br: &mut BitReader<'_>,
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
        color_cache = Some(ColorCache::new(bits));
    }
    let mut hdr = Metadata {
        color_cache,
        ..Metadata::EMPTY
    };
    read_huffman_codes(br, &mut hdr, xsize, ysize, is_level0)?;
    Ok(hdr)
}

/// Marks a group of codes that no tile uses.
const UNMAPPED: u32 = u32::MAX;

/// `ReadHuffmanCodes`.
fn read_huffman_codes(
    br: &mut BitReader<'_>,
    hdr: &mut Metadata,
    xsize: usize,
    ysize: usize,
    allow_recursion: bool,
) -> Result<(), DecodingError> {
    let mut num_htree_groups_max = 1;
    // The place each group is stored at, when not its own number.
    let mut mapping: Option<Vec<u32>> = None;

    if allow_recursion && br.read_flag() {
        let bits = MIN_HUFFMAN_BITS + br.read_bits(NUM_HUFFMAN_BITS);
        hdr.huffman_subsample_bits = bits;
        hdr.huffman_mask = (1 << bits) - 1;
        hdr.huffman_xsize = dsp::sub_sample_size(xsize, bits);
        let mut huffman_image =
            decode_sub_image(br, hdr.huffman_xsize, dsp::sub_sample_size(ysize, bits))?;
        for group in &mut huffman_image {
            // The group is in the red and green bytes.
            *group = (*group >> 8) & 0xffff;
            num_htree_groups_max = num_htree_groups_max.max(*group as usize + 1);
        }
        // With more groups than seems right, store only those in use, so that
        // a few high numbers do not take much memory.
        if num_htree_groups_max > 1000 || num_htree_groups_max > xsize * ysize {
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
            hdr.htree_groups = vec![HTreeGroup::EMPTY; num_htree_groups as usize];
            mapping = Some(places);
        }
        hdr.huffman_image = huffman_image;
    }

    if br.eos() {
        return Err(DecodingError::BitStreamError);
    }

    let color_cache_size = hdr.color_cache.as_ref().map_or(0, ColorCache::size);
    let mut code_lengths = vec![0; ALPHABET_SIZE[GREEN] + color_cache_size];
    for i in 0..num_htree_groups_max {
        match &mapping {
            None => {
                let group = read_htree_group(br, &mut hdr.huffman_tables, &mut code_lengths)?;
                hdr.htree_groups.push(group);
            }
            Some(places) if places[i] != UNMAPPED => {
                let group = read_htree_group(br, &mut hdr.huffman_tables, &mut code_lengths)?;
                hdr.htree_groups[places[i] as usize] = group;
            }
            Some(_) => {
                // Not used. The codes still have to be valid.
                for j in 0..HUFFMAN_CODES_PER_META_CODE {
                    let alphabet_size = alphabet_size(j, code_lengths.len());
                    read_huffman_code(br, alphabet_size, &mut code_lengths)?;
                    huffman_table_size(HUFFMAN_TABLE_BITS, &code_lengths[..alphabet_size])
                        .ok_or(DecodingError::HuffmanError)?;
                }
            }
        }
    }
    Ok(())
}

/// The number of symbols of code `j`, given that of the green one, which
/// depends on the colour cache.
fn alphabet_size(j: usize, green: usize) -> usize {
    if j == GREEN { green } else { ALPHABET_SIZE[j] }
}

/// Reads the five codes of a group and builds their tables. `code_lengths` has
/// room for the green alphabet, which is the largest.
fn read_htree_group(
    br: &mut BitReader<'_>,
    tables: &mut HuffmanTables,
    code_lengths: &mut [u8],
) -> Result<HTreeGroup, DecodingError> {
    let mut group = HTreeGroup::EMPTY;
    let mut max_bits = 0;
    for (j, htree) in group.htrees.iter_mut().enumerate() {
        let alphabet_size = alphabet_size(j, code_lengths.len());
        read_huffman_code(br, alphabet_size, code_lengths)?;
        let code_lengths = &code_lengths[..alphabet_size];
        *htree = tables
            .build(HUFFMAN_TABLE_BITS, code_lengths)
            .ok_or(DecodingError::HuffmanError)?;
        if j <= ALPHA {
            max_bits += code_lengths.iter().copied().max().map_or(0, u32::from);
        }
    }

    let first = |tree: usize| tables.get(group.htrees[tree] as usize);
    let (green, red, blue, alpha) = (first(GREEN), first(RED), first(BLUE), first(ALPHA));
    let distance = first(DIST);
    group.is_trivial_literal = red.bits == 0 && blue.bits == 0 && alpha.bits == 0;
    if group.is_trivial_literal {
        group.literal_arb =
            (u32::from(alpha.value) << 24) | (u32::from(red.value) << 16) | u32::from(blue.value);
        if green.bits == 0 && distance.bits == 0 && usize::from(green.value) < NUM_LITERAL_CODES {
            group.is_trivial_code = true;
            group.literal_arb |= u32::from(green.value) << 8;
        }
    }
    group.use_packed_table = !group.is_trivial_code && max_bits < HUFFMAN_PACKED_BITS;
    if group.use_packed_table {
        group.build_packed_table(tables);
    }
    Ok(group)
}

/// Reads the lengths of a code into `code_lengths[..alphabet_size]`:
/// `ReadHuffmanCode`. `code_lengths` has 256 entries or more.
fn read_huffman_code(
    br: &mut BitReader<'_>,
    alphabet_size: usize,
    code_lengths: &mut [u8],
) -> Result<(), DecodingError> {
    let simple_code = br.read_flag();
    code_lengths[..alphabet_size].fill(0);
    if simple_code {
        // One or two symbols, given directly. In the distance alphabet they
        // can be ones it does not have, and those are ignored.
        let num_symbols = br.read_bits(1) + 1;
        let first_symbol_len_code = br.read_bits(1);
        let first = br.read_bits(if first_symbol_len_code == 0 { 1 } else { 8 });
        let second = (num_symbols == 2).then(|| br.read_bits(8));
        for symbol in std::iter::once(first).chain(second) {
            if let Some(length) = code_lengths[..alphabet_size].get_mut(symbol as usize) {
                *length = 1;
            }
        }
    } else {
        // The lengths are themselves coded.
        let mut code_length_code_lengths = [0; CODE_LENGTH_CODES];
        let num_codes = br.read_bits(4) as usize + 4;
        for &symbol in &CODE_LENGTH_CODE_ORDER[..num_codes] {
            code_length_code_lengths[symbol] = br.read_bits(3) as u8;
        }
        read_huffman_code_lengths(
            br,
            &code_length_code_lengths,
            &mut code_lengths[..alphabet_size],
        )?;
    }
    if br.eos() {
        return Err(DecodingError::BitStreamError);
    }
    Ok(())
}

/// `ReadHuffmanCodeLengths`. `code_lengths` starts out all zero.
fn read_huffman_code_lengths(
    br: &mut BitReader<'_>,
    code_length_code_lengths: &[u8; CODE_LENGTH_CODES],
    code_lengths: &mut [u8],
) -> Result<(), DecodingError> {
    let num_symbols = code_lengths.len();
    let mut tables = HuffmanTables::new();
    tables
        .build(LENGTHS_TABLE_BITS, code_length_code_lengths)
        .ok_or(DecodingError::HuffmanError)?;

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
        let code = tables.get(br.prefetch_bits() as usize & ((1 << LENGTHS_TABLE_BITS) - 1));
        br.skip_bits(u32::from(code.bits));
        if code.value < CODE_LENGTH_LITERALS {
            let code_len = code.value as u8;
            code_lengths[symbol] = code_len;
            symbol += 1;
            if code_len != 0 {
                prev_code_len = code_len;
            }
        } else {
            let (extra_bits, repeat_offset) = match code.value {
                16 => (2, 3),
                17 => (3, 3),
                _ => (7, 11),
            };
            let repeat = br.read_bits(extra_bits) as usize + repeat_offset;
            let length = if code.value == CODE_LENGTH_REPEAT_CODE {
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

/// `PlaneCodeToDistance`. `plane_code` is 1 or more.
#[inline(always)]
fn plane_code_to_distance(xsize: usize, plane_code: usize) -> usize {
    match CODE_TO_PLANE.get(plane_code - 1) {
        None => plane_code - CODE_TO_PLANE.len(),
        Some(&dist_code) => {
            let yoffset = usize::from(dist_code >> 4);
            let xoffset = usize::from(dist_code & 0xf);
            // Below 1 only in very narrow images.
            (yoffset * xsize + 8).saturating_sub(xoffset).max(1)
        }
    }
}

/// Copies `length` elements to `pos` from `dist` before it, repeating the
/// pattern when the two overlap: `CopyBlock32b` and `CopyBlock8b`.
///
/// `1 <= dist <= pos` and `pos + length <= data.len()`.
#[inline(always)]
fn copy_block<T: Copy>(data: &mut [T], pos: usize, dist: usize, length: usize) {
    let src = pos - dist;
    if dist >= length {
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

/// Decodes an entropy-coded image `width` pixels wide that fills `data`:
/// `DecodeImageData`.
///
/// `process_rows` is called with the image and the number of rows complete
/// each time that reaches a multiple of [`NUM_ARGB_CACHE_ROWS`], and at the
/// end.
fn decode_image_data(
    br: &mut BitReader<'_>,
    hdr: &mut Metadata,
    data: &mut [u32],
    width: usize,
    process_rows: &mut dyn FnMut(&[u32], usize),
) -> Result<(), DecodingError> {
    let mut color_cache = hdr.color_cache.take();
    let hdr = &*hdr;
    let tables = &hdr.huffman_tables;
    let color_cache_limit = LEN_CODE_LIMIT + color_cache.as_ref().map_or(0, ColorCache::size);
    let mask = hdr.huffman_mask;
    let src_end = data.len();
    let mut row = 0;
    let mut col = 0;
    let mut src = 0;
    // Pixels from here on are not in the colour cache yet.
    let mut last_cached = 0;
    // A copy, so that it can stay in registers.
    let mut reader = *br;
    let mut htree_group = hdr.htree_group_for_pos(0, 0)?;

    'pixels: while src < src_end {
        // Only look the group up when changing tile.
        if col & mask == 0 {
            htree_group = hdr.htree_group_for_pos(col, row)?;
        }
        let pixel = 'pixel: {
            if htree_group.is_trivial_code {
                break 'pixel htree_group.literal_arb;
            }
            reader.fill_bit_window();
            let code = if htree_group.use_packed_table {
                match htree_group.read_packed_symbols(&mut reader) {
                    PackedSymbol::Literal(argb) => {
                        if reader.is_end_of_stream() {
                            return Err(DecodingError::BitStreamError);
                        }
                        break 'pixel argb;
                    }
                    PackedSymbol::NonLiteral(code) => code,
                }
            } else {
                tables.read_symbol(htree_group.htrees[GREEN], &mut reader)
            };
            if reader.is_end_of_stream() {
                return Err(DecodingError::BitStreamError);
            }

            if code < NUM_LITERAL_CODES {
                if htree_group.is_trivial_literal {
                    break 'pixel htree_group.literal_arb | ((code as u32) << 8);
                }
                let red = tables.read_symbol(htree_group.htrees[RED], &mut reader);
                reader.fill_bit_window();
                let blue = tables.read_symbol(htree_group.htrees[BLUE], &mut reader);
                let alpha = tables.read_symbol(htree_group.htrees[ALPHA], &mut reader);
                if reader.is_end_of_stream() {
                    return Err(DecodingError::BitStreamError);
                }
                ((alpha as u32) << 24) | ((red as u32) << 16) | ((code as u32) << 8) | (blue as u32)
            } else if code < LEN_CODE_LIMIT {
                // A copy of earlier pixels.
                let length = get_copy_distance(code - NUM_LITERAL_CODES, &mut reader);
                let dist_symbol = tables.read_symbol(htree_group.htrees[DIST], &mut reader);
                reader.fill_bit_window();
                let dist_code = get_copy_distance(dist_symbol, &mut reader);
                let dist = plane_code_to_distance(width, dist_code);
                if reader.is_end_of_stream() || src < dist || src_end - src < length {
                    return Err(DecodingError::BitStreamError);
                }
                copy_block(data, src, dist, length);
                src += length;
                col += length;
                while col >= width {
                    col -= width;
                    row += 1;
                    if row % NUM_ARGB_CACHE_ROWS == 0 {
                        process_rows(data, row);
                    }
                }
                if col & mask != 0 {
                    htree_group = hdr.htree_group_for_pos(col, row)?;
                }
                if let Some(color_cache) = &mut color_cache {
                    color_cache.insert_all(&data[last_cached..src]);
                    last_cached = src;
                }
                continue 'pixels;
            } else if code < color_cache_limit
                && let Some(color_cache) = &mut color_cache
            {
                color_cache.insert_all(&data[last_cached..src]);
                last_cached = src;
                color_cache.lookup(code - LEN_CODE_LIMIT)
            } else {
                return Err(DecodingError::BitStreamError);
            }
        };

        data[src] = pixel;
        src += 1;
        col += 1;
        if col >= width {
            col = 0;
            row += 1;
            if row % NUM_ARGB_CACHE_ROWS == 0 {
                process_rows(data, row);
            }
            if let Some(color_cache) = &mut color_cache {
                color_cache.insert_all(&data[last_cached..src]);
                last_cached = src;
            }
        }
    }

    *br = reader;
    if reader.is_end_of_stream() {
        return Err(DecodingError::BitStreamError);
    }
    // The rows after the last multiple.
    process_rows(data, row);
    Ok(())
}

/// Decodes alpha whose only transform is colour indexing and whose pixels are
/// all green, one byte each: `DecodeAlphaData` with
/// `ExtractPalettedAlphaRows`. `width` is that of the packed pixels.
fn decode_paletted_alpha(
    br: &mut BitReader<'_>,
    hdr: &Metadata,
    transform: &Transform,
    width: usize,
    height: usize,
    alpha: &mut [u8],
) -> Result<(), DecodingError> {
    let mut data = vec![0u8; width * height];
    let mut last_row = 0;
    let mut extract_rows = |data: &[u8], row: usize| {
        if row > last_row {
            dsp::color_index_inverse_transform_alpha(
                transform,
                row - last_row,
                &data[width * last_row..],
                &mut alpha[transform.xsize * last_row..],
            );
            last_row = row;
        }
    };

    let tables = &hdr.huffman_tables;
    let mask = hdr.huffman_mask;
    let end = data.len();
    let mut row = 0;
    let mut col = 0;
    let mut pos = 0;
    let mut reader = *br;
    let mut htree_group = hdr.htree_group_for_pos(0, 0)?;

    while pos < end {
        // Only look the group up when changing tile.
        if col & mask == 0 {
            htree_group = hdr.htree_group_for_pos(col, row)?;
        }
        reader.fill_bit_window();
        let code = tables.read_symbol(htree_group.htrees[GREEN], &mut reader);
        if code < NUM_LITERAL_CODES {
            data[pos] = code as u8;
            pos += 1;
            col += 1;
            if col >= width {
                col = 0;
                row += 1;
                if row % NUM_ARGB_CACHE_ROWS == 0 {
                    extract_rows(&data, row);
                }
            }
        } else if code < LEN_CODE_LIMIT {
            let length = get_copy_distance(code - NUM_LITERAL_CODES, &mut reader);
            let dist_symbol = tables.read_symbol(htree_group.htrees[DIST], &mut reader);
            reader.fill_bit_window();
            let dist_code = get_copy_distance(dist_symbol, &mut reader);
            let dist = plane_code_to_distance(width, dist_code);
            if pos < dist || end - pos < length {
                return Err(DecodingError::BitStreamError);
            }
            copy_block(&mut data, pos, dist, length);
            pos += length;
            col += length;
            while col >= width {
                col -= width;
                row += 1;
                if row % NUM_ARGB_CACHE_ROWS == 0 {
                    extract_rows(&data, row);
                }
            }
            if pos < end && col & mask != 0 {
                htree_group = hdr.htree_group_for_pos(col, row)?;
            }
        } else {
            return Err(DecodingError::BitStreamError);
        }
        // Reading past the end is only an error with pixels still missing.
        if pos < end && reader.is_end_of_stream() {
            return Err(DecodingError::BitStreamError);
        }
    }
    *br = reader;
    extract_rows(&data, row);
    Ok(())
}
