// Ported from libwebp 1.6.0 (4fa2191): src/enc/vp8l_enc.c, src/enc/webp_enc.c,
// src/enc/picture_tools_enc.c
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the file is returned instead
// of written through a callback, and its headers are completed in place;
// transparent pixels are replaced as they are read, which leaves the picture
// as it is and needs no copy; a picture that is not needed afterwards is
// transformed in place; an alpha plane is coded from its bytes, without a picture
// that has them in its green channel.

//! The lossless encoder: libwebp's `src/enc/vp8l_enc.c`.

use std::borrow::Cow;

use self::{
    bit_writer::BitWriter,
    palette::{MAX_PALETTE_SIZE, get_color_palette},
    pixels::{ColorTable, Pixel, Pixels},
};
use super::{Config, EncodeError, Picture};

mod backward_refs;
mod backward_refs_cost;
mod bit_writer;
mod color_cache;
mod encoder;
mod histogram;
mod huffman_encode;
mod near_lossless;
mod palette;
#[cfg(all(test, not(target_family = "wasm")))]
mod perf;
mod pixels;
mod predictor;
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;

/// A vector of copies of a value, or the error for a refused allocation.
fn try_vec<T: Clone>(len: usize, value: T) -> Result<Vec<T>, EncodeError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| EncodeError::OutOfMemory)?;
    vec.resize(len, value);
    Ok(vec)
}

/// The pixels to code.
#[derive(Clone, Copy)]
struct Source<'a, P: Pixel = u32> {
    width: usize,
    height: usize,
    pixels: Pixels<'a, P>,
    stride: usize,
    /// Whether fully transparent pixels are taken to be zero.
    clear_transparent: bool,
}

/// The colours of the levels of an alpha plane.
static LEVEL_COLORS: ColorTable = green_colors(0);

/// The colours of bytes that are the green of a pixel, whose other channels are
/// those of `others`.
const fn green_colors(others: u32) -> ColorTable {
    let mut colors = [others; 256];
    let mut green = 0;
    while green < colors.len() {
        colors[green] |= (green as u32) << 8;
        green += 1;
    }
    colors
}

impl<'a> Source<'a, u8> {
    /// The levels of an alpha plane as the green of pixels that are otherwise
    /// zero.
    fn levels(levels: &'a [u8], width: usize, height: usize) -> Source<'a, u8> {
        Source {
            width,
            height,
            pixels: Pixels::bytes(levels, &LEVEL_COLORS),
            stride: width,
            clear_transparent: false,
        }
    }
}

impl<'a> Source<'a> {
    /// The pixels of a picture that has been checked.
    fn new(picture: &'a Picture, clear_transparent: bool) -> Source<'a> {
        Source {
            width: picture.width,
            height: picture.height,
            pixels: Pixels::argb(&picture.argb),
            stride: picture.argb_stride,
            clear_transparent,
        }
    }
}

impl<'a, P: Pixel> Source<'a, P> {
    /// The rows as they are in the picture.
    fn stored_rows(self) -> impl Iterator<Item = &'a [P]> {
        self.pixels
            .stored()
            .chunks(self.stride)
            .take(self.height)
            .map(move |row| &row[..self.width])
    }

    /// The pixels of each row.
    #[inline]
    fn rows(self) -> impl Iterator<Item = impl ExactSizeIterator<Item = u32> + Clone> {
        self.stored_rows()
            .map(move |row| row.iter().map(move |&pixel| self.pixel(pixel)))
    }

    /// A pixel of the picture as it is coded.
    #[inline]
    fn pixel(&self, stored: P) -> u32 {
        let stored = self.pixels.color(stored);
        if self.clear_transparent && stored >> 24 == 0 {
            0
        } else {
            stored
        }
    }

    fn first_pixel(&self) -> u32 {
        self.pixel(self.pixels[0])
    }
}

/// How many colours a rectangle of pixels has, or 257 when it has more than
/// 256. The pixels start with its first one.
pub(crate) fn count_colors(argb: &[u32], stride: usize, width: usize, height: usize) -> usize {
    if width == 0 || height == 0 {
        return 0;
    }
    let source = Source {
        width,
        height,
        pixels: Pixels::argb(argb),
        stride,
        clear_transparent: false,
    };
    get_color_palette(source).map_or(MAX_PALETTE_SIZE + 1, |palette| palette.len())
}

/// The largest width or height of a picture.
const WEBP_MAX_DIMENSION: usize = 16383;
const VP8L_IMAGE_SIZE_BITS: u32 = 14;
const VP8L_VERSION_BITS: u32 = 3;
const VP8L_VERSION: u32 = 0;
const VP8L_MAGIC_BYTE: u8 = 0x2F;
/// Where the VP8L chunk of a file starts, after the headers of the file and of
/// the chunk.
const CHUNK_START: usize = 20;

/// Refuses a picture that cannot be coded or that lacks ARGB samples.
fn check(config: &Config, picture: &Picture<'_>) -> Result<(), EncodeError> {
    config.validate()?;
    let dimensions = 1..=WEBP_MAX_DIMENSION;
    if !dimensions.contains(&picture.width) || !dimensions.contains(&picture.height) {
        return Err(EncodeError::BadDimension);
    }
    let size = picture
        .argb_stride
        .checked_mul(picture.height - 1)
        .and_then(|size| size.checked_add(picture.width));
    if picture.argb_stride < picture.width || size.is_none_or(|size| picture.argb.len() < size) {
        return Err(EncodeError::InvalidConfiguration);
    }
    Ok(())
}

/// `VP8LEncodeImage`: a complete WebP file for a picture with ARGB samples.
///
/// Unless the configuration is exact, the colour of fully transparent pixels
/// is not kept, as in `WebPEncode`.
pub(crate) fn encode(
    config: &Config,
    picture: Cow<'_, Picture<'_>>,
) -> Result<Vec<u8>, EncodeError> {
    check(config, &picture)?;
    let has_alpha = Source::new(&picture, false)
        .stored_rows()
        .any(|row| row.iter().fold(!0, |all, pixel| all & pixel) >> 24 != 0xFF);
    let clear_transparent = has_alpha && !config.exact;

    // The size expected is 16 bits per pixel. Memory that is not written to takes
    // no space.
    let expected = 2 * picture.width * picture.height;
    let mut file = Vec::new();
    file.try_reserve_exact(CHUNK_START + expected)
        .map_err(|_| EncodeError::OutOfMemory)?;
    // The sizes are filled in once they are known.
    file.extend_from_slice(b"RIFF\0\0\0\0WEBPVP8L\0\0\0\0");
    file.push(VP8L_MAGIC_BYTE);
    let mut bw = BitWriter::append_to(file, 0)?;
    // Write image size.
    bw.put_bits(picture.width as u32 - 1, VP8L_IMAGE_SIZE_BITS);
    bw.put_bits(picture.height as u32 - 1, VP8L_IMAGE_SIZE_BITS);
    // Write the non-trivial Alpha flag and lossless version.
    bw.put_bits(u32::from(has_alpha), 1);
    bw.put_bits(VP8L_VERSION, VP8L_VERSION_BITS);

    // Encode main image stream.
    encoder::encode_stream(config, picture, clear_transparent, &mut bw)?;
    let mut file = bw.finish();

    // Finish the RIFF chunk.
    let vp8l_size = file.len() - CHUNK_START;
    if vp8l_size & 1 != 0 {
        file.push(0);
    }
    let riff_size = u32::try_from(file.len() - 8).map_err(|_| EncodeError::FileTooBig)?;
    file[4..8].copy_from_slice(&riff_size.to_le_bytes());
    file[CHUNK_START - 4..CHUNK_START].copy_from_slice(&(vp8l_size as u32).to_le_bytes());
    file.shrink_to_fit();
    Ok(file)
}

/// `VP8LEncodeStream` for an alpha plane: codes the levels, whose rows follow
/// each other, as the green of pixels that are otherwise zero. The result is a
/// VP8L stream without its header: the transforms and the entropy-coded image
/// only.
///
/// The bits are appended to `out`, which is byte-aligned on entry and on
/// return, and is lost on error. Levels that are owned are gone as soon as they
/// are not needed.
pub(crate) fn encode_levels(
    config: &Config,
    levels: Cow<'_, [u8]>,
    width: usize,
    height: usize,
    out: &mut Vec<u8>,
) -> Result<(), EncodeError> {
    config.validate()?;
    let dimensions = 1..=WEBP_MAX_DIMENSION;
    if !dimensions.contains(&width) || !dimensions.contains(&height) {
        return Err(EncodeError::BadDimension);
    }
    if levels.len() != width * height {
        return Err(EncodeError::InvalidConfiguration);
    }
    // One bit per pixel, as is expected of an alpha plane.
    let expected = (width * height) >> 3;
    let mut bw = BitWriter::append_to(std::mem::take(out), expected)?;
    encoder::encode_levels(config, levels, width, height, &mut bw)?;
    *out = bw.finish();
    Ok(())
}
