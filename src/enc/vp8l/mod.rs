// Ported from libwebp 1.6.0 (4fa2191): src/enc/vp8l_enc.c, src/enc/webp_enc.c,
// src/enc/picture_tools_enc.c
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the file is returned instead
// of written through a callback; transparent pixels are replaced in a copy of
// the picture.

//! The lossless encoder: libwebp's `src/enc/vp8l_enc.c`.

use std::borrow::Cow;

use self::bit_writer::BitWriter;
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
#[cfg(test)]
mod perf;
mod predictor;
#[cfg(test)]
mod tests;

/// A vector of copies of a value, or the error for a refused allocation.
fn try_vec<T: Clone>(len: usize, value: T) -> Result<Vec<T>, EncodeError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| EncodeError::OutOfMemory)?;
    vec.resize(len, value);
    Ok(vec)
}

/// The rows of a picture.
fn rows(pic: &Picture) -> impl Iterator<Item = &[u32]> {
    pic.argb
        .chunks(pic.argb_stride)
        .take(pic.height)
        .map(|row| &row[..pic.width])
}

/// The largest width or height of a picture.
const WEBP_MAX_DIMENSION: usize = 16383;
const VP8L_IMAGE_SIZE_BITS: u32 = 14;
const VP8L_VERSION_BITS: u32 = 3;
const VP8L_VERSION: u32 = 0;
const VP8L_MAGIC_BYTE: u8 = 0x2F;

/// Refuses a picture that cannot be coded or that lacks ARGB samples.
fn check(config: &Config, picture: &Picture) -> Result<(), EncodeError> {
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

/// `WebPReplaceTransparentPixels`: makes the fully transparent pixels zero.
fn replace_transparent_pixels(picture: &Picture) -> Result<Cow<'_, Picture>, EncodeError> {
    let is_changed = |pixel: u32| pixel != 0 && pixel >> 24 == 0;
    if !rows(picture).flatten().any(|&pixel| is_changed(pixel)) {
        return Ok(Cow::Borrowed(picture));
    }
    let mut argb = Vec::new();
    argb.try_reserve_exact(picture.width * picture.height)
        .map_err(|_| EncodeError::OutOfMemory)?;
    for row in rows(picture) {
        argb.extend(row.iter().map(|&p| if is_changed(p) { 0 } else { p }));
    }
    Ok(Cow::Owned(Picture {
        use_argb: true,
        width: picture.width,
        height: picture.height,
        argb,
        argb_stride: picture.width,
        ..Picture::default()
    }))
}

/// `VP8LEncodeImage`: a complete WebP file for a picture with ARGB samples.
///
/// Unless the configuration is exact, the colour of fully transparent pixels
/// is not kept, as in `WebPEncode`.
pub(crate) fn encode(config: &Config, picture: &Picture) -> Result<Vec<u8>, EncodeError> {
    check(config, picture)?;
    let picture = if config.exact {
        Cow::Borrowed(picture)
    } else {
        replace_transparent_pixels(picture)?
    };

    let mut bw = BitWriter::new();
    // Write image size.
    bw.put_bits(picture.width as u32 - 1, VP8L_IMAGE_SIZE_BITS);
    bw.put_bits(picture.height as u32 - 1, VP8L_IMAGE_SIZE_BITS);
    // Write the non-trivial Alpha flag and lossless version.
    let has_alpha = rows(&picture).flatten().any(|&pixel| pixel >> 24 != 0xFF);
    bw.put_bits(u32::from(has_alpha), 1);
    bw.put_bits(VP8L_VERSION, VP8L_VERSION_BITS);

    // Encode main image stream.
    encoder::encode_stream(config, &picture, &mut bw)?;
    let stream = bw.finish();

    // Finish the RIFF chunk.
    let vp8l_size = 1 + stream.len();
    let pad = vp8l_size & 1;
    let riff_size = 4 + 8 + vp8l_size + pad;
    let riff_size_field = u32::try_from(riff_size).map_err(|_| EncodeError::FileTooBig)?;
    let mut file = Vec::new();
    file.try_reserve_exact(8 + riff_size)
        .map_err(|_| EncodeError::OutOfMemory)?;
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&riff_size_field.to_le_bytes());
    file.extend_from_slice(b"WEBPVP8L");
    file.extend_from_slice(&(vp8l_size as u32).to_le_bytes());
    file.push(VP8L_MAGIC_BYTE);
    file.extend_from_slice(&stream);
    file.extend_from_slice(&[0][..pad]);
    Ok(file)
}

/// `VP8LEncodeStream`: codes the picture's ARGB samples as a VP8L stream
/// without its header: the transforms and the entropy-coded image only.
///
/// The bits are appended to `out`, which is byte-aligned on entry and on
/// return. The colour of transparent pixels is not replaced beforehand.
pub(crate) fn encode_stream(
    config: &Config,
    picture: &Picture,
    out: &mut Vec<u8>,
) -> Result<(), EncodeError> {
    check(config, picture)?;
    let mut bw = BitWriter::new();
    encoder::encode_stream(config, picture, &mut bw)?;
    let stream = bw.finish();
    out.try_reserve(stream.len())
        .map_err(|_| EncodeError::OutOfMemory)?;
    out.extend_from_slice(&stream);
    Ok(())
}
