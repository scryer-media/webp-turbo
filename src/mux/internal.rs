// Ported from libwebp 1.6.0 (4fa2191): src/mux/muxinternal.c, src/mux/muxi.h,
// src/webp/format_constants.h, src/webp/mux.h, src/webp/mux_types.h
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the linked lists of chunks
// and images are vectors; a chunk's payload is borrowed or owned as the caller
// supplied it; an image list that mixes still images and frames, or a file too
// large for its size field, is an error where the original asserts.

//! Chunks, images and the checks a container must pass.

use std::borrow::Cow;

use super::Mux;

/// Bytes in a chunk's tag.
pub(super) const TAG_SIZE: usize = 4;
/// Bytes in a chunk's header: its tag and its size.
pub(super) const CHUNK_HEADER_SIZE: usize = 8;
/// Bytes in the file header: `RIFF`, the size and `WEBP`.
pub(super) const RIFF_HEADER_SIZE: usize = 12;
/// Bytes of an `ANMF` chunk before its image chunks.
pub(super) const ANMF_CHUNK_SIZE: usize = 16;
/// Bytes in an `ANIM` chunk.
pub(super) const ANIM_CHUNK_SIZE: usize = 6;
/// Bytes in a `VP8X` chunk.
pub(super) const VP8X_CHUNK_SIZE: usize = 10;
/// The largest canvas side.
pub(super) const MAX_CANVAS_SIZE: u32 = 1 << 24;
/// The canvas area must be below this.
pub(super) const MAX_IMAGE_AREA: u64 = 1 << 32;
/// The loop count must be below this.
pub(super) const MAX_LOOP_COUNT: u32 = 1 << 16;
/// A frame's duration must be below this.
pub(super) const MAX_DURATION: u32 = 1 << 24;
/// A frame's offsets must be below this.
pub(super) const MAX_POSITION_OFFSET: u32 = 1 << 24;
/// The largest chunk payload: leaves room for the header and the padding in
/// 32 bits.
pub(super) const MAX_CHUNK_PAYLOAD: usize = (u32::MAX - CHUNK_HEADER_SIZE as u32 - 1) as usize;

/// Why a container could not be read, changed or written: libwebp's
/// `WebPMuxError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum MuxError {
    /// `WEBP_MUX_NOT_FOUND`: no such chunk or frame, or the place for the
    /// chunk is taken.
    NotFound,
    /// `WEBP_MUX_INVALID_ARGUMENT`: a value is out of range, or the parts do
    /// not make a valid file.
    InvalidArgument,
    /// `WEBP_MUX_BAD_DATA`: the bytes are not a valid container.
    BadData,
    /// `WEBP_MUX_NOT_ENOUGH_DATA`: the file ends inside a chunk.
    NotEnoughData,
}

impl std::fmt::Display for MuxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MuxError::NotFound => "no such chunk or frame",
            MuxError::InvalidArgument => "a value is out of range or the parts are inconsistent",
            MuxError::BadData => "not a valid WebP container",
            MuxError::NotEnoughData => "the file ends inside a chunk",
        })
    }
}

impl std::error::Error for MuxError {}

/// What a file contains, as its `VP8X` chunk declares: `WebPFeatureFlags`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Features(pub(super) u32);

impl Features {
    pub(super) const ANIMATION: u32 = 0x02;
    pub(super) const XMP: u32 = 0x04;
    pub(super) const EXIF: u32 = 0x08;
    pub(super) const ALPHA: u32 = 0x10;
    pub(super) const ICCP: u32 = 0x20;

    /// The file is an animation.
    pub(crate) fn animation(self) -> bool {
        self.0 & Self::ANIMATION != 0
    }

    /// The file has XMP metadata.
    pub(crate) fn xmp(self) -> bool {
        self.0 & Self::XMP != 0
    }

    /// The file has Exif metadata.
    pub(crate) fn exif(self) -> bool {
        self.0 & Self::EXIF != 0
    }

    /// An image in the file may have transparency.
    pub(crate) fn alpha(self) -> bool {
        self.0 & Self::ALPHA != 0
    }

    /// The file has an ICC profile.
    pub(crate) fn iccp(self) -> bool {
        self.0 & Self::ICCP != 0
    }
}

/// What happens to a frame's rectangle once its duration ends:
/// `WebPMuxAnimDispose`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Dispose {
    /// It stays as it is.
    #[default]
    None,
    /// It is cleared to the background colour.
    Background,
}

/// How a frame's pixels meet the canvas: `WebPMuxAnimBlend`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Blend {
    /// Alpha-blended over it.
    #[default]
    Over,
    /// Replacing it.
    Replace,
}

/// One frame of an animation: `WebPMuxFrameInfo`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Frame<'a> {
    /// A still WebP file, or the payload of a `VP8 ` or `VP8L` chunk.
    pub(crate) bitstream: Cow<'a, [u8]>,
    /// Left edge on the canvas. Odd values are rounded down to even.
    pub(crate) x_offset: u32,
    /// Top edge on the canvas. Odd values are rounded down to even.
    pub(crate) y_offset: u32,
    /// Milliseconds the frame is shown for, below 2^24.
    pub(crate) duration: u32,
    /// What happens to the rectangle afterwards.
    pub(crate) dispose: Dispose,
    /// How the pixels meet the canvas.
    pub(crate) blend: Blend,
}

/// Settings for the whole animation: `WebPMuxAnimParams`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AnimParams {
    /// Background colour, `0xAARRGGBB` as a number: the bytes in the file are
    /// blue, green, red, alpha. Decoders may ignore it.
    pub(crate) bgcolor: u32,
    /// How many times to play the animation. 0 is forever.
    pub(crate) loop_count: u16,
}

/// Which part of a container a chunk belongs to: `WebPChunkId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChunkId {
    Vp8x,
    Iccp,
    Anim,
    Anmf,
    Alpha,
    Image,
    Exif,
    Xmp,
    Unknown,
}

pub(super) const VP8X: [u8; 4] = *b"VP8X";
pub(super) const ICCP: [u8; 4] = *b"ICCP";
pub(super) const ANIM: [u8; 4] = *b"ANIM";
pub(super) const ANMF: [u8; 4] = *b"ANMF";
pub(super) const ALPH: [u8; 4] = *b"ALPH";
pub(super) const VP8: [u8; 4] = *b"VP8 ";
pub(super) const VP8L: [u8; 4] = *b"VP8L";
pub(super) const EXIF: [u8; 4] = *b"EXIF";
pub(super) const XMP: [u8; 4] = *b"XMP ";

impl ChunkId {
    /// `ChunkGetIdFromTag`.
    pub(super) fn from_tag(tag: [u8; 4]) -> ChunkId {
        match tag {
            VP8X => ChunkId::Vp8x,
            ICCP => ChunkId::Iccp,
            ANIM => ChunkId::Anim,
            ANMF => ChunkId::Anmf,
            ALPH => ChunkId::Alpha,
            VP8 | VP8L => ChunkId::Image,
            EXIF => ChunkId::Exif,
            XMP => ChunkId::Xmp,
            _ => ChunkId::Unknown,
        }
    }

    /// Whether the chunk is part of an image: `IsWPI`.
    pub(super) fn is_image_part(self) -> bool {
        matches!(self, ChunkId::Anmf | ChunkId::Alpha | ChunkId::Image)
    }
}

/// `WebPChunk`: a tag and its payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Chunk<'a> {
    pub(super) tag: [u8; 4],
    pub(super) data: Cow<'a, [u8]>,
}

impl Chunk<'_> {
    /// `ChunkDiskSize`: the header, the payload and any padding.
    pub(super) fn disk_size(&self) -> u64 {
        size_with_padding(self.data.len() as u64)
    }

    /// `ChunkEmit`.
    pub(super) fn emit(&self, dst: &mut Vec<u8>) {
        self.emit_with_size(self.data.len() as u32, dst);
    }

    fn emit_with_size(&self, size: u32, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.tag);
        dst.extend_from_slice(&size.to_le_bytes());
        dst.extend_from_slice(&self.data);
        if self.data.len() & 1 != 0 {
            dst.push(0);
        }
    }
}

/// `SizeWithPadding`: the bytes a chunk with this payload takes in a file.
pub(super) fn size_with_padding(chunk_size: u64) -> u64 {
    CHUNK_HEADER_SIZE as u64 + ((chunk_size + 1) & !1)
}

/// `ChunkListDiskSize`.
pub(super) fn chunk_list_disk_size(chunks: &[Chunk<'_>]) -> u64 {
    chunks.iter().map(Chunk::disk_size).sum()
}

/// `ChunkListEmit`.
pub(super) fn chunk_list_emit(chunks: &[Chunk<'_>], dst: &mut Vec<u8>) {
    for chunk in chunks {
        chunk.emit(dst);
    }
}

/// `MuxEmitRiffHeader`, for a file of `size` bytes in all.
pub(super) fn emit_riff_header(size: u32, dst: &mut Vec<u8>) {
    dst.extend_from_slice(b"RIFF");
    dst.extend_from_slice(&(size - CHUNK_HEADER_SIZE as u32).to_le_bytes());
    dst.extend_from_slice(b"WEBP");
}

/// `WebPMuxImage`: one image, with the frame header it has in an animation.
#[derive(Clone, Debug)]
pub(super) struct MuxImage<'a> {
    /// The first 16 bytes of the `ANMF` chunk.
    pub(super) header: Option<Chunk<'a>>,
    /// The `ALPH` chunk.
    pub(super) alpha: Option<Chunk<'a>>,
    /// The `VP8 ` or `VP8L` chunk.
    pub(super) img: Chunk<'a>,
    /// Chunks after the image inside an `ANMF` chunk.
    pub(super) unknown: Vec<Chunk<'a>>,
    pub(super) width: u32,
    pub(super) height: u32,
    /// Through an `ALPH` chunk or as part of a `VP8L` one.
    pub(super) has_alpha: bool,
}

impl MuxImage<'_> {
    /// `MuxImageDiskSize`.
    pub(super) fn disk_size(&self) -> u64 {
        self.header.as_ref().map_or(0, Chunk::disk_size)
            + self.alpha.as_ref().map_or(0, Chunk::disk_size)
            + self.img.disk_size()
            + chunk_list_disk_size(&self.unknown)
    }

    /// `MuxImageEmit`.
    pub(super) fn emit(&self, dst: &mut Vec<u8>) {
        if let Some(header) = &self.header {
            // An ANMF chunk holds the image's other chunks.
            header.emit_with_size((self.disk_size() - CHUNK_HEADER_SIZE as u64) as u32, dst);
        }
        if let Some(alpha) = &self.alpha {
            alpha.emit(dst);
        }
        self.img.emit(dst);
        chunk_list_emit(&self.unknown, dst);
    }
}

/// Whether the number of chunks contradicts the flag that announces them:
/// `IsNotCompatible`.
fn is_not_compatible(flags: u32, feature: u32, num_items: usize) -> bool {
    (flags & feature != 0) != (num_items > 0)
}

impl Mux<'_> {
    /// `MuxHasAlpha`.
    pub(super) fn has_alpha(&self) -> bool {
        self.images.iter().any(|image| image.has_alpha)
    }

    /// The number of images inside an `ANMF` chunk.
    pub(super) fn num_frames(&self) -> usize {
        self.images.iter().filter(|i| i.header.is_some()).count()
    }

    /// `MuxValidate`: whether the parts make a valid file.
    pub(super) fn validate(&self) -> Result<(), MuxError> {
        const BAD: Result<(), MuxError> = Err(MuxError::InvalidArgument);
        let Some(first) = self.images.first() else {
            return BAD;
        };
        let flags = self.features()?.0;

        // At most one of each, present exactly when its flag says so.
        for (chunks, feature) in [
            (&self.iccp, Features::ICCP),
            (&self.exif, Features::EXIF),
            (&self.xmp, Features::XMP),
        ] {
            if chunks.len() > 1 || is_not_compatible(flags, feature, chunks.len()) {
                return BAD;
            }
        }

        // The animation flag, the ANIM chunk and the ANMF chunks agree.
        let (num_anim, num_frames) = (self.anim.len(), self.num_frames());
        if num_anim > 1 {
            return BAD;
        }
        if flags & Features::ANIMATION != 0 {
            if num_anim == 0 || num_frames == 0 {
                return BAD;
            }
        } else {
            if num_anim == 1 || num_frames > 0 || self.images.len() != 1 {
                return BAD;
            }
            if self.canvas_width > 0
                && (first.width, first.height) != (self.canvas_width, self.canvas_height)
            {
                return BAD;
            }
        }

        // Without a VP8X chunk there is exactly one image.
        if self.vp8x.len() > 1 || (self.vp8x.is_empty() && self.images.len() != 1) {
            return BAD;
        }

        // The flag can be set with no alpha present, but not the reverse. A
        // file with no VP8X chunk has no ALPH chunk.
        if self.has_alpha() {
            if !self.vp8x.is_empty() {
                if flags & Features::ALPHA == 0 {
                    return BAD;
                }
            } else if self.images.iter().any(|image| image.alpha.is_some()) {
                return BAD;
            }
        }
        Ok(())
    }
}

/// Three bytes at `pos`, little-endian: `GetLE24`.
pub(super) fn get_le24(data: &[u8], pos: usize) -> Option<u32> {
    match data.get(pos..)? {
        [a, b, c, ..] => Some(u32::from_le_bytes([*a, *b, *c, 0])),
        _ => None,
    }
}

/// Four bytes at `pos`, little-endian: `GetLE32`.
pub(super) fn get_le32(data: &[u8], pos: usize) -> Option<u32> {
    Some(u32::from_le_bytes(*data.get(pos..)?.first_chunk()?))
}

/// The low three bytes of `value`, little-endian: `PutLE24`.
pub(super) fn put_le24(dst: &mut [u8], value: u32) {
    debug_assert!(value < 1 << 24);
    dst[..3].copy_from_slice(&value.to_le_bytes()[..3]);
}
