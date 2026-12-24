// Ported from libwebp 1.6.0 (4fa2191): src/mux/muxread.c, and VP8GetInfo from
// src/dec/vp8_dec.c and VP8LGetInfo from src/dec/vp8l_dec.c
//
// Copyright 2010-2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; a file that cannot be read
// gives the reason, with the chunk and what is wrong with it; frames are counted
// from 0.

//! Taking a container apart.

use std::borrow::Cow;

use super::Mux;
use super::internal::{
    ALPH, ANIM, ANIM_CHUNK_SIZE, ANMF, ANMF_CHUNK_SIZE, AnimParams, Blend, CHUNK_HEADER_SIZE,
    Chunk, ChunkId, Dispose, Features, Frame, MAX_CHUNK_PAYLOAD, MAX_IMAGE_AREA, MuxError,
    MuxImage, RIFF_HEADER_SIZE, Refusal, TAG_SIZE, VP8L, VP8X, VP8X_CHUNK_SIZE, emit_riff_header,
    get_le24, get_le32, put_le24, size_with_padding,
};
use crate::Rgba;
use crate::decode::lossless_header;
use crate::error::{FourCc, Malformed, Vp8Error};
use crate::lossy::frame_size;

/// `VP8LCheckSignature`.
pub(super) fn vp8l_check_signature(data: &[u8]) -> bool {
    matches!(data, [0x2f, _, _, _, b4, ..] if b4 >> 5 == 0)
}

/// `VP8LGetInfo`: width, height, and whether the image has alpha.
fn vp8l_get_info(data: &[u8]) -> Option<(u32, u32, bool)> {
    if !vp8l_check_signature(data) {
        return None;
    }
    let bits = get_le32(data, 1)?;
    Some((
        (bits & 0x3fff) + 1,
        ((bits >> 14) & 0x3fff) + 1,
        (bits >> 28) & 1 != 0,
    ))
}

/// `VP8GetInfo`: width and height of a key frame that is shown.
fn vp8_get_info(data: &[u8]) -> Option<(u32, u32)> {
    let [b0, b1, b2, 0x9d, 0x01, 0x2a, w0, w1, h0, h1, ..] = *data else {
        return None;
    };
    let bits = u32::from_le_bytes([b0, b1, b2, 0]);
    let width = u32::from(u16::from_le_bytes([w0, w1]) & 0x3fff);
    let height = u32::from(u16::from_le_bytes([h0, h1]) & 0x3fff);
    let key_frame = bits & 1 == 0;
    let profile = (bits >> 1) & 7;
    let shown = (bits >> 4) & 1 != 0;
    let partition_length = u64::from(bits >> 5);
    (key_frame
        && profile <= 3
        && shown
        && partition_length < data.len() as u64
        && width != 0
        && height != 0)
        .then_some((width, height))
}

/// Why `VP8GetInfo` or `VP8LGetInfo` refuses the data of an image chunk.
fn image_error(img: &Chunk<'_>) -> MuxError {
    let header = if img.tag == VP8L {
        lossless_header(&img.data).map(|_| ())
    } else {
        frame_size(&img.data).map(|_| ())
    };
    match header {
        Err(error) => MuxError::bad_image(error),
        // The decoder looks at the length of the first partition later.
        Ok(()) => MuxError::bad(Malformed::Vp8(Vp8Error::TooShort)),
    }
}

/// The chunk that goes on after the end of `file`, if its header is there.
fn cut_chunk(file: &[u8]) -> Option<FourCc> {
    let mut chunk = file.get(RIFF_HEADER_SIZE..)?;
    loop {
        let (tag, size) = (chunk.first_chunk::<4>()?, get_le32(chunk, TAG_SIZE)?);
        let next = usize::try_from(size_with_padding(size.into())).ok();
        match next.and_then(|next| chunk.get(next..)) {
            Some(rest) => chunk = rest,
            None => return Some(FourCc(*tag)),
        }
    }
}

/// `ChunkVerifyAndAssign`: the chunk at the start of `data`, and the bytes it
/// takes with its padding. `no_header` is what is wrong when `data` is too short
/// for a header.
fn read_chunk(
    data: &[u8],
    riff_size: u64,
    no_header: Malformed,
) -> Result<(Chunk<'_>, usize), MuxError> {
    let (Some(tag), Some(chunk_size)) = (data.first_chunk::<4>(), get_le32(data, TAG_SIZE)) else {
        return Err(MuxError::NotEnoughData(no_header.into()));
    };
    let wrong_size = Malformed::ChunkSize(FourCc(*tag));
    let chunk_size = chunk_size as usize;
    if chunk_size > MAX_CHUNK_PAYLOAD {
        return Err(MuxError::bad(wrong_size));
    }
    let disk_size = size_with_padding(chunk_size as u64);
    if disk_size > riff_size {
        return Err(MuxError::bad(wrong_size));
    }
    // All of the file is there, so that it is the chunk that is too long.
    if disk_size > data.len() as u64 {
        return Err(MuxError::NotEnoughData(wrong_size.into()));
    }
    let payload = data
        .get(CHUNK_HEADER_SIZE..CHUNK_HEADER_SIZE + chunk_size)
        .ok_or(MuxError::NotEnoughData(wrong_size.into()))?;
    Ok((
        Chunk {
            tag: *tag,
            data: Cow::Borrowed(payload),
        },
        disk_size as usize,
    ))
}

impl<'a> MuxImage<'a> {
    /// `MuxImageFinalize`: reads the image's size, and drops an `ALPH` chunk
    /// that accompanies a `VP8L` one. Fails when the image chunk is not valid.
    pub(super) fn finalize(img: Chunk<'a>, alpha: Option<Chunk<'a>>) -> Result<Self, MuxError> {
        let (width, height, has_alpha, alpha) = if img.tag == VP8L {
            let info = vp8l_get_info(&img.data);
            let (width, height, has_alpha) = info.ok_or_else(|| image_error(&img))?;
            (width, height, has_alpha, None)
        } else {
            let info = vp8_get_info(&img.data);
            let (width, height) = info.ok_or_else(|| image_error(&img))?;
            (width, height, alpha.is_some(), alpha)
        };
        Ok(MuxImage {
            header: None,
            alpha,
            img,
            unknown: Vec::new(),
            width,
            height,
            has_alpha,
        })
    }

    /// `MuxImageParse`: the frame in an `ANMF` payload.
    fn parse(payload: &'a [u8]) -> Result<Self, MuxError> {
        const WRONG_SIZE: Malformed = Malformed::ChunkSize(FourCc(ANMF));
        let Some((header, mut data)) = payload.split_at_checked(ANMF_CHUNK_SIZE) else {
            return Err(MuxError::bad(WRONG_SIZE));
        };
        let mut alpha = None;
        let mut image: Option<MuxImage<'a>> = None;
        while !data.is_empty() {
            let (chunk, disk_size) = read_chunk(data, data.len() as u64, WRONG_SIZE)?;
            match (ChunkId::from_tag(chunk.tag), &mut image) {
                // An ALPH chunk belongs before the image it goes with.
                (ChunkId::Alpha, None) if alpha.is_none() => alpha = Some(chunk),
                (ChunkId::Image, None) => {
                    image = Some(MuxImage::finalize(chunk, alpha.take())?);
                }
                (ChunkId::Unknown, Some(image)) => image.unknown.push(chunk),
                _ => return Err(MuxError::bad(Malformed::MisplacedChunk(FourCc(chunk.tag)))),
            }
            data = data.get(disk_size..).unwrap_or_default();
        }
        let mut image = image.ok_or(MuxError::bad(Malformed::MissingImage))?;
        image.header = Some(Chunk {
            tag: ANMF,
            data: Cow::Borrowed(header),
        });
        Ok(image)
    }

    /// `SynthesizeBitstream`: the image as a still WebP file.
    fn synthesize_bitstream(&self) -> Result<Vec<u8>, MuxError> {
        let vp8x = self.alpha.as_ref().map(|_| {
            let mut data = vec![0; VP8X_CHUNK_SIZE];
            data[..4].copy_from_slice(&Features::ALPHA.to_le_bytes());
            put_le24(&mut data[4..], self.width - 1);
            put_le24(&mut data[7..], self.height - 1);
            Chunk {
                tag: VP8X,
                data: Cow::Owned(data),
            }
        });
        let chunks = [vp8x.as_ref(), self.alpha.as_ref(), Some(&self.img)];
        let size = RIFF_HEADER_SIZE as u64
            + chunks
                .iter()
                .flatten()
                .map(|chunk| chunk.disk_size())
                .sum::<u64>();
        let size = u32::try_from(size).map_err(|_| MuxError::bad(Malformed::FileSize))?;
        let mut dst = Vec::with_capacity(size as usize);
        emit_riff_header(size, &mut dst);
        for chunk in chunks.into_iter().flatten() {
            chunk.emit(&mut dst);
        }
        Ok(dst)
    }
}

impl<'a> Mux<'a> {
    /// Takes a WebP file apart: `WebPMuxCreate`. The parts borrow from
    /// `file`. Bytes after the end its header gives are ignored.
    ///
    /// The images are checked only as far as their headers.
    pub(crate) fn read(file: &'a [u8]) -> Result<Self, MuxError> {
        let cut = || MuxError::NotEnoughData(Refusal::Truncated(cut_chunk(file)));
        let riff_size = get_le32(file, TAG_SIZE).ok_or_else(cut)?;
        // The padding is libwebp's: its demuxer does not add it.
        let end = size_with_padding(u64::from(riff_size));
        if file.len() < RIFF_HEADER_SIZE + CHUNK_HEADER_SIZE {
            // The header can say so, too, and leave no room for an image.
            return Err(if end > file.len() as u64 {
                cut()
            } else {
                MuxError::NotEnoughData(Malformed::FileSize.into())
            });
        }
        if !file.starts_with(b"RIFF") || file.get(8..12) != Some(b"WEBP") {
            return Err(MuxError::BadData(Refusal::NotWebP));
        }
        if let Some(tag) = file.get(12..).and_then(|data| data.first_chunk::<4>())
            && !matches!(tag, b"VP8 " | b"VP8L" | b"VP8X")
        {
            return Err(MuxError::bad(Malformed::MisplacedChunk(FourCc(*tag))));
        }
        if riff_size as usize > MAX_CHUNK_PAYLOAD || end < RIFF_HEADER_SIZE as u64 {
            return Err(MuxError::bad(Malformed::FileSize));
        }
        let riff_size = end;
        if riff_size > file.len() as u64 {
            return Err(cut());
        }
        let mut data = file
            .get(RIFF_HEADER_SIZE..riff_size as usize)
            .ok_or_else(cut)?;

        let mut mux = Mux::new();
        // An ALPH chunk waiting for its image, which has to be the next chunk.
        const LONE_ALPHA: Malformed = Malformed::MisplacedChunk(FourCc(ALPH));
        let mut alpha = None;
        while !data.is_empty() {
            let (chunk, disk_size) = read_chunk(data, riff_size, Malformed::FileSize)?;
            let id = ChunkId::from_tag(chunk.tag);
            match id {
                ChunkId::Image => {
                    mux.images.push(MuxImage::finalize(chunk, alpha.take())?);
                }
                _ if alpha.is_some() => return Err(MuxError::bad(LONE_ALPHA)),
                ChunkId::Alpha => alpha = Some(chunk),
                ChunkId::Anmf => {
                    let Cow::Borrowed(payload) = chunk.data else {
                        return Err(MuxError::bad(Malformed::MissingImage));
                    };
                    mux.images.push(MuxImage::parse(payload)?);
                }
                ChunkId::Vp8x
                | ChunkId::Iccp
                | ChunkId::Anim
                | ChunkId::Exif
                | ChunkId::Xmp
                | ChunkId::Unknown => {
                    if id == ChunkId::Vp8x {
                        let (Some(w), Some(h)) =
                            (get_le24(&chunk.data, 4), get_le24(&chunk.data, 7))
                        else {
                            return Err(MuxError::bad(Malformed::ChunkSize(FourCc(VP8X))));
                        };
                        (mux.canvas_width, mux.canvas_height) = (w + 1, h + 1);
                    }
                    mux.chunk_list_mut(id).push(chunk);
                }
            }
            data = data.get(disk_size..).unwrap_or_default();
        }
        if alpha.is_some() {
            return Err(MuxError::bad(LONE_ALPHA));
        }
        mux.validate()?;
        Ok(mux)
    }

    /// `MuxGetCanvasInfo`.
    fn canvas_info(&self) -> Result<(u32, u32, Features), MuxError> {
        let (width, height, flags) = if let Some(vp8x) = self.vp8x.first() {
            let (Some(flags), Some(w), Some(h)) = (
                get_le32(&vp8x.data, 0),
                get_le24(&vp8x.data, 4),
                get_le24(&vp8x.data, 7),
            ) else {
                return Err(MuxError::bad(Malformed::ChunkSize(FourCc(VP8X))));
            };
            (w + 1, h + 1, flags)
        } else {
            let (mut w, mut h) = (self.canvas_width, self.canvas_height);
            // A lone still image with no canvas size set is its own canvas.
            if let ([image], (0, 0)) = (&self.images[..], (w, h))
                && image.header.is_none()
            {
                (w, h) = (image.width, image.height);
            }
            let alpha = self.images.first().is_some_and(|image| image.has_alpha);
            (w, h, if alpha { Features::ALPHA } else { 0 })
        };
        if u64::from(width) * u64::from(height) >= MAX_IMAGE_AREA {
            return Err(MuxError::bad(Malformed::CanvasSize));
        }
        Ok((width, height, Features(flags)))
    }

    /// Canvas width and height: `WebPMuxGetCanvasSize`.
    #[cfg(all(test, not(target_family = "wasm")))]
    pub(crate) fn canvas_size(&self) -> Result<(u32, u32), MuxError> {
        self.canvas_info().map(|(width, height, _)| (width, height))
    }

    /// What the file declares it contains: `WebPMuxGetFeatures`.
    pub(crate) fn features(&self) -> Result<Features, MuxError> {
        self.canvas_info().map(|(_, _, features)| features)
    }

    /// The payload of the first chunk with this tag: `WebPMuxGetChunk`. Image
    /// chunks are read with [`frame`](Self::frame) and are refused here.
    pub(crate) fn chunk(&self, fourcc: [u8; 4]) -> Result<&[u8], MuxError> {
        let id = ChunkId::from_tag(fourcc);
        if id.is_image_part() {
            return Err(MuxError::InvalidArgument);
        }
        let mut chunks = self.chunk_list(id).iter();
        let chunk = chunks.find(|chunk| chunk.tag == fourcc);
        chunk.map(|chunk| &*chunk.data).ok_or(MuxError::NotFound)
    }

    /// The number of images: 1 for a still file, the number of frames for an
    /// animation.
    pub(crate) fn num_images(&self) -> usize {
        self.images.len()
    }

    /// An image or frame, counting from 0, as a still WebP file with its
    /// place in the animation: `WebPMuxGetFrame`. A still image has zero
    /// offsets and a duration of 1.
    pub(crate) fn frame(&self, index: usize) -> Result<Frame<'static>, MuxError> {
        let image = self.images.get(index).ok_or(MuxError::NotFound)?;
        let bitstream = Cow::Owned(image.synthesize_bitstream()?);
        let Some(header) = &image.header else {
            return Ok(Frame {
                bitstream,
                x_offset: 0,
                y_offset: 0,
                duration: 1,
                dispose: Dispose::None,
                blend: Blend::Over,
            });
        };
        let (Some(x), Some(y), Some(duration), Some(bits)) = (
            get_le24(&header.data, 0),
            get_le24(&header.data, 3),
            get_le24(&header.data, 12),
            header.data.get(15),
        ) else {
            return Err(MuxError::bad(Malformed::ChunkSize(FourCc(ANMF))));
        };
        Ok(Frame {
            bitstream,
            x_offset: 2 * x,
            y_offset: 2 * y,
            duration,
            dispose: if bits & 1 != 0 {
                Dispose::Background
            } else {
                Dispose::None
            },
            blend: if bits & 2 != 0 {
                Blend::Replace
            } else {
                Blend::Over
            },
        })
    }

    /// The background colour and the loop count: `WebPMuxGetAnimationParams`.
    pub(crate) fn animation_params(&self) -> Result<AnimParams, MuxError> {
        let data = self.chunk(ANIM)?;
        match data.first_chunk::<ANIM_CHUNK_SIZE>() {
            Some(&[b, g, r, a, lo, hi]) => Ok(AnimParams {
                background: Rgba::from_file([b, g, r, a]),
                loop_count: u16::from_le_bytes([lo, hi]),
            }),
            None => Err(MuxError::bad(Malformed::ChunkSize(FourCc(ANIM)))),
        }
    }
}
