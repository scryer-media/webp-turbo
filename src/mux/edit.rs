// Ported from libwebp 1.6.0 (4fa2191): src/mux/muxedit.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the opaque handle is a struct
// and its functions are methods; frames are counted from 0; whether data is
// copied follows from the caller passing it owned or borrowed; a file over
// 4 GiB is an error where the original asserts; parts that do not make a file
// say why.

//! Building a container and writing it out.

use std::borrow::Cow;

use super::internal::{
    ALPH, ANIM, ANIM_CHUNK_SIZE, ANMF, ANMF_CHUNK_SIZE, AnimParams, Blend, Chunk, ChunkId, Dispose,
    Features, Frame, MAX_CANVAS_SIZE, MAX_CHUNK_PAYLOAD, MAX_DURATION, MAX_IMAGE_AREA,
    MAX_POSITION_OFFSET, MuxError, MuxImage, RIFF_HEADER_SIZE, VP8, VP8L, VP8X, VP8X_CHUNK_SIZE,
    chunk_list_disk_size, chunk_list_emit, emit_riff_header, put_le24,
};
use super::read::vp8l_check_signature;
use crate::error::{FourCc, Malformed};

/// The parts of a WebP file: `WebPMux`.
///
/// Start from [`Mux::new`] or [`Mux::read`], change the parts, and write the
/// file with [`Mux::assemble`]. Data passed in as a borrowed slice is not
/// copied until then.
#[derive(Clone, Debug, Default)]
pub(crate) struct Mux<'a> {
    pub(super) images: Vec<MuxImage<'a>>,
    pub(super) iccp: Vec<Chunk<'a>>,
    pub(super) exif: Vec<Chunk<'a>>,
    pub(super) xmp: Vec<Chunk<'a>>,
    pub(super) anim: Vec<Chunk<'a>>,
    pub(super) vp8x: Vec<Chunk<'a>>,
    pub(super) unknown: Vec<Chunk<'a>>,
    pub(super) canvas_width: u32,
    pub(super) canvas_height: u32,
}

/// `GetImageData`: the `VP8 ` or `VP8L` payload in `bitstream`, which is
/// either that payload or a WebP file whose first image is taken, and the
/// `ALPH` payload that goes with it.
#[allow(clippy::type_complexity)]
fn get_image_data(
    bitstream: Cow<'_, [u8]>,
) -> Result<(Cow<'_, [u8]>, Option<Cow<'_, [u8]>>), MuxError> {
    fn first_image(file: &[u8]) -> Result<(Cow<'_, [u8]>, Option<Cow<'_, [u8]>>), MuxError> {
        let image = Mux::read(file)?.images.into_iter().next();
        let image = image.ok_or(MuxError::bad(Malformed::MissingImage))?;
        Ok((image.img.data, image.alpha.map(|alpha| alpha.data)))
    }

    if !bitstream.starts_with(b"RIFF") {
        return Ok((bitstream, None));
    }
    match bitstream {
        Cow::Borrowed(file) => first_image(file),
        Cow::Owned(file) => {
            let (image, alpha) = first_image(&file)?;
            Ok((
                Cow::Owned(image.into_owned()),
                alpha.map(|alpha| Cow::Owned(alpha.into_owned())),
            ))
        }
    }
}

/// `SetAlphaAndImageChunks`: an image with no frame header.
fn image_from_bitstream(bitstream: Cow<'_, [u8]>) -> Result<MuxImage<'_>, MuxError> {
    if bitstream.len() > MAX_CHUNK_PAYLOAD {
        return Err(MuxError::InvalidArgument);
    }
    let (image, alpha) = get_image_data(bitstream)?;
    let tag = if vp8l_check_signature(&image) {
        VP8L
    } else {
        VP8
    };
    MuxImage::finalize(
        Chunk { tag, data: image },
        alpha.map(|data| Chunk { tag: ALPH, data }),
    )
    .map_err(|_| MuxError::InvalidArgument)
}

/// `CreateFrameData`: the `ANMF` header for an image of this size.
fn create_frame_data(width: u32, height: u32, frame: &Frame<'_>) -> [u8; ANMF_CHUNK_SIZE] {
    let mut data = [0; ANMF_CHUNK_SIZE];
    put_le24(&mut data[0..], frame.x_offset / 2);
    put_le24(&mut data[3..], frame.y_offset / 2);
    put_le24(&mut data[6..], width - 1);
    put_le24(&mut data[9..], height - 1);
    put_le24(&mut data[12..], frame.duration);
    data[15] = match frame.blend {
        Blend::Replace => 2,
        Blend::Over => 0,
    } | match frame.dispose {
        Dispose::Background => 1,
        Dispose::None => 0,
    };
    data
}

impl<'a> Mux<'a> {
    /// A container with nothing in it: `WebPMuxNew`.
    pub(crate) fn new() -> Self {
        Mux::default()
    }

    /// A container with the same parts, which borrows them.
    pub(super) fn borrowed(&self) -> Mux<'_> {
        fn list<'a>(chunks: &'a [Chunk<'_>]) -> Vec<Chunk<'a>> {
            chunks.iter().map(Chunk::borrowed).collect()
        }
        let images = self.images.iter().map(|image| MuxImage {
            header: image.header.as_ref().map(Chunk::borrowed),
            alpha: image.alpha.as_ref().map(Chunk::borrowed),
            img: image.img.borrowed(),
            unknown: list(&image.unknown),
            width: image.width,
            height: image.height,
            has_alpha: image.has_alpha,
        });
        Mux {
            images: images.collect(),
            iccp: list(&self.iccp),
            exif: list(&self.exif),
            xmp: list(&self.xmp),
            anim: list(&self.anim),
            vp8x: list(&self.vp8x),
            unknown: list(&self.unknown),
            canvas_width: self.canvas_width,
            canvas_height: self.canvas_height,
        }
    }

    /// `MuxGetChunkListFromId`. Image parts have no list here.
    pub(super) fn chunk_list(&self, id: ChunkId) -> &Vec<Chunk<'a>> {
        match id {
            ChunkId::Vp8x => &self.vp8x,
            ChunkId::Iccp => &self.iccp,
            ChunkId::Anim => &self.anim,
            ChunkId::Exif => &self.exif,
            ChunkId::Xmp => &self.xmp,
            ChunkId::Anmf | ChunkId::Alpha | ChunkId::Image | ChunkId::Unknown => &self.unknown,
        }
    }

    pub(super) fn chunk_list_mut(&mut self, id: ChunkId) -> &mut Vec<Chunk<'a>> {
        match id {
            ChunkId::Vp8x => &mut self.vp8x,
            ChunkId::Iccp => &mut self.iccp,
            ChunkId::Anim => &mut self.anim,
            ChunkId::Exif => &mut self.exif,
            ChunkId::Xmp => &mut self.xmp,
            ChunkId::Anmf | ChunkId::Alpha | ChunkId::Image | ChunkId::Unknown => &mut self.unknown,
        }
    }

    /// Sets the chunk with this tag, replacing any it already has:
    /// `WebPMuxSetChunk`. `ICCP`, `EXIF` and `XMP ` hold metadata. At most one
    /// kind of chunk the format does not define can be set. Image chunks are
    /// set with [`set_image`](Self::set_image) and
    /// [`push_frame`](Self::push_frame) and are refused here. After an error the
    /// container is as it was.
    pub(crate) fn set_chunk(
        &mut self,
        fourcc: [u8; 4],
        data: impl Into<Cow<'a, [u8]>>,
    ) -> Result<(), MuxError> {
        let data = data.into();
        if data.len() > MAX_CHUNK_PAYLOAD {
            return Err(MuxError::InvalidArgument);
        }
        let id = ChunkId::from_tag(fourcc);
        if id.is_image_part() {
            return Err(MuxError::InvalidArgument);
        }
        let list = self.chunk_list_mut(id);
        if list.iter().any(|chunk| chunk.tag != fourcc) {
            return Err(MuxError::NotFound);
        }
        list.clear();
        list.push(Chunk { tag: fourcc, data });
        Ok(())
    }

    /// Makes this a still image, dropping any images it has:
    /// `WebPMuxSetImage`. `bitstream` is a WebP file, whose first image is
    /// taken, or the payload of a `VP8 ` or `VP8L` chunk. If it cannot be used,
    /// the images stay.
    pub(crate) fn set_image(
        &mut self,
        bitstream: impl Into<Cow<'a, [u8]>>,
    ) -> Result<(), MuxError> {
        let bitstream = bitstream.into();
        if bitstream.len() > MAX_CHUNK_PAYLOAD {
            return Err(MuxError::InvalidArgument);
        }
        let image = image_from_bitstream(bitstream)?;
        self.images.clear();
        self.images.push(image);
        Ok(())
    }

    /// Adds a frame to the animation: `WebPMuxPushFrame`. Refused when the
    /// container holds a still image.
    pub(crate) fn push_frame(&mut self, mut frame: Frame<'a>) -> Result<(), MuxError> {
        if self.images.first().is_some_and(|i| i.header.is_none()) {
            return Err(MuxError::InvalidArgument);
        }
        let mut image = image_from_bitstream(std::mem::take(&mut frame.bitstream))?;
        // The file stores half of each offset.
        frame.x_offset &= !1;
        frame.y_offset &= !1;
        if frame.x_offset >= MAX_POSITION_OFFSET
            || frame.y_offset >= MAX_POSITION_OFFSET
            || frame.duration >= MAX_DURATION
        {
            return Err(MuxError::InvalidArgument);
        }
        let header = create_frame_data(image.width, image.height, &frame);
        image.header = Some(Chunk {
            tag: ANMF,
            data: Cow::Owned(header.to_vec()),
        });
        self.images.push(image);
        Ok(())
    }

    /// Removes an image or frame, counting from 0: `WebPMuxDeleteFrame`.
    pub(crate) fn delete_frame(&mut self, index: usize) -> Result<(), MuxError> {
        if index >= self.images.len() {
            return Err(MuxError::NotFound);
        }
        self.images.remove(index);
        Ok(())
    }

    /// Sets the background colour and the loop count:
    /// `WebPMuxSetAnimationParams`.
    pub(crate) fn set_animation_params(&mut self, params: AnimParams) {
        let mut data = Vec::with_capacity(ANIM_CHUNK_SIZE);
        data.extend_from_slice(&params.background.to_file());
        data.extend_from_slice(&params.loop_count.to_le_bytes());
        self.anim.clear();
        self.anim.push(Chunk {
            tag: ANIM,
            data: Cow::Owned(data),
        });
    }

    /// Sets the canvas size: `WebPMuxSetCanvasSize`. Zero for both, the
    /// default, sizes the canvas to fit its images.
    pub(crate) fn set_canvas_size(&mut self, width: u32, height: u32) -> Result<(), MuxError> {
        if width > MAX_CANVAS_SIZE
            || height > MAX_CANVAS_SIZE
            || u64::from(width) * u64::from(height) >= MAX_IMAGE_AREA
            || (width == 0) != (height == 0)
        {
            return Err(MuxError::InvalidArgument);
        }
        // A VP8X chunk made earlier has the old size.
        self.vp8x.clear();
        self.canvas_width = width;
        self.canvas_height = height;
        Ok(())
    }

    /// `GetAdjustedCanvasSize`: the smallest canvas the images fit.
    pub(super) fn adjusted_canvas_size(&self) -> Result<(u32, u32), MuxError> {
        if let [image] = &self.images[..] {
            return Ok((image.width, image.height));
        }
        let mut size = (0, 0);
        for image in &self.images {
            let misplaced = Malformed::MisplacedChunk(FourCc(image.img.tag));
            let (x, y) = (image.offset()).ok_or(MuxError::InvalidParts(misplaced))?;
            size.0 = size.0.max(x + image.width);
            size.1 = size.1.max(y + image.height);
        }
        Ok(size)
    }

    /// `CreateVP8XChunk`: replaces the `VP8X` chunk with one that describes
    /// the parts, or with nothing when the simple format can hold them.
    fn create_vp8x_chunk(&mut self) -> Result<(), MuxError> {
        let first = self.images.first();
        let first = first.ok_or(MuxError::InvalidParts(Malformed::MissingImage))?;
        self.vp8x.clear();

        let mut flags = 0;
        for (present, flag) in [
            (!self.iccp.is_empty(), Features::ICCP),
            (!self.exif.is_empty(), Features::EXIF),
            (!self.xmp.is_empty(), Features::XMP),
            (first.header.is_some(), Features::ANIMATION),
            (
                self.images.iter().any(|image| image.alpha.is_some()),
                Features::ALPHA,
            ),
        ] {
            if present {
                flags |= flag;
            }
        }

        let (mut width, mut height) = self.adjusted_canvas_size()?;
        if width == 0 || height == 0 || width > MAX_CANVAS_SIZE || height > MAX_CANVAS_SIZE {
            return Err(MuxError::InvalidParts(Malformed::CanvasSize));
        }
        if self.canvas_width != 0 || self.canvas_height != 0 {
            if width > self.canvas_width || height > self.canvas_height {
                return Err(MuxError::InvalidParts(Malformed::FrameOutsideCanvas));
            }
            (width, height) = (self.canvas_width, self.canvas_height);
        }

        if flags == 0 && self.unknown.is_empty() {
            return Ok(());
        }
        // Alpha inside a VP8L chunk needs the flag, but not a VP8X chunk made
        // for its sake.
        if self.has_alpha() {
            flags |= Features::ALPHA;
        }

        let mut data = vec![0; VP8X_CHUNK_SIZE];
        data[..4].copy_from_slice(&flags.to_le_bytes());
        put_le24(&mut data[4..], width - 1);
        put_le24(&mut data[7..], height - 1);
        self.vp8x.push(Chunk {
            tag: VP8X,
            data: Cow::Owned(data),
        });
        Ok(())
    }

    /// `MuxCleanup`: a lone frame that covers the canvas becomes a still
    /// image, and a still image has no `ANIM` chunk.
    fn cleanup(&mut self) {
        let mut num_frames = self.num_frames();
        if num_frames == 1 {
            let canvas = (self.canvas_width, self.canvas_height);
            if let Some(image) = self.images.first_mut()
                && image.header.is_some()
                && (canvas == (0, 0) || canvas == (image.width, image.height))
            {
                image.header = None;
                num_frames = 0;
            }
        }
        if num_frames == 0 {
            self.anim.clear();
        }
    }

    /// Writes the file: `WebPMuxAssemble`.
    ///
    /// A single frame that covers the canvas is written as a still image, and
    /// the extended format is used only when the parts need it. This is what
    /// the container then holds.
    pub(crate) fn assemble(&mut self) -> Result<Vec<u8>, MuxError> {
        self.cleanup();
        self.create_vp8x_chunk()?;
        self.validate()?;

        let size = RIFF_HEADER_SIZE as u64
            + [
                &self.vp8x,
                &self.iccp,
                &self.anim,
                &self.exif,
                &self.xmp,
                &self.unknown,
            ]
            .into_iter()
            .map(|chunks| chunk_list_disk_size(chunks))
            .sum::<u64>()
            + self.images.iter().map(MuxImage::disk_size).sum::<u64>();
        let size = u32::try_from(size).map_err(|_| MuxError::InvalidArgument)?;

        let mut dst = Vec::new();
        dst.try_reserve_exact(size as usize)
            .map_err(|_| MuxError::OutOfMemory)?;
        emit_riff_header(size, &mut dst);
        chunk_list_emit(&self.vp8x, &mut dst);
        chunk_list_emit(&self.iccp, &mut dst);
        chunk_list_emit(&self.anim, &mut dst);
        for image in &self.images {
            image.emit(&mut dst);
        }
        chunk_list_emit(&self.exif, &mut dst);
        chunk_list_emit(&self.xmp, &mut dst);
        chunk_list_emit(&self.unknown, &mut dst);
        debug_assert_eq!(dst.len(), size as usize);
        Ok(dst)
    }
}
