//! Editing WebP files without decoding them.
//!
//! [`Mux`] takes a file apart into its images and metadata, and builds one from
//! them. The compressed images stay as they are. To encode an animation from
//! pictures, use [`AnimationEncoder`](crate::AnimationEncoder).
//!
//! ```
//! use webp_turbo::mux::Mux;
//! use webp_turbo::{EncodeOptions, encode_rgba8};
//!
//! let file = encode_rgba8(&[90; 8 * 8 * 4], 8, 8, &EncodeOptions::lossless())?;
//!
//! // Another description, and no Exif metadata.
//! let mut mux = Mux::read(&file)?;
//! mux.set_xmp(&b"<x:xmpmeta/>"[..])?;
//! mux.set_exif(&[][..])?;
//! let file = mux.to_bytes()?;
//! # assert_eq!(webp_turbo::read(&file, 64)?.xmp(), Some(&b"<x:xmpmeta/>"[..]));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::borrow::Cow;
use std::fmt;

use super::Refusal;
use super::edit;
use super::internal::{
    AnimParams, Chunk, ChunkId, EXIF, Frame, ICCP, MAX_CANVAS_SIZE, MAX_CHUNK_PAYLOAD,
    MAX_DURATION, MAX_IMAGE_AREA, MAX_POSITION_OFFSET, MuxImage, RIFF_HEADER_SIZE, VP8X_CHUNK_SIZE,
    XMP, chunk_list_disk_size, size_with_padding,
};
pub use super::internal::{Blend, Dispose};
use crate::decode::LoopCount;
use crate::error::{FourCc, Malformed, Unsupported};
use crate::pixel::Rgba;

/// Why a file was not read, changed or written.
///
/// `NotWebP`, `Truncated`, `Malformed` and `Unsupported` are about the file given to
/// [`Mux::read`], and the rest about the call. They say what
/// [`DecodeError`](crate::DecodeError) says, and the rule that is broken is the
/// [`source`](std::error::Error::source) of the error here, too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MuxError {
    /// The bytes do not begin with the header of a WebP file.
    NotWebP,
    /// The file ends early. With the rest of it, it might be read.
    Truncated {
        /// The chunk that ends too early; `None` if it is between two of them.
        within: Option<FourCc>,
    },
    /// The file breaks a rule of its format.
    Malformed(Malformed),
    /// The file has an image that this crate does not read.
    Unsupported(Unsupported),
    /// What was given as an image is not a WebP file, or the lossy or lossless data
    /// of one.
    InvalidImage,
    /// The data is too long for a chunk, which holds a little less than 4 GiB.
    ChunkTooLarge(FourCc),
    /// Chunks of this kind have a method of their own, or are written by themselves.
    ReservedChunk(FourCc),
    /// The left or top edge of a frame is odd, or 2^24 or more. The file has half of
    /// each.
    Offset {
        /// The left edge.
        x: u32,
        /// The top edge.
        y: u32,
    },
    /// A frame is to be shown for 2^24 milliseconds or more.
    Duration {
        /// The time given, in milliseconds.
        duration_ms: u64,
    },
    /// A side of the canvas is zero or over 2^24, it has 2^32 pixels or more, or it
    /// is not of the size of a still image.
    CanvasSize {
        /// The width of the canvas.
        width: u32,
        /// The height of the canvas.
        height: u32,
    },
    /// A frame goes over the edge of the canvas.
    FrameOutsideCanvas {
        /// Which frame, counted from 0.
        index: u32,
    },
    /// There is no such frame.
    NoSuchFrame {
        /// The frame asked for, counted from 0.
        index: u32,
        /// How many there are.
        num_frames: u32,
    },
    /// A still image cannot have frames added to it.
    StillImage,
    /// A file has to have an image.
    NoImage,
    /// The file would be over the 4 GiB the format allows.
    FileTooLarge,
    /// An allocation failed.
    OutOfMemory,
}

impl fmt::Display for MuxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotWebP => f.write_str("not a WebP file"),
            Self::Truncated { within: None } => f.write_str("WebP file is cut short"),
            Self::Truncated { within: Some(kind) } => {
                write!(f, "WebP chunk '{kind}' is cut short")
            }
            Self::Malformed(_) => f.write_str("malformed WebP container"),
            Self::Unsupported(_) => f.write_str("not supported in a WebP container"),
            Self::InvalidImage => f.write_str("the image is not WebP data"),
            Self::ChunkTooLarge(kind) => write!(f, "too much data for a '{kind}' chunk"),
            Self::ReservedChunk(kind) => write!(f, "'{kind}' chunks cannot be set as unknown ones"),
            Self::Offset { x, y } => {
                write!(
                    f,
                    "a frame cannot be at {x},{y}: both must be even and below 2^24"
                )
            }
            Self::Duration { duration_ms } => {
                write!(f, "a frame cannot be shown for {duration_ms} ms")
            }
            Self::CanvasSize { width, height } => {
                write!(f, "the canvas cannot be {width}x{height} pixels")
            }
            Self::FrameOutsideCanvas { index } => {
                write!(f, "frame {index} goes over the edge of the canvas")
            }
            Self::NoSuchFrame { index, num_frames } => {
                write!(f, "there is no frame {index} among {num_frames}")
            }
            Self::StillImage => f.write_str("a still image cannot have frames"),
            Self::NoImage => f.write_str("the file has no image"),
            Self::FileTooLarge => f.write_str("the file would be over 4 GiB"),
            Self::OutOfMemory => f.write_str("out of memory while writing a WebP file"),
        }
    }
}

impl std::error::Error for MuxError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Malformed(error) => Some(error),
            Self::Unsupported(error) => Some(error),
            _ => None,
        }
    }
}

impl From<Refusal> for MuxError {
    fn from(refusal: Refusal) -> Self {
        match refusal {
            Refusal::NotWebP => Self::NotWebP,
            Refusal::Truncated(within) => Self::Truncated { within },
            Refusal::Malformed(error) => Self::Malformed(error),
            Refusal::Unsupported(error) => Self::Unsupported(error),
        }
    }
}

/// The error for the container's own, of a file that is read or written.
fn public_error(error: super::MuxError) -> MuxError {
    match error {
        super::MuxError::BadData(refusal) | super::MuxError::NotEnoughData(refusal) => {
            refusal.into()
        }
        super::MuxError::InvalidParts(rule) => MuxError::Malformed(rule),
        super::MuxError::OutOfMemory => MuxError::OutOfMemory,
        // Nothing is looked for or given then, but the size of the file.
        super::MuxError::NotFound | super::MuxError::InvalidArgument => MuxError::FileTooLarge,
    }
}

/// One frame of an animation, still compressed.
///
/// ```
/// use webp_turbo::mux::{Blend, MuxFrame};
/// # let file = &[][..];
///
/// let frame = MuxFrame::new(file, 40)
///     .with_offset(16, 8)
///     .with_blend(Blend::Replace);
/// ```
#[derive(Clone, PartialEq, Eq)]
#[must_use]
pub struct MuxFrame<'a> {
    /// Its duration is 0, whatever `duration_ms` is.
    frame: Frame<'a>,
    duration_ms: u64,
}

impl<'a> MuxFrame<'a> {
    /// A frame in the top left corner of the canvas, which is shown for
    /// `duration_ms`, blended over the frame before it, and left there.
    ///
    /// `image` is a still WebP file, or the payload of a `VP8 ` or `VP8L` chunk. The
    /// metadata of a file is left out. It is looked at when the frame is added.
    pub fn new(image: impl Into<Cow<'a, [u8]>>, duration_ms: u64) -> Self {
        Self {
            frame: Frame {
                bitstream: image.into(),
                ..Frame::default()
            },
            duration_ms,
        }
    }

    /// Where its left and top edges are on the canvas. Both have to be even.
    pub const fn with_offset(mut self, x: u32, y: u32) -> Self {
        self.frame.x_offset = x;
        self.frame.y_offset = y;
        self
    }

    /// How its pixels meet what is on the canvas. [`Blend::Over`] by default.
    pub const fn with_blend(mut self, blend: Blend) -> Self {
        self.frame.blend = blend;
        self
    }

    /// What happens to its part of the canvas afterwards. [`Dispose::None`] by
    /// default.
    pub const fn with_dispose(mut self, dispose: Dispose) -> Self {
        self.frame.dispose = dispose;
        self
    }

    /// The compressed image. That of a frame from [`Mux::frame`] is a WebP file.
    #[must_use]
    pub fn image(&self) -> &[u8] {
        &self.frame.bitstream
    }

    /// Its left edge on the canvas.
    #[must_use]
    pub const fn x(&self) -> u32 {
        self.frame.x_offset
    }

    /// Its top edge on the canvas.
    #[must_use]
    pub const fn y(&self) -> u32 {
        self.frame.y_offset
    }

    /// How long it is shown, in milliseconds.
    #[must_use]
    pub const fn duration_ms(&self) -> u64 {
        self.duration_ms
    }

    /// How its pixels meet what is on the canvas.
    #[must_use]
    pub const fn blend(&self) -> Blend {
        self.frame.blend
    }

    /// What happens to its part of the canvas afterwards.
    #[must_use]
    pub const fn dispose(&self) -> Dispose {
        self.frame.dispose
    }
}

impl fmt::Debug for MuxFrame<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MuxFrame")
            .field("image_len", &self.image().len())
            .field("x", &self.x())
            .field("y", &self.y())
            .field("duration_ms", &self.duration_ms())
            .field("blend", &self.blend())
            .field("dispose", &self.dispose())
            .finish()
    }
}

/// The parts of a WebP file.
///
/// Start from [`Mux::new`] or [`Mux::read`], change the parts, and write the file
/// with [`Mux::to_bytes`]. Data passed in as a borrowed slice is not copied until
/// then. After an error, the parts are what they were.
///
/// ```
/// use webp_turbo::mux::{Mux, MuxFrame};
/// use webp_turbo::{EncodeOptions, encode_rgba8};
///
/// // An animation from two still files.
/// let options = EncodeOptions::lossy(75.0);
/// let first = encode_rgba8(&[90, 90, 90, 255].repeat(16 * 16), 16, 16, &options)?;
/// let second = encode_rgba8(&[200, 90, 90, 255].repeat(8 * 8), 8, 8, &options)?;
/// let mut mux = Mux::new();
/// mux.push_frame(MuxFrame::new(&first, 100))?;
/// mux.push_frame(MuxFrame::new(&second, 100).with_offset(4, 4))?;
/// let file = mux.to_bytes()?;
/// # assert!(webp_turbo::read(&file, 256)?.is_animated());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Default)]
pub struct Mux<'a> {
    parts: edit::Mux<'a>,
}

impl<'a> Mux<'a> {
    /// Without any parts.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes a file apart. The parts borrow from it. Bytes after the end that its
    /// header gives are ignored.
    ///
    /// The images are checked only as far as their headers, so that a file that can
    /// be read here need not decode.
    ///
    /// # Errors
    ///
    /// [`MuxError::NotWebP`], [`MuxError::Truncated`], [`MuxError::Malformed`] or
    /// [`MuxError::Unsupported`].
    pub fn read(file: &'a [u8]) -> Result<Self, MuxError> {
        let header = file.get(..RIFF_HEADER_SIZE).unwrap_or(file);
        let is_webp = header
            .iter()
            .zip(b"RIFF\0\0\0\0WEBP")
            .enumerate()
            .all(|(i, (byte, expected))| (4..8).contains(&i) || byte == expected);
        if !is_webp {
            return Err(MuxError::NotWebP);
        }
        let parts = edit::Mux::read(file).map_err(public_error)?;
        Ok(Self { parts })
    }

    /// The ICC profile. `None` if there is none, or an empty one.
    #[must_use]
    pub fn icc_profile(&self) -> Option<&[u8]> {
        self.metadata(ICCP)
    }

    /// Sets the ICC profile, or with an empty one removes it.
    ///
    /// # Errors
    ///
    /// [`MuxError::ChunkTooLarge`].
    pub fn set_icc_profile(&mut self, icc: impl Into<Cow<'a, [u8]>>) -> Result<(), MuxError> {
        self.set_metadata(ICCP, icc.into())
    }

    /// The Exif metadata. `None` if there is none, or it is empty.
    #[must_use]
    pub fn exif(&self) -> Option<&[u8]> {
        self.metadata(EXIF)
    }

    /// Sets the Exif metadata, or with an empty one removes it.
    ///
    /// # Errors
    ///
    /// [`MuxError::ChunkTooLarge`].
    pub fn set_exif(&mut self, exif: impl Into<Cow<'a, [u8]>>) -> Result<(), MuxError> {
        self.set_metadata(EXIF, exif.into())
    }

    /// The XMP packet. `None` if there is none, or an empty one.
    #[must_use]
    pub fn xmp(&self) -> Option<&[u8]> {
        self.metadata(XMP)
    }

    /// Sets the XMP packet, or with an empty one removes it.
    ///
    /// # Errors
    ///
    /// [`MuxError::ChunkTooLarge`].
    pub fn set_xmp(&mut self, xmp: impl Into<Cow<'a, [u8]>>) -> Result<(), MuxError> {
        self.set_metadata(XMP, xmp.into())
    }

    /// The first chunk of a kind that the format does not define. `None` if there is
    /// none, or an empty one.
    #[must_use]
    pub fn unknown_chunk(&self, kind: FourCc) -> Option<&[u8]> {
        let mut chunks = self.parts.unknown.iter();
        let chunk = chunks.find(|chunk| chunk.tag == kind.0)?;
        Some(&*chunk.data).filter(|data| !data.is_empty())
    }

    /// Sets a chunk of a kind that the format does not define, or with an empty one
    /// removes it. Decoders skip such chunks. They are written at the end of the
    /// file.
    ///
    /// # Errors
    ///
    /// [`MuxError::ReservedChunk`] for a kind that the format does define, and
    /// [`MuxError::ChunkTooLarge`].
    pub fn set_unknown_chunk(
        &mut self,
        kind: FourCc,
        data: impl Into<Cow<'a, [u8]>>,
    ) -> Result<(), MuxError> {
        if ChunkId::from_tag(kind.0) != ChunkId::Unknown {
            return Err(MuxError::ReservedChunk(kind));
        }
        self.set_metadata(kind.0, data.into())
    }

    fn metadata(&self, tag: [u8; 4]) -> Option<&[u8]> {
        let data = self.parts.chunk(tag).ok();
        data.filter(|data| !data.is_empty())
    }

    /// Replaces the chunks of a kind, where the first of them is.
    fn set_metadata(&mut self, tag: [u8; 4], data: Cow<'a, [u8]>) -> Result<(), MuxError> {
        if data.len() > MAX_CHUNK_PAYLOAD {
            return Err(MuxError::ChunkTooLarge(FourCc(tag)));
        }
        let chunks = self.parts.chunk_list_mut(ChunkId::from_tag(tag));
        let position = chunks.iter().position(|chunk| chunk.tag == tag);
        chunks.retain(|chunk| chunk.tag != tag);
        if !data.is_empty() {
            chunks.insert(position.unwrap_or(chunks.len()), Chunk { tag, data });
        }
        Ok(())
    }

    /// Makes this a still image, in place of any images it has.
    ///
    /// `image` is a WebP file, whose first image is taken without its metadata, or
    /// the payload of a `VP8 ` or `VP8L` chunk. The canvas gets its size.
    ///
    /// # Errors
    ///
    /// [`MuxError::InvalidImage`].
    pub fn set_image(&mut self, image: impl Into<Cow<'a, [u8]>>) -> Result<(), MuxError> {
        let set = self.parts.set_image(image);
        set.map_err(|_| MuxError::InvalidImage)?;
        self.set_canvas_size(None)
    }

    /// The number of images: 1 for a still file, the number of frames for an
    /// animation.
    #[must_use]
    pub fn num_frames(&self) -> u32 {
        // Each image takes far more than a byte of memory.
        u32::try_from(self.parts.num_images()).unwrap_or(u32::MAX)
    }

    /// An image or frame, counted from 0. The image is copied into a file of its own.
    /// That of a still file is at 0,0 and has a duration of 1.
    ///
    /// # Errors
    ///
    /// [`MuxError::NoSuchFrame`].
    pub fn frame(&self, index: u32) -> Result<MuxFrame<'static>, MuxError> {
        match self.parts.frame(index as usize) {
            Ok(mut frame) => Ok(MuxFrame {
                duration_ms: std::mem::take(&mut frame.duration).into(),
                frame,
            }),
            Err(super::MuxError::NotFound) => Err(self.no_such_frame(index)),
            // The alpha and the image together are over 4 GiB.
            Err(_) => Err(MuxError::FileTooLarge),
        }
    }

    /// Adds a frame to the end of the animation.
    ///
    /// # Errors
    ///
    /// [`MuxError::StillImage`] when this is a still image, and
    /// [`MuxError::Offset`], [`MuxError::Duration`] or [`MuxError::InvalidImage`] for
    /// what is wrong with the frame. That it is on the canvas is checked when the
    /// file is written.
    pub fn push_frame(&mut self, frame: MuxFrame<'a>) -> Result<(), MuxError> {
        let MuxFrame {
            mut frame,
            duration_ms,
        } = frame;
        let is_still = |image: &MuxImage<'_>| image.header.is_none();
        if self.parts.images.first().is_some_and(is_still) {
            return Err(MuxError::StillImage);
        }
        let (x, y) = (frame.x_offset, frame.y_offset);
        if (x | y) % 2 != 0 || x >= MAX_POSITION_OFFSET || y >= MAX_POSITION_OFFSET {
            return Err(MuxError::Offset { x, y });
        }
        frame.duration = match u32::try_from(duration_ms) {
            Ok(duration) if duration < MAX_DURATION => duration,
            _ => return Err(MuxError::Duration { duration_ms }),
        };
        let push = self.parts.push_frame(frame);
        push.map_err(|_| MuxError::InvalidImage)
    }

    /// Removes an image or frame, counted from 0.
    ///
    /// # Errors
    ///
    /// [`MuxError::NoSuchFrame`].
    pub fn remove_frame(&mut self, index: u32) -> Result<(), MuxError> {
        let removed = self.parts.delete_frame(index as usize);
        removed.map_err(|_| self.no_such_frame(index))
    }

    fn no_such_frame(&self, index: u32) -> MuxError {
        MuxError::NoSuchFrame {
            index,
            num_frames: self.num_frames(),
        }
    }

    /// The width and height of the canvas: those that are set or were read, or else
    /// those the images need. `None` when there is neither.
    #[must_use]
    pub fn canvas_size(&self) -> Option<(u32, u32)> {
        let set = (self.parts.canvas_width, self.parts.canvas_height);
        if set != (0, 0) {
            return Some(set);
        }
        if self.parts.images.is_empty() {
            return None;
        }
        self.parts.adjusted_canvas_size().ok()
    }

    /// Sets the width and height of the canvas, or makes it fit the images with
    /// `None`. A file that was read has the size it says.
    ///
    /// # Errors
    ///
    /// [`MuxError::CanvasSize`].
    pub fn set_canvas_size(&mut self, size: Option<(u32, u32)>) -> Result<(), MuxError> {
        let (width, height) = size.unwrap_or((0, 0));
        let error = MuxError::CanvasSize { width, height };
        if size.is_some() && (width == 0 || height == 0) {
            return Err(error);
        }
        let set = self.parts.set_canvas_size(width, height);
        set.map_err(|_| error)
    }

    /// How many times an animation is shown. [`LoopCount::Forever`] unless it is set
    /// or was read.
    #[must_use]
    pub fn loop_count(&self) -> LoopCount {
        LoopCount::from_file(self.params().loop_count)
    }

    /// Sets how many times an animation is shown.
    pub fn set_loop_count(&mut self, count: LoopCount) {
        self.parts.set_animation_params(AnimParams {
            loop_count: count.to_file(),
            ..self.params()
        });
    }

    /// The colour behind the frames of an animation. White unless it is set or was
    /// read. Decoders may show another one, and most show none.
    #[must_use]
    pub fn background(&self) -> Rgba {
        self.params().background
    }

    /// Sets the colour behind the frames of an animation.
    pub fn set_background(&mut self, color: Rgba) {
        self.parts.set_animation_params(AnimParams {
            background: color,
            ..self.params()
        });
    }

    fn params(&self) -> AnimParams {
        self.parts.animation_params().unwrap_or_default()
    }

    /// Writes the file.
    ///
    /// A single frame that covers the canvas is written as a still image, and the
    /// extended format is used only when the parts need it.
    ///
    /// # Errors
    ///
    /// [`MuxError::NoImage`], [`MuxError::CanvasSize`],
    /// [`MuxError::FrameOutsideCanvas`] or [`MuxError::FileTooLarge`] when the parts
    /// do not make a file, [`MuxError::Malformed`] when what was read does not, and
    /// [`MuxError::OutOfMemory`].
    pub fn to_bytes(&self) -> Result<Vec<u8>, MuxError> {
        self.check()?;
        // Writing changes the parts, so it gets others with the same data.
        let mut parts = self.parts.borrowed();
        if parts.anim.is_empty() && parts.num_frames() > 0 {
            parts.set_animation_params(AnimParams::default());
        }
        parts.assemble().map_err(public_error)
    }

    /// Names what keeps the parts from being written.
    fn check(&self) -> Result<(), MuxError> {
        let parts = &self.parts;
        let first = parts.images.first().ok_or(MuxError::NoImage)?;
        let (width, height) = self.canvas_size().ok_or(MuxError::NoImage)?;
        let canvas = MuxError::CanvasSize { width, height };
        let is_still = first.header.is_none();
        if width > MAX_CANVAS_SIZE
            || height > MAX_CANVAS_SIZE
            || u64::from(width) * u64::from(height) >= MAX_IMAGE_AREA
            || (is_still && (first.width, first.height) != (width, height))
        {
            return Err(canvas);
        }
        for (index, image) in (0..).zip(&parts.images) {
            let (x, y) = image.offset().unwrap_or((0, 0));
            if x + image.width > width || y + image.height > height {
                return Err(MuxError::FrameOutsideCanvas { index });
            }
        }
        let chunks = [
            &parts.iccp,
            &parts.exif,
            &parts.xmp,
            &parts.anim,
            &parts.unknown,
        ];
        // The header is not always needed, but a file is never that close.
        let size = RIFF_HEADER_SIZE as u64
            + size_with_padding(VP8X_CHUNK_SIZE as u64)
            + chunks
                .map(|chunks| chunk_list_disk_size(chunks))
                .iter()
                .sum::<u64>()
            + parts.images.iter().map(MuxImage::disk_size).sum::<u64>();
        if size > u32::MAX.into() {
            return Err(MuxError::FileTooLarge);
        }
        Ok(())
    }
}

impl fmt::Debug for Mux<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mux")
            .field("num_frames", &self.num_frames())
            .field("canvas_size", &self.canvas_size())
            .finish_non_exhaustive()
    }
}
