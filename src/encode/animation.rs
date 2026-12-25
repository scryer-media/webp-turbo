//! Encoding of animations.

use std::borrow::Cow;
use std::fmt;

use super::Metadata;
use super::error::EncodeError;
use super::pixels::Pixels;
use super::settings::Coding;
use crate::container::{
    AnimEncodeError, AnimEncoder, AnimEncoderOptions, MAX_CANVAS_SIZE, MAX_DURATION, MuxError,
    encode_still,
};
use crate::decode::LoopCount;
use crate::enc::{self, Config, Picture};
use crate::pixel::Rgba;

type StillEncoder = fn(&Config, Cow<'_, Picture<'_>>) -> Result<Vec<u8>, enc::EncodeError>;

/// What an animation as a whole is like, and how hard to work on it.
///
/// The defaults are libwebp's: it repeats forever, over white, and only its first
/// frame is a key frame.
///
/// ```
/// use std::num::NonZeroU16;
/// use webp_turbo::{AnimationOptions, LoopCount};
///
/// let twice = NonZeroU16::new(2).unwrap();
/// let options = AnimationOptions::new()
///     .with_loop_count(LoopCount::Times(twice))
///     .with_key_frame_interval(9, 17);
/// ```
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct AnimationOptions<'a> {
    options: AnimEncoderOptions,
    threads: u16,
    metadata: Metadata<'a>,
}

impl<'a> AnimationOptions<'a> {
    /// The defaults.
    pub fn new() -> Self {
        Self {
            options: AnimEncoderOptions::default(),
            threads: 1,
            metadata: Metadata::default(),
        }
    }

    /// How many times the animation is shown. [`LoopCount::Forever`] by default.
    pub fn with_loop_count(mut self, count: LoopCount) -> Self {
        self.options.params.loop_count = count.to_file();
        self
    }

    /// The colour behind the frames, which is white by default. Decoders may show
    /// another one, and most show none.
    pub const fn with_background(mut self, color: Rgba) -> Self {
        self.options.params.background = color;
        self
    }

    /// The fewest and the most frames from one key frame to the next.
    ///
    /// A key frame does not depend on those before it, so that a decoder can start
    /// there, which makes seeking faster and the file larger. A `max` of 1 makes
    /// every frame one, and 0 only the first, which is the default. `min` is moved
    /// to where it is below `max` and above half of it, and no more than 30 below it.
    pub const fn with_key_frame_interval(mut self, min: u32, max: u32) -> Self {
        self.options.kmin = min;
        self.options.kmax = max;
        self
    }

    /// Tries every way of storing each frame and keeps the smallest. It takes
    /// several times as long, and no frame but the first is a key frame.
    pub const fn with_minimized_size(mut self, minimized: bool) -> Self {
        self.options.minimize_size = minimized;
        self
    }

    /// Encodes each frame both lossily and losslessly where either may be smaller,
    /// and keeps the smaller one, whichever [`Coding`] the frame is given with.
    ///
    /// The other way of encoding has the method, the quality or effort and the
    /// exactness of the one that is given, and defaults for the rest.
    pub const fn with_mixed_coding(mut self, mixed: bool) -> Self {
        self.options.allow_mixed = mixed;
        self
    }

    /// Encodes each picture on up to `threads` threads, as
    /// [`EncodeOptions::with_threads`](crate::EncodeOptions::with_threads) does.
    pub const fn with_threads(mut self, threads: u16) -> Self {
        self.threads = threads;
        self
    }

    /// Attaches an ICC profile, as it is; an empty one is left out.
    pub const fn with_icc_profile(mut self, icc: &'a [u8]) -> Self {
        self.metadata.icc = icc;
        self
    }

    /// Attaches Exif metadata, as it is; an empty one is left out.
    pub const fn with_exif(mut self, exif: &'a [u8]) -> Self {
        self.metadata.exif = exif;
        self
    }

    /// Attaches an XMP packet, as it is; an empty one is left out.
    pub const fn with_xmp(mut self, xmp: &'a [u8]) -> Self {
        self.metadata.xmp = xmp;
        self
    }
}

impl Default for AnimationOptions<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// Encodes an animation from pictures of the size of its canvas.
///
/// Only the part of a picture that differs from the last one is stored, in the
/// smallest of several ways, and a picture that is the same makes the last one last
/// longer. The file is the one libwebp's animation encoder writes.
///
/// ```
/// use webp_turbo::{AnimationEncoder, AnimationOptions, Lossy, Pixels};
///
/// let mut encoder = AnimationEncoder::new(16, 16, &AnimationOptions::new())?;
/// for (index, grey) in [0, 100, 200].into_iter().enumerate() {
///     let pixels = Pixels::luma8(vec![grey; 16 * 16], 16, 16);
///     encoder.add_frame(pixels, index as u64 * 40, Lossy::new(75.0))?;
/// }
/// let file = encoder.finish(Some(120))?;
/// # assert!(webp_turbo::read(&file, 256).unwrap().is_animated());
/// # Ok::<(), webp_turbo::EncodeError>(())
/// ```
pub struct AnimationEncoder {
    encoder: AnimEncoder<StillEncoder>,
    size: (u32, u32),
    threads: u16,
    /// The times of the first and of the last picture.
    times_ms: Option<(u64, u64)>,
}

impl fmt::Debug for AnimationEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnimationEncoder")
            .field("width", &self.size.0)
            .field("height", &self.size.1)
            .finish_non_exhaustive()
    }
}

impl AnimationEncoder {
    /// Starts an animation on a canvas of this size.
    ///
    /// # Errors
    ///
    /// [`EncodeError::Dimensions`] when a side is zero or over 2^24, or the canvas
    /// has 2^32 pixels or more.
    pub fn new(
        width: u32,
        height: u32,
        options: &AnimationOptions<'_>,
    ) -> Result<Self, EncodeError> {
        let dimensions = EncodeError::Dimensions { width, height };
        if width > MAX_CANVAS_SIZE || height > MAX_CANVAS_SIZE {
            return Err(dimensions);
        }
        let side = |side| usize::try_from(side).map_err(|_| dimensions);
        let encoder = AnimEncoder::new(
            side(width)?,
            side(height)?,
            options.options,
            encode_still as StillEncoder,
        );
        let mut encoder = encoder.map_err(|_| dimensions)?;
        let Metadata { icc, exif, xmp } = options.metadata;
        for (fourcc, data) in [(*b"ICCP", icc), (*b"EXIF", exif), (*b"XMP ", xmp)] {
            if !data.is_empty() {
                // It is refused only when it is too long for a chunk.
                encoder
                    .set_chunk(fourcc, data.to_vec())
                    .map_err(|_| EncodeError::FileTooLarge)?;
            }
        }
        Ok(Self {
            encoder,
            size: (width, height),
            threads: options.threads,
            times_ms: None,
        })
    }

    /// Shows a picture from `timestamp_ms` on, until the next one or the end.
    ///
    /// `pixels` is all of the canvas. Any timestamp will do for the first picture;
    /// the time of the others is counted from it. `coding` is of [`Lossy`] or
    /// [`Lossless`], and can be another one for each picture.
    ///
    /// Up to two pictures are held, however many there are, and the frames that are
    /// encoded.
    ///
    /// [`Lossy`]: crate::Lossy
    /// [`Lossless`]: crate::Lossless
    ///
    /// # Errors
    ///
    /// Those of [`encode`](crate::encode), a picture that is not of the size of the
    /// canvas, and a time that is out of order. The picture is not added then, and
    /// the encoder can still be used.
    pub fn add_frame(
        &mut self,
        pixels: Pixels<'_>,
        timestamp_ms: u64,
        coding: impl Into<Coding>,
    ) -> Result<(), EncodeError> {
        let actual = pixels.size();
        if actual != self.size {
            return Err(EncodeError::FrameSize {
                expected: self.size,
                actual,
            });
        }
        let time = self.time_in_encoder(timestamp_ms)?;
        let config = coding.into().config(self.threads)?;
        let picture = pixels.import(None)?;
        let result = self.encoder.add(picture, time, Some(&config));
        result.map_err(|error| public_error(error, self.size))?;
        let (first, _) = self.times_ms.unwrap_or((timestamp_ms, timestamp_ms));
        self.times_ms = Some((first, timestamp_ms));
        Ok(())
    }

    /// The time since the first picture. The encoder takes the difference to the one
    /// before, for which the lower 32 bits are enough.
    fn time_in_encoder(&self, timestamp_ms: u64) -> Result<u32, EncodeError> {
        let Some((first, previous_ms)) = self.times_ms else {
            return Ok(0);
        };
        match timestamp_ms.checked_sub(previous_ms) {
            Some(duration) if duration < MAX_DURATION.into() => Ok((timestamp_ms - first) as u32),
            _ => Err(EncodeError::Timestamp {
                previous_ms,
                timestamp_ms,
            }),
        }
    }

    /// Writes the file.
    ///
    /// The last picture is shown until `end_timestamp_ms`, or without it for the average time
    /// of the others. An animation that comes to one frame is written as a still
    /// image when it can be.
    ///
    /// # Errors
    ///
    /// [`EncodeError::NoFrames`] without a picture, [`EncodeError::Timestamp`] when
    /// the end is before the last picture, and [`EncodeError::FileTooLarge`].
    pub fn finish(mut self, end_timestamp_ms: Option<u64>) -> Result<Vec<u8>, EncodeError> {
        let size = self.size;
        if let Some(end) = end_timestamp_ms {
            let time = self.time_in_encoder(end)?;
            let result = self.encoder.end(time);
            result.map_err(|error| public_error(error, size))?;
        }
        let result = self.encoder.assemble();
        result.map_err(|error| public_error(error, size))
    }
}

fn public_error(error: AnimEncodeError, (width, height): (u32, u32)) -> EncodeError {
    match error {
        // What changed on a large canvas is larger than a frame can be.
        AnimEncodeError::Encode(enc::EncodeError::BadDimension) | AnimEncodeError::BadCanvas => {
            EncodeError::Dimensions { width, height }
        }
        AnimEncodeError::Encode(error) => error.into(),
        AnimEncodeError::NoFrames => EncodeError::NoFrames,
        AnimEncodeError::Mux(MuxError::OutOfMemory) => EncodeError::OutOfMemory,
        // The parts of the file are the encoder's own, so that only their size can
        // be refused.
        AnimEncodeError::Mux(_) => EncodeError::FileTooLarge,
        // Times are checked before the encoder gets them.
        AnimEncodeError::BadTimestamp | AnimEncodeError::BadPicture | AnimEncodeError::Decode => {
            EncodeError::Internal
        }
    }
}
