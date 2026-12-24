// Ported from libwebp 1.6.0 (4fa2191): src/mux/anim_encode.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the still encoder is a
// parameter; a frame's rectangle is moved together or copied out for the
// encoder, where the original encodes a view of the canvas, and the change the
// encoder makes to the canvas through that view is made here; the previous
// canvas with its frame disposed of is not a third canvas, as the two take
// turns in one; what changed is looked for by row, several pixels at a time;
// errors are values where the original formats a string, and there are no
// warnings to print; assembling consumes the encoder; cached frames are in a
// queue.

//! Encoding an animation from full-canvas pictures.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::fmt;
use std::io::Cursor;

use super::internal::{MAX_DURATION, MAX_IMAGE_AREA};
use super::{AnimParams, Blend, Dispose, Frame, Mux, MuxError};
use crate::decoder::WebPDecoder;
use crate::enc::picture::replace_transparent_pixels;
use crate::enc::{Config, EncodeError, Picture};
use crate::encoder::EncodingError;

/// How an animation is encoded: libwebp's `WebPAnimEncoderOptions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimEncoderOptions {
    /// Background colour and loop count. Default: white, forever.
    pub params: AnimParams,
    /// Try every way of storing each frame and keep the smallest. Slow, and
    /// makes the first frame the only key frame. Default: false.
    pub minimize_size: bool,
    /// The fewest frames from one key frame to the next. It is adjusted to lie
    /// below `kmax` and above half of it, and no more than 30 below it.
    pub kmin: u32,
    /// The most frames from one key frame to the next. 0 makes the first frame
    /// the only key frame, and 1 makes every frame one. Playback can start or
    /// seek only at a key frame. Default: no limit.
    pub kmax: u32,
    /// Choose between lossy and lossless for each frame, whichever is smaller,
    /// instead of what its settings say. Default: false.
    pub allow_mixed: bool,
}

/// `INT_MAX`, which stands for no limit.
const KMAX_NONE: u32 = i32::MAX as u32;

impl Default for AnimEncoderOptions {
    /// `DefaultEncoderOptions`: loops forever over white, with one key frame.
    fn default() -> Self {
        AnimEncoderOptions {
            params: AnimParams {
                bgcolor: 0xffff_ffff,
                loop_count: 0,
            },
            minimize_size: false,
            kmin: KMAX_NONE - 1,
            kmax: KMAX_NONE,
            allow_mixed: false,
        }
    }
}

impl AnimEncoderOptions {
    /// `SanitizeEncoderOptions`.
    fn sanitized(mut self) -> Self {
        const MAX_CACHED_FRAMES: u32 = 30;
        self.kmax = self.kmax.min(KMAX_NONE);
        if self.minimize_size || self.kmax == 0 {
            self.kmax = KMAX_NONE;
            self.kmin = self.kmax - 1;
        }
        if self.kmax == 1 {
            // Every frame is a key frame.
            self.kmin = 0;
            self.kmax = 0;
            return self;
        }
        if self.kmin >= self.kmax {
            self.kmin = self.kmax - 1;
        } else {
            // So that every cached frame can be written once `kmax` frames
            // have passed since the last key frame.
            let kmin_limit = self.kmax / 2 + 1;
            if self.kmin < kmin_limit && kmin_limit < self.kmax {
                self.kmin = kmin_limit;
            }
        }
        if self.kmax - self.kmin > MAX_CACHED_FRAMES {
            self.kmin = self.kmax - MAX_CACHED_FRAMES;
        }
        self
    }
}

/// Why an animation could not be encoded.
#[derive(Debug)]
#[non_exhaustive]
pub enum AnimEncodeError {
    /// A picture could not be encoded.
    Encode(EncodingError),
    /// The container could not be written.
    Mux(MuxError),
    /// The canvas has a zero side, or an area of 2^32 pixels or more.
    BadCanvas,
    /// The pixels given are not as many as the canvas has.
    BadPicture,
    /// A timestamp is below the one before it, or 2^24 ms or more above it.
    BadTimestamp,
    /// No picture was added.
    NoFrames,
    /// The one frame of the animation could not be decoded again, to store it
    /// as a still image.
    Decode,
}

impl fmt::Display for AnimEncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            AnimEncodeError::Encode(error) => return error.fmt(f),
            AnimEncodeError::Mux(error) => return error.fmt(f),
            AnimEncodeError::BadCanvas => "the canvas is empty or too large",
            AnimEncodeError::BadPicture => "a picture is not the size of the canvas",
            AnimEncodeError::BadTimestamp => "a timestamp is out of order or too late",
            AnimEncodeError::NoFrames => "the animation has no pictures",
            AnimEncodeError::Decode => "the only frame could not be decoded again",
        })
    }
}

impl std::error::Error for AnimEncodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AnimEncodeError::Encode(error) => Some(error),
            AnimEncodeError::Mux(error) => Some(error),
            AnimEncodeError::BadCanvas
            | AnimEncodeError::BadPicture
            | AnimEncodeError::BadTimestamp
            | AnimEncodeError::NoFrames
            | AnimEncodeError::Decode => None,
        }
    }
}

impl From<EncodingError> for AnimEncodeError {
    fn from(error: EncodingError) -> Self {
        AnimEncodeError::Encode(error)
    }
}

impl From<EncodeError> for AnimEncodeError {
    fn from(error: EncodeError) -> Self {
        AnimEncodeError::Encode(error.into())
    }
}

impl From<MuxError> for AnimEncodeError {
    fn from(error: MuxError) -> Self {
        AnimEncodeError::Mux(error)
    }
}

/// `FrameRectangle`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Rect {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

impl Rect {
    /// All of a picture.
    fn of(picture: &Picture) -> Rect {
        Rect {
            x: 0,
            y: 0,
            width: picture.width,
            height: picture.height,
        }
    }

    fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    fn area(&self) -> u64 {
        self.width as u64 * self.height as u64
    }

    /// `SnapToEvenOffsets`.
    fn snap_to_even_offsets(&mut self) {
        self.width += self.x & 1;
        self.height += self.y & 1;
        self.x &= !1;
        self.y &= !1;
    }
}

/// `EncodedFrame`: the two forms a cached frame has while it is undecided
/// which will be written.
#[derive(Debug, Default)]
struct EncodedFrame {
    /// As a rectangle over the previous frame.
    sub_frame: Frame<'static>,
    /// As a key frame.
    key_frame: Frame<'static>,
    /// Whether the key frame is chosen.
    is_key_frame: bool,
}

/// `Candidate`: one encoding of a frame.
struct Candidate {
    bitstream: Vec<u8>,
    rect: Rect,
    blend: Blend,
}

/// The candidates of a frame, in the order in which ties are settled:
/// lossless then lossy, each with the previous frame kept then disposed.
type Candidates = [Option<Candidate>; 4];

/// `SubFrameParams`: what changed since the canvas a frame is drawn on.
#[derive(Clone, Copy)]
struct SubRects {
    lossless: Rect,
    /// Can be smaller, as lossy coding ignores small differences.
    lossy: Rect,
}

const DELTA_INFINITY: i64 = 1 << 32;

/// A fully transparent pixel. The lossless encoder writes every transparent
/// pixel as this unless told to be exact.
const TRANSPARENT_COLOR: u32 = 0;

/// Builds an animation from full-canvas pictures: `WebPAnimEncoder`.
///
/// `E` encodes one still picture, always given as ARGB, and returns the
/// complete WebP file. It is called with several settings and rectangles for
/// each frame, and the smallest result is kept.
pub(crate) struct AnimEncoder<E> {
    encode: E,
    options: AnimEncoderOptions,
    /// The rectangle of the previous frame.
    prev_rect: Rect,
    /// The configuration of the last picture added.
    last_config: Config,
    /// The same with lossy and lossless exchanged.
    last_config_reversed: Config,

    /// The current canvas, with changes that help it compress.
    curr_canvas_copy: Picture,
    /// Whether the copy has changes that the next candidate must not see.
    curr_canvas_copy_modified: bool,
    /// The previous canvas. While a frame is tried on top of the canvas after
    /// the previous frame is disposed of, it is that one. Before the first
    /// frame it is a single transparent row, with a stride of 0.
    prev_canvas: Picture,

    /// Frames not yet written, because which form they take is undecided.
    encoded_frames: VecDeque<EncodedFrame>,
    /// How many frames `encoded_frames` may hold.
    size: usize,
    /// How many of them are decided and ready to write.
    flush_count: usize,

    /// The smallest cost of a key frame over a rectangle since the last one.
    best_delta: i64,
    /// Which cached frame has that cost.
    keyframe: Option<usize>,
    count_since_key_frame: u32,

    first_timestamp: u32,
    prev_timestamp: u32,
    /// Whether the previous frame can still become a key frame.
    prev_candidate_undecided: bool,

    is_first_frame: bool,
    got_end: bool,
    in_frame_count: usize,
    out_frame_count: usize,

    mux: Mux<'static>,
}

impl<E> AnimEncoder<E>
where
    E: FnMut(&Config, &Picture) -> Result<Vec<u8>, EncodeError>,
{
    /// Starts an animation on a canvas of this size: `WebPAnimEncoderNew`.
    pub(crate) fn new(
        width: usize,
        height: usize,
        options: AnimEncoderOptions,
        encode: E,
    ) -> Result<Self, AnimEncodeError> {
        let area = (width as u64).checked_mul(height as u64);
        let len = match (area, width.checked_mul(height)) {
            (Some(area), Some(len)) if area != 0 && area < MAX_IMAGE_AREA => len,
            _ => return Err(AnimEncodeError::BadCanvas),
        };
        let options = options.sanitized();
        let canvas = |len, argb_stride| Picture {
            use_argb: true,
            width,
            height,
            argb: vec![TRANSPARENT_COLOR; len],
            argb_stride,
            ..Picture::default()
        };
        Ok(AnimEncoder {
            encode,
            options,
            prev_rect: Rect::default(),
            last_config: Config::default(),
            last_config_reversed: Config::default(),
            curr_canvas_copy: canvas(len, width),
            curr_canvas_copy_modified: true,
            prev_canvas: canvas(width, 0),
            encoded_frames: VecDeque::new(),
            // One more than the frames between key frames, for the previous
            // frame, and room for at least two.
            size: ((options.kmax - options.kmin) as usize + 1).max(2),
            flush_count: 0,
            best_delta: DELTA_INFINITY,
            keyframe: None,
            count_since_key_frame: 0,
            first_timestamp: 0,
            prev_timestamp: 0,
            prev_candidate_undecided: false,
            is_first_frame: true,
            got_end: false,
            in_frame_count: 0,
            out_frame_count: 0,
            mux: Mux::new(),
        })
    }

    /// Adds a picture to be shown from `timestamp`, in milliseconds:
    /// `WebPAnimEncoderAdd`. It is the size of the canvas. Without a
    /// configuration it is encoded losslessly with default settings.
    ///
    /// A picture identical to the last one lengthens it instead of adding a
    /// frame. A YUV picture is converted to RGB, which loses a little.
    pub(crate) fn add(
        &mut self,
        picture: &Picture,
        timestamp: u32,
        config: Option<&Config>,
    ) -> Result<(), AnimEncodeError> {
        self.advance(timestamp)?;

        if (picture.width, picture.height)
            != (self.curr_canvas_copy.width, self.curr_canvas_copy.height)
        {
            return Err(AnimEncodeError::BadPicture);
        }
        let converted;
        let picture = if picture.use_argb {
            picture
        } else {
            converted = picture.yuva_as_argb().map_err(|error| match error {
                EncodeError::OutOfMemory => error.into(),
                _ => AnimEncodeError::BadPicture,
            })?;
            &converted
        };
        if picture.argb_stride < picture.width
            || picture.argb.len() < picture.argb_stride * (picture.height - 1) + picture.width
        {
            return Err(AnimEncodeError::BadPicture);
        }

        let config = match config {
            Some(config) => {
                config.validate().map_err(EncodingError::from)?;
                config.clone()
            }
            None => Config {
                lossless: true,
                ..Config::default()
            },
        };

        self.copy_current_canvas(picture);
        let result = self.cache_frame(picture, &config);
        self.curr_canvas_copy_modified = true;
        result?;
        self.flush_frames()?;
        self.prev_timestamp = timestamp;
        Ok(())
    }

    /// Says when the last picture stops being shown: `WebPAnimEncoderAdd`
    /// with no frame. Without this the last picture is shown for the average
    /// time of the others.
    pub(crate) fn end(&mut self, timestamp: u32) -> Result<(), AnimEncodeError> {
        self.advance(timestamp)?;
        self.got_end = true;
        self.prev_timestamp = timestamp;
        Ok(())
    }

    /// Sets a metadata chunk: `WebPAnimEncoderSetChunk`.
    pub(crate) fn set_chunk(&mut self, fourcc: [u8; 4], data: Vec<u8>) -> Result<(), MuxError> {
        self.mux.set_chunk(fourcc, data)
    }

    /// Reads a metadata chunk back: `WebPAnimEncoderGetChunk`.
    pub(crate) fn chunk(&self, fourcc: [u8; 4]) -> Result<&[u8], MuxError> {
        self.mux.chunk(fourcc)
    }

    /// Removes a metadata chunk: `WebPAnimEncoderDeleteChunk`.
    pub(crate) fn delete_chunk(&mut self, fourcc: [u8; 4]) -> Result<(), MuxError> {
        self.mux.delete_chunk(fourcc)
    }

    /// Writes the file: `WebPAnimEncoderAssemble`. An animation that comes to
    /// one frame may be written as a still image.
    pub(crate) fn assemble(mut self) -> Result<Vec<u8>, AnimEncodeError> {
        if self.in_frame_count == 0 {
            return Err(AnimEncodeError::NoFrames);
        }
        if !self.got_end && self.in_frame_count > 1 && !self.encoded_frames.is_empty() {
            let delta_time = f64::from(self.prev_timestamp.wrapping_sub(self.first_timestamp));
            let average = (delta_time / (self.in_frame_count - 1) as f64) as u32;
            self.increase_previous_duration(average);
        }
        self.flush_count = self.encoded_frames.len();
        self.flush_frames()?;

        let (width, height) = (self.prev_canvas.width, self.prev_canvas.height);
        let side = |side| u32::try_from(side).map_err(|_| AnimEncodeError::BadCanvas);
        self.mux.set_canvas_size(side(width)?, side(height)?)?;
        self.mux.set_animation_params(self.options.params);
        // Writing the file takes as much memory again as the frames do.
        self.prev_canvas = Picture::default();
        if self.out_frame_count != 1 {
            self.curr_canvas_copy = Picture::default();
        }
        let file = self.mux.assemble()?;
        if self.out_frame_count == 1 {
            return self.optimize_single_frame(file);
        }
        Ok(file)
    }

    /// Extends the previous frame to `timestamp`: the part of
    /// `WebPAnimEncoderAdd` before the frame itself.
    fn advance(&mut self, timestamp: u32) -> Result<(), AnimEncodeError> {
        if self.is_first_frame {
            self.first_timestamp = timestamp;
            return Ok(());
        }
        // Wrapping around is fine.
        let duration = timestamp.wrapping_sub(self.prev_timestamp);
        if duration >= MAX_DURATION {
            return Err(AnimEncodeError::BadTimestamp);
        }
        self.increase_previous_duration(duration);
        // That may have added a frame, which can fill the cache.
        if self.encoded_frames.len() == self.size {
            self.flush_frames()?;
        }
        Ok(())
    }

    /// `CopyCurrentCanvas`.
    fn copy_current_canvas(&mut self, picture: &Picture) {
        if self.curr_canvas_copy_modified {
            copy_pixels(picture, &mut self.curr_canvas_copy);
            self.curr_canvas_copy_modified = false;
        }
    }

    /// `EncodeCandidate`: encodes a rectangle of the canvas copy.
    fn encode_candidate(
        &mut self,
        rect: Rect,
        config: &Config,
        use_blending: bool,
    ) -> Result<Candidate, EncodeError> {
        let blended_lossy;
        let config = if !config.lossless && use_blending {
            // Filtering would show as blocks once the frame is blended.
            blended_lossy = Config {
                autofilter: false,
                filter_strength: 0,
                ..config.clone()
            };
            &blended_lossy
        } else {
            config
        };

        // The original marks the copy as modified by every lossy encoding.
        self.curr_canvas_copy_modified |= !config.lossless;
        let bitstream = if self.curr_canvas_copy_modified {
            // The next candidate gets a new copy, so this one can be broken up.
            let pixels = std::mem::take(&mut self.curr_canvas_copy.argb);
            let len = pixels.len();
            let mut picture = take_rect(pixels, self.curr_canvas_copy.argb_stride, &rect);
            let result = (self.encode)(config, &picture);
            picture.argb.resize(len, TRANSPARENT_COLOR);
            self.curr_canvas_copy.argb = picture.argb;
            result?
        } else {
            let copy = &self.curr_canvas_copy;
            let bitstream = if rect == Rect::of(copy) {
                (self.encode)(config, copy)?
            } else {
                (self.encode)(config, &copy_rect(copy, &rect))?
            };
            if !config.exact {
                // The lossless encoder does this to its input.
                let pixels = rows_mut(&mut self.curr_canvas_copy, &rect);
                replace_transparent_pixels(pixels, TRANSPARENT_COLOR);
            }
            bitstream
        };
        Ok(Candidate {
            bitstream,
            rect,
            blend: if use_blending {
                Blend::Over
            } else {
                Blend::Replace
            },
        })
    }

    /// `GenerateCandidates`, for one way of disposing of the previous frame,
    /// which `prev_canvas` shows the result of.
    #[allow(clippy::too_many_arguments)]
    fn generate_candidates(
        &mut self,
        picture: &Picture,
        candidates: &mut Candidates,
        dispose: Dispose,
        is_lossless: bool,
        is_key_frame: bool,
        rects: SubRects,
        config_ll: &Config,
        config_lossy: &Config,
    ) -> Result<(), EncodeError> {
        // Below the first number lossy is not tried, above the second
        // lossless is not.
        const MIN_COLORS_LOSSY: usize = 31;
        const MAX_COLORS_LOSSLESS: usize = 194;

        self.copy_current_canvas(picture);
        let index = match dispose {
            Dispose::None => 0,
            Dispose::Background => 1,
        };
        let (evaluate_ll, evaluate_lossy) = if !self.options.allow_mixed {
            (is_lossless, !is_lossless)
        } else if self.options.minimize_size {
            (true, true)
        } else {
            let num_colors = count_colors(&self.curr_canvas_copy, &rects.lossless);
            (
                num_colors < MAX_COLORS_LOSSLESS,
                num_colors >= MIN_COLORS_LOSSY,
            )
        };

        let max_diff = quality_to_max_diff(config_lossy.quality);
        // Both before the lossless encoder changes the copy.
        let (prev, curr) = (&self.prev_canvas, &self.curr_canvas_copy);
        let use_blending_ll = evaluate_ll
            && !is_key_frame
            && is_blending_possible(prev, curr, &rects.lossless, |a, b| a == b);
        let use_blending_lossy = evaluate_lossy
            && !is_key_frame
            && is_blending_possible(prev, curr, &rects.lossy, |a, b| {
                pixels_are_similar(a, b, max_diff)
            });

        if evaluate_ll {
            self.copy_current_canvas(picture);
            if use_blending_ll {
                self.curr_canvas_copy_modified = increase_transparency(
                    &self.prev_canvas,
                    &rects.lossless,
                    &mut self.curr_canvas_copy,
                );
            }
            candidates[index] =
                Some(self.encode_candidate(rects.lossless, config_ll, use_blending_ll)?);
        }
        if evaluate_lossy {
            self.copy_current_canvas(picture);
            if use_blending_lossy {
                self.curr_canvas_copy_modified = flatten_similar_blocks(
                    &self.prev_canvas,
                    &rects.lossy,
                    &mut self.curr_canvas_copy,
                    max_diff,
                );
            }
            candidates[2 + index] =
                Some(self.encode_candidate(rects.lossy, config_lossy, use_blending_lossy)?);
        }
        Ok(())
    }

    /// `SetPreviousDisposeMethod`. The current frame is not in the cache yet.
    fn set_previous_dispose_method(&mut self, dispose: Dispose) {
        let Some(prev) = self.encoded_frames.back_mut() else {
            return;
        };
        if self.prev_candidate_undecided {
            debug_assert_eq!(dispose, Dispose::None);
            prev.sub_frame.dispose = dispose;
            prev.key_frame.dispose = dispose;
        } else if prev.is_key_frame {
            prev.key_frame.dispose = dispose;
        } else {
            prev.sub_frame.dispose = dispose;
        }
    }

    /// `IncreasePreviousDuration`.
    fn increase_previous_duration(&mut self, duration: u32) {
        /// A transparent pixel.
        const LOSSLESS_1X1: [u8; 28] = [
            0x52, 0x49, 0x46, 0x46, 0x14, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x4c, 0x08, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x10, 0x88, 0x88, 0x08,
        ];
        const LOSSY_1X1: [u8; 72] = [
            0x52, 0x49, 0x46, 0x46, 0x40, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x58, 0x0a, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x41, 0x4c, 0x50, 0x48, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x56, 0x50,
            0x38, 0x20, 0x18, 0x00, 0x00, 0x00, 0x30, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x01, 0x00,
            0x01, 0x00, 0x02, 0x00, 0x34, 0x25, 0xa4, 0x00, 0x03, 0x70, 0x00, 0xfe, 0xfb, 0xfd,
            0x50, 0x00,
        ];
        let Some(prev) = self.encoded_frames.back_mut() else {
            return;
        };
        let new_duration = prev.sub_frame.duration + duration;
        if new_duration < MAX_DURATION {
            prev.sub_frame.duration = new_duration;
            prev.key_frame.duration = new_duration;
            return;
        }
        // Too long for one frame: carry on with a transparent one blended
        // over it.
        let bitstream: &'static [u8] = if self.last_config.lossless || self.options.allow_mixed {
            &LOSSLESS_1X1
        } else {
            &LOSSY_1X1
        };
        self.flush_count = self.encoded_frames.len();
        self.encoded_frames.push_back(EncodedFrame {
            sub_frame: Frame {
                bitstream: Cow::Borrowed(bitstream),
                duration,
                ..Frame::default()
            },
            ..EncodedFrame::default()
        });
        self.count_since_key_frame += 1;
        self.prev_candidate_undecided = false;
        self.prev_rect = Rect {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        };
    }

    /// `PickBestCandidate`: the smallest, as a frame whose duration is set
    /// when the next one arrives.
    fn pick_best_candidate(
        &mut self,
        candidates: Candidates,
        is_key_frame: bool,
    ) -> Option<Frame<'static>> {
        let candidates = candidates.into_iter().enumerate();
        // The first of those that tie.
        let (index, best) = candidates
            .filter_map(|(index, candidate)| Some((index, candidate?)))
            .min_by_key(|(_, candidate)| candidate.bitstream.len())?;
        if !is_key_frame {
            // A key frame does not care how the previous one is disposed of,
            // and must not undo what the rectangle needs.
            self.set_previous_dispose_method(if index % 2 == 0 {
                Dispose::None
            } else {
                Dispose::Background
            });
        }
        self.prev_rect = best.rect;
        Some(Frame {
            bitstream: Cow::Owned(best.bitstream),
            // Below 2^32, as the canvas area is.
            x_offset: best.rect.x as u32,
            y_offset: best.rect.y as u32,
            duration: 0,
            dispose: Dispose::None,
            blend: best.blend,
        })
    }

    /// `SetFrame`: encodes the picture in the ways worth trying and returns
    /// the smallest, or `None` when nothing changed.
    fn set_frame(
        &mut self,
        picture: &Picture,
        config: &Config,
        is_key_frame: bool,
    ) -> Result<Option<Frame<'static>>, EncodeError> {
        let is_lossless = config.lossless;
        let consider_lossless = is_lossless || self.options.allow_mixed;
        let consider_lossy = !is_lossless || self.options.allow_mixed;
        let is_first_frame = self.is_first_frame;
        // Nothing to dispose of before a key frame, and while the previous
        // frame is undecided its rectangle is not known.
        let dispose_bg_possible = !is_key_frame && !self.prev_candidate_undecided;

        let config_ll = Config {
            lossless: true,
            ..config.clone()
        };
        let config_lossy = Config {
            lossless: false,
            ..config.clone()
        };
        self.last_config = config.clone();
        self.last_config_reversed = if is_lossless {
            config_lossy.clone()
        } else {
            config_ll.clone()
        };
        let quality = config.quality;

        // The first frame has no previous one to be merged into, so it is
        // written even when it is empty.
        let none_rects = get_sub_rects(
            &self.prev_canvas,
            &self.curr_canvas_copy,
            is_key_frame,
            is_first_frame,
            !is_first_frame,
            quality,
        );
        if (consider_lossless && none_rects.lossless.is_empty())
            || (consider_lossy && none_rects.lossy.is_empty())
        {
            return Ok(None);
        }

        let mut try_none = true;
        let mut try_bg = None;
        // What the previous frame's rectangle has on the canvas that
        // `prev_canvas` is not at the moment.
        let mut other_pixels = Vec::new();
        if dispose_bg_possible {
            other_pixels.resize(self.prev_rect.width * self.prev_rect.height, 0);
            swap_pixels(&mut self.prev_canvas, &self.prev_rect, &mut other_pixels);
            // Matching the disposed canvas is not matching the previous one,
            // so an empty rectangle does not mean the frame can be skipped.
            let bg_rects = get_sub_rects(
                &self.prev_canvas,
                &self.curr_canvas_copy,
                is_key_frame,
                is_first_frame,
                false,
                quality,
            );
            swap_pixels(&mut self.prev_canvas, &self.prev_rect, &mut other_pixels);
            if self.options.minimize_size {
                try_bg = Some(bg_rects);
            } else if (is_lossless && bg_rects.lossless.area() < none_rects.lossless.area())
                || (!is_lossless && bg_rects.lossy.area() < none_rects.lossy.area())
            {
                try_bg = Some(bg_rects);
                try_none = false;
            }
        }
        if try_bg.is_none() {
            other_pixels = Vec::new();
        }

        let mut candidates = Candidates::default();
        let mut generate = |encoder: &mut Self, dispose, rects| {
            encoder.generate_candidates(
                picture,
                &mut candidates,
                dispose,
                is_lossless,
                is_key_frame,
                rects,
                &config_ll,
                &config_lossy,
            )
        };
        if try_none {
            generate(self, Dispose::None, none_rects)?;
        }
        if let Some(rects) = try_bg {
            swap_pixels(&mut self.prev_canvas, &self.prev_rect, &mut other_pixels);
            let result = generate(self, Dispose::Background, rects);
            swap_pixels(&mut self.prev_canvas, &self.prev_rect, &mut other_pixels);
            result?;
        }
        Ok(self.pick_best_candidate(candidates, is_key_frame))
    }

    /// `CacheFrame`: encodes the picture and decides, or leaves for later,
    /// whether it is a key frame.
    fn cache_frame(&mut self, picture: &Picture, config: &Config) -> Result<(), AnimEncodeError> {
        // Its place in the cache.
        let position = self.encoded_frames.len();
        let mut encoded_frame = EncodedFrame::default();

        if self.is_first_frame {
            let frame = self.set_frame(picture, config, true)?;
            encoded_frame.key_frame = frame.unwrap_or_default();
            encoded_frame.is_key_frame = true;
            self.flush_count = 0;
            self.count_since_key_frame = 0;
            self.prev_candidate_undecided = false;
        } else {
            let Some(frame) = self.set_frame(picture, config, false)? else {
                // Nothing changed: the previous frame will be shown longer.
                self.in_frame_count += 1;
                return Ok(());
            };
            encoded_frame.sub_frame = frame;
            if self.count_since_key_frame < self.options.kmin {
                self.count_since_key_frame += 1;
                self.flush_count = position;
                self.prev_candidate_undecided = false;
            } else {
                let prev_rect_sub = self.prev_rect;
                let key_frame = self.set_frame(picture, config, true)?;
                encoded_frame.key_frame = key_frame.unwrap_or_default();
                let prev_rect_key = self.prev_rect;
                self.count_since_key_frame += 1;

                // What it costs to make this the key frame.
                let curr_delta = encoded_frame.key_frame.bitstream.len() as i64
                    - encoded_frame.sub_frame.bitstream.len() as i64;
                if curr_delta <= self.best_delta {
                    if let Some(old) = self.keyframe.and_then(|k| self.encoded_frames.get_mut(k)) {
                        old.is_key_frame = false;
                    }
                    encoded_frame.is_key_frame = true;
                    self.prev_candidate_undecided = true;
                    self.keyframe = Some(position);
                    self.best_delta = curr_delta;
                    self.flush_count = position;
                } else {
                    self.prev_candidate_undecided = false;
                }
                // Always so when both limits are zero.
                if self.count_since_key_frame >= self.options.kmax {
                    self.flush_count = position;
                    self.count_since_key_frame = 0;
                    self.keyframe = None;
                    self.best_delta = DELTA_INFINITY;
                }
                if !self.prev_candidate_undecided {
                    self.prev_rect = if encoded_frame.is_key_frame {
                        prev_rect_key
                    } else {
                        prev_rect_sub
                    };
                }
            }
        }

        self.encoded_frames.push_back(encoded_frame);
        if self.is_first_frame {
            self.prev_canvas = copy_rect(picture, &Rect::of(picture));
        } else {
            copy_pixels(picture, &mut self.prev_canvas);
        }
        self.is_first_frame = false;
        self.in_frame_count += 1;
        Ok(())
    }

    /// `FlushFrames`: writes the frames that are decided.
    fn flush_frames(&mut self) -> Result<(), MuxError> {
        while self.flush_count > 0 {
            let Some(frame) = self.encoded_frames.pop_front() else {
                self.flush_count = 0;
                break;
            };
            self.mux.push_frame(if frame.is_key_frame {
                frame.key_frame
            } else {
                frame.sub_frame
            })?;
            self.out_frame_count += 1;
            self.flush_count -= 1;
            self.keyframe = self.keyframe.and_then(|index| index.checked_sub(1));
        }
        Ok(())
    }

    /// `OptimizeSingleFrame`: when the only frame does not cover the canvas,
    /// encodes the whole canvas as a still image and keeps the smaller file.
    fn optimize_single_frame(mut self, file: Vec<u8>) -> Result<Vec<u8>, AnimEncodeError> {
        let mut mux = Mux::read(&file)?;
        if mux.num_frames() == 0 {
            return Ok(file);
        }
        let frame = mux.frame(0)?;
        let full_image = self.frame_to_full_canvas(&frame)?;
        mux.set_image(full_image)?;
        let still = mux.assemble()?;
        Ok(if still.len() < file.len() {
            still
        } else {
            file
        })
    }

    /// `FrameToFullCanvas`.
    fn frame_to_full_canvas(&mut self, frame: &Frame<'_>) -> Result<Vec<u8>, AnimEncodeError> {
        let mut canvas = std::mem::take(&mut self.curr_canvas_copy);
        decode_frame_onto_canvas(frame, &mut canvas).ok_or(AnimEncodeError::Decode)?;
        let first = (self.encode)(&self.last_config, &canvas)?;
        if !self.options.allow_mixed {
            return Ok(first);
        }
        if self.last_config.lossless && !self.last_config.exact {
            canvas.replace_transparent_pixels(TRANSPARENT_COLOR);
        }
        let second = (self.encode)(&self.last_config_reversed, &canvas)?;
        Ok(if second.len() < first.len() {
            second
        } else {
            first
        })
    }
}

/// The pixels of `rect` in each of its rows.
fn rows<'a>(picture: &'a Picture, rect: &Rect) -> impl Iterator<Item = &'a [u32]> {
    let (x, width) = (rect.x, rect.width);
    let start = (rect.y * picture.argb_stride).min(picture.argb.len());
    picture.argb[start..]
        .chunks(picture.argb_stride.max(1))
        .take(rect.height)
        .map(move |row| &row[x..x + width])
}

/// As [`rows`], to be written to.
fn rows_mut<'a>(picture: &'a mut Picture, rect: &Rect) -> impl Iterator<Item = &'a mut [u32]> {
    let (x, width) = (rect.x, rect.width);
    let start = (rect.y * picture.argb_stride).min(picture.argb.len());
    picture.argb[start..]
        .chunks_mut(picture.argb_stride.max(1))
        .take(rect.height)
        .map(move |row| &mut row[x..x + width])
}

/// `WebPCopyPixels`, between pictures of the same size.
fn copy_pixels(src: &Picture, dst: &mut Picture) {
    let all = Rect::of(src);
    for (src, dst) in rows(src, &all).zip(rows_mut(dst, &all)) {
        dst.copy_from_slice(src);
    }
}

/// `WebPPictureView`, as a copy.
fn copy_rect(picture: &Picture, rect: &Rect) -> Picture {
    let mut argb = Vec::with_capacity(rect.width * rect.height);
    for row in rows(picture, rect) {
        argb.extend_from_slice(row);
    }
    rect_picture(argb, rect)
}

/// The same, made out of the picture's own pixels, in rows of `stride`.
fn take_rect(mut argb: Vec<u32>, stride: usize, rect: &Rect) -> Picture {
    for row in 0..rect.height {
        // Never to further on than where it comes from.
        let start = (rect.y + row) * stride + rect.x;
        let to = row * rect.width;
        if start != to {
            argb.copy_within(start..start + rect.width, to);
        }
    }
    argb.truncate(rect.width * rect.height);
    rect_picture(argb, rect)
}

/// A picture of the size of `rect`.
fn rect_picture(argb: Vec<u32>, rect: &Rect) -> Picture {
    Picture {
        use_argb: true,
        width: rect.width,
        height: rect.height,
        argb,
        argb_stride: rect.width,
        ..Picture::default()
    }
}

/// Exchanges the pixels of `rect` with others. Those are transparent to start
/// with, which makes this `ClearRectangle` and then its undoing.
fn swap_pixels(picture: &mut Picture, rect: &Rect, pixels: &mut [u32]) {
    let pixels = pixels.chunks_exact_mut(rect.width.max(1));
    for (row, pixels) in rows_mut(picture, rect).zip(pixels) {
        row.swap_with_slice(pixels);
    }
}

/// How many colours a rectangle has, or 257 when it has more than 256:
/// `WebPGetColorPalette` with no palette.
// LANE-SEAM: duplicates src/enc/vp8l (GetColorPalette)
fn count_colors(picture: &Picture, rect: &Rect) -> usize {
    const MAX_PALETTE_SIZE: usize = 256;
    const HASH_BITS: u32 = 10;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let mut table = [None; HASH_SIZE];
    let mut num_colors = 0;
    let mut last = None;
    for &pixel in rows(picture, rect).flatten() {
        if last == Some(pixel) {
            continue;
        }
        last = Some(pixel);
        let mut key = (pixel.wrapping_mul(0x1e35_a7bd) >> (32 - HASH_BITS)) as usize;
        // There are always free entries.
        while let Some(color) = table[key]
            && color != pixel
        {
            key = (key + 1) % HASH_SIZE;
        }
        if table[key].is_none() {
            table[key] = Some(pixel);
            num_colors += 1;
            if num_colors > MAX_PALETTE_SIZE {
                break;
            }
        }
    }
    num_colors
}

/// `PixelsAreSimilar`: the same alpha, and no channel further apart than
/// `max_allowed_diff` once weighted by it.
// Without branches, so that it can be done for several pixels at once.
#[inline(always)]
fn pixels_are_similar(src: u32, dst: u32, max_allowed_diff: u32) -> bool {
    let dst_a = dst >> 24;
    let near = |shift: u32| {
        let (src, dst) = ((src >> shift) & 0xff, (dst >> shift) & 0xff);
        src.abs_diff(dst) * dst_a <= max_allowed_diff * 255
    };
    (src >> 24 == dst_a) & near(16) & near(8) & near(0)
}

/// How many pixels are compared at once.
const RUN: usize = 16;

/// Whether `same` holds for each pair of pixels. It should have no branches.
#[inline(always)]
fn all_same<const N: usize>(
    src: &[u32; N],
    dst: &[u32; N],
    same: impl Fn(u32, u32) -> bool,
) -> bool {
    let pairs = src.iter().zip(dst);
    pairs.fold(true, |all, (&src, &dst)| all & same(src, dst))
}

/// Whether `same` holds for each pair of pixels of two rows.
#[inline(always)]
fn row_is_same(src: &[u32], dst: &[u32], same: impl Fn(u32, u32) -> bool) -> bool {
    let (src_runs, src_rest) = src.as_chunks::<RUN>();
    let (dst_runs, dst_rest) = dst.as_chunks::<RUN>();
    let mut runs = src_runs.iter().zip(dst_runs);
    runs.all(|(src, dst)| all_same(src, dst, &same))
        && src_rest.iter().zip(dst_rest).all(|(&a, &b)| same(a, b))
}

/// The first pair for which `same` does not hold.
#[inline(always)]
fn first_change(src: &[u32], dst: &[u32], same: impl Fn(u32, u32) -> bool) -> Option<usize> {
    let runs = src.as_chunks::<RUN>().0.iter().zip(dst.as_chunks().0);
    let start = RUN
        * runs
            .take_while(|(src, dst)| all_same(src, dst, &same))
            .count();
    let mut rest = src[start..].iter().zip(&dst[start..]);
    Some(start + rest.position(|(&a, &b)| !same(a, b))?)
}

/// The last pair for which `same` does not hold.
#[inline(always)]
fn last_change(src: &[u32], dst: &[u32], same: impl Fn(u32, u32) -> bool) -> Option<usize> {
    let runs = src.as_rchunks::<RUN>().1.iter().zip(dst.as_rchunks().1);
    let end = src.len()
        - RUN
            * (runs.rev())
                .take_while(|(src, dst)| all_same(src, dst, &same))
                .count();
    let mut rest = src[..end].iter().zip(&dst[..end]);
    rest.rposition(|(&a, &b)| !same(a, b))
}

/// `QualityToMaxDiff`: 31 at quality 0, 1 at quality 100.
fn quality_to_max_diff(quality: f32) -> u32 {
    let val = (f64::from(quality) / 100.0).powf(0.5);
    let max_diff = 31.0 * (1.0 - val) + 1.0 * val;
    (max_diff + 0.5) as u32
}

/// `MinimizeChangeRectangle`: shrinks `rect` while its outer rows and columns
/// are the same in both pictures, for a meaning of "same" that depends on
/// whether the coding is lossless.
fn minimize_change_rectangle(
    src: &Picture,
    dst: &Picture,
    rect: &mut Rect,
    is_lossless: bool,
    quality: f32,
) {
    if is_lossless {
        minimize_change_rectangle_with(src, dst, rect, |a, b| a == b);
    } else {
        let max_diff = quality_to_max_diff(quality);
        minimize_change_rectangle_with(src, dst, rect, |a, b| pixels_are_similar(a, b, max_diff));
    }
}

fn minimize_change_rectangle_with(
    src: &Picture,
    dst: &Picture,
    rect: &mut Rect,
    same: impl Fn(u32, u32) -> bool,
) {
    let row = |rect: &Rect, y: usize| {
        let src = &src.argb[y * src.argb_stride + rect.x..][..rect.width];
        let dst = &dst.argb[y * dst.argb_stride + rect.x..][..rect.width];
        (src, dst)
    };
    let row_is_same = |rect: &Rect, y: usize| {
        let (src, dst) = row(rect, y);
        row_is_same(src, dst, &same)
    };

    while rect.height > 0 && row_is_same(rect, rect.y) {
        rect.y += 1;
        rect.height -= 1;
    }
    while rect.height > 0 && row_is_same(rect, rect.y + rect.height - 1) {
        rect.height -= 1;
    }
    // Each row can only widen what the ones before it have left.
    let (mut left, mut right) = (rect.width, 0);
    for y in rect.y..rect.y + rect.height {
        let (src, dst) = row(rect, y);
        if let Some(first) = first_change(&src[..left], &dst[..left], &same) {
            left = first;
        }
        if let Some(last) = last_change(&src[right..], &dst[right..], &same) {
            right += last + 1;
        }
    }
    if left < right {
        rect.x += left;
        rect.width = right - left;
    } else {
        *rect = Rect::default();
    }
}

/// `GetSubRect`: the part of the canvas a frame must cover. `rect` is a first
/// guess that contains it.
fn get_sub_rect(
    prev_canvas: &Picture,
    curr_canvas: &Picture,
    minimize: bool,
    empty_rect_allowed: bool,
    is_lossless: bool,
    quality: f32,
    mut rect: Rect,
) -> Rect {
    if minimize {
        minimize_change_rectangle(prev_canvas, curr_canvas, &mut rect, is_lossless, quality);
    }
    if rect.is_empty() {
        if empty_rect_allowed {
            return rect;
        }
        rect.width = 1;
        rect.height = 1;
    }
    rect.snap_to_even_offsets();
    rect
}

/// `GetSubRects`.
fn get_sub_rects(
    prev_canvas: &Picture,
    curr_canvas: &Picture,
    is_key_frame: bool,
    is_first_frame: bool,
    empty_rect_allowed: bool,
    quality: f32,
) -> SubRects {
    // A key frame covers the canvas, except that the first one can leave out
    // what is transparent, which is how the canvas starts.
    let minimize = !is_key_frame || is_first_frame;
    let sub_rect = |is_lossless, guess| {
        get_sub_rect(
            prev_canvas,
            curr_canvas,
            minimize,
            empty_rect_allowed,
            is_lossless,
            quality,
            guess,
        )
    };
    let lossless = sub_rect(
        true,
        Rect {
            x: 0,
            y: 0,
            width: curr_canvas.width,
            height: curr_canvas.height,
        },
    );
    SubRects {
        lossless,
        lossy: sub_rect(false, lossless),
    }
}

/// Shrinks a rectangle, given as `(x, y, width, height)`, to what changed
/// between two canvases: `WebPAnimEncoderRefineRect`. `None` when the
/// canvases are not ARGB pictures of one size.
#[cfg(test)]
pub(super) fn refine_rect(
    prev_canvas: &Picture,
    curr_canvas: &Picture,
    is_lossless: bool,
    quality: f32,
    (x, y, width, height): (usize, usize, usize, usize),
) -> Option<(usize, usize, usize, usize)> {
    let (canvas_width, canvas_height) = (curr_canvas.width, curr_canvas.height);
    if (prev_canvas.width, prev_canvas.height) != (canvas_width, canvas_height)
        || !prev_canvas.use_argb
        || !curr_canvas.use_argb
        || canvas_width == 0
        || canvas_height == 0
    {
        return None;
    }
    let (left, top) = (x.min(canvas_width - 1), y.min(canvas_height - 1));
    let right = x.saturating_add(width).min(canvas_width);
    let bottom = y.saturating_add(height).min(canvas_height);
    let mut rect = Rect {
        x: left,
        y: top,
        width: right.saturating_sub(left),
        height: bottom.saturating_sub(top),
    };
    minimize_change_rectangle(prev_canvas, curr_canvas, &mut rect, is_lossless, quality);
    rect.snap_to_even_offsets();
    Some((rect.x, rect.y, rect.width, rect.height))
}

/// `IsLosslessBlendingPossible` and `IsLossyBlendingPossible`: blending can
/// reach an opaque pixel, or one that is already there, and no other.
fn is_blending_possible(
    src: &Picture,
    dst: &Picture,
    rect: &Rect,
    same: impl Fn(u32, u32) -> bool,
) -> bool {
    // Without a branch between the two.
    let is_reached = |src: u32, dst: u32| (dst >> 24 == 0xff) | same(src, dst);
    let mut rows = rows(src, rect).zip(rows(dst, rect));
    rows.all(|(src, dst)| row_is_same(src, dst, is_reached))
}

/// `IncreaseTransparency`: makes the pixels of `dst` that are already in
/// `src` transparent. True when any changed.
fn increase_transparency(src: &Picture, rect: &Rect, dst: &mut Picture) -> bool {
    let mut changed = 0;
    for (src, dst) in rows(src, rect).zip(rows_mut(dst, rect)) {
        for (&src, dst) in src.iter().zip(dst) {
            let new = if src == *dst { TRANSPARENT_COLOR } else { *dst };
            changed |= new ^ *dst;
            *dst = new;
        }
    }
    changed != 0
}

/// `FlattenSimilarBlocks`: gives each 8x8 block of `dst` that is close to
/// `src` one transparent colour, its average, which compresses well when
/// lossy. True when any changed.
fn flatten_similar_blocks(
    src: &Picture,
    rect: &Rect,
    dst: &mut Picture,
    max_allowed_diff: u32,
) -> bool {
    const BLOCK_SIZE: usize = 8;
    const MASK: usize = !(BLOCK_SIZE - 1);
    let mut modified = false;
    let (x_start, x_end) = ((rect.x + BLOCK_SIZE) & MASK, (rect.x + rect.width) & MASK);
    let (y_start, y_end) = ((rect.y + BLOCK_SIZE) & MASK, (rect.y + rect.height) & MASK);
    for y in (y_start..y_end).step_by(BLOCK_SIZE) {
        for x in (x_start..x_end).step_by(BLOCK_SIZE) {
            let block = Rect {
                x,
                y,
                width: BLOCK_SIZE,
                height: BLOCK_SIZE,
            };
            let mut sum = [0u32; 3];
            let similar = rows(src, &block).zip(rows(dst, &block)).all(|(src, dst)| {
                let (Some(src), Some(dst)) = (src.first_chunk(), dst.first_chunk()) else {
                    return false;
                };
                for &pixel in src {
                    for (sum, shift) in sum.iter_mut().zip([0, 8, 16]) {
                        *sum += (pixel >> shift) & 0xff;
                    }
                }
                all_same::<BLOCK_SIZE>(src, dst, |src, dst| {
                    (src >> 24 == 0xff) & pixels_are_similar(src, dst, max_allowed_diff)
                })
            });
            if similar {
                let [b, g, r] = sum.map(|sum| sum / (BLOCK_SIZE * BLOCK_SIZE) as u32);
                for row in rows_mut(dst, &block) {
                    row.fill(r << 16 | g << 8 | b);
                }
                modified = true;
            }
        }
    }
    modified
}

/// `DecodeFrameOntoCanvas`: a frame's pixels in place on a transparent
/// canvas.
fn decode_frame_onto_canvas(frame: &Frame<'_>, canvas: &mut Picture) -> Option<()> {
    canvas.argb.fill(TRANSPARENT_COLOR);
    let mut decoder = WebPDecoder::new(Cursor::new(&*frame.bitstream)).ok()?;
    let (width, height) = decoder.dimensions();
    let rect = Rect {
        x: frame.x_offset as usize,
        y: frame.y_offset as usize,
        width: width as usize,
        height: height as usize,
    };
    if rect.is_empty()
        || rect.x.checked_add(rect.width)? > canvas.width
        || rect.y.checked_add(rect.height)? > canvas.height
    {
        return None;
    }
    let mut pixels = vec![0; decoder.output_buffer_size()?];
    decoder.read_image(&mut pixels).ok()?;
    let channels = if decoder.has_alpha() { 4 } else { 3 };
    for (dst, src) in rows_mut(canvas, &rect).zip(pixels.chunks_exact(rect.width * channels)) {
        for (dst, src) in dst.iter_mut().zip(src.chunks_exact(channels)) {
            let alpha = src.get(3).copied().unwrap_or(0xff);
            *dst = u32::from_be_bytes([alpha, src[0], src[1], src[2]]);
        }
    }
    Some(())
}

#[cfg(test)]
mod rect_tests {
    use super::*;

    fn picture(width: usize, height: usize, argb: Vec<u32>) -> Picture {
        let all = Rect {
            x: 0,
            y: 0,
            width,
            height,
        };
        rect_picture(argb, &all)
    }

    /// The smallest rectangle around the changes is found wherever they are,
    /// as looking at every pixel finds it.
    #[test]
    fn changes_are_bounded() {
        for (width, height) in [(1, 1), (15, 3), (16, 2), (17, 4), (53, 5)] {
            let len = width * height;
            let before = picture(width, height, vec![0xff10_2030; len]);
            for first in 0..len {
                for second in [first, len - 1 - first, (first * 7 + 3) % len] {
                    let mut after = before.clone();
                    after.argb[first] = 0xff90_2030;
                    after.argb[second] = 0xff10_2090;
                    let (columns, lines) = ([first % width, second % width], {
                        [first / width, second / width]
                    });
                    let x = columns[0].min(columns[1]);
                    let y = lines[0].min(lines[1]);
                    let expected = Rect {
                        x,
                        y,
                        width: columns[0].max(columns[1]) + 1 - x,
                        height: lines[0].max(lines[1]) + 1 - y,
                    };
                    for is_lossless in [true, false] {
                        let mut rect = Rect::of(&before);
                        minimize_change_rectangle(&before, &after, &mut rect, is_lossless, 75.0);
                        assert!(rect == expected, "{width}x{height}: {first}, {second}");
                    }
                }
            }
            let mut rect = Rect::of(&before);
            minimize_change_rectangle(&before, &before, &mut rect, true, 75.0);
            assert!(rect.is_empty());
        }
    }

    /// Moving a rectangle together gives what copying it out does.
    #[test]
    fn a_rectangle_is_taken_as_it_is_copied() {
        let (width, height) = (9, 7);
        let canvas = picture(width, height, (0..63).collect());
        for x in 0..width {
            for y in 0..height {
                for (w, h) in [
                    (1, 1),
                    (width - x, 1),
                    (1, height - y),
                    (width - x, height - y),
                ] {
                    let rect = Rect {
                        x,
                        y,
                        width: w,
                        height: h,
                    };
                    let taken = take_rect(canvas.argb.clone(), width, &rect);
                    assert_eq!(taken.argb, copy_rect(&canvas, &rect).argb);
                }
            }
        }
    }

    #[test]
    fn colors_are_counted_up_to_a_palette() {
        for count in [1, 2, 255, 256, 257, 300] {
            let colors = (0..600u32).map(|i| (i % count).wrapping_mul(0x0101_4001));
            let canvas = picture(30, 20, colors.collect());
            let expected = count.min(257) as usize;
            assert_eq!(count_colors(&canvas, &Rect::of(&canvas)), expected);
        }
    }
}
