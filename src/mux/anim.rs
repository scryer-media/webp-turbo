// Ported from libwebp 1.6.0 (4fa2191): src/mux/anim_encode.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the still encoder is a
// parameter; a frame's rectangle is copied out for the encoder, where the
// original encodes a view of the canvas, and the change the encoder makes to
// the canvas through that view is made here; errors are values where the
// original formats a string, and there are no warnings to print; assembling
// consumes the encoder; cached frames are in a queue.

//! Encoding an animation from full-canvas pictures.

use std::borrow::Cow;
use std::collections::{HashSet, VecDeque};
use std::io::Cursor;

use super::internal::{MAX_DURATION, MAX_IMAGE_AREA};
use super::{AnimParams, Blend, Dispose, Frame, Mux, MuxError};
use crate::decoder::WebPDecoder;
use crate::enc::{Config, EncodeError, Picture};

/// How an animation is encoded: `WebPAnimEncoderOptions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AnimEncoderOptions {
    /// Background colour and loop count.
    pub(crate) params: AnimParams,
    /// Try every way of encoding each frame and keep the smallest. Slow, and
    /// adds no key frames after the first.
    pub(crate) minimize_size: bool,
    /// The fewest frames from one key frame to the next. Kept below `kmax`,
    /// and raised to at least half of it.
    pub(crate) kmin: u32,
    /// The most frames from one key frame to the next. 0 adds none after the
    /// first; 1 makes every frame a key frame.
    pub(crate) kmax: u32,
    /// Choose between lossy and lossless for each frame.
    pub(crate) allow_mixed: bool,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum AnimEncodeError {
    /// The still encoder failed.
    Encode(EncodeError),
    /// The container could not be written.
    Mux(MuxError),
    /// The canvas has a zero side, or an area of 2^32 pixels or more.
    BadCanvas,
    /// A picture is not the size of the canvas, or its planes are too short.
    BadPicture,
    /// A timestamp is below the one before it, or 2^24 ms or more above it.
    BadTimestamp,
    /// No picture was added.
    NoFrames,
    /// The one frame of the animation could not be decoded again.
    Decode,
}

impl From<EncodeError> for AnimEncodeError {
    fn from(error: EncodeError) -> Self {
        AnimEncodeError::Encode(error)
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
    prev_canvas: Picture,
    /// The previous canvas after its frame is cleared to the background.
    prev_canvas_disposed: Picture,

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
        let canvas = || Picture {
            use_argb: true,
            width,
            height,
            argb: vec![TRANSPARENT_COLOR; len],
            argb_stride: width,
            ..Picture::default()
        };
        Ok(AnimEncoder {
            encode,
            options,
            prev_rect: Rect::default(),
            last_config: Config::default(),
            last_config_reversed: Config::default(),
            curr_canvas_copy: canvas(),
            curr_canvas_copy_modified: true,
            prev_canvas: canvas(),
            prev_canvas_disposed: canvas(),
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
            converted = yuva_to_argb(picture).ok_or(AnimEncodeError::BadPicture)?;
            &converted
        };
        if picture.argb_stride < picture.width
            || picture.argb.len() < picture.argb_stride * (picture.height - 1) + picture.width
        {
            return Err(AnimEncodeError::BadPicture);
        }

        let config = match config {
            Some(config) => {
                config.validate().map_err(EncodeError::from)?;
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
        let picture = copy_rect(&self.curr_canvas_copy, &rect);
        let bitstream = if !config.lossless && use_blending {
            // Filtering would show as blocks once the frame is blended.
            let config = Config {
                autofilter: false,
                filter_strength: 0,
                ..config.clone()
            };
            (self.encode)(&config, &picture)?
        } else {
            (self.encode)(config, &picture)?
        };
        if config.lossless && !config.exact {
            replace_transparent_pixels(&mut self.curr_canvas_copy, &rect);
        }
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

    /// `GenerateCandidates`, for one way of disposing of the previous frame.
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
        let (index, prev_canvas) = match dispose {
            Dispose::None => (0, &self.prev_canvas),
            Dispose::Background => (1, &self.prev_canvas_disposed),
        };
        let max_diff = quality_to_max_diff(config_lossy.quality);
        let use_blending_ll = !is_key_frame
            && is_blending_possible(
                prev_canvas,
                &self.curr_canvas_copy,
                &rects.lossless,
                |a, b| a == b,
            );
        let use_blending_lossy = !is_key_frame
            && is_blending_possible(prev_canvas, &self.curr_canvas_copy, &rects.lossy, |a, b| {
                pixels_are_similar(a, b, max_diff)
            });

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

        if evaluate_ll {
            self.copy_current_canvas(picture);
            if use_blending_ll {
                let prev_canvas = match dispose {
                    Dispose::None => &self.prev_canvas,
                    Dispose::Background => &self.prev_canvas_disposed,
                };
                self.curr_canvas_copy_modified =
                    increase_transparency(prev_canvas, &rects.lossless, &mut self.curr_canvas_copy);
            }
            candidates[index] =
                Some(self.encode_candidate(rects.lossless, config_ll, use_blending_ll)?);
        }
        if evaluate_lossy {
            self.copy_current_canvas(picture);
            if use_blending_lossy {
                let prev_canvas = match dispose {
                    Dispose::None => &self.prev_canvas,
                    Dispose::Background => &self.prev_canvas_disposed,
                };
                self.curr_canvas_copy_modified = flatten_similar_blocks(
                    prev_canvas,
                    &rects.lossy,
                    &mut self.curr_canvas_copy,
                    max_diff,
                );
            }
            candidates[2 + index] =
                Some(self.encode_candidate(rects.lossy, config_lossy, use_blending_lossy)?);
            self.curr_canvas_copy_modified = true;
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
        if dispose_bg_possible {
            self.prev_canvas_disposed
                .argb
                .copy_from_slice(&self.prev_canvas.argb);
            clear_rectangle(&mut self.prev_canvas_disposed, &self.prev_rect);
            // Matching the disposed canvas is not matching the previous one,
            // so an empty rectangle does not mean the frame can be skipped.
            let bg_rects = get_sub_rects(
                &self.prev_canvas_disposed,
                &self.curr_canvas_copy,
                is_key_frame,
                is_first_frame,
                false,
                quality,
            );
            if self.options.minimize_size {
                try_bg = Some(bg_rects);
            } else if (is_lossless && bg_rects.lossless.area() < none_rects.lossless.area())
                || (!is_lossless && bg_rects.lossy.area() < none_rects.lossy.area())
            {
                try_bg = Some(bg_rects);
                try_none = false;
            }
        }

        let mut candidates = Candidates::default();
        for (dispose, rects) in [
            (Dispose::None, try_none.then_some(none_rects)),
            (Dispose::Background, try_bg),
        ] {
            if let Some(rects) = rects {
                self.generate_candidates(
                    picture,
                    &mut candidates,
                    dispose,
                    is_lossless,
                    is_key_frame,
                    rects,
                    &config_ll,
                    &config_lossy,
                )?;
            }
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
        copy_pixels(picture, &mut self.prev_canvas);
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
            let rect = Rect {
                x: 0,
                y: 0,
                width: canvas.width,
                height: canvas.height,
            };
            replace_transparent_pixels(&mut canvas, &rect);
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
    let all = Rect {
        x: 0,
        y: 0,
        width: src.width,
        height: src.height,
    };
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
    Picture {
        use_argb: true,
        width: rect.width,
        height: rect.height,
        argb,
        argb_stride: rect.width,
        ..Picture::default()
    }
}

/// `ClearRectangle`.
fn clear_rectangle(picture: &mut Picture, rect: &Rect) {
    for row in rows_mut(picture, rect) {
        row.fill(TRANSPARENT_COLOR);
    }
}

/// What the lossless encoder does to its input unless told to be exact.
// LANE-SEAM: duplicates src/enc/picture (WebPReplaceTransparentPixels)
fn replace_transparent_pixels(picture: &mut Picture, rect: &Rect) {
    for row in rows_mut(picture, rect) {
        for pixel in row {
            if *pixel >> 24 == 0 {
                *pixel = TRANSPARENT_COLOR;
            }
        }
    }
}

/// How many colours a rectangle has, or 257 when it has more than 256:
/// `WebPGetColorPalette` with no palette.
// LANE-SEAM: duplicates src/enc/vp8l (GetColorPalette)
fn count_colors(picture: &Picture, rect: &Rect) -> usize {
    const MAX_PALETTE_SIZE: usize = 256;
    let mut colors = HashSet::new();
    let mut last = None;
    for &pixel in rows(picture, rect).flatten() {
        if last != Some(pixel) {
            last = Some(pixel);
            colors.insert(pixel);
            if colors.len() > MAX_PALETTE_SIZE {
                break;
            }
        }
    }
    colors.len()
}

/// `PixelsAreSimilar`: the same alpha, and no channel further apart than
/// `max_allowed_diff` once weighted by it.
fn pixels_are_similar(src: u32, dst: u32, max_allowed_diff: u32) -> bool {
    let [src_b, src_g, src_r, src_a] = src.to_le_bytes();
    let [dst_b, dst_g, dst_r, dst_a] = dst.to_le_bytes();
    let near = |a: u8, b: u8| u32::from(a.abs_diff(b)) * u32::from(dst_a) <= max_allowed_diff * 255;
    src_a == dst_a && near(src_r, dst_r) && near(src_g, dst_g) && near(src_b, dst_b)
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
    let same_column = |rect: &Rect, x: usize| {
        (rect.y..rect.y + rect.height).all(|y| {
            same(
                src.argb[y * src.argb_stride + x],
                dst.argb[y * dst.argb_stride + x],
            )
        })
    };
    let same_row = |rect: &Rect, y: usize| {
        let src = &src.argb[y * src.argb_stride + rect.x..][..rect.width];
        let dst = &dst.argb[y * dst.argb_stride + rect.x..][..rect.width];
        src.iter().zip(dst).all(|(&a, &b)| same(a, b))
    };

    while rect.width > 0 && same_column(rect, rect.x) {
        rect.x += 1;
        rect.width -= 1;
    }
    while rect.width > 0 && same_column(rect, rect.x + rect.width - 1) {
        rect.width -= 1;
    }
    if rect.width > 0 {
        while rect.height > 0 && same_row(rect, rect.y) {
            rect.y += 1;
            rect.height -= 1;
        }
        while rect.height > 0 && same_row(rect, rect.y + rect.height - 1) {
            rect.height -= 1;
        }
    }
    if rect.is_empty() {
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
    rows(src, rect).zip(rows(dst, rect)).all(|(src, dst)| {
        src.iter()
            .zip(dst)
            .all(|(&src, &dst)| dst >> 24 == 0xff || same(src, dst))
    })
}

/// `IncreaseTransparency`: makes the pixels of `dst` that are already in
/// `src` transparent. True when any changed.
fn increase_transparency(src: &Picture, rect: &Rect, dst: &mut Picture) -> bool {
    let mut modified = false;
    for (src, dst) in rows(src, rect).zip(rows_mut(dst, rect)) {
        for (&src, dst) in src.iter().zip(dst) {
            if src == *dst && *dst != TRANSPARENT_COLOR {
                *dst = TRANSPARENT_COLOR;
                modified = true;
            }
        }
    }
    modified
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
                src.iter().zip(dst).all(|(&src, &dst)| {
                    let [b, g, r, a] = src.to_le_bytes();
                    for (sum, channel) in sum.iter_mut().zip([b, g, r]) {
                        *sum += u32::from(channel);
                    }
                    a == 0xff && pixels_are_similar(src, dst, max_allowed_diff)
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

/// `WebPPictureYUVAToARGB`, with libwebp's fancy upsampling. `None` when a
/// plane is too short for the picture's size.
// LANE-SEAM: duplicates src/enc/picture (WebPPictureYUVAToARGB) and
// src/dsp/picture (UpsampleArgbLinePair_C, VP8YuvToArgb)
fn yuva_to_argb(picture: &Picture) -> Option<Picture> {
    let (width, height) = (picture.width, picture.height);
    if width == 0 || height == 0 {
        return None;
    }
    let (uv_width, uv_height) = (picture.uv_width(), picture.uv_height());
    let row = |plane: &[u8], stride: usize, y: usize, width: usize| -> Option<Vec<u8>> {
        let start = y.checked_mul(stride)?;
        Some(plane.get(start..start.checked_add(width)?)?.to_vec())
    };
    // The samples of the nearer chroma row weigh three times the others.
    let convert = |y: &[u8], near: [&[u8]; 2], far: [&[u8]; 2], dst: &mut Vec<u32>| {
        for (x, &luma) in y.iter().enumerate() {
            let near_x = x / 2;
            // To the left of an even pixel, to the right of an odd one.
            let far_x = if x % 2 == 0 {
                near_x.saturating_sub(1)
            } else {
                (near_x + 1).min(uv_width - 1)
            };
            let [u, v] = [0, 1].map(|plane| {
                let sample = |row: &[u8], x: usize| u32::from(row[x]);
                let (near, far) = (near[plane], far[plane]);
                let (a, b) = (sample(near, near_x), sample(near, far_x));
                let (c, d) = (sample(far, near_x), sample(far, far_x));
                if near_x == far_x {
                    (3 * a + c + 2) >> 2
                } else {
                    // Rounded in two steps, as the original is.
                    ((a + b + c + d + 8 + 2 * (b + c)) / 8 + a) / 2
                }
            });
            dst.push(yuv_to_argb(luma, u, v));
        }
    };

    let mut argb = Vec::with_capacity(width.checked_mul(height)?);
    for y in 0..height {
        let near_y = y / 2;
        let far_y = if y % 2 == 0 {
            near_y.saturating_sub(1)
        } else {
            (near_y + 1).min(uv_height - 1)
        };
        let luma = row(&picture.y, picture.y_stride, y, width)?;
        let stride = picture.uv_stride;
        let near_u = row(&picture.u, stride, near_y, uv_width)?;
        let near_v = row(&picture.v, stride, near_y, uv_width)?;
        let far_u = row(&picture.u, stride, far_y, uv_width)?;
        let far_v = row(&picture.v, stride, far_y, uv_width)?;
        convert(&luma, [&near_u, &near_v], [&far_u, &far_v], &mut argb);
        if picture.has_alpha_plane() {
            let alpha = row(&picture.a, picture.a_stride, y, width)?;
            let start = argb.len() - width;
            for (pixel, alpha) in argb[start..].iter_mut().zip(alpha) {
                *pixel = *pixel & 0x00ff_ffff | u32::from(alpha) << 24;
            }
        }
    }
    Some(Picture {
        use_argb: true,
        width,
        height,
        argb,
        argb_stride: width,
        ..Picture::default()
    })
}

/// `VP8YuvToArgb`, opaque.
fn yuv_to_argb(y: u8, u: u32, v: u32) -> u32 {
    let mult_hi = |v: u32, coeff: i32| (v as i32 * coeff) >> 8;
    let clip8 = |v: i32| (v >> 6).clamp(0, 255) as u32;
    let y = mult_hi(y.into(), 19077);
    let r = clip8(y + mult_hi(v, 26149) - 14234);
    let g = clip8(y - mult_hi(u, 6419) - mult_hi(v, 13320) + 8708);
    let b = clip8(y + mult_hi(u, 33050) - 17685);
    0xff00_0000 | r << 16 | g << 8 | b
}
