//! The frames of an animation, put together as `WebPAnimDecoder` does.

use std::fmt;

use crate::decode::format::{Output, Window};
use crate::decode::memory::{self, copied, set_len, zeros};
use crate::dsp::dec::yuv::{PixelFormat, PixelLayout};
use crate::dsp::picture::alpha;
use crate::error::{DecodeError, Malformed};
use crate::extended::{self, decode_alpha_chunk};
use crate::lossless::LosslessDecoder;
use crate::lossy::{decode_pixels, decode_pixels_into};
use crate::pixel::Rgba;

use super::file::{Chunk, Frame, Frames, VP8, VP8L};
use super::{DecodeLimits, LoopCount, OutputSize, Upsampling};

/// The longest side of an image: `MAX_IMAGE_SIZE` of the lossless format.
const MAX_IMAGE_SIZE: u32 = 1 << 14;

/// The frames of an animation, from [`Image::animation`](crate::Image::animation).
///
/// Each is a whole canvas, on which the frames before it are where they belong.
/// The buffer for it is the caller's. Another canvas is kept here only when a later
/// frame needs one.
///
/// The canvas is transparent where no frame has been, whatever
/// [`background`](Self::background) the file asks for, unless
/// [`with_background`](Self::with_background) is used. Browsers do the same.
#[derive(Clone)]
pub struct Animation<'a> {
    file: &'a [u8],
    /// Memory that `file` takes, if it counts.
    held: u64,
    frames: Frames,
    width: u32,
    height: u32,
    output: Output,
    len: usize,
    upsampling: Upsampling,
    limits: DecodeLimits,
    background: Rgba,
    /// Whether the canvas has alpha. It has none as long as every frame is opaque,
    /// which makes no difference to what comes out unless that has alpha.
    canvas_has_alpha: bool,
    /// How many frames the caller has. More than `state` has when that had to
    /// start again.
    num_read: u32,
    state: State,
}

/// Where in the animation the canvas is.
#[derive(Clone, Default)]
struct State {
    next_frame: u32,
    /// Where to look for it.
    position: u64,
    timestamp_ms: u64,
    previous: Option<Previous>,
    /// The canvas after the last frame, without what that disposes of. `None` if
    /// the next frame does not need it.
    canvas: Option<Vec<u8>>,
}

/// The frame before the next one.
#[derive(Clone, Copy)]
struct Previous {
    position: u64,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    dispose: bool,
    /// Whether all of the canvas that it does not cover was empty.
    is_key: bool,
}

/// What becomes of the canvas after a frame.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Keep {
    IfNeeded,
    No,
}

/// A frame that [`Animation::next_frame`] gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct FrameInfo {
    /// The number of the frame, from 0.
    pub index: u32,
    /// When the frame is to be shown, in milliseconds from the start of the loop.
    pub timestamp_ms: u64,
    /// How long the frame is to be shown, in milliseconds.
    ///
    /// Many files have 0 or 10 here and do not mean it. Browsers show such a frame
    /// for 100 milliseconds.
    pub duration_ms: u32,
}

impl fmt::Debug for Animation<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Animation")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("num_frames", &self.num_frames())
            .field("next_frame", &self.num_read)
            .finish_non_exhaustive()
    }
}

impl<'a> Animation<'a> {
    /// `output` is all of the canvas, in rows without padding. `held` is what
    /// `file` counts for in the limit for memory.
    pub(super) fn new(
        (file, held): (&'a [u8], u64),
        frames: Frames,
        (width, height): (u32, u32),
        output: Output,
        upsampling: Upsampling,
        limits: DecodeLimits,
    ) -> Result<Self, DecodeError> {
        let mut animation = Self {
            file,
            held,
            frames,
            width,
            height,
            output,
            len: output.len()?,
            upsampling,
            limits,
            background: Rgba::TRANSPARENT,
            canvas_has_alpha: frames.use_alpha || output.layout.bytes() == 4,
            num_read: 0,
            state: State::default(),
        };
        animation.restart();
        Ok(animation)
    }

    /// The number of frames of one loop, which is 1 or more.
    #[must_use]
    pub fn num_frames(&self) -> u32 {
        self.frames.num_frames
    }

    /// How many times the animation is to be shown.
    #[must_use]
    pub fn loop_count(&self) -> LoopCount {
        self.frames.loop_count
    }

    /// How long one loop takes, in milliseconds.
    #[must_use]
    pub fn duration_ms(&self) -> u64 {
        self.frames.duration_ms
    }

    /// The background colour in the file.
    ///
    /// It is a hint, which most viewers ignore. Frames are not put on it unless
    /// [`with_background`](Self::with_background) gets it.
    #[must_use]
    pub fn background(&self) -> Rgba {
        self.frames.background
    }

    /// Puts the frames on this colour instead of a transparent canvas, from the
    /// first frame on.
    ///
    /// ```
    /// use webp_turbo::{DecodeLimits, DecodeOptions, PixelFormat, read};
    ///
    /// # let file = std::fs::read("tests/images/animated/random_lossy.webp")?;
    /// let image = read(&file, DecodeLimits::default())?;
    /// let animation = image.animation(&DecodeOptions::new(PixelFormat::Rgba8))?;
    /// let background = animation.background();
    /// let mut animation = animation.with_background(background);
    /// # let mut canvas = vec![0; animation.output_size().len];
    /// # animation.next_frame(&mut canvas)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn with_background(mut self, color: Rgba) -> Self {
        self.background = color;
        self.rewind();
        self
    }

    /// The size of the canvas.
    #[must_use]
    pub fn output_size(&self) -> OutputSize {
        OutputSize {
            width: self.width,
            height: self.height,
            len: self.len,
        }
    }

    /// Decodes the next frame, and writes the whole canvas with it to `out`. `None`
    /// after the last frame, which leaves `out` as it is.
    ///
    /// `out` need not have the canvas from before. It can be longer than the
    /// [`output_size`](Self::output_size), and the rest of it is left as it is.
    ///
    /// # Errors
    ///
    /// [`BufferLength`](DecodeError::BufferLength) if `out` is too short, which
    /// leaves it as it is.
    ///
    /// If the frame is damaged, `out` holds the canvas as it was before it, or is
    /// blank before the first. The same goes for
    /// [`TooMuchMemory`](DecodeError::TooMuchMemory) and
    /// [`OutOfMemory`](DecodeError::OutOfMemory), but that `out` can also be
    /// unchanged. Another call tries the same frame again.
    pub fn next_frame(&mut self, out: &mut [u8]) -> Result<Option<FrameInfo>, DecodeError> {
        if self.num_read == self.num_frames() {
            return Ok(None);
        }
        let out = self.output.part_of(out)?;
        let frame = self.read_frame(out, Keep::IfNeeded, self.held)?;
        self.num_read += 1;
        Ok(Some(frame))
    }

    /// Goes back to the first frame.
    pub fn rewind(&mut self) {
        self.num_read = 0;
        self.restart();
    }

    /// Decodes the first frame of a new animation to `out`, while `held` bytes are
    /// in use, with those of the file.
    pub(super) fn decode_first(mut self, out: &mut [u8], held: u64) -> Result<(), DecodeError> {
        self.read_frame(out, Keep::No, held).map(|_| ())
    }

    fn restart(&mut self) {
        self.state = State {
            position: self.frames.start,
            ..State::default()
        };
    }

    /// [`Self::read_next_frame`], after those that have to be read again.
    fn read_frame(
        &mut self,
        out: &mut [u8],
        keep: Keep,
        held: u64,
    ) -> Result<FrameInfo, DecodeError> {
        loop {
            let again = self.state.next_frame < self.num_read;
            let keep = if again { Keep::IfNeeded } else { keep };
            match self.read_next_frame(out, keep, held)? {
                Some(frame) if !again => return Ok(frame),
                Some(_) => {}
                // This happens once for a file.
                None => {
                    self.canvas_has_alpha = true;
                    self.restart();
                }
            }
        }
    }

    /// The layout of the canvas. The colours are in the order in which they come
    /// out.
    fn canvas_layout(&self) -> PixelLayout {
        let layout = self.output.layout;
        let format = match layout.format {
            format if !self.canvas_has_alpha => format,
            PixelFormat::Bgr => PixelFormat::Bgra,
            PixelFormat::Rgb => PixelFormat::Rgba,
            format => format,
        };
        PixelLayout { format, ..layout }
    }

    /// The background as a pixel of the canvas.
    fn canvas_color(&self) -> [u8; 4] {
        let mut color: [u8; 4] = self.background.into();
        let layout = self.canvas_layout();
        if matches!(layout.format, PixelFormat::Bgr | PixelFormat::Bgra) {
            color.swap(0, 2);
        }
        if layout.premultiplied {
            (alpha::kernels().apply_alpha_multiply)(&mut color, false, 1, 1, 4);
        }
        color
    }

    /// Whether an image takes the place of the whole canvas.
    fn replaces_canvas(&self, frame: &Frame, canvas_color: [u8; 4]) -> bool {
        let is_vp8 = matches!(frame.image, Ok(image) if image.kind == VP8);
        let is_opaque = !self.canvas_has_alpha || (is_vp8 && !frame.uses_alpha);
        (frame.width, frame.height) == (self.width, self.height)
            && (is_opaque || !frame.blend || (!frame.uses_alpha && canvas_color == [0; 4]))
    }

    /// Whether the frame at `position` shows anything of the canvas before it.
    fn needs_canvas(&self, position: u64, canvas_color: [u8; 4]) -> bool {
        match self.frames.find(self.file, position) {
            Ok(Some(frame)) if frame.image.is_ok() => !self.replaces_canvas(&frame, canvas_color),
            // It will not be read, or could be after all.
            _ => true,
        }
    }

    /// The frame at `position`, of which there is one, and its image.
    fn find_frame(&self, position: u64) -> Result<(Frame, Chunk), DecodeError> {
        let frame = (self.frames.find(self.file, position)?).ok_or(Malformed::MissingImage)?;
        // The size of an image that is missing is of no interest.
        let image = frame.image?;
        if frame.width > MAX_IMAGE_SIZE || frame.height > MAX_IMAGE_SIZE {
            return Err(Malformed::ImageSize.into());
        }
        if frame.x + frame.width > self.width || frame.y + frame.height > self.height {
            return Err(Malformed::FrameOutsideCanvas.into());
        }
        Ok((frame, image))
    }

    /// Puts the last canvas back into `out`.
    fn restore(&mut self, out: &mut [u8], held: u64) {
        if let Some(canvas) = &self.state.canvas {
            return extended::copy_canvas(canvas, out);
        }
        // There is no canvas because that frame is all of it, or disposes of all. It
        // is what it is on an empty canvas.
        if let Some(previous) = self.state.previous {
            let state = State {
                next_frame: self.state.next_frame - 1,
                position: previous.position,
                ..State::default()
            };
            let current = std::mem::replace(&mut self.state, state);
            let result = self.read_next_frame(out, Keep::No, held);
            self.state = current;
            if matches!(result, Ok(Some(_))) {
                return;
            }
        }
        out.fill(0);
    }

    /// Reads the next frame, of which there is one. The one after it can be read
    /// only if the canvas is not dropped. `held` is memory that is in use besides,
    /// which counts towards the limit.
    ///
    /// `None` if the canvas was RGB and has to be RGBA, for which all frames have
    /// to be read again.
    fn read_next_frame(
        &mut self,
        out: &mut [u8],
        keep: Keep,
        held: u64,
    ) -> Result<Option<FrameInfo>, DecodeError> {
        let position = self.state.position;
        let (frame, image) = match self.find_frame(position) {
            Ok(found) => found,
            Err(error) => {
                self.restore(out, held);
                return Err(error);
            }
        };
        let is_lossless = image.kind == VP8L;
        let (width, height) = (frame.width, frame.height);
        if frame.uses_alpha && !self.canvas_has_alpha {
            return Ok(None);
        }

        // The frame is decoded to where the canvas goes in the end, if it fits
        // there. It does unless it has alpha and the file says it has none.
        let canvas_layout = self.canvas_layout();
        let canvas_bytes = canvas_layout.bytes();
        let frame_layout = if !is_lossless && frame.alpha.is_none() {
            self.output.layout
        } else {
            canvas_layout
        };
        let frame_bytes = frame_layout.bytes();
        let output = Output::new(frame_layout, Window::full(width, height));
        let frame_len = output.len()?;
        let mut separate = (frame_len > out.len()).then(Vec::new);

        // `IsKeyFrame`: whether all of the canvas that the frame does not cover
        // is empty.
        let canvas_size = (self.width, self.height);
        let is_full = (width, height) == canvas_size;
        let is_key = self.state.previous.is_none_or(|previous| {
            (is_full && !(frame.uses_alpha && frame.blend))
                || (previous.dispose
                    && ((previous.width, previous.height) == canvas_size || previous.is_key))
        });

        // A frame is not blended with an empty canvas. Its transparent pixels keep
        // their colours then. A canvas with a background colour is not empty.
        let background = self.canvas_color();
        let blend_alpha = frame.blend && !(is_key && background == [0; 4]);
        let blend = self.canvas_has_alpha && (is_lossless || frame.uses_alpha) && blend_alpha;
        // A frame that replaces the canvas is what comes out. The canvas is not
        // needed then, unless the next frame is put on top.
        let is_canvas = is_full && !blend && frame_bytes == self.output.layout.bytes();
        let keep_canvas = keep == Keep::IfNeeded
            && self.state.next_frame + 1 < self.num_frames()
            && !(is_canvas && frame.dispose)
            && (!is_canvas || self.needs_canvas(frame.end, background));

        let canvas_len = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|pixels| pixels.checked_mul(canvas_bytes))
            .ok_or(DecodeError::OutOfMemory)?;
        let has_canvas = self.state.canvas.is_some();
        let (color_memory, alpha_memory) = {
            let held = held + separate.as_ref().map_or(0, |_| frame_len as u64);
            let with_canvas = held + canvas_len as u64;
            // When the frame is put on the canvas.
            if has_canvas || keep_canvas || !is_canvas {
                memory::budget(self.limits, with_canvas, 0)?;
            }
            // While it is decoded.
            let used = if has_canvas { with_canvas } else { held };
            let least = if is_lossless {
                memory::lossless(width, height)
            } else {
                memory::lossy(width, width)
            };
            let info = |data: &[u8]| data.first().copied().unwrap_or(0);
            let alpha =
                (frame.alpha).map_or(0, |a| memory::alpha(width, height, info(a.data(self.file))));
            (
                memory::budget(self.limits, used, least)?,
                memory::budget(self.limits, used, alpha)?,
            )
        };

        let upsampling = self.upsampling;
        // Whether the frame is as opaque as it has to be.
        let decoded = if is_lossless {
            let mut decoder = LosslessDecoder::new(image.data(self.file), color_memory);
            let result = if frame_bytes == 3 {
                let pixels = &mut out[..frame_len];
                decoder
                    .decode_opaque_frame(width, height, frame_layout, pixels)
                    .map(|is_opaque| is_opaque || !(blend_alpha || keep_canvas))
            } else {
                let pixels = match &mut separate {
                    Some(pixels) => {
                        set_len(pixels, frame_len)?;
                        &mut pixels[..]
                    }
                    None => &mut out[..frame_len],
                };
                decoder
                    .decode_frame(width, height, output, pixels)
                    .map(|()| true)
            };
            result.map_err(|e| image.error(e))
        } else {
            let colors = match &mut separate {
                Some(pixels) => decode_pixels(
                    image.data(self.file),
                    width,
                    height,
                    &output,
                    upsampling,
                    pixels,
                ),
                None => {
                    let pixels = &mut out[..frame_len];
                    decode_pixels_into(
                        image.data(self.file),
                        width,
                        height,
                        &output,
                        upsampling,
                        pixels,
                    )
                }
            };
            match (colors, frame.alpha) {
                (Err(error), _) => Err(image.error(error)),
                (Ok(()), None) => Ok(true),
                (Ok(()), Some(alpha)) => {
                    let pixels = match &mut separate {
                        Some(pixels) => &mut pixels[..],
                        None => &mut out[..frame_len],
                    };
                    decode_alpha_chunk(
                        alpha.data(self.file),
                        width,
                        height,
                        output,
                        pixels,
                        alpha_memory,
                    )
                    .map(|()| true)
                    .map_err(|e| alpha.error(e))
                }
            }
        };
        match decoded {
            Ok(true) => {}
            Ok(false) => return Ok(None),
            Err(error) => {
                // Lossless data gets all its memory before the first pixel.
                let is_untouched = is_lossless
                    && matches!(
                        error,
                        DecodeError::TooMuchMemory { .. } | DecodeError::OutOfMemory
                    );
                if !is_untouched {
                    // In place of the part of the frame that was decoded.
                    drop(separate);
                    self.restore(out, held);
                }
                return Err(error);
            }
        }

        let state = &mut self.state;
        if keep_canvas || !is_canvas {
            if is_canvas && canvas_len == out.len() && !has_canvas {
                state.canvas = Some(copied(out)?);
            } else {
                let canvas = match &mut state.canvas {
                    Some(canvas) => canvas,
                    place => {
                        let mut canvas = zeros(canvas_len)?;
                        if background != [0; 4] {
                            extended::fill(&mut canvas, canvas_bytes, background);
                        }
                        place.insert(canvas)
                    }
                };
                // The previous frame's disposal clears its area, whatever this frame
                // holds. A new canvas is clear.
                let previous = state.previous;
                let clear_color = previous
                    .is_some_and(|previous| previous.dispose && has_canvas)
                    .then_some(background);
                let area = previous.map_or((0, 0, 0, 0), |p| (p.x, p.y, p.width, p.height));
                extended::composite_frame(
                    canvas,
                    self.width,
                    self.height,
                    canvas_bytes,
                    canvas_layout.premultiplied,
                    clear_color,
                    separate.as_deref().unwrap_or_else(|| &out[..frame_len]),
                    frame.x,
                    frame.y,
                    width,
                    height,
                    frame_bytes == 4,
                    blend,
                    area.2,
                    area.3,
                    area.0,
                    area.1,
                );
                if !is_canvas {
                    extended::copy_canvas(canvas, out);
                }
            }
        }
        if !keep_canvas {
            state.canvas = None;
        }

        let info = FrameInfo {
            index: state.next_frame,
            timestamp_ms: state.timestamp_ms,
            duration_ms: frame.duration_ms,
        };
        state.previous = Some(Previous {
            position,
            x: frame.x,
            y: frame.y,
            width,
            height,
            dispose: frame.dispose,
            is_key,
        });
        state.position = frame.end;
        state.next_frame += 1;
        state.timestamp_ms += u64::from(frame.duration_ms);
        Ok(Some(info))
    }
}
