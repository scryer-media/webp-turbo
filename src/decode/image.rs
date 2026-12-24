//! A file whose headers were read, and the ways to decode it.

use std::fmt;

use crate::decode::format::{Output, Window};
use crate::decode::memory;
use crate::dsp::dec::yuv::PixelLayout;
use crate::error::{DecodeError, Unsupported};
use crate::extended::decode_alpha_chunk;
use crate::lossless::LosslessDecoder;
use crate::lossy;
use crate::pixel::{AlphaOutput, PixelFormat};

use super::file::{self, Chunk, Content, File, Still, VP8L};
use super::{Animation, Compression, DecodeLimits, DecodeOptions, OutputSize, Upsampling};

/// Reads the headers of a WebP file, still or animated. Nothing is decoded.
///
/// `limits` hold for the size of the picture now, and for the memory whenever it
/// is decoded. A number of pixels will do for them.
///
/// ```
/// use webp_turbo::{AlphaOutput, DecodeLimits, read};
///
/// # let file = std::fs::read("tests/images/gallery1/1.webp")?;
/// let image = read(&file, DecodeLimits::default())?;
/// println!("{}x{}", image.width(), image.height());
/// let pixels = image.to_rgba8(AlphaOutput::Straight)?;
/// assert_eq!(pixels.len(), image.width() as usize * image.height() as usize * 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`NotWebP`](DecodeError::NotWebP), [`Truncated`](DecodeError::Truncated),
/// [`Malformed`](DecodeError::Malformed) or
/// [`Unsupported`](DecodeError::Unsupported) for what is wrong with the file as far
/// as its headers show it, and [`TooLarge`](DecodeError::TooLarge) if the picture is
/// over the limits.
pub fn read(file: &[u8], limits: impl Into<DecodeLimits>) -> Result<Image<'_>, DecodeError> {
    Image::new(file, 0, limits.into())
}

/// The headers of a file whose picture is within the limits.
pub(super) fn headers(bytes: &[u8], limits: DecodeLimits) -> Result<File, DecodeError> {
    let file = file::parse(bytes)?;
    let (width, height) = (file.width, file.height);
    if !limits.allow(width, height) {
        return Err(DecodeError::TooLarge {
            width,
            height,
            limits,
        });
    }
    Ok(file)
}

/// Decodes a WebP file to RGBA. This is [`read`] and [`Image::to_rgba8`] in one.
///
/// ```
/// # let file = std::fs::read("tests/images/gallery1/1.webp")?;
/// // At most four million pixels.
/// let image = webp_turbo::decode(&file, 4_000_000)?;
/// let first_row = &image.pixels[..image.width as usize * 4];
/// # assert!(!first_row.is_empty());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Those of [`read`] and [`Image::to_rgba8`].
pub fn decode(file: &[u8], limits: impl Into<DecodeLimits>) -> Result<RgbaImage, DecodeError> {
    let image = read(file, limits)?;
    Ok(RgbaImage {
        width: image.width(),
        height: image.height(),
        pixels: image.to_rgba8(AlphaOutput::Straight)?,
    })
}

/// A decoded picture: red, green, blue and alpha, 8 bits each, in rows without
/// padding. The colours are not multiplied by alpha.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RgbaImage {
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
    /// The rows from top to bottom.
    pub pixels: Vec<u8>,
}

impl fmt::Debug for RgbaImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RgbaImage")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

/// A WebP file whose headers were [read](read()).
///
/// It borrows the file, and holds nothing that is decoded. Each method that
/// decodes starts anew, on the thread that it is called on.
///
/// An animation can be decoded as if it was still. That gives its first frame, on
/// a transparent canvas. (libwebp's `WebPDecode` refuses animations.)
#[derive(Clone)]
pub struct Image<'a> {
    bytes: &'a [u8],
    /// What `bytes` count for in the limit for memory.
    held: u64,
    file: File,
    limits: DecodeLimits,
}

impl fmt::Debug for Image<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Image")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("has_alpha", &self.has_alpha())
            .field("is_animated", &self.is_animated())
            .field("compression", &self.compression())
            .finish_non_exhaustive()
    }
}

impl<'a> Image<'a> {
    pub(super) fn new(
        bytes: &'a [u8],
        held: u64,
        limits: DecodeLimits,
    ) -> Result<Self, DecodeError> {
        let file = headers(bytes, limits)?;
        Ok(Self::with_headers(bytes, held, file, limits))
    }

    /// `file` is what [`headers`] gave for `bytes`.
    pub(super) const fn with_headers(
        bytes: &'a [u8],
        held: u64,
        file: File,
        limits: DecodeLimits,
    ) -> Self {
        Self {
            bytes,
            held,
            file,
            limits,
        }
    }

    /// The width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.file.width
    }

    /// The height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.file.height
    }

    /// Whether the file says that there is alpha. All pixels can be opaque in
    /// spite of it.
    #[must_use]
    pub fn has_alpha(&self) -> bool {
        self.file.has_alpha
    }

    /// Whether it is an animation, which can have a single frame.
    #[must_use]
    pub fn is_animated(&self) -> bool {
        matches!(self.file.content, Content::Animation(_))
    }

    /// How the pixels are compressed.
    #[must_use]
    pub fn compression(&self) -> Compression {
        self.file.compression
    }

    /// The smallest format that leaves nothing out: [`PixelFormat::Rgba8`] if there
    /// [is alpha](Self::has_alpha), and [`PixelFormat::Rgb8`] if not.
    #[must_use]
    pub fn native_format(&self) -> PixelFormat {
        if self.has_alpha() {
            PixelFormat::Rgba8
        } else {
            PixelFormat::Rgb8
        }
    }

    /// The ICC profile. `None` if there is none, or if it is empty or the file ends
    /// before it does.
    ///
    /// The pixels are decoded as they are in the file. The profile says what colours
    /// they stand for.
    #[must_use]
    pub fn icc_profile(&self) -> Option<&'a [u8]> {
        self.metadata(self.file.extras.icc_profile)
    }

    /// The Exif metadata, which begins with its TIFF header. `None` as for
    /// [`icc_profile`](Self::icc_profile).
    ///
    /// An orientation in it is not applied to the pixels.
    #[must_use]
    pub fn exif(&self) -> Option<&'a [u8]> {
        self.metadata(self.file.extras.exif)
    }

    /// The XMP metadata. `None` as for [`icc_profile`](Self::icc_profile).
    #[must_use]
    pub fn xmp(&self) -> Option<&'a [u8]> {
        self.metadata(self.file.extras.xmp)
    }

    /// Decodes to red, green, blue and alpha, in rows without padding.
    ///
    /// # Errors
    ///
    /// Those of [`to_pixels`](Self::to_pixels).
    pub fn to_rgba8(&self, alpha: AlphaOutput) -> Result<Vec<u8>, DecodeError> {
        self.to_pixels(&rgba8(alpha))
    }

    /// Decodes to red, green, blue and alpha, in rows without padding, at the start
    /// of `out`.
    ///
    /// # Errors
    ///
    /// Those of [`write_pixels`](Self::write_pixels).
    pub fn write_rgba8(&self, out: &mut [u8], alpha: AlphaOutput) -> Result<(), DecodeError> {
        self.write_pixels(out, &rgba8(alpha))
    }

    /// The size of what `options` decode to.
    ///
    /// # Errors
    ///
    /// [`Crop`](DecodeError::Crop), [`Stride`](DecodeError::Stride) or
    /// [`Unsupported`](DecodeError::Unsupported) if the options do not go with this
    /// picture.
    pub fn output_size(&self, options: &DecodeOptions) -> Result<OutputSize, DecodeError> {
        OutputSize::of(&self.output(options)?)
    }

    /// Decodes to a new buffer, of [`output_size`](Self::output_size).
    ///
    /// ```
    /// use webp_turbo::{Crop, DecodeLimits, DecodeOptions, PixelFormat, read};
    ///
    /// # let file = std::fs::read("tests/images/gallery1/1.webp")?;
    /// let image = read(&file, DecodeLimits::default())?;
    /// let options = DecodeOptions::new(PixelFormat::Rgb8).with_crop(Crop::new(100, 50, 64, 64));
    /// let pixels = image.to_pixels(&options)?;
    /// assert_eq!(pixels.len(), 64 * 64 * 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`write_pixels`](Self::write_pixels), but for the length of the
    /// buffer.
    pub fn to_pixels(&self, options: &DecodeOptions) -> Result<Vec<u8>, DecodeError> {
        let output = self.output(options)?;
        let len = output.len()?;
        let held = self.held.saturating_add(len as u64);
        memory::budget(self.limits, held, 0)?;
        let mut pixels = memory::zeros(len)?;
        self.decode_to(&output, options, &mut pixels, held)?;
        Ok(pixels)
    }

    /// Decodes to `out`, which can be longer than the
    /// [`output_size`](Self::output_size). The rest of it is left as it is.
    ///
    /// ```
    /// use webp_turbo::{AlphaOutput, DecodeLimits, DecodeOptions, PixelFormat, read};
    ///
    /// # let file = std::fs::read("tests/images/gallery1/1.webp")?;
    /// let image = read(&file, DecodeLimits::default())?;
    /// // A surface whose rows are aligned to 256 bytes.
    /// let stride = (image.width() as usize * 4).next_multiple_of(256);
    /// let mut surface = vec![0; stride * image.height() as usize];
    /// let options = DecodeOptions::new(PixelFormat::Bgra8)
    ///     .with_alpha(AlphaOutput::Premultiplied)
    ///     .with_stride(stride);
    /// image.write_pixels(&mut surface, &options)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`output_size`](Self::output_size), and
    /// [`BufferLength`](DecodeError::BufferLength) if `out` is too short. `out` is
    /// unchanged then.
    ///
    /// [`Truncated`](DecodeError::Truncated), [`Malformed`](DecodeError::Malformed) or
    /// [`Unsupported`](DecodeError::Unsupported) if the image is damaged, and
    /// [`TooMuchMemory`](DecodeError::TooMuchMemory) or
    /// [`OutOfMemory`](DecodeError::OutOfMemory). Some rows can have been written.
    pub fn write_pixels(&self, out: &mut [u8], options: &DecodeOptions) -> Result<(), DecodeError> {
        let output = self.output(options)?;
        self.decode_to(&output, options, output.part_of(out)?, self.held)
    }

    /// The memory that decoding takes, in bytes, beside the pixels, whose size is the
    /// [`output_size`](Self::output_size).
    ///
    /// It is worked out from the headers. A lossy picture takes no more. What
    /// lossless data takes, which compressed alpha is too, depends on what is in
    /// it: the estimate is more than what files from common encoders take, and a
    /// file can be made that takes more. [`DecodeLimits::with_max_memory`] stops
    /// that one. For an animation it is for all of its frames.
    ///
    /// ```
    /// use webp_turbo::{DecodeLimits, DecodeOptions, PixelFormat, read};
    ///
    /// # let file = std::fs::read("tests/images/gallery1/1.webp")?;
    /// let image = read(&file, DecodeLimits::default())?;
    /// let options = DecodeOptions::new(PixelFormat::Rgb8);
    /// let pixels = image.output_size(&options)?.len as u64;
    /// println!("{} bytes in all", pixels + image.memory_estimate(&options)?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`output_size`](Self::output_size).
    pub fn memory_estimate(&self, options: &DecodeOptions) -> Result<u64, DecodeError> {
        let output = self.output(options)?;
        let (width, height) = (self.width(), self.height());
        let frames = match &self.file.content {
            Content::Still(still) => return Ok(self.estimate(still, width, &output)),
            Content::Animation(frames) => frames,
        };
        let has_alpha = frames.use_alpha || output.layout.bytes() == 4;
        let canvas = u64::from(width) * u64::from(height) * if has_alpha { 4 } else { 3 };
        let mut most = 0;
        let mut next = frames.start;
        while let Some(frame) = frames.find(self.bytes, next)? {
            next = frame.end;
            let Ok(image) = frame.image else {
                continue;
            };
            let still = Still {
                image,
                alpha: frame.alpha,
            };
            // With alpha if the canvas has it.
            let layout = if has_alpha {
                PixelLayout::RGBA
            } else {
                output.layout
            };
            let frame_output = Output::new(layout, Window::full(frame.width, frame.height));
            // Decoded apart if the output has no room for alpha.
            let apart = if has_alpha && output.layout.bytes() == 3 {
                u64::from(frame.width) * u64::from(frame.height) * 4
            } else {
                0
            };
            most = most.max(apart + self.estimate(&still, frame.width, &frame_output));
        }
        Ok(canvas + most)
    }

    /// The frames of an animation, each as a whole canvas.
    ///
    /// ```
    /// use webp_turbo::{DecodeLimits, DecodeOptions, PixelFormat, read};
    ///
    /// # let file = std::fs::read("tests/images/animated/random_lossy.webp")?;
    /// let image = read(&file, DecodeLimits::default())?;
    /// let mut animation = image.animation(&DecodeOptions::new(PixelFormat::Rgba8))?;
    /// let mut canvas = vec![0; animation.output_size().len];
    /// while let Some(frame) = animation.next_frame(&mut canvas)? {
    ///     println!("at {} ms for {} ms", frame.timestamp_ms, frame.duration_ms);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Unsupported::NotAnimated`] for a still picture. A crop, a stride or
    /// [`PixelFormat::Argb8`] is [`Unsupported`], too.
    pub fn animation(&self, options: &DecodeOptions) -> Result<Animation<'a>, DecodeError> {
        let output = self.output(options)?;
        match self.file.content {
            Content::Still(_) => Err(Unsupported::NotAnimated.into()),
            Content::Animation(frames) => {
                let size = (self.width(), self.height());
                let file = (self.bytes, self.held);
                Animation::new(
                    file,
                    frames,
                    size,
                    output,
                    options.upsampling(),
                    self.limits,
                )
            }
        }
    }

    /// What comes out with `options`.
    fn output(&self, options: &DecodeOptions) -> Result<Output, DecodeError> {
        if self.is_animated() {
            check_animation_options(options)?;
        }
        let is_lossy = self.compression() == Compression::Lossy;
        options.output(self.width(), self.height(), is_lossy)
    }

    /// Decodes to `out`, which has the length of the output, while `held` bytes of
    /// memory are in use.
    fn decode_to(
        &self,
        output: &Output,
        options: &DecodeOptions,
        out: &mut [u8],
        held: u64,
    ) -> Result<(), DecodeError> {
        let upsampling = options.upsampling();
        match self.file.content {
            Content::Still(still) => self.decode_still(&still, output, upsampling, out, held),
            Content::Animation(frames) => {
                let size = (self.width(), self.height());
                let file = (self.bytes, self.held);
                Animation::new(file, frames, size, *output, upsampling, self.limits)?
                    .decode_first(out, held)
            }
        }
    }

    fn metadata(&self, chunk: Option<Chunk>) -> Option<&'a [u8]> {
        let chunk = chunk?;
        let data = chunk.data(self.bytes);
        (!chunk.is_cut && !data.is_empty()).then_some(data)
    }

    /// Decodes an image to `out`, which has the length of the output.
    fn decode_still(
        &self,
        still: &Still,
        output: &Output,
        upsampling: Upsampling,
        out: &mut [u8],
        held: u64,
    ) -> Result<(), DecodeError> {
        let Still { image, alpha } = still;
        let (file, limits) = (self.bytes, self.limits);
        let (width, height) = (self.width(), self.height());
        let window = output.window;
        let rows = window.bottom() as u32;
        if image.kind == VP8L {
            let memory = memory::budget(limits, held, memory::lossless(width, rows))?;
            return LosslessDecoder::new(image.data(file), memory)
                .decode_frame(width, height, *output, out)
                .map_err(|e| image.error(e));
        }
        // The two are decoded in turn.
        memory::budget(limits, held, memory::lossy(width, window.width as u32))?;
        // The file can say that there is alpha and have none. The image is opaque then.
        let alpha = match alpha.filter(|_| output.layout.bytes() == 4) {
            Some(alpha) => {
                let info = alpha.data(file).first().copied().unwrap_or(0);
                let least = memory::alpha(width, rows, info);
                Some((alpha, memory::budget(limits, held, least)?))
            }
            None => None,
        };
        lossy::decode_pixels_into(image.data(file), width, height, output, upsampling, out)
            .map_err(|e| image.error(e))?;
        if let Some((alpha, memory)) = alpha {
            decode_alpha_chunk(alpha.data(file), width, height, *output, out, memory)
                .map_err(|e| alpha.error(e))?;
        }
        Ok(())
    }

    /// The memory that decoding an image of this width takes.
    fn estimate(&self, still: &Still, width: u32, output: &Output) -> u64 {
        let rows = output.window.bottom() as u32;
        if still.image.kind == VP8L {
            return memory::lossless_estimate(width, rows);
        }
        let colors = memory::lossy(width, output.window.width as u32);
        // The two are decoded in turn.
        match still.alpha.filter(|_| output.layout.bytes() == 4) {
            Some(alpha) => {
                let info = alpha.data(self.bytes).first().copied().unwrap_or(0);
                colors.max(memory::alpha_estimate(width, rows, info))
            }
            None => colors,
        }
    }
}

const fn rgba8(alpha: AlphaOutput) -> DecodeOptions {
    DecodeOptions::new(PixelFormat::Rgba8).with_alpha(alpha)
}

/// Refuses what an animation cannot be decoded with.
pub(super) fn check_animation_options(options: &DecodeOptions) -> Result<(), DecodeError> {
    Err(if options.crop().is_some() {
        Unsupported::CropOfAnimation.into()
    } else if options.stride().is_some() {
        Unsupported::StrideOfAnimation.into()
    } else if options.format() == PixelFormat::Argb8 {
        Unsupported::AlphaFirstAnimation.into()
    } else {
        return Ok(());
    })
}
