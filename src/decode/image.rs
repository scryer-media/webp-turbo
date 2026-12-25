//! A file whose headers were read, and the ways to decode it.

use std::fmt;

use crate::decode::format::{Band, Output, Window};
use crate::decode::memory;
use crate::dsp::dec::yuv::PixelLayout;
use crate::error::{DecodeError, Unsupported};
use crate::extended::{AlphaDecoder, decode_alpha_chunk};
use crate::lossless::{self, LosslessDecoder};
use crate::lossy;
use crate::pixel::{AlphaOutput, PixelFormat};

use super::file::{self, Chunk, Content, File, Still, VP8L};
use super::rows::{CodedRows, PixelRows, PlanarPicture, TakeRows, or_stop, until_stopped};
use super::{
    Animation, Compression, DecodeLimits, DecodeOptions, DecodeOutput, OutputSize, Upsampling,
};

/// Reads the headers of a WebP file, still or animated. Nothing is decoded.
///
/// `limits` hold for the size of the picture now. For the memory they hold whenever it is
/// decoded, and now if no way to decode any of it would take little enough. A number of
/// pixels will do for them.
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
///
/// [`TooMuchMemory`](DecodeError::TooMuchMemory) if every way to decode it is over the
/// limit for memory: all [outputs](DecodeOutput), and the smallest crop. A picture that is
/// let through can still be refused for the output that is asked for. With no limit for
/// memory, the size and the metadata of any picture can be read.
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
/// The [format](DecodedPixels::format) is always [`PixelFormat::Rgba8`]. The rows have no
/// padding, and the colours are not multiplied by alpha.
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
pub fn decode(file: &[u8], limits: impl Into<DecodeLimits>) -> Result<DecodedPixels, DecodeError> {
    let image = read(file, limits)?;
    Ok(DecodedPixels {
        width: image.width(),
        height: image.height(),
        format: PixelFormat::Rgba8,
        pixels: image.to_rgba8(AlphaOutput::Straight)?,
    })
}

/// A picture that [`decode`] or [`decode_from`](crate::decode_from) gave.
///
/// The stride and what is done with alpha are those that were asked for.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodedPixels {
    /// The width in pixels, of the crop if there is one.
    pub width: u32,
    /// The height in pixels, of the crop if there is one.
    pub height: u32,
    /// The channels of a pixel and their order.
    pub format: PixelFormat,
    /// The rows from top to bottom.
    pub pixels: Vec<u8>,
}

impl fmt::Debug for DecodedPixels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecodedPixels")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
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
        let image = Self::with_headers(bytes, held, file, limits);
        image.check_least_memory()?;
        Ok(image)
    }

    /// Refuses a picture that is over the limit for memory whatever it is decoded to.
    pub(super) fn check_least_memory(&self) -> Result<(), DecodeError> {
        memory::budget(self.limits, self.held, self.least_memory()).map(|_| ())
    }

    /// The least that is asked of the budget before anything is decoded, over all outputs.
    fn least_memory(&self) -> u64 {
        // One row, without alpha.
        let least = |image: Chunk, width| match image.kind {
            VP8L => memory::lossless(width, 1),
            _ => memory::lossy(width, 0),
        };
        let frames = match &self.file.content {
            Content::Still(still) => return least(still.image, self.width()),
            Content::Animation(frames) => frames,
        };
        // Each output has the first frame. What is wrong with it shows when it is decoded.
        let Ok(Some(frame)) = frames.find(self.bytes, frames.start) else {
            return 0;
        };
        let Ok(image) = frame.image else {
            return 0;
        };
        let size = (self.width(), self.height());
        // A frame that is not all of the canvas is put on one.
        let canvas = if (frame.width, frame.height) == size {
            0
        } else {
            u64::from(size.0) * u64::from(size.1) * 3
        };
        canvas.max(least(image, frame.width))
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

    /// The number of bytes of the picture as RGBA, four for each pixel. This is what
    /// [`write_rgba8`](Self::write_rgba8) writes.
    ///
    /// It is [`usize::MAX`] where a `usize` has no room for it, and no buffer can hold it.
    #[must_use]
    pub fn rgba_len(&self) -> usize {
        let width = self.width() as usize;
        let len = width.saturating_mul(self.height() as usize);
        len.saturating_mul(4)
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

    /// Decodes to red, green, blue and alpha, in rows without padding, to `out`, which has
    /// exactly [`rgba_len`](Self::rgba_len) bytes.
    ///
    /// # Errors
    ///
    /// [`BufferLength`](DecodeError::BufferLength) if `out` has any other length. It is
    /// unchanged then. Otherwise those of [`write_pixels`](Self::write_pixels).
    pub fn write_rgba8(&self, out: &mut [u8], alpha: AlphaOutput) -> Result<(), DecodeError> {
        let (expected, actual) = (self.rgba_len(), out.len());
        if actual != expected {
            return Err(DecodeError::BufferLength { expected, actual });
        }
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

    /// Decodes to the start of `out`, which has at least as many bytes as the
    /// [`len`](OutputSize::len) of [`output_size`](Self::output_size) for the same options.
    /// The rest of it is left as it is, and so is the padding that a stride makes.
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

    /// Decodes a few rows at a time and hands them to `take`, from the top down and each
    /// once. All the pixels are never held together, so that a large picture can be scaled
    /// or passed on in little memory.
    ///
    /// The rows are those that [`to_pixels`](Self::to_pixels) gives. How many there are at a
    /// time depends on the file, and can differ from one call to the next: for a still
    /// picture there are at most 25. An animation is the exception. Its first frame is
    /// decoded to a whole canvas, whose rows come at once.
    ///
    /// ```
    /// use webp_turbo::{DecodeError, DecodeLimits, DecodeOptions, PixelFormat, read};
    ///
    /// # let file = std::fs::read("tests/images/gallery1/1.webp")?;
    /// let image = read(&file, DecodeLimits::default())?;
    /// // The mean of green, without the picture.
    /// let mut sum = 0;
    /// image.decode_pixel_rows(&DecodeOptions::new(PixelFormat::Rgb8), |rows| {
    ///     for y in rows.rows() {
    ///         let row = rows.row(y).unwrap_or_default();
    ///         sum += row.iter().skip(1).step_by(3).map(|&v| u64::from(v)).sum::<u64>();
    ///     }
    ///     Ok::<_, DecodeError>(())
    /// })?;
    /// println!("{}", sum / (u64::from(image.width()) * u64::from(image.height())));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// When `take` fails it is not called again, and its error comes back.
    ///
    /// Otherwise those of [`to_pixels`](Self::to_pixels). Damage can show only after rows
    /// were handed out.
    pub fn decode_pixel_rows<E: From<DecodeError>>(
        &self,
        options: &DecodeOptions,
        mut take: impl FnMut(&PixelRows<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        until_stopped(|reason| self.pixel_rows(options, &mut |rows| or_stop(take(rows), reason)))
    }

    /// Decodes a lossy still picture to its planes, a few rows of each at a time, and hands
    /// them to `take` from the top down and each once.
    ///
    /// Nothing is converted, and no plane is held as a whole. Alpha comes with the colours
    /// of the same rows, in the same [`CodedRows`].
    ///
    /// ```
    /// use webp_turbo::{Channel, DecodeError, DecodeLimits, read};
    ///
    /// # let file = std::fs::read("tests/images/gallery1/1.webp")?;
    /// let image = read(&file, DecodeLimits::default())?;
    /// let mut histogram = [0; 256];
    /// image.decode_rows(|rows| {
    ///     if let Some(luma) = rows.plane(Channel::Luma) {
    ///         for row in luma.rows().filter_map(|y| luma.row(y)) {
    ///             row.iter().for_each(|&sample| histogram[usize::from(sample)] += 1);
    ///         }
    ///     }
    ///     Ok::<_, DecodeError>(())
    /// })?;
    /// assert_eq!(histogram.iter().sum::<u32>(), image.width() * image.height());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// When `take` fails it is not called again, and its error comes back.
    ///
    /// Otherwise those of [`decode_planes`](Self::decode_planes). Damage can show only after
    /// rows were handed out.
    pub fn decode_rows<E: From<DecodeError>>(
        &self,
        mut take: impl FnMut(&CodedRows<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        until_stopped(|reason| self.coded_rows(&mut |rows| or_stop(take(rows), reason)))
    }

    /// Decodes a lossy still picture to its planes: luma, Cb and Cr for each two by two
    /// pixels, and alpha if there is any. Nothing is converted.
    ///
    /// ```
    /// use webp_turbo::{DecodeLimits, EncodeOptions, encode_planes, read};
    ///
    /// # let file = std::fs::read("tests/images/gallery1/1.webp")?;
    /// // To a smaller file, without a loss from converting to RGB and back.
    /// let planes = read(&file, DecodeLimits::default())?.decode_planes()?;
    /// let smaller = encode_planes(&planes.as_image(), &EncodeOptions::lossy(40.0))?;
    /// # assert!(smaller.len() < file.len());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Unsupported::PlanesOfLossless`] or [`Unsupported::PlanesOfAnimation`] for a picture
    /// that is not lossy or not still.
    ///
    /// [`Truncated`](DecodeError::Truncated), [`Malformed`](DecodeError::Malformed) or
    /// [`Unsupported`](DecodeError::Unsupported) if the image is damaged, and
    /// [`TooMuchMemory`](DecodeError::TooMuchMemory) or
    /// [`OutOfMemory`](DecodeError::OutOfMemory).
    pub fn decode_planes(&self) -> Result<PlanarPicture, DecodeError> {
        let Still { image, alpha } = self.lossy_still()?;
        let (width, height) = (self.width(), self.height());
        let (uv_width, uv_height) = (width.div_ceil(2), height.div_ceil(2));
        let (y_len, uv_len) = (plane_len(width, height)?, plane_len(uv_width, uv_height)?);
        let alpha_len = if alpha.is_some() { y_len } else { 0 };
        let held = self.held + (y_len as u64 + 2 * uv_len as u64 + alpha_len as u64);
        memory::budget(self.limits, held, memory::lossy(width, 0))?;
        // The two are decoded in turn.
        let alpha = match alpha {
            Some(alpha) => Some((alpha, self.alpha_budget(&alpha, height, held)?)),
            None => None,
        };

        let mut planes = [Vec::new(), Vec::new(), Vec::new()];
        for (plane, len) in planes.iter_mut().zip([y_len, uv_len, uv_len]) {
            memory::reserve(plane, len)?;
        }
        lossy::decode_samples(image.data(self.bytes), width, height, &mut |rows| {
            let rows = CodedRows::new((width, height), rows, None);
            let rows = rows.iter().flat_map(CodedRows::planes);
            for (rows, plane) in rows.zip(&mut planes) {
                for row in rows.samples().chunks(rows.stride()) {
                    plane.extend_from_slice(&row[..rows.width() as usize]);
                }
            }
            Ok(())
        })
        .map_err(|e| image.error(e))?;
        let alpha = match alpha {
            Some((chunk, memory)) => {
                let data = chunk.data(self.bytes);
                let mut plane = memory::zeros(alpha_len)?;
                AlphaDecoder::new_plane(data, width, height, memory)
                    .and_then(|mut decoder| {
                        decoder.decode(data, height as usize, Band::whole(&mut plane))
                    })
                    .map_err(|e| chunk.error(e))?;
                Some(plane)
            }
            None => None,
        };
        let [luma, cb, cr] = planes;
        Ok(PlanarPicture {
            width,
            height,
            luma,
            cb,
            cr,
            alpha,
        })
    }

    /// About the most memory that decoding to `output` takes, in bytes.
    ///
    /// It is worked out from the headers, and nothing is decoded. A lossy picture takes
    /// no more. What lossless data takes, which compressed alpha is too, depends on what
    /// is in it: the estimate is more than what files from common encoders take, and a
    /// file can be made that takes more. [`DecodeLimits::with_max_memory`] stops that
    /// one. For an animation it is for all of its frames.
    ///
    /// Counted is what is allocated here at one time, what the method returns included.
    /// The caller's buffers and the bytes of the file are not. An
    /// [`IncrementalDecoder`](crate::IncrementalDecoder) and the functions that take a
    /// reader have no estimate, because the headers are not there when they start.
    ///
    /// ```
    /// use webp_turbo::{DecodeLimits, DecodeOptions, DecodeOutput, PixelFormat, read};
    ///
    /// # let file = std::fs::read("tests/images/gallery1/1.webp")?;
    /// let image = read(&file, DecodeLimits::default())?;
    /// let options = DecodeOptions::new(PixelFormat::Rgb8);
    /// let whole = image.memory_estimate(DecodeOutput::ToPixels(options))?;
    /// let rows = image.memory_estimate(DecodeOutput::PixelRows(options))?;
    /// assert!(rows < whole);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of the method that `output` names, as far as the headers show them.
    pub fn memory_estimate(&self, output: DecodeOutput) -> Result<u64, DecodeError> {
        const RGBA8: DecodeOptions = rgba8(AlphaOutput::Straight);
        match output {
            DecodeOutput::WriteRgba8 => self.write_estimate(&RGBA8),
            DecodeOutput::ToRgba8 => self.to_pixels_estimate(&RGBA8),
            DecodeOutput::WritePixels(options) => self.write_estimate(&options),
            DecodeOutput::ToPixels(options) => self.to_pixels_estimate(&options),
            DecodeOutput::PixelRows(options) => self.pixel_rows_estimate(&options),
            DecodeOutput::Planes => {
                let Still { alpha, .. } = self.lossy_still()?;
                let (width, height) = (self.width(), self.height());
                let pixels = u64::from(width) * u64::from(height);
                let chroma = u64::from(width.div_ceil(2)) * u64::from(height.div_ceil(2));
                let num_full = 1 + u64::from(alpha.is_some());
                // The two are decoded in turn.
                let decode = memory::lossy(width, 0).max(self.alpha_estimate(alpha, width, height));
                Ok(num_full * pixels + 2 * chroma + decode)
            }
            DecodeOutput::Rows => {
                let Still { alpha, .. } = self.lossy_still()?;
                let (width, height) = (self.width(), self.height());
                let rows = alpha.map_or(0, |_| height.min(lossy::MAX_ROWS as u32));
                let room = u64::from(width) * u64::from(rows);
                Ok(memory::lossy(width, 0) + room + self.alpha_estimate(alpha, width, height))
            }
        }
    }

    /// The most memory that [`to_pixels`](Self::to_pixels) takes.
    fn to_pixels_estimate(&self, options: &DecodeOptions) -> Result<u64, DecodeError> {
        let len = self.output(options)?.len()? as u64;
        Ok(len.saturating_add(self.write_estimate(options)?))
    }

    /// The most memory that [`decode_pixel_rows`](Self::decode_pixel_rows) takes.
    fn pixel_rows_estimate(&self, options: &DecodeOptions) -> Result<u64, DecodeError> {
        let output = self.output(options)?;
        let Content::Still(Still { image, alpha }) = self.file.content else {
            return self.to_pixels_estimate(options);
        };
        let bottom = output.window.bottom() as u32;
        let is_lossless = image.kind == VP8L;
        let decode = if is_lossless {
            memory::lossless_estimate(self.width(), bottom)
        } else {
            // The two are decoded together.
            let alpha = alpha.filter(|_| output.layout.bytes() == 4);
            memory::lossy(self.width(), output.window.width as u32)
                + self.alpha_estimate(alpha, self.width(), bottom)
        };
        Ok((room_len(&output, is_lossless)? as u64).saturating_add(decode))
    }

    /// The most memory that decoding takes beside a buffer for all pixels, for each frame
    /// of an animation.
    fn write_estimate(&self, options: &DecodeOptions) -> Result<u64, DecodeError> {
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

    /// Decodes and hands out a few rows at a time.
    pub(super) fn pixel_rows(
        &self,
        options: &DecodeOptions,
        take: &mut TakeRows<'_>,
    ) -> Result<(), DecodeError> {
        let output = self.output(options)?;
        let Content::Still(Still { image, alpha }) = self.file.content else {
            let mut pixels = self.to_pixels(options)?;
            return take(&PixelRows::new(&output, Band::whole(&mut pixels)));
        };
        let (file, limits) = (self.bytes, self.limits);
        let (width, height) = (self.width(), self.height());
        let window = output.window;
        let bottom = window.bottom() as u32;
        let is_lossless = image.kind == VP8L;
        let room_len = room_len(&output, is_lossless)?;
        let held = self.held.saturating_add(room_len as u64);
        let mut take = |band: Band<'_>| take(&PixelRows::new(&output, band));
        if is_lossless {
            let memory = memory::budget(limits, held, memory::lossless(width, bottom))?;
            let mut room = memory::zeros(room_len)?;
            return LosslessDecoder::new(image.data(file), memory)
                .decode_bands(width, height, &output, &mut room, &mut take)
                .map_err(|e| image.error(e));
        }
        let held = held.saturating_add(memory::lossy(width, window.width as u32));
        memory::budget(limits, held, 0)?;
        let mut alpha = match alpha.filter(|_| output.layout.bytes() == 4) {
            Some(alpha) => {
                let (data, memory) = (alpha.data(file), self.alpha_budget(&alpha, bottom, held)?);
                let decoder = AlphaDecoder::new(data, width, height, output, memory)
                    .map_err(|e| alpha.error(e))?;
                Some((alpha, decoder))
            }
            None => None,
        };
        let mut room = memory::zeros(room_len)?;
        let upsampling = options.upsampling();
        // The error of alpha is about another chunk.
        let mut alpha_error = None;
        let result = lossy::decode_bands(
            image.data(file),
            width,
            height,
            &output,
            upsampling,
            &mut room,
            &mut |band| {
                let Band { first_row, pixels } = band;
                if let Some((chunk, decoder)) = &mut alpha {
                    let band = Band {
                        first_row,
                        pixels: &mut *pixels,
                    };
                    let end = first_row + output.rows_in(band.pixels.len());
                    decoder
                        .decode_rows(chunk.data(file), end, band)
                        .inspect_err(|&e| alpha_error = Some(chunk.error(e)))?;
                }
                take(Band { first_row, pixels })
            },
        );
        match alpha_error {
            Some(error) => Err(error),
            None => result.map_err(|e| image.error(e)),
        }
    }

    /// Decodes and hands out a few rows of each plane at a time.
    fn coded_rows(
        &self,
        take: &mut dyn FnMut(&CodedRows<'_>) -> Result<(), DecodeError>,
    ) -> Result<(), DecodeError> {
        let Still { image, alpha } = self.lossy_still()?;
        let (width, height) = (self.width(), self.height());
        let held = self.held.saturating_add(memory::lossy(width, 0));
        memory::budget(self.limits, held, 0)?;
        let mut alpha = match alpha {
            Some(alpha) => {
                let len = width as usize * lossy::MAX_ROWS.min(height as usize);
                let held = held.saturating_add(len as u64);
                let memory = self.alpha_budget(&alpha, height, held)?;
                let decoder =
                    AlphaDecoder::new_plane(alpha.data(self.bytes), width, height, memory)
                        .map_err(|e| alpha.error(e))?;
                Some((alpha, decoder, memory::zeros::<u8>(len)?))
            }
            None => None,
        };
        // The error of alpha is about another chunk.
        let mut alpha_error = None;
        let result = lossy::decode_samples(image.data(self.bytes), width, height, &mut |rows| {
            let size = (width, height);
            let Some(without_alpha) = CodedRows::new(size, rows, None) else {
                return Ok(());
            };
            let Some((chunk, decoder, plane)) = &mut alpha else {
                return take(&without_alpha);
            };
            let range = without_alpha.rows();
            let band = Band {
                first_row: range.start as usize,
                pixels: plane,
            };
            decoder
                .decode(chunk.data(self.bytes), range.end as usize, band)
                .inspect_err(|&e| alpha_error = Some(chunk.error(e)))?;
            CodedRows::new(size, rows, Some(plane)).map_or(Ok(()), |rows| take(&rows))
        });
        match alpha_error {
            Some(error) => Err(error),
            None => result.map_err(|e| image.error(e)),
        }
    }

    /// The image and its alpha, if it has planes.
    fn lossy_still(&self) -> Result<Still, DecodeError> {
        match self.file.content {
            Content::Still(still) if still.image.kind == VP8L => {
                Err(Unsupported::PlanesOfLossless.into())
            }
            Content::Still(still) => Ok(still),
            Content::Animation(_) => Err(Unsupported::PlanesOfAnimation.into()),
        }
    }

    /// What is left for decoding the first `rows` rows of alpha beside `held` bytes.
    fn alpha_budget(
        &self,
        alpha: &Chunk,
        rows: u32,
        held: u64,
    ) -> Result<memory::Budget, DecodeError> {
        let info = alpha.data(self.bytes).first().copied().unwrap_or(0);
        memory::budget(self.limits, held, memory::alpha(self.width(), rows, info))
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
            Some(alpha) => Some((alpha, self.alpha_budget(&alpha, rows, held)?)),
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
        let alpha = still.alpha.filter(|_| output.layout.bytes() == 4);
        // The two are decoded in turn.
        memory::lossy(width, output.window.width as u32)
            .max(self.alpha_estimate(alpha, width, rows))
    }

    /// The memory that decoding the first `rows` rows of alpha of this width takes.
    fn alpha_estimate(&self, alpha: Option<Chunk>, width: u32, rows: u32) -> u64 {
        alpha.map_or(0, |alpha| {
            let info = alpha.data(self.bytes).first().copied().unwrap_or(0);
            memory::alpha_estimate(width, rows, info)
        })
    }
}

/// The number of bytes that the rows take that are handed out at a time.
pub(super) fn room_len(output: &Output, is_lossless: bool) -> Result<usize, DecodeError> {
    let most = if is_lossless {
        lossless::MAX_ROWS
    } else {
        lossy::MAX_ROWS
    };
    output.len_of(most.min(output.window.height))
}

fn plane_len(width: u32, height: u32) -> Result<usize, DecodeError> {
    let len = (width as usize).checked_mul(height as usize);
    len.ok_or(DecodeError::OutOfMemory)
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
