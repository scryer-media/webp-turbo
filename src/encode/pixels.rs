//! Pixels to encode.

use std::borrow::Cow;
use std::fmt;

use super::error::EncodeError;
use crate::enc::Picture;
use crate::enc::picture::{PixelLayout, YuvConversion};
use crate::pixel::PixelFormat;

/// The pixels of a picture to encode, 8 bits a channel, whose colours are not
/// multiplied by alpha.
///
/// They may be borrowed or owned. An owned buffer is freed as soon as its pixels
/// are converted to what the encoder works with, before the encode takes most of
/// its memory. The file is the same either way.
///
/// Nothing is checked until the picture is encoded.
///
/// ```
/// use webp_turbo::{EncodeOptions, PixelFormat, Pixels, encode};
///
/// // Rows of 5 pixels in BGRA, 32 bytes apart.
/// let surface = [128; 32 * 4];
/// let pixels = Pixels::new(&surface[..], 5, 4, PixelFormat::Bgra8).with_stride(32);
/// let file = encode(pixels, &EncodeOptions::lossless())?;
/// # Ok::<(), webp_turbo::EncodeError>(())
/// ```
#[derive(Clone)]
#[must_use]
pub struct Pixels<'a> {
    data: Cow<'a, [u8]>,
    width: u32,
    height: u32,
    layout: Layout,
    stride: Option<usize>,
    opaque: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    Color(PixelFormat),
    Luma,
    LumaAlpha,
}

impl Layout {
    const fn bytes(self) -> usize {
        match self {
            Self::Color(format) => format.bytes_per_pixel(),
            Self::Luma => 1,
            Self::LumaAlpha => 2,
        }
    }
}

impl<'a> Pixels<'a> {
    /// `width` by `height` pixels of `format`, row by row, without padding.
    pub fn new(
        data: impl Into<Cow<'a, [u8]>>,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Self {
        Self::with_layout(data.into(), width, height, Layout::Color(format))
    }

    /// Grey pixels, a byte each.
    pub fn luma8(data: impl Into<Cow<'a, [u8]>>, width: u32, height: u32) -> Self {
        Self::with_layout(data.into(), width, height, Layout::Luma)
    }

    /// Grey pixels with alpha, two bytes each.
    pub fn luma_alpha8(data: impl Into<Cow<'a, [u8]>>, width: u32, height: u32) -> Self {
        Self::with_layout(data.into(), width, height, Layout::LumaAlpha)
    }

    const fn with_layout(data: Cow<'a, [u8]>, width: u32, height: u32, layout: Layout) -> Self {
        Self {
            data,
            width,
            height,
            layout,
            stride: None,
            opaque: false,
        }
    }

    /// The number of bytes from the start of one row to that of the next. Bytes
    /// between two rows are not looked at, and the last row may end with its last
    /// pixel.
    pub const fn with_stride(mut self, bytes: usize) -> Self {
        self.stride = Some(bytes);
        self
    }

    /// Takes every pixel to be opaque, whatever its alpha says. This is for formats
    /// whose fourth byte has no meaning, such as RGBX and BGRX.
    pub const fn with_opaque(mut self, opaque: bool) -> Self {
        self.opaque = opaque;
        self
    }

    pub(super) const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Checks the buffer against the size, and returns the stride.
    pub(super) fn check(&self) -> Result<usize, EncodeError> {
        let dimensions = EncodeError::Dimensions {
            width: self.width,
            height: self.height,
        };
        let side = |side| usize::try_from(side).map_err(|_| dimensions);
        let (width, height) = (side(self.width)?, side(self.height)?);
        let Some(rows) = height.checked_sub(1).filter(|_| width > 0) else {
            return Err(dimensions);
        };
        let row = width.checked_mul(self.layout.bytes()).ok_or(dimensions)?;
        let stride = self.stride.unwrap_or(row);
        if stride < row {
            return Err(EncodeError::Stride {
                expected: row,
                actual: stride,
            });
        }
        let expected = rows
            .checked_mul(stride)
            .and_then(|len| len.checked_add(row));
        let expected = expected.unwrap_or(usize::MAX);
        let actual = self.data.len();
        // Without a stride, a buffer that is too long is most likely one of another
        // size or format.
        if actual < expected || (self.stride.is_none() && actual != expected) {
            return Err(EncodeError::BufferLength { expected, actual });
        }
        Ok(stride)
    }

    /// Converts the pixels, to YUV as `conversion` says or without one to ARGB, and
    /// lets go of them.
    pub(super) fn import(
        self,
        conversion: Option<YuvConversion>,
    ) -> Result<Picture<'static>, EncodeError> {
        let stride = self.check()?;
        let (width, height) = (self.width as usize, self.height as usize);
        let is_plain = matches!(conversion, None | Some(YuvConversion::Plain));
        let layout = match self.layout {
            Layout::Color(format) => PixelLayout::of(format, self.opaque),
            grey @ (Layout::Luma | Layout::LumaAlpha) => {
                let has_alpha = grey == Layout::LumaAlpha;
                if !is_plain || (has_alpha && self.opaque) {
                    let expanded = self.expanded(stride)?;
                    drop(self);
                    return expanded.import(conversion);
                }
                let use_argb = conversion.is_none();
                let picture =
                    Picture::import_grey(width, height, &self.data, stride, has_alpha, use_argb)?;
                return Ok(picture);
            }
        };
        Ok(match conversion {
            Some(conversion) => {
                Picture::import_yuva(width, height, &self.data, stride, layout, conversion)?
            }
            None => Picture::import(width, height, &self.data, stride, layout, true)?,
        })
    }

    /// Grey pixels as RGB or RGBA, for what is only done for those.
    fn expanded(&self, stride: usize) -> Result<Pixels<'static>, EncodeError> {
        let step = self.layout.bytes();
        let has_alpha = step == 2 && !self.opaque;
        let format = if has_alpha {
            PixelFormat::Rgba8
        } else {
            PixelFormat::Rgb8
        };
        let row = self.width as usize * step;
        let len = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|len| len.checked_mul(format.bytes_per_pixel()))
            .ok_or(EncodeError::OutOfMemory)?;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(len)
            .map_err(|_| EncodeError::OutOfMemory)?;
        // With a stride, the buffer may go on after the last row.
        let rows = self.data.chunks(stride).take(self.height as usize);
        for row in rows.map(|data| &data[..row]) {
            for pixel in row.chunks_exact(step) {
                pixels.extend_from_slice(&[pixel[0]; 3]);
                if has_alpha {
                    pixels.push(pixel[1]);
                }
            }
        }
        Ok(Pixels::new(pixels, self.width, self.height, format))
    }
}

impl fmt::Debug for Pixels<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pixels")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("layout", &self.layout)
            .field("stride", &self.stride)
            .field("opaque", &self.opaque)
            .finish_non_exhaustive()
    }
}
