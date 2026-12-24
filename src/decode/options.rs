//! What a caller asks for.

use crate::decoder::UpsamplingMethod;
use crate::decoder::format::{Output, Window};
use crate::error::DecodeError;
use crate::pixel::{AlphaOutput, PixelFormat};

/// The part of a picture to decode.
///
/// It has to be inside the picture and must not be empty. As in libwebp, `left`
/// and `top` are rounded down to even numbers for a lossy picture, whose colours
/// are stored for two by two pixels. The size stays the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Crop {
    /// The first column.
    pub left: u32,
    /// The first row.
    pub top: u32,
    /// The number of columns.
    pub width: u32,
    /// The number of rows.
    pub height: u32,
}

impl Crop {
    /// A rectangle of `width` by `height` pixels, the first of which is `left`
    /// pixels from the left of the picture and `top` from its top.
    #[must_use]
    pub const fn new(left: u32, top: u32, width: u32, height: u32) -> Self {
        Self {
            left,
            top,
            width,
            height,
        }
    }
}

/// How the colours of a lossy picture, which are stored for two by two pixels, are
/// made into those of each pixel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Upsampling {
    /// Interpolates between them. This is what libwebp calls fancy upsampling, and
    /// does by default.
    #[default]
    Fancy,
    /// Repeats them, which takes less time and shows at edges between colours.
    Nearest,
}

impl From<Upsampling> for UpsamplingMethod {
    fn from(upsampling: Upsampling) -> Self {
        match upsampling {
            Upsampling::Fancy => Self::Bilinear,
            Upsampling::Nearest => Self::Simple,
        }
    }
}

/// Which pixels to decode, and what they look like.
///
/// ```
/// use webp_turbo::{AlphaOutput, Crop, DecodeOptions, PixelFormat};
///
/// let options = DecodeOptions::new(PixelFormat::Bgra8)
///     .with_alpha(AlphaOutput::Premultiplied)
///     .with_crop(Crop::new(16, 0, 320, 240))
///     .with_stride(320 * 4 + 64);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[must_use]
pub struct DecodeOptions {
    format: PixelFormat,
    alpha: AlphaOutput,
    crop: Option<Crop>,
    stride: Option<usize>,
    upsampling: Upsampling,
}

impl DecodeOptions {
    /// All of the picture, in rows without padding, with alpha that is not
    /// multiplied into the colours.
    ///
    /// A picture without alpha is opaque in a format that has it. A format without
    /// alpha leaves out that of a picture which has it, and the colours are what
    /// they are in the file.
    pub const fn new(format: PixelFormat) -> Self {
        Self {
            format,
            alpha: AlphaOutput::Straight,
            crop: None,
            stride: None,
            upsampling: Upsampling::Fancy,
        }
    }

    /// Whether the colours are multiplied by alpha.
    pub const fn with_alpha(mut self, alpha: AlphaOutput) -> Self {
        self.alpha = alpha;
        self
    }

    /// Decodes a part of the picture. Not for animations.
    ///
    /// Nothing is done for the rows below it. What is above it and on its sides is
    /// decoded, because the rest depends on it, but not made into pixels.
    ///
    /// The colours at the borders of a part of a lossy picture can differ a little
    /// from those of the whole one, because they are interpolated from the inside
    /// alone, as in libwebp.
    pub const fn with_crop(mut self, crop: Crop) -> Self {
        self.crop = Some(crop);
        self
    }

    /// The number of bytes from the start of one row to that of the next. Not for
    /// animations.
    ///
    /// It has to be at least what the pixels of a row take, which it is by default.
    /// Bytes between two rows are left as they are.
    pub const fn with_stride(mut self, bytes: usize) -> Self {
        self.stride = Some(bytes);
        self
    }

    /// How the colours of a lossy picture are made into those of each pixel. It
    /// makes no difference to a lossless one.
    pub const fn with_upsampling(mut self, upsampling: Upsampling) -> Self {
        self.upsampling = upsampling;
        self
    }

    pub(crate) const fn format(&self) -> PixelFormat {
        self.format
    }

    pub(crate) const fn crop(&self) -> Option<Crop> {
        self.crop
    }

    pub(crate) const fn stride(&self) -> Option<usize> {
        self.stride
    }

    pub(crate) const fn upsampling(&self) -> Upsampling {
        self.upsampling
    }

    /// What comes out for a picture of `width` by `height` pixels.
    pub(crate) fn output(
        &self,
        width: u32,
        height: u32,
        is_lossy: bool,
    ) -> Result<Output, DecodeError> {
        let window = Window::new(self.crop, width, height, is_lossy)?;
        let output = Output::new(self.format.layout(self.alpha), window);
        match self.stride {
            Some(stride) => output.with_stride(stride),
            None => Ok(output),
        }
    }
}

/// The size of what is decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct OutputSize {
    /// The width in pixels, of the crop if there is one.
    pub width: u32,
    /// The height in pixels, of the crop if there is one.
    pub height: u32,
    /// The bytes that a buffer for the pixels has at least. After the last row
    /// there need not be any padding.
    pub len: usize,
}

impl OutputSize {
    pub(crate) fn of(output: &Output) -> Result<Self, DecodeError> {
        Ok(Self {
            width: output.window.width as u32,
            height: output.window.height as u32,
            len: output.len()?,
        })
    }
}
