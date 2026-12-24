//! What a decoded image looks like: the layout of its pixels, and which part of
//! the image it is.

use crate::decode::Crop;
use crate::dsp::dec::yuv::{PixelFormat, PixelLayout};
use crate::error::DecodeError;

/// The order of the bytes of a decoded pixel.
///
/// The pixels are always 8 bits per channel, in rows without padding. An image
/// without alpha is opaque, with an alpha of 255, in a format that has it. A
/// format without alpha leaves out that of an image which has it, and does not
/// change the colors.
///
/// In the premultiplied formats, which surfaces of browsers and toolkits often
/// need, red, green and blue are multiplied by alpha, with the rounding of
/// libwebp.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OutputFormat {
    /// Red, green, blue.
    Rgb,
    /// Red, green, blue, alpha.
    Rgba,
    /// Blue, green, red.
    Bgr,
    /// Blue, green, red, alpha.
    Bgra,
    /// Alpha, red, green, blue. Not for animations.
    Argb,
    /// [`Rgba`](Self::Rgba) with the colors multiplied by alpha.
    RgbaPremultiplied,
    /// [`Bgra`](Self::Bgra) with the colors multiplied by alpha.
    BgraPremultiplied,
    /// [`Argb`](Self::Argb) with the colors multiplied by alpha. Not for
    /// animations.
    ArgbPremultiplied,
}

impl OutputFormat {
    /// The number of bytes of a pixel, 3 or 4.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        self.layout().bytes()
    }

    /// Whether the pixels have an alpha channel.
    #[must_use]
    pub const fn has_alpha(self) -> bool {
        self.bytes_per_pixel() == 4
    }

    /// Whether the colors are multiplied by alpha.
    #[must_use]
    pub const fn is_premultiplied(self) -> bool {
        self.layout().premultiplied
    }

    pub(crate) const fn layout(self) -> PixelLayout {
        match self {
            Self::Rgb => PixelLayout::RGB,
            Self::Rgba => PixelLayout::RGBA,
            Self::Bgr => PixelLayout::straight(PixelFormat::Bgr),
            Self::Bgra => PixelLayout::straight(PixelFormat::Bgra),
            Self::Argb => PixelLayout::straight(PixelFormat::Argb),
            Self::RgbaPremultiplied => PixelLayout::premultiplied(PixelFormat::Rgba),
            Self::BgraPremultiplied => PixelLayout::premultiplied(PixelFormat::Bgra),
            Self::ArgbPremultiplied => PixelLayout::premultiplied(PixelFormat::Argb),
        }
    }
}

/// A part of an image that is known to be inside it and not empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Window {
    pub(crate) left: usize,
    pub(crate) top: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl Window {
    /// All of an image.
    pub(crate) const fn full(width: u32, height: u32) -> Self {
        Self {
            left: 0,
            top: 0,
            width: width as usize,
            height: height as usize,
        }
    }

    /// `crop` in an image of `width` by `height`, or all of it.
    pub(crate) fn new(
        crop: Option<Crop>,
        width: u32,
        height: u32,
        is_lossy: bool,
    ) -> Result<Self, DecodeError> {
        let Some(crop) = crop else {
            return Ok(Self::full(width, height));
        };
        let mask = if is_lossy { !1 } else { !0 };
        let (left, top) = (crop.left & mask, crop.top & mask);
        let fits = |start: u32, len: u32, size: u32| {
            len > 0 && start.checked_add(len).is_some_and(|end| end <= size)
        };
        if !fits(left, crop.width, width) || !fits(top, crop.height, height) {
            return Err(DecodeError::Crop {
                crop,
                width,
                height,
            });
        }
        Ok(Self {
            left: left as usize,
            top: top as usize,
            width: crop.width as usize,
            height: crop.height as usize,
        })
    }

    /// The first row below it.
    pub(crate) const fn bottom(&self) -> usize {
        self.top + self.height
    }

    /// The first column to the right of it.
    pub(crate) const fn right(&self) -> usize {
        self.left + self.width
    }

    /// Of `rows` rows of the image from `first_row` on, how many are above the
    /// window, and how many of the others are in it.
    pub(crate) fn clip_rows(&self, first_row: usize, rows: usize) -> (usize, usize) {
        let above = self.top.saturating_sub(first_row).min(rows);
        let end = self.bottom().saturating_sub(first_row).min(rows);
        (above, end.saturating_sub(above))
    }
}

/// How and which pixels are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Output {
    pub(crate) layout: PixelLayout,
    pub(crate) window: Window,
    /// The bytes from one row to the next. What is between two rows is left
    /// alone.
    pub(crate) stride: usize,
}

impl Output {
    /// Rows without padding.
    pub(crate) const fn new(layout: PixelLayout, window: Window) -> Self {
        Self {
            layout,
            window,
            stride: window.width * layout.bytes(),
        }
    }

    /// Rows that begin `stride` bytes apart.
    pub(crate) const fn with_stride(self, stride: usize) -> Result<Self, DecodeError> {
        let expected = self.row_len();
        if stride < expected {
            return Err(DecodeError::Stride {
                expected,
                actual: stride,
            });
        }
        Ok(Self { stride, ..self })
    }

    /// The number of bytes in a row.
    pub(crate) const fn row_len(&self) -> usize {
        self.window.width * self.layout.bytes()
    }

    /// Whether there is nothing between the rows.
    pub(crate) const fn is_contiguous(&self) -> bool {
        self.stride == self.row_len()
    }

    /// The number of bytes in the first `rows` rows, but for what follows the
    /// last. Fails if a `usize` cannot hold it.
    pub(crate) const fn len_of(&self, rows: usize) -> Result<usize, DecodeError> {
        let Some(others) = rows.checked_sub(1) else {
            return Ok(0);
        };
        if let Some(len) = others.checked_mul(self.stride)
            && let Some(len) = len.checked_add(self.row_len())
        {
            return Ok(len);
        }
        Err(DecodeError::OutOfMemory)
    }

    /// The number of bytes in all rows. Fails if a `usize` cannot hold it.
    pub(crate) const fn len(&self) -> Result<usize, DecodeError> {
        self.len_of(self.window.height)
    }

    /// The part of `buf` that is for the pixels. Fails if it is too short.
    pub(crate) fn part_of<'b>(&self, buf: &'b mut [u8]) -> Result<&'b mut [u8], DecodeError> {
        let expected = self.len()?;
        let actual = buf.len();
        buf.get_mut(..expected)
            .ok_or(DecodeError::BufferLength { expected, actual })
    }
}
