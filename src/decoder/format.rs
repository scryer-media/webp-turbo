//! What a decoded image looks like: the layout of its pixels, and which part of
//! the image it is.

use crate::decoder::DecodingError;
use crate::dsp::dec::yuv::{PixelFormat, PixelLayout};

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

/// The part of an image to decode.
///
/// It has to be inside the image and must not be empty. As in libwebp, `left`
/// and `top` are rounded down to even numbers for a lossy image, whose colors
/// are stored for two by two pixels. The size stays the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct CropRect {
    /// The first column.
    pub left: u32,
    /// The first row.
    pub top: u32,
    /// The number of columns.
    pub width: u32,
    /// The number of rows.
    pub height: u32,
}

impl CropRect {
    /// A rectangle of `width` by `height` pixels, the first of which is `left`
    /// pixels from the left of the image and `top` from its top.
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
        crop: Option<CropRect>,
        width: u32,
        height: u32,
        is_lossy: bool,
    ) -> Result<Self, DecodingError> {
        let Some(crop) = crop else {
            return Ok(Self::full(width, height));
        };
        let mask = if is_lossy { !1 } else { !0 };
        let (left, top) = (crop.left & mask, crop.top & mask);
        let fits = |start: u32, len: u32, size: u32| {
            len > 0 && start.checked_add(len).is_some_and(|end| end <= size)
        };
        if !fits(left, crop.width, width) || !fits(top, crop.height, height) {
            return Err(DecodingError::InvalidParameter(
                "The part to decode is empty or not inside the image".to_owned(),
            ));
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
}

impl Output {
    pub(crate) const fn new(layout: PixelLayout, window: Window) -> Self {
        Self { layout, window }
    }

    /// The number of bytes in a row.
    pub(crate) const fn stride(&self) -> usize {
        self.window.width * self.layout.bytes()
    }

    /// The number of bytes, if a `usize` can hold it.
    pub(crate) fn len(&self) -> Option<usize> {
        self.window
            .width
            .checked_mul(self.window.height)?
            .checked_mul(self.layout.bytes())
    }
}
