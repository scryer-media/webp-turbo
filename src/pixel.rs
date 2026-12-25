//! What a pixel looks like to the caller.

use std::fmt;

use crate::dsp::dec::yuv::{PixelFormat as Order, PixelLayout};

/// The channels of a pixel, 8 bits each, in the order they have in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PixelFormat {
    /// Red, green, blue.
    Rgb8,
    /// Red, green, blue, alpha.
    Rgba8,
    /// Blue, green, red.
    Bgr8,
    /// Blue, green, red, alpha. This is what most surfaces of browsers and
    /// toolkits have.
    Bgra8,
    /// Alpha, red, green, blue.
    Argb8,
}

impl PixelFormat {
    /// The number of bytes of a pixel, 3 or 4.
    ///
    /// ```
    /// use webp_turbo::PixelFormat;
    ///
    /// assert_eq!(PixelFormat::Bgr8.bytes_per_pixel(), 3);
    /// assert_eq!(PixelFormat::Rgba8.bytes_per_pixel(), 4);
    /// ```
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        self.order().bytes()
    }

    /// Whether the pixels have an alpha channel.
    #[must_use]
    pub const fn has_alpha(self) -> bool {
        self.bytes_per_pixel() == 4
    }

    const fn order(self) -> Order {
        match self {
            Self::Rgb8 => Order::Rgb,
            Self::Rgba8 => Order::Rgba,
            Self::Bgr8 => Order::Bgr,
            Self::Bgra8 => Order::Bgra,
            Self::Argb8 => Order::Argb,
        }
    }

    pub(crate) const fn layout(self, alpha: AlphaOutput) -> PixelLayout {
        match alpha {
            AlphaOutput::Premultiplied if self.has_alpha() => {
                PixelLayout::premultiplied(self.order())
            }
            _ => PixelLayout::straight(self.order()),
        }
    }
}

/// Whether the colours of decoded pixels are multiplied by alpha.
///
/// It makes no difference to a [`PixelFormat`] without alpha.
///
/// No other way will be added: colours are stored multiplied by alpha or not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AlphaOutput {
    /// The colours are as they are in the file.
    #[default]
    Straight,
    /// The colours are multiplied by alpha, with the rounding of libwebp.
    Premultiplied,
}

/// One plane of a picture.
///
/// Nothing will be added: the lossy format has these planes and no others.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Channel {
    /// Luma, Y.
    Luma,
    /// The first chroma plane, Cb.
    Cb,
    /// The second chroma plane, Cr.
    Cr,
    /// Alpha.
    Alpha,
}

impl fmt::Display for Channel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Luma => "luma",
            Self::Cb => "Cb",
            Self::Cr => "Cr",
            Self::Alpha => "alpha",
        })
    }
}

/// A colour of 8 bits a channel, whose red, green and blue are not multiplied by
/// its alpha.
///
/// Every background colour in this crate is one of these, whatever the order of
/// its bytes in the file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rgba {
    /// Red.
    pub r: u8,
    /// Green.
    pub g: u8,
    /// Blue.
    pub b: u8,
    /// Alpha: 0 is transparent, 255 opaque.
    pub a: u8,
}

impl Rgba {
    /// Nothing at all, which is the default.
    pub const TRANSPARENT: Self = Self::new(0, 0, 0, 0);

    /// A colour with these channels.
    #[must_use]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// The colour in the four bytes of an ANIM chunk.
    pub(crate) const fn from_file([b, g, r, a]: [u8; 4]) -> Self {
        Self { r, g, b, a }
    }

    /// The four bytes of an ANIM chunk.
    pub(crate) const fn to_file(self) -> [u8; 4] {
        [self.b, self.g, self.r, self.a]
    }
}

impl From<[u8; 4]> for Rgba {
    /// From red, green, blue and alpha.
    fn from([r, g, b, a]: [u8; 4]) -> Self {
        Self { r, g, b, a }
    }
}

impl From<Rgba> for [u8; 4] {
    /// Red, green, blue and alpha.
    fn from(color: Rgba) -> Self {
        [color.r, color.g, color.b, color.a]
    }
}
