//! What a pixel looks like to the caller.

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
