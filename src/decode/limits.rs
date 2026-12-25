//! What a caller lets a file ask for.

/// The most pixels that [`DecodeLimits::default`] allows. A file can have more: a still
/// picture up to [`MAX_DIMENSION`](crate::MAX_DIMENSION) on each side.
pub const MAX_PIXELS: u64 = 100_000_000;

/// The largest picture a caller is ready to decode.
///
/// A file can declare any size in a few bytes. The size is held to these limits
/// before anything is decoded or memory is taken for it, and a larger one is
/// refused with [`DecodeError::TooLarge`](crate::DecodeError::TooLarge). They
/// are for the whole picture, which is the canvas of an animation, before any
/// [crop](crate::Crop). No limit changes what a picture decodes to.
///
/// The default allows [`MAX_PIXELS`], 100 million, of any width and height, which take 300
/// to 400 megabytes. A still image can have more, up to 16383 by 16383, or 268
/// million. Give a higher number to decode those too. A number of pixels converts
/// to limits, so it can be given in their place.
///
/// There is no limit to the memory besides unless
/// [one is set](Self::with_max_memory).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[must_use]
pub struct DecodeLimits {
    max_pixels: u64,
    max_width: u32,
    max_height: u32,
    max_memory: u64,
}

impl DecodeLimits {
    /// At most `max_pixels` pixels, of any width and height.
    pub const fn new(max_pixels: u64) -> Self {
        Self {
            max_pixels,
            max_width: u32::MAX,
            max_height: u32::MAX,
            max_memory: u64::MAX,
        }
    }

    /// Allows at most `max_pixels` pixels.
    pub const fn with_max_pixels(mut self, max_pixels: u64) -> Self {
        self.max_pixels = max_pixels;
        self
    }

    /// Allows at most `max_width` columns.
    pub const fn with_max_width(mut self, max_width: u32) -> Self {
        self.max_width = max_width;
        self
    }

    /// Allows at most `max_height` rows.
    pub const fn with_max_height(mut self, max_height: u32) -> Self {
        self.max_height = max_height;
        self
    }

    /// Allows a decode to have at most `max_memory` bytes allocated at once.
    ///
    /// A picture that takes more is refused with
    /// [`DecodeError::TooMuchMemory`](crate::DecodeError::TooMuchMemory). What a
    /// lossy one takes is known from its headers, but for a little that it may turn
    /// out not to need. For lossless data, which compressed alpha is too, what is
    /// allocated is counted, and one that takes too much is refused at that point.
    /// [`read`](crate::read()) refuses a picture if every way to decode it takes too much.
    ///
    /// The pixels count where they are allocated here. A buffer that the caller
    /// provides does not, and neither does the file, unless it is read here, by
    /// [`decode_from`](crate::decode_from) or [`read_from`](crate::read_from).
    /// [`u64::MAX`], the default, is no limit.
    pub const fn with_max_memory(mut self, max_memory: u64) -> Self {
        self.max_memory = max_memory;
        self
    }

    /// The most pixels allowed.
    pub const fn max_pixels(&self) -> u64 {
        self.max_pixels
    }

    /// The most columns allowed.
    pub const fn max_width(&self) -> u32 {
        self.max_width
    }

    /// The most rows allowed.
    pub const fn max_height(&self) -> u32 {
        self.max_height
    }

    /// The most bytes a decode may take; [`u64::MAX`] when there is no limit.
    pub const fn max_memory(&self) -> u64 {
        self.max_memory
    }

    /// Whether a picture of this size is within the limits.
    pub(crate) fn allow(&self, width: u32, height: u32) -> bool {
        width <= self.max_width
            && height <= self.max_height
            && u64::from(width) * u64::from(height) <= self.max_pixels
    }
}

impl Default for DecodeLimits {
    /// [`MAX_PIXELS`], and no limit to the memory.
    fn default() -> Self {
        Self::new(MAX_PIXELS)
    }
}

impl From<u64> for DecodeLimits {
    /// At most this many pixels.
    fn from(max_pixels: u64) -> Self {
        Self::new(max_pixels)
    }
}
