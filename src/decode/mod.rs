//! Decoding.

pub use animation::{Animation, FrameInfo};
pub(crate) use file::lossless_header;
pub use image::{DecodedPixels, Image, decode, read};
pub use incremental::{IncrementalDecoder, Progress};
pub use limits::{DecodeLimits, MAX_PIXELS};
pub use options::{Crop, DecodeOptions, DecodeOutput, OutputSize, Upsampling};
pub use rows::{CodedRows, PixelRows, PlanarPicture, PlaneRows};
pub use stream::{OwnedImage, decode_from, decode_pixel_rows_from, read_from, write_pixels_from};

mod animation;
mod file;
pub(crate) mod format;
mod image;
mod incremental;
mod limits;
pub(crate) mod memory;
mod options;
mod rows;
mod stream;
#[cfg(test)]
pub(crate) mod work;

use std::num::NonZeroU16;

/// How the pixels of a file are compressed.
///
/// No other kind will be added: these are the codings of the format, and the two
/// together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Compression {
    /// As VP8. Alpha can be lossless in spite of it.
    Lossy,
    /// As VP8L.
    Lossless,
    /// An animation with frames of both kinds.
    Mixed,
}

/// How many times an animation is shown.
///
/// Nothing will be added: it has an end or it has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoopCount {
    /// Again and again.
    Forever,
    /// So many times.
    Times(NonZeroU16),
}

impl LoopCount {
    /// From a file, where 0 is forever.
    pub(crate) fn from_file(count: u16) -> Self {
        NonZeroU16::new(count).map_or(Self::Forever, Self::Times)
    }

    /// The other way round.
    pub(crate) fn to_file(self) -> u16 {
        match self {
            Self::Forever => 0,
            Self::Times(times) => times.get(),
        }
    }
}
