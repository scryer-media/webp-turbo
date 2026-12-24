//! Decoding.

pub use animation::{Animation, FrameInfo};
pub use image::{Image, RgbaImage, decode, read};
pub use incremental::{IncrementalDecoder, Progress};
pub use limits::DecodeLimits;
pub use options::{Crop, DecodeOptions, OutputSize, Upsampling};

mod animation;
mod file;
mod image;
mod incremental;
mod limits;
mod options;

/// How the pixels of a file are compressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Compression {
    /// As VP8. Alpha can be lossless in spite of it.
    Lossy,
    /// As VP8L.
    Lossless,
    /// An animation with frames of both kinds.
    Mixed,
}
