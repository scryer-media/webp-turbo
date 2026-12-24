//! Decoding and Encoding of WebP Images

// `unsafe` is allowed in `dsp` alone, which opts back in.
#![deny(unsafe_code)]
#![deny(missing_docs)]
// Increase recursion limit for the `quick_error!` macro.
#![recursion_limit = "256"]

pub use decode::{
    Animation, Compression, Crop, Crop as CropRect, DecodeLimits, DecodeOptions, FrameInfo, Image,
    IncrementalDecoder, OutputSize, Progress, RgbaImage, Upsampling, decode, read,
};
pub use decoder::{
    DecodingError, LoopCount, OutputFormat, UpsamplingMethod, WebPDecodeOptions, WebPDecoder,
};
pub use enc::{
    AlphaFiltering, Config as EncoderConfig, ConfigField, FilterType, ImageHint, InvalidConfig,
    Preset,
};
pub use encoder::{ColorType, EncoderParams, EncodingError, WebPEncoder};
pub use error::{DecodeError, FourCc, LosslessError, Malformed, Unsupported, Vp8Error};
pub use pixel::{AlphaOutput, PixelFormat, Rgba};
// The module itself keeps its internal animation encoder under the names of
// the public one.
pub use container::api as mux;

mod alpha_blending;
#[path = "mux/mod.rs"]
mod container;
mod contraction;
mod decode;
mod decoder;
mod dsp;
mod enc;
mod encoder;
mod error;
mod extended;
mod lossless;
mod lossy;
mod pixel;
mod sharpyuv;

/// What the targets in `fuzz/` run.
#[cfg(fuzzing)]
#[doc(hidden)]
#[path = "mux/fuzzing.rs"]
pub mod fuzzing;

/// An implementation of the VP8 Video Codec
///
/// This module contains a partial implementation of the
/// VP8 video format as defined in RFC-6386.
///
/// It decodes Keyframes only.
/// VP8 is the underpinning of the WebP image format
///
/// # Related Links
/// * [rfc-6386](http://tools.ietf.org/html/rfc6386) - The VP8 Data Format and Decoding Guide
/// * [VP8.pdf](http://static.googleusercontent.com/media/research.google.com/en//pubs/archive/37073.pdf) - An overview of of the VP8 format
pub mod vp8 {
    pub use crate::lossy::{Frame, Vp8Decoder};
}
