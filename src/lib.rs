//! Decoding and Encoding of WebP Images

// `unsafe` is allowed in `dsp` alone, which opts back in.
#![deny(unsafe_code)]
#![deny(missing_docs)]

pub use decode::{
    Animation, CodedRows, Compression, Crop, DecodeLimits, DecodeOptions, DecodeOutput,
    DecodedPixels, FrameInfo, Image, IncrementalDecoder, LoopCount, MAX_PIXELS, OutputSize,
    OwnedImage, PixelRows, PlanarPicture, PlaneRows, Progress, RgbaImage, Upsampling, decode,
    decode_from, decode_pixel_rows_from, read, read_from, write_pixels_from,
};
pub use dsp::cpu::cpu_level;
pub use enc::{AlphaFilter, Preset};
pub use encode::{
    AnimationEncoder, AnimationOptions, Coding, EncodeError, EncodeOptions, InputPlane, LoopFilter,
    Lossless, Lossy, MAX_DIMENSION, Pixels, PlanarImage, RowEncoder, Setting, Target, encode,
    encode_planes, encode_rgba8,
};
pub use error::{DecodeError, FourCc, LosslessError, Malformed, ReadError, Unsupported, Vp8Error};
pub use pixel::{AlphaOutput, Channel, PixelFormat, Rgba};
// The module itself has the container and the animation encoder that the public
// ones are made of.
pub use container::api as mux;

mod alpha_blending;
#[path = "mux/mod.rs"]
mod container;
mod contraction;
mod decode;
mod dsp;
mod enc;
mod encode;
mod error;
mod extended;
mod lossless;
mod lossy;
mod pixel;
mod sharpyuv;

/// The examples of the README, which are tested with those of the documentation.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

/// What the targets in `fuzz/` run.
#[cfg(fuzzing)]
#[doc(hidden)]
#[path = "mux/fuzzing.rs"]
pub mod fuzzing;
