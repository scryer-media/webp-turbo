//! WebP images: encode and decode, still and animated, lossy and lossless.
//!
//! The encoder is a port of that of Google's libwebp, and the reference for all of the
//! crate is libwebp 1.6.0: the same pixels and settings give the same file, byte for
//! byte, and a file decodes to the same pixels.
//!
//! [`encode_rgba8`] makes a file of pixels:
//!
//! ```
//! use webp_turbo::{EncodeOptions, encode_rgba8};
//!
//! // 32x16 pixels of red, green, blue and alpha, row by row.
//! let pixels = [200, 40, 40, 255].repeat(32 * 16);
//! // Lossy at quality 80. `EncodeOptions::lossless()` keeps every pixel.
//! let file: Vec<u8> = encode_rgba8(&pixels, 32, 16, &EncodeOptions::lossy(80.0))?;
//! # Ok::<(), webp_turbo::EncodeError>(())
//! ```
//!
//! [`read`] opens a file, and the [`Image`] it gives decodes it:
//!
//! ```
//! use webp_turbo::{AlphaOutput, DecodeLimits, read};
//!
//! # let file = webp_turbo::encode_rgba8(&[90; 32 * 16 * 4], 32, 16, &webp_turbo::EncodeOptions::lossless())?;
//! let image = read(&file, DecodeLimits::default())?;
//! println!("{}x{}", image.width(), image.height());
//! let pixels = image.to_rgba8(AlphaOutput::Straight)?;
//! # assert_eq!(pixels, [90; 32 * 16 * 4]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Decoding
//!
//! [`read`] looks at the headers and decodes nothing. The [`Image`] has the size, the
//! kind of compression and the metadata, and borrows the file. What to decode is said
//! with [`DecodeOptions`]: the [`PixelFormat`], a [`Crop`], a stride, and whether the
//! colours are multiplied by alpha.
//!
//! | The file is | Function | Gives |
//! | --- | --- | --- |
//! | in memory | [`decode`] | [`DecodedPixels`] as RGBA, in one call |
//! | | [`Image::to_rgba8`], [`Image::to_pixels`] | pixels in a new buffer |
//! | | [`Image::write_rgba8`] | RGBA pixels in a buffer of the caller, of exactly [`Image::rgba_len`] bytes |
//! | | [`Image::write_pixels`] | pixels in a buffer of the caller, of at least [`OutputSize::len`] bytes |
//! | | [`Image::decode_pixel_rows`] | a few rows of pixels at a time |
//! | | [`Image::decode_planes`], [`Image::decode_rows`] | the YUV planes of a lossy picture, whole or a few rows at a time |
//! | | [`Image::animation`] | the frames of an animation, one by one |
//! | in a [`Read`](std::io::Read) | [`decode_from`], [`write_pixels_from`], [`decode_pixel_rows_from`] | pixels, while the file is read |
//! | | [`read_from`] | an [`OwnedImage`], for frames and metadata |
//! | arriving in pieces | [`IncrementalDecoder`] | the rows that are finished so far |
//!
//! [`Image::memory_estimate`] says from the headers what each method of [`Image`] takes.
//!
//! # Encoding
//!
//! [`EncodeOptions`] has the compression, the threads and the metadata. The settings of
//! the two kinds of compression are in [`Lossy`] and [`Lossless`].
//!
//! | The caller has | Function | Held until the picture is encoded |
//! | --- | --- | --- |
//! | pixels as RGBA | [`encode_rgba8`] | the pixels, or with a `Vec` only until they are converted |
//! | pixels in another [`PixelFormat`], grey ones, or rows with padding | [`encode`] with [`Pixels`] | the same |
//! | rows that come a few at a time | [`RowEncoder`] | 1.5 bytes a pixel for an opaque lossy picture |
//! | YUV 4:2:0 planes | [`encode_planes`] with a [`PlanarImage`] | the planes |
//! | the pictures of an animation | [`AnimationEncoder`] | up to two pictures, and the frames that are encoded |
//!
//! For the same pixels and options, the first three give the same file. The [`mux`] module
//! changes the metadata, the frames and the settings of an animation without encoding
//! anything again.
//!
//! # Threads
//!
//! Every function works on the thread it is called on. Only an encode can use another
//! one, if [`EncodeOptions::with_threads`] or [`AnimationOptions::with_threads`] allows
//! it. The file is the same with any number of threads. The types that hold a picture or lend
//! one are `Send` and `Sync`.
//!
//! # Files that are not trusted
//!
//! A few bytes can declare a picture of any size. [`DecodeLimits`] bounds the pixels, the
//! width and the height, and is held before memory is taken for the picture. The default
//! is [`MAX_PIXELS`], 100 million. There is no limit to the memory unless
//! [`DecodeLimits::with_max_memory`] sets one. [`read`] refuses a picture that is over it
//! whatever it is decoded to. What else a file declares is held to the bytes that it has,
//! and a file that breaks its format gives a [`DecodeError`].
//!
//! # Processors
//!
//! There are vector kernels for x86, AArch64 and WebAssembly, and portable code for
//! everything else, which give the same files and pixels. On x86 and AArch64 they are chosen
//! when the program runs, and [`cpu_level`] names the set. A WebAssembly module has them if
//! it is built with `-C target-feature=+simd128`.

// `unsafe` is allowed in `dsp` alone, which opts back in.
#![deny(unsafe_code)]
#![deny(missing_docs)]

pub use decode::{
    Animation, CodedRows, Compression, Crop, DecodeLimits, DecodeOptions, DecodeOutput,
    DecodedPixels, FrameInfo, Image, IncrementalDecoder, LoopCount, MAX_PIXELS, OutputSize,
    OwnedImage, PixelRows, PlanarPicture, PlaneRows, Progress, Upsampling, decode, decode_from,
    decode_pixel_rows_from, read, read_from, write_pixels_from,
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

/// The types that a caller may keep or move to another thread.
#[cfg(test)]
const _: () = {
    const fn shared<T: Send + Sync + std::fmt::Debug>() {}
    shared::<Image<'_>>();
    shared::<OwnedImage>();
    shared::<Animation<'_>>();
    shared::<IncrementalDecoder>();
    shared::<PixelRows<'_>>();
    shared::<CodedRows<'_>>();
    shared::<DecodedPixels>();
    shared::<PlanarPicture>();
    shared::<DecodeOptions>();
    shared::<DecodeError>();
    shared::<ReadError>();
    shared::<EncodeOptions<'_>>();
    shared::<Pixels<'_>>();
    shared::<PlanarImage<'_>>();
    shared::<RowEncoder<'_>>();
    shared::<AnimationOptions<'_>>();
    shared::<AnimationEncoder>();
    shared::<EncodeError>();
    shared::<mux::Mux<'_>>();
    shared::<mux::MuxFrame<'_>>();
    shared::<mux::MuxError>();
};

/// What the targets in `fuzz/` run.
#[cfg(fuzzing)]
#[doc(hidden)]
#[path = "mux/fuzzing.rs"]
pub mod fuzzing;
