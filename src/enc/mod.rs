//! The encoder ported from libwebp: its configuration, the picture it reads,
//! and the lossy, lossless and alpha coders.

pub(crate) mod alpha;
mod config;
mod encode;
mod error;
mod pic;
// Cropping, rescaling, blending, distortion and some pixel layouts are not
// reached from the public API.
#[allow(dead_code, unused_imports)]
pub(crate) mod picture;
#[cfg(all(test, not(target_family = "wasm")))]
pub(crate) mod test_util;
pub(crate) mod vp8;
pub(crate) mod vp8l;

pub use config::{AlphaFilter, Preset};
pub(crate) use config::{Config, ConfigField, FilterType, InvalidConfig};
pub(crate) use encode::{encode, encode_owned};
pub(crate) use error::EncodeError;
pub(crate) use pic::Picture;
