//! The encoder ported from libwebp: its configuration, the picture it reads,
//! and the lossy, lossless and alpha coders.

pub(crate) mod alpha;
mod config;
mod encode;
mod error;
mod pic;
// Not every operation on a picture is reached from the public API.
#[allow(dead_code, unused_imports)]
pub(crate) mod picture;
#[cfg(test)]
pub(crate) mod test_util;
// A few of its helpers are used by the tests alone.
#[allow(dead_code)]
pub(crate) mod vp8;
pub(crate) mod vp8l;

pub use config::{
    AlphaFiltering, Config, ConfigField, FilterType, ImageHint, InvalidConfig, Preset,
};
pub(crate) use encode::{encode, encode_owned};
pub(crate) use error::EncodeError;
pub(crate) use pic::Picture;
