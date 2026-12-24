//! The encoder ported from libwebp: its configuration, the picture it reads,
//! and the lossy, lossless and alpha coders.

// The port lands in pieces and is wired into the public API when complete.
#![allow(dead_code, unused_imports)]

pub(crate) mod alpha;
mod config;
mod encode;
mod error;
mod pic;
pub(crate) mod picture;
#[cfg(test)]
pub(crate) mod test_util;
pub(crate) mod vp8;
pub(crate) mod vp8l;

pub(crate) use config::{
    AlphaFiltering, Config, ConfigField, FilterType, ImageHint, InvalidConfig, Preset,
};
pub(crate) use encode::{encode, encode_owned};
pub(crate) use error::EncodeError;
pub(crate) use pic::Picture;
