//! Writing WebP containers: the extended format's chunks and animation.
//! Ported from libwebp's `src/mux/`.
//!
//! [`Mux`] builds a file from an encoded image or a list of animation frames,
//! with optional metadata, and takes a file apart again. [`AnimEncoder`]
//! chooses what to encode for each picture of an animation and builds the
//! file from the results.

// Nothing in the public API reaches the container writer yet.
#![allow(dead_code, unused_imports)]

mod anim;
mod edit;
mod internal;
mod read;

#[cfg(test)]
mod anim_tests;
#[cfg(test)]
mod tests;

pub(crate) use anim::{AnimEncodeError, AnimEncoder, AnimEncoderOptions};
pub(crate) use edit::Mux;
pub(crate) use internal::{AnimParams, Blend, Dispose, Features, Frame, MuxError};
