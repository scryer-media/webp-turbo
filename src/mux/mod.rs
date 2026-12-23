//! Writing WebP containers: the extended format's chunks and animation.
//! Ported from libwebp's `src/mux/`.
//!
//! [`Mux`] builds a file from an encoded image or a list of animation frames,
//! with optional metadata, and takes a file apart again.

// Nothing in the public API reaches the container writer yet.
#![allow(dead_code, unused_imports)]

mod edit;
mod internal;
mod read;

#[cfg(test)]
mod tests;

pub(crate) use edit::Mux;
pub(crate) use internal::{AnimParams, Blend, Dispose, Features, Frame, MuxError};
