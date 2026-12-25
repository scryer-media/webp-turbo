//! Writing WebP containers: the extended format's chunks and animation.
//! Ported from libwebp's `src/mux/`.
//!
//! [`Mux`] builds a file from an encoded image or a list of animation frames,
//! with optional metadata, and takes a file apart again. [`AnimEncoder`]
//! chooses what to encode for each picture of an animation and builds the
//! file from the results. [`api`] is what of this is public.

mod anim;
pub mod api;
mod edit;
mod internal;
mod read;

#[cfg(all(test, not(target_family = "wasm")))]
mod anim_tests;
#[cfg(all(test, not(target_family = "wasm")))]
mod api_tests;
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;

pub(crate) use anim::{AnimEncodeError, AnimEncoder, AnimEncoderOptions, encode_still};
pub(crate) use edit::Mux;
pub(crate) use internal::{
    AnimParams, Blend, Dispose, Frame, MAX_CANVAS_SIZE, MAX_DURATION, MuxError, Refusal,
};
