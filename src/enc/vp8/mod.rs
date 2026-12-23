//! The lossy (VP8) encoder, ported from libwebp's `src/enc/`.
//!
//! The entry point this module provides is
//! `pub(crate) fn encode(config: &Config, picture: &Picture) -> Result<Vec<u8>, EncodeError>`:
//! the equivalent of `VP8EncodeImage` plus the container that
//! `syntax_enc.c` writes. It takes a YUV 4:2:0 picture and returns the
//! complete WebP file, with the `ALPH` chunk from
//! [`alpha::encode_alpha`](super::alpha::encode_alpha) when the picture has an
//! alpha plane.

mod bit_writer;
mod cost;
mod iterator;
mod tables;
mod token;
mod tree;
mod types;
