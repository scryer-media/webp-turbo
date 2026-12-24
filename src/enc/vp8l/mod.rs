//! The lossless (VP8L) encoder, ported from libwebp's `src/enc/`.
//!
//! Besides [`encode_stream`], this module provides
//! `pub(crate) fn encode(config: &Config, picture: &Picture) -> Result<Vec<u8>, EncodeError>`:
//! the equivalent of `VP8LEncodeImage`. It takes an ARGB picture and returns
//! the complete WebP file.

use super::{Config, EncodeError, Picture};

/// The equivalent of libwebp's `VP8LEncodeStream`: the transforms and the
/// entropy-coded image of an ARGB picture, with no RIFF container, no VP8L
/// signature and no image-size header. The alpha plane of a lossy image is
/// stored as one of these.
///
/// The bits are appended to `out`, which is byte-aligned on entry and on
/// return.
pub(crate) fn encode_stream(
    config: &Config,
    picture: &Picture,
    out: &mut Vec<u8>,
) -> Result<(), EncodeError> {
    // Placeholder until the lossless encoder lands: nothing is written.
    let _ = (config, picture, out);
    Err(EncodeError::InvalidConfiguration)
}

/// The equivalent of libwebp's `VP8LEncodeImage`: the complete WebP file of
/// an ARGB picture.
pub(crate) fn encode(config: &Config, picture: &Picture) -> Result<Vec<u8>, EncodeError> {
    // Placeholder until the lossless encoder lands.
    let _ = (config, picture);
    Err(EncodeError::InvalidConfiguration)
}
