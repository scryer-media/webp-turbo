//! The lossless encoder: libwebp's `src/enc/vp8l_enc.c`.

use super::{Config, EncodeError, Picture};

mod backward_refs;
mod backward_refs_cost;
mod bit_writer;
mod color_cache;
mod histogram;
mod huffman_encode;
mod palette;

/// A vector of copies of a value, or the error for a refused allocation.
fn try_vec<T: Clone>(len: usize, value: T) -> Result<Vec<T>, EncodeError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| EncodeError::OutOfMemory)?;
    vec.resize(len, value);
    Ok(vec)
}

/// The rows of a picture.
fn rows(pic: &Picture) -> impl Iterator<Item = &[u32]> {
    pic.argb
        .chunks(pic.argb_stride)
        .take(pic.height)
        .map(|row| &row[..pic.width])
}

/// `VP8LEncodeStream`: codes the picture's ARGB samples as a VP8L stream
/// without its header, appended to `out`.
pub(crate) fn encode_stream(
    _config: &Config,
    _picture: &Picture,
    _out: &mut Vec<u8>,
) -> Result<(), EncodeError> {
    Err(EncodeError::InvalidConfiguration)
}
