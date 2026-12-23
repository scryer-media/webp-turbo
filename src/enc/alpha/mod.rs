//! Encoding the alpha plane of a lossy image, ported from libwebp's
//! `src/enc/alpha_enc.c` and the level quantisation in `src/utils/`.

use super::{Config, EncodeError, Picture};

/// The equivalent of libwebp's `VP8EncStartAlpha` to `VP8EncFinishAlpha`:
/// returns the payload of the `ALPH` chunk for the picture's alpha plane,
/// honouring `alpha_compression`, `alpha_filtering` and `alpha_quality`.
/// The picture must have an alpha plane.
pub(crate) fn encode_alpha(config: &Config, picture: &Picture) -> Result<Vec<u8>, EncodeError> {
    // Placeholder until the alpha encoder lands: nothing is produced.
    let _ = (config, picture);
    Err(EncodeError::InvalidConfiguration)
}
