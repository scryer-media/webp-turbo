//! Why an encode stopped.

use super::InvalidConfig;
use crate::encoder::EncodingError;

/// Why an encode stopped. The variants are libwebp's `WebPEncodingError`
/// codes, less the ones a Rust caller cannot cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum EncodeError {
    /// `VP8_ENC_ERROR_OUT_OF_MEMORY`: an allocation was refused.
    OutOfMemory,
    /// `VP8_ENC_ERROR_INVALID_CONFIGURATION`: the configuration is not valid,
    /// or asks for something this build cannot do.
    InvalidConfiguration,
    /// `VP8_ENC_ERROR_BAD_DIMENSION`: a side is zero or over 16383 pixels.
    BadDimension,
    /// `VP8_ENC_ERROR_PARTITION0_OVERFLOW`: the first partition is over 512 KiB.
    Partition0Overflow,
    /// `VP8_ENC_ERROR_PARTITION_OVERFLOW`: a token partition is over 16 MiB.
    PartitionOverflow,
    /// `VP8_ENC_ERROR_FILE_TOO_BIG`: the file would be over 4 GiB.
    FileTooBig,
}

impl From<InvalidConfig> for EncodeError {
    fn from(_: InvalidConfig) -> Self {
        EncodeError::InvalidConfiguration
    }
}

impl From<EncodeError> for EncodingError {
    fn from(error: EncodeError) -> Self {
        match error {
            EncodeError::OutOfMemory => EncodingError::OutOfMemory,
            // The public API checks the settings first, to name the one that
            // is out of range, so this is one that cannot be carried out.
            EncodeError::InvalidConfiguration => EncodingError::Unsupported,
            EncodeError::BadDimension => EncodingError::InvalidDimensions,
            EncodeError::Partition0Overflow => EncodingError::Partition0Overflow,
            EncodeError::PartitionOverflow => EncodingError::PartitionOverflow,
            EncodeError::FileTooBig => EncodingError::FileTooBig,
        }
    }
}
