mod decoder;
mod encoder;

pub use encoder::EncoderParams;

pub(crate) use decoder::LosslessDecoder;
pub(crate) use encoder::encode_frame_lossless;

const CODE_LENGTH_CODES: usize = 19;
const CODE_LENGTH_CODE_ORDER: [usize; CODE_LENGTH_CODES] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];
