//! Why a picture was not decoded.

use std::fmt;

use crate::decode::{Crop, DecodeLimits};

/// A four-character code: the kind of a chunk.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FourCc(pub [u8; 4]);

impl fmt::Display for FourCc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0.escape_ascii())
    }
}

impl fmt::Debug for FourCc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "\"{self}\"")
    }
}

/// Why a file was not decoded.
///
/// `TooLarge` and `TooMuchMemory` are the caller's [limits](DecodeLimits).
/// `NotWebP`, `Truncated`, `Malformed` and `Unsupported` are about the file, and
/// the rest about the call.
///
/// The rule that a malformed file breaks is the
/// [`source`](std::error::Error::source) of the error, and not in its message, as is
/// what is unsupported.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DecodeError {
    /// The bytes do not begin with the header of a WebP file.
    NotWebP,
    /// The file ends early. With the rest of it, it might decode.
    Truncated {
        /// The chunk that ends too early; `None` if it is between two of them.
        within: Option<FourCc>,
    },
    /// The file breaks a rule of its format.
    Malformed(Malformed),
    /// The file, or what was asked of it, is outside what this crate does.
    Unsupported(Unsupported),
    /// The picture is larger than the caller allows. Nothing was decoded.
    TooLarge {
        /// The declared width.
        width: u32,
        /// The declared height.
        height: u32,
        /// What the caller allows.
        limits: DecodeLimits,
    },
    /// Decoding takes more memory than the caller allows. [`read`](crate::read()) gives
    /// this when it is so for every [`DecodeOutput`](crate::DecodeOutput).
    TooMuchMemory {
        /// The bytes it takes, as far as that was known when it was refused. It can
        /// take more: lossless data is refused at the first allocation that goes over
        /// the limit. [`Image::memory_estimate`](crate::Image::memory_estimate) says
        /// what it takes in all.
        estimate: u64,
        /// What the caller allows.
        limits: DecodeLimits,
    },
    /// An allocation failed.
    OutOfMemory,
    /// The output buffer is too short, or has another length than
    /// [`Image::write_rgba8`](crate::Image::write_rgba8) takes.
    BufferLength {
        /// The bytes the output needs.
        expected: usize,
        /// The bytes the buffer holds.
        actual: usize,
    },
    /// The rows are closer together than they are long.
    Stride {
        /// The bytes in a row.
        expected: usize,
        /// The stride given.
        actual: usize,
    },
    /// The part to decode is empty, or not inside the picture.
    Crop {
        /// The part asked for.
        crop: Crop,
        /// The width of the picture.
        width: u32,
        /// The height of the picture.
        height: u32,
    },
    /// An incremental decoder was given data by both of its methods, or less of the
    /// file than before.
    InputMode,
}

/// The rule that a malformed file breaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Malformed {
    /// The size in the header of the file is not one that a file can have.
    FileSize,
    /// The size of a chunk is not one that its kind can have, or goes past the
    /// end of what it is in.
    ChunkSize(FourCc),
    /// A chunk that has to be there is missing.
    MissingChunk(FourCc),
    /// There is no image in the file, or in a frame.
    MissingImage,
    /// A chunk is where it cannot be.
    MisplacedChunk(FourCc),
    /// A chunk that can be there once is there again.
    DuplicateChunk(FourCc),
    /// A chunk, or the alpha in it, is not announced by a VP8X chunk, as it has to be.
    UndeclaredChunk(FourCc),
    /// The canvas has more pixels than the format allows.
    CanvasSize,
    /// A frame goes over the edge of the canvas.
    FrameOutsideCanvas,
    /// The image is not of the size that the file declares.
    ImageSize,
    /// The width or height is zero.
    ZeroSize,
    /// The alpha channel has an unknown coding, or is too short.
    Alpha,
    /// Lossy data is not valid.
    Vp8(Vp8Error),
    /// Lossless data, which alpha can be too, is not valid.
    Lossless(LosslessError),
}

/// What is wrong with lossy data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Vp8Error {
    /// It does not have the signature of a key frame.
    Signature,
    /// VP8 has no such profile.
    Profile,
    /// VP8 has no such colour space.
    ColorSpace,
    /// It is shorter than its header says.
    TooShort,
    /// The header ends early.
    Header,
    /// The data of the macroblocks ends early.
    Data,
}

/// What is wrong with lossless data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LosslessError {
    /// It does not begin with the signature.
    Signature,
    /// The format has no such version.
    Version,
    /// The size of the colour cache is not one it can have.
    ColorCache,
    /// A Huffman code is not complete, or has too many symbols.
    HuffmanCode,
    /// A transform is there twice.
    Transform,
    /// It ends early, or refers to what is not there.
    Data,
}

/// What this crate does not do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Unsupported {
    /// Lossy data that is not a key frame.
    InterFrame,
    /// Lossy data that says it is not to be shown.
    HiddenFrame,
    /// Decoding an animation while it arrives.
    IncrementalAnimation,
    /// Decoding a part of an animation.
    CropOfAnimation,
    /// Rows of an animation that are further apart than they are long.
    StrideOfAnimation,
    /// Decoding an animation to pixels whose first byte is alpha.
    AlphaFirstAnimation,
    /// The frames of a file that is not an animation.
    NotAnimated,
    /// The planes of a lossless picture, which has none.
    PlanesOfLossless,
    /// The planes of an animation.
    PlanesOfAnimation,
}

impl From<Malformed> for DecodeError {
    fn from(error: Malformed) -> Self {
        Self::Malformed(error)
    }
}

impl From<Vp8Error> for DecodeError {
    fn from(error: Vp8Error) -> Self {
        Self::Malformed(Malformed::Vp8(error))
    }
}

impl From<LosslessError> for DecodeError {
    fn from(error: LosslessError) -> Self {
        Self::Malformed(Malformed::Lossless(error))
    }
}

impl From<Unsupported> for DecodeError {
    fn from(error: Unsupported) -> Self {
        Self::Unsupported(error)
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotWebP => f.write_str("not a WebP file"),
            Self::Truncated { within: None } => f.write_str("WebP file is cut short"),
            Self::Truncated { within: Some(kind) } => {
                write!(f, "WebP chunk '{kind}' is cut short")
            }
            Self::Malformed(_) => f.write_str("malformed WebP file"),
            Self::Unsupported(_) => f.write_str("not supported for this WebP file"),
            Self::TooLarge {
                width,
                height,
                limits,
            } => {
                let pixels = limits.max_pixels();
                write!(
                    f,
                    "WebP picture of {width}x{height} exceeds the limit of {pixels} pixels"
                )?;
                let sides = [
                    ("width", limits.max_width()),
                    ("height", limits.max_height()),
                ];
                for (side, most) in sides {
                    if most != u32::MAX {
                        write!(f, ", {side} {most}")?;
                    }
                }
                Ok(())
            }
            Self::TooMuchMemory { estimate, limits } => {
                let most = limits.max_memory();
                write!(
                    f,
                    "decoding the WebP picture takes {estimate} bytes or more, over the limit of {most}"
                )
            }
            Self::OutOfMemory => f.write_str("out of memory while decoding WebP"),
            Self::BufferLength { expected, actual } => write!(
                f,
                "WebP output buffer holds {actual} bytes, the picture needs {expected}"
            ),
            Self::Stride { expected, actual } => {
                write!(f, "stride of {actual} bytes for rows of {expected}")
            }
            Self::Crop {
                crop,
                width,
                height,
            } => write!(
                f,
                "crop of {}x{} at {},{} is empty or not inside the WebP picture of {width}x{height}",
                crop.width, crop.height, crop.left, crop.top
            ),
            Self::InputMode => f.write_str(
                "an incremental decoder takes its data by push alone, or as a file that grows",
            ),
        }
    }
}

impl std::error::Error for DecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Malformed(error) => Some(error),
            Self::Unsupported(error) => Some(error),
            _ => None,
        }
    }
}

impl std::error::Error for Malformed {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vp8(error) => Some(error),
            Self::Lossless(error) => Some(error),
            _ => None,
        }
    }
}

impl std::error::Error for Vp8Error {}

/// Why a file was not read or decoded from a reader, by [`decode_from`](crate::decode_from),
/// [`read_from`](crate::read_from) and the other functions that take one.
///
/// Nothing will be added: either the reader failed or the decoder did.
#[derive(Debug)]
pub enum ReadError {
    /// The error that the reader gave.
    Io(std::io::Error),
    /// What is wrong with the file, or with the limits or options for it.
    Decode(DecodeError),
}

impl From<std::io::Error> for ReadError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<DecodeError> for ReadError {
    fn from(error: DecodeError) -> Self {
        Self::Decode(error)
    }
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Io(_) => "the WebP file cannot be read",
            Self::Decode(_) => "the WebP file cannot be decoded",
        })
    }
}

impl std::error::Error for ReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(match self {
            Self::Io(error) => error,
            Self::Decode(error) => error,
        })
    }
}

impl std::error::Error for LosslessError {}
impl std::error::Error for Unsupported {}

impl fmt::Display for Malformed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FileSize => f.write_str("the file size is not valid"),
            Self::ChunkSize(kind) => write!(f, "the size of a '{kind}' chunk is not valid"),
            Self::MissingChunk(kind) => write!(f, "no '{kind}' chunk"),
            Self::MissingImage => f.write_str("no image"),
            Self::MisplacedChunk(kind) => write!(f, "a '{kind}' chunk is out of place"),
            Self::DuplicateChunk(kind) => write!(f, "more than one '{kind}' chunk"),
            Self::UndeclaredChunk(kind) => write!(f, "a '{kind}' chunk is not declared"),
            Self::CanvasSize => f.write_str("the canvas has too many pixels"),
            Self::FrameOutsideCanvas => f.write_str("a frame is not inside the canvas"),
            Self::ImageSize => f.write_str("an image is not of the size declared"),
            Self::ZeroSize => f.write_str("the width or height is zero"),
            Self::Alpha => f.write_str("the alpha channel is not valid"),
            Self::Vp8(_) => f.write_str("the lossy data is not valid"),
            Self::Lossless(_) => f.write_str("the lossless data is not valid"),
        }
    }
}

impl fmt::Display for Vp8Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Signature => "no signature",
            Self::Profile => "unknown profile",
            Self::ColorSpace => "unknown colour space",
            Self::TooShort => "shorter than its header says",
            Self::Header => "the header ends early",
            Self::Data => "the macroblocks end early",
        })
    }
}

impl fmt::Display for LosslessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Signature => "no signature",
            Self::Version => "unknown version",
            Self::ColorCache => "the size of the colour cache is not valid",
            Self::HuffmanCode => "a Huffman code is not valid",
            Self::Transform => "a transform is there twice",
            Self::Data => "the pixels are not valid",
        })
    }
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InterFrame => "lossy data that is not a key frame",
            Self::HiddenFrame => "lossy data that is not to be shown",
            Self::IncrementalAnimation => "incremental decoding of an animation",
            Self::CropOfAnimation => "a part of an animation",
            Self::StrideOfAnimation => "padding between the rows of an animation",
            Self::AlphaFirstAnimation => "an animation with alpha before the colours",
            Self::NotAnimated => "the frames of a still image",
            Self::PlanesOfLossless => "the planes of a lossless image",
            Self::PlanesOfAnimation => "the planes of an animation",
        })
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;

    /// The messages of an error and of what is behind it.
    fn chain(error: &DecodeError) -> String {
        let first: &(dyn Error + 'static) = error;
        let errors = std::iter::successors(Some(first), |&error| error.source());
        errors
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(": ")
    }

    #[test]
    fn messages_have_the_numbers() {
        let limits = DecodeLimits::new(100).with_max_width(20);
        let cases = [
            (
                DecodeError::Truncated {
                    within: Some(FourCc(*b"VP8 ")),
                },
                "WebP chunk 'VP8 ' is cut short",
            ),
            (
                LosslessError::Version.into(),
                "malformed WebP file: the lossless data is not valid: unknown version",
            ),
            (
                Malformed::MissingChunk(FourCc(*b"\0ab\n")).into(),
                "malformed WebP file: no '\\x00ab\\n' chunk",
            ),
            (
                DecodeError::TooLarge {
                    width: 30,
                    height: 40,
                    limits,
                },
                "WebP picture of 30x40 exceeds the limit of 100 pixels, width 20",
            ),
            (
                Unsupported::NotAnimated.into(),
                "not supported for this WebP file: the frames of a still image",
            ),
            (
                DecodeError::Crop {
                    crop: Crop::new(1, 2, 3, 4),
                    width: 3,
                    height: 9,
                },
                "crop of 3x4 at 1,2 is empty or not inside the WebP picture of 3x9",
            ),
        ];
        for (error, message) in cases {
            assert_eq!(chain(&error), message);
        }
    }
}
