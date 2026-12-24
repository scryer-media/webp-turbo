//! Why a picture was not encoded.

use std::fmt;

use crate::enc;
use crate::pixel::Channel;

/// Why a picture was not encoded.
///
/// `OutOfMemory` and `Internal` are not about the call. `FirstPartitionTooLarge`,
/// `PartitionTooLarge` and `FileTooLarge` depend on the picture and its settings
/// together. The rest is a mistake in the arguments, and found before anything is
/// encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EncodeError {
    /// A side is zero or exceeds [`MAX_DIMENSION`](crate::MAX_DIMENSION), or the
    /// canvas of an animation is larger than the format allows.
    Dimensions {
        /// The width asked for.
        width: u32,
        /// The height asked for.
        height: u32,
    },
    /// The buffer does not hold the pixels its dimensions call for.
    BufferLength {
        /// The bytes that the dimensions, the format and the stride call for.
        expected: usize,
        /// The bytes the buffer holds.
        actual: usize,
    },
    /// Rows that were pushed do not end with a whole row. None of them was taken.
    RowLength {
        /// The bytes in a row.
        expected: usize,
        /// The bytes pushed at once.
        actual: usize,
    },
    /// More rows were pushed than the picture has, and none of them was taken, or it was
    /// finished without all of them.
    RowCount {
        /// The height of the picture.
        expected: u32,
        /// The rows there would have been with those just pushed, or those there were at
        /// the end.
        actual: u64,
    },
    /// The rows are closer together than they are long.
    Stride {
        /// The bytes in a row.
        expected: usize,
        /// The stride given.
        actual: usize,
    },
    /// A plane ends before its last row does.
    PlaneLength {
        /// The plane.
        plane: Channel,
        /// The bytes its size and stride call for, at least.
        expected: usize,
        /// The bytes it holds.
        actual: usize,
    },
    /// A plane's rows are closer together than they are long.
    PlaneStride {
        /// The plane.
        plane: Channel,
        /// The bytes in a row.
        expected: usize,
        /// The stride given.
        actual: usize,
    },
    /// Planes were to be encoded losslessly, which only pixels can be.
    PlanesNeedLossy,
    /// A setting is outside its range.
    Setting(Setting),
    /// A picture of an animation is not of the size of its canvas.
    FrameSize {
        /// The width and height of the canvas.
        expected: (u32, u32),
        /// The width and height of the picture.
        actual: (u32, u32),
    },
    /// The time of a picture is before that of the last one, or 2^24 milliseconds
    /// or more after it.
    Timestamp {
        /// When the last picture is shown, in milliseconds.
        previous_ms: u64,
        /// The time given, in milliseconds.
        timestamp_ms: u64,
    },
    /// An animation was finished without a picture.
    NoFrames,
    /// The first partition of a lossy picture, which has the modes of all its
    /// blocks, is over the 512 KiB the format allows. A higher
    /// [`with_partition_limit`](crate::Lossy::with_partition_limit) or a lower
    /// quality can bring it under.
    FirstPartitionTooLarge,
    /// A partition of a lossy picture is over the 16 MiB the format allows. More
    /// [`with_partitions`](crate::Lossy::with_partitions) or a lower quality can
    /// bring it under.
    PartitionTooLarge,
    /// The file would be over the 4 GiB the format allows.
    FileTooLarge,
    /// An allocation failed, or a thread could not be started.
    OutOfMemory,
    /// The encoder failed in a way that it should not.
    Internal,
}

/// A setting with a range, and the method that sets it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Setting {
    /// [`Lossy::new`](crate::Lossy::new): 0 to 100.
    Quality,
    /// [`Lossless::with_effort`](crate::Lossless::with_effort): 0 to 100.
    Effort,
    /// [`Lossless::with_level`](crate::Lossless::with_level): 0 to 9.
    Level,
    /// [`Lossy::with_method`](crate::Lossy::with_method) and
    /// [`Lossless::with_method`](crate::Lossless::with_method): 0 to 6.
    Method,
    /// [`Target::Psnr`](crate::Target::Psnr): a finite number above 0.
    TargetPsnr,
    /// [`Lossy::with_passes`](crate::Lossy::with_passes): 1 to 10.
    Passes,
    /// [`Lossy::with_quality_range`](crate::Lossy::with_quality_range): both 0 to
    /// 100, and the first no higher than the second.
    QualityRange,
    /// [`Lossy::with_segments`](crate::Lossy::with_segments): 1 to 4.
    Segments,
    /// [`Lossy::with_noise_shaping`](crate::Lossy::with_noise_shaping): 0 to 100.
    NoiseShaping,
    /// [`LoopFilter::new`](crate::LoopFilter::new): 0 to 100.
    FilterStrength,
    /// [`LoopFilter::with_sharpness`](crate::LoopFilter::with_sharpness): 0 to 7.
    FilterSharpness,
    /// [`Lossy::with_alpha_quality`](crate::Lossy::with_alpha_quality): 0 to 100.
    AlphaQuality,
    /// [`Lossy::with_partitions`](crate::Lossy::with_partitions): 1, 2, 4 or 8.
    Partitions,
    /// [`Lossy::with_partition_limit`](crate::Lossy::with_partition_limit): 0 to
    /// 100.
    PartitionLimit,
    /// [`Lossless::with_near_lossless`](crate::Lossless::with_near_lossless): 0 to
    /// 100.
    NearLossless,
}

impl fmt::Display for Setting {
    /// The setting and its range.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Quality => "the quality must be 0 to 100",
            Self::Effort => "the lossless effort must be 0 to 100",
            Self::Level => "the lossless level must be 0 to 9",
            Self::Method => "the method must be 0 to 6",
            Self::TargetPsnr => "the target PSNR must be a number above 0",
            Self::Passes => "the passes must be 1 to 10",
            Self::QualityRange => "the quality range must be within 0 to 100 and in order",
            Self::Segments => "the segments must be 1 to 4",
            Self::NoiseShaping => "the noise shaping must be 0 to 100",
            Self::FilterStrength => "the filter strength must be 0 to 100",
            Self::FilterSharpness => "the filter sharpness must be 0 to 7",
            Self::AlphaQuality => "the alpha quality must be 0 to 100",
            Self::Partitions => "the partitions must be 1, 2, 4 or 8",
            Self::PartitionLimit => "the partition limit must be 0 to 100",
            Self::NearLossless => "the near-lossless level must be 0 to 100",
        })
    }
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dimensions { width, height } => {
                write!(f, "WebP cannot hold a picture of {width}x{height} pixels")
            }
            Self::BufferLength { expected, actual } => {
                write!(f, "pixel buffer has {actual} bytes instead of {expected}")
            }
            Self::RowLength { expected, actual } => write!(
                f,
                "{actual} bytes are not a whole number of rows of {expected} bytes"
            ),
            Self::RowCount { expected, actual } => {
                write!(f, "{actual} rows for a picture that has {expected}")
            }
            Self::Stride { expected, actual } => {
                write!(f, "rows of {expected} bytes are {actual} bytes apart")
            }
            Self::PlaneLength {
                plane,
                expected,
                actual,
            } => write!(f, "{plane} plane needs {expected} bytes but has {actual}"),
            Self::PlaneStride {
                plane,
                expected,
                actual,
            } => write!(
                f,
                "rows of {expected} bytes of the {plane} plane are {actual} bytes apart"
            ),
            Self::PlanesNeedLossy => f.write_str("planes can only be encoded lossily"),
            Self::Setting(setting) => setting.fmt(f),
            Self::FrameSize { expected, actual } => write!(
                f,
                "picture of {}x{} pixels for a canvas of {}x{}",
                actual.0, actual.1, expected.0, expected.1
            ),
            Self::Timestamp {
                previous_ms,
                timestamp_ms,
            } => write!(
                f,
                "a picture at {timestamp_ms} ms cannot follow one at {previous_ms} ms"
            ),
            Self::NoFrames => f.write_str("the animation has no pictures"),
            Self::FirstPartitionTooLarge => {
                f.write_str("the first partition of the lossy data is over 512 KiB")
            }
            Self::PartitionTooLarge => f.write_str("a partition of the lossy data is over 16 MiB"),
            Self::FileTooLarge => f.write_str("the file would be over 4 GiB"),
            Self::OutOfMemory => f.write_str("out of memory while encoding WebP"),
            Self::Internal => f.write_str("the WebP encoder failed"),
        }
    }
}

impl std::error::Error for EncodeError {}

impl From<enc::EncodeError> for EncodeError {
    fn from(error: enc::EncodeError) -> Self {
        match error {
            enc::EncodeError::OutOfMemory => Self::OutOfMemory,
            enc::EncodeError::Partition0Overflow => Self::FirstPartitionTooLarge,
            enc::EncodeError::PartitionOverflow => Self::PartitionTooLarge,
            enc::EncodeError::FileTooBig => Self::FileTooLarge,
            // Both are checked before the encoder starts.
            enc::EncodeError::InvalidConfiguration | enc::EncodeError::BadDimension => {
                Self::Internal
            }
        }
    }
}
