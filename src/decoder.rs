use byteorder_lite::{LittleEndian, ReadBytesExt};
use quick_error::quick_error;

use std::io::{self, BufRead, Read, Seek};
use std::num::NonZeroU16;
use std::ops::Range;

use crate::Rgba;
use crate::decode::{Crop, DecodeLimits};
use crate::dsp::dec::yuv::{PixelFormat, PixelLayout};
use crate::dsp::picture::alpha;
use crate::error::{DecodeError, FourCc, LosslessError, Malformed, Vp8Error};
use crate::extended::{self, WebPExtendedInfo, decode_alpha_chunk};

use super::lossless::LosslessDecoder;
use super::lossy::{decode_pixels, decode_pixels_into};
use format::{Output, Window};
use memory::{Budget, copied, set_len, zeros};

pub use format::OutputFormat;
pub use incremental::{IncrementalDecoder, IncrementalStatus};

pub(crate) mod format;
mod incremental;
pub(crate) mod memory;

quick_error! {
    /// Errors that can occur when attempting to decode a WebP image
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum DecodingError {
        /// An IO error occurred while reading the file
        IoError(err: io::Error) {
            from()
            display("IO Error: {}", err)
            source(err)
        }

        /// RIFF's "RIFF" signature not found or invalid
        RiffSignatureInvalid(err: [u8; 4]) {
            display("Invalid RIFF signature: {err:x?}")
        }

        /// WebP's "WEBP" signature not found or invalid
        WebpSignatureInvalid(err: [u8; 4]) {
            display("Invalid WebP signature: {err:x?}")
        }

        /// An expected chunk was missing
        ChunkMissing {
            display("An expected chunk was missing")
        }

        /// Chunk Header was incorrect or invalid in its usage
        ChunkHeaderInvalid(err: [u8; 4]) {
            display("Invalid Chunk header: {err:x?}")
        }

        #[allow(deprecated)]
        #[deprecated]
        /// Some bits were invalid
        ReservedBitSet {
            display("Reserved bits set")
        }

        /// The ALPH chunk preprocessing info flag was invalid
        InvalidAlphaPreprocessing {
            display("Alpha chunk preprocessing flag invalid")
        }

        /// Invalid compression method
        InvalidCompressionMethod {
            display("Invalid compression method")
        }

        /// Alpha chunk doesn't match the frame's size
        AlphaChunkSizeMismatch {
            display("Alpha chunk size mismatch")
        }

        /// Image is too large, either for the platform's pointer size or generally
        ImageTooLarge {
            display("Image too large")
        }

        /// Frame would go out of the canvas
        FrameOutsideImage {
            display("Frame outside image")
        }

        /// Signature of 0x2f not found
        LosslessSignatureInvalid(err: u8) {
            display("Invalid lossless signature: {err:x?}")
        }

        /// Version Number was not zero
        VersionNumberInvalid(err: u8) {
            display("Invalid lossless version number: {err}")
        }

        /// Invalid color cache bits
        InvalidColorCacheBits(err: u8) {
            display("Invalid color cache bits: {err}")
        }

        /// An invalid Huffman code was encountered
        HuffmanError {
            display("Invalid Huffman code")
        }

        /// The bitstream was somehow corrupt
        BitStreamError {
            display("Corrupt bitstream")
        }

        /// The transforms specified were invalid
        TransformError {
            display("Invalid transform")
        }

        /// VP8's `[0x9D, 0x01, 0x2A]` magic not found or invalid
        Vp8MagicInvalid(err: [u8; 3]) {
            display("Invalid VP8 magic: {err:x?}")
        }

        /// VP8 Decoder initialisation wasn't provided with enough data
        NotEnoughInitData {
            display("Not enough VP8 init data")
        }

        /// At time of writing, only the YUV colour-space encoded as `0` is specified
        ColorSpaceInvalid(err: u8) {
            display("Invalid VP8 color space: {err}")
        }

        /// LUMA prediction mode was not recognised
        LumaPredictionModeInvalid(err: i8) {
            display("Invalid VP8 luma prediction mode: {err}")
        }

        /// Intra-prediction mode was not recognised
        IntraPredictionModeInvalid(err: i8) {
            display("Invalid VP8 intra prediction mode: {err}")
        }

        /// Chroma prediction mode was not recognised
        ChromaPredictionModeInvalid(err: i8) {
            display("Invalid VP8 chroma prediction mode: {err}")
        }

        /// Inconsistent image sizes
        InconsistentImageSizes {
            display("Inconsistent image sizes")
        }

        /// The file may be valid, but this crate doesn't support decoding it.
        UnsupportedFeature(err: String) {
            display("Unsupported feature: {err}")
        }

        /// Invalid function call or parameter
        InvalidParameter(err: String) {
            display("Invalid parameter: {err}")
        }

        /// Memory limit exceeded
        MemoryLimitExceeded {
            display("Memory limit exceeded")
        }

        /// Invalid chunk size
        InvalidChunkSize {
            display("Invalid chunk size")
        }

        /// No more frames in image
        NoMoreFrames {
            display("No more frames")
        }
    }
}

impl From<DecodeError> for DecodingError {
    fn from(error: DecodeError) -> Self {
        let error = match error {
            DecodeError::Malformed(error) => error,
            DecodeError::TooMuchMemory { .. } | DecodeError::OutOfMemory => {
                return Self::MemoryLimitExceeded;
            }
            DecodeError::TooLarge { .. } | DecodeError::BufferLength { .. } => {
                return Self::ImageTooLarge;
            }
            DecodeError::Truncated { .. } => {
                return Self::IoError(io::ErrorKind::UnexpectedEof.into());
            }
            DecodeError::Unsupported(what) => return Self::UnsupportedFeature(what.to_string()),
            _ => return Self::InvalidParameter(error.to_string()),
        };
        match error {
            Malformed::FileSize | Malformed::ChunkSize(_) => Self::InvalidChunkSize,
            Malformed::MissingChunk(_) | Malformed::MissingImage => Self::ChunkMissing,
            Malformed::MisplacedChunk(FourCc(kind)) => Self::ChunkHeaderInvalid(kind),
            Malformed::CanvasSize => Self::ImageTooLarge,
            Malformed::FrameOutsideCanvas => Self::FrameOutsideImage,
            Malformed::ImageSize | Malformed::ZeroSize => Self::InconsistentImageSizes,
            Malformed::Alpha => Self::InvalidCompressionMethod,
            Malformed::Vp8(Vp8Error::Signature) => Self::Vp8MagicInvalid([0; 3]),
            Malformed::Vp8(Vp8Error::ColorSpace) => Self::ColorSpaceInvalid(1),
            Malformed::Vp8(Vp8Error::TooShort) => {
                Self::IoError(io::ErrorKind::UnexpectedEof.into())
            }
            Malformed::Vp8(_) | Malformed::Lossless(LosslessError::Data) => Self::BitStreamError,
            Malformed::Lossless(LosslessError::Signature) => Self::LosslessSignatureInvalid(0),
            Malformed::Lossless(LosslessError::Version) => Self::VersionNumberInvalid(1),
            Malformed::Lossless(LosslessError::ColorCache) => Self::InvalidColorCacheBits(0),
            Malformed::Lossless(LosslessError::HuffmanCode) => Self::HuffmanError,
            Malformed::Lossless(LosslessError::Transform) => Self::TransformError,
        }
    }
}

/// All possible RIFF chunks in a WebP image file
#[allow(clippy::upper_case_acronyms)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WebPRiffChunk {
    RIFF,
    WEBP,
    VP8,
    VP8L,
    VP8X,
    ANIM,
    ANMF,
    ALPH,
    ICCP,
    EXIF,
    XMP,
    Unknown([u8; 4]),
}

impl WebPRiffChunk {
    pub(crate) const fn from_fourcc(chunk_fourcc: [u8; 4]) -> Self {
        match &chunk_fourcc {
            b"RIFF" => Self::RIFF,
            b"WEBP" => Self::WEBP,
            b"VP8 " => Self::VP8,
            b"VP8L" => Self::VP8L,
            b"VP8X" => Self::VP8X,
            b"ANIM" => Self::ANIM,
            b"ANMF" => Self::ANMF,
            b"ALPH" => Self::ALPH,
            b"ICCP" => Self::ICCP,
            b"EXIF" => Self::EXIF,
            b"XMP " => Self::XMP,
            _ => Self::Unknown(chunk_fourcc),
        }
    }

    pub(crate) const fn to_fourcc(self) -> [u8; 4] {
        match self {
            Self::RIFF => *b"RIFF",
            Self::WEBP => *b"WEBP",
            Self::VP8 => *b"VP8 ",
            Self::VP8L => *b"VP8L",
            Self::VP8X => *b"VP8X",
            Self::ANIM => *b"ANIM",
            Self::ANMF => *b"ANMF",
            Self::ALPH => *b"ALPH",
            Self::ICCP => *b"ICCP",
            Self::EXIF => *b"EXIF",
            Self::XMP => *b"XMP ",
            Self::Unknown(fourcc) => fourcc,
        }
    }

    pub(crate) const fn is_unknown(self) -> bool {
        matches!(self, Self::Unknown(_))
    }
}

/// Where the first chunk of each known kind is in the file. A list, because
/// there are few kinds and most files have only one or two.
#[derive(Default)]
struct ChunkRanges(Vec<(WebPRiffChunk, Range<u64>)>);

impl ChunkRanges {
    /// Notes a chunk, unless it is of an unknown kind or there was one of its
    /// kind before.
    fn insert_first(&mut self, chunk: WebPRiffChunk, range: Range<u64>) {
        if !chunk.is_unknown() && !self.contains(chunk) {
            self.0.push((chunk, range));
        }
    }

    fn get(&self, chunk: WebPRiffChunk) -> Option<Range<u64>> {
        let entry = self.0.iter().find(|(kind, _)| *kind == chunk);
        entry.map(|(_, range)| range.clone())
    }

    fn contains(&self, chunk: WebPRiffChunk) -> bool {
        self.get(chunk).is_some()
    }
}

// enum WebPImage {
//     Lossy(VP8Frame),
//     Lossless(LosslessFrame),
//     Extended(ExtendedImage),
// }

enum ImageKind {
    Lossy,
    Lossless,
    Extended(WebPExtendedInfo),
}

/// Whether the canvas has to be there after a frame.
#[derive(Clone, Copy, PartialEq)]
enum Canvas {
    Drop,
    /// If the next frame shows anything of it.
    KeepIfNeeded,
    Keep,
}

/// What the caller can set between two frames.
#[derive(Clone, Copy)]
struct FrameSettings {
    /// The color of the empty canvas, as RGBA.
    canvas_color: [u8; 4],
    upsampling: UpsamplingMethod,
}

struct AnimationState {
    next_frame: u32,
    next_frame_start: u64,
    dispose_next_frame: bool,
    /// Whether the previous frame owed nothing to those before it.
    previous_frame_was_key: bool,
    previous_frame_width: u32,
    previous_frame_height: u32,
    previous_frame_x_offset: u32,
    previous_frame_y_offset: u32,
    /// Where the previous frame is. `None` if there is none to go back to.
    previous_frame_start: Option<u64>,
    /// The number of frames the caller has got. More than `next_frame` while they
    /// are read again.
    num_read: u32,
    /// Settings that were changed since, each for the frames before the one with
    /// this number. They apply when a frame is read again.
    old_settings: Vec<(u32, FrameSettings)>,
    /// The last image, before the previous frame is disposed of.
    ///
    /// `None` if that is the previous frame, and nothing of it is needed for the
    /// next one. In place of a canvas is an empty one then.
    canvas: Option<Vec<u8>>,
}
impl Default for AnimationState {
    fn default() -> Self {
        Self {
            next_frame: 0,
            next_frame_start: 0,
            dispose_next_frame: true,
            previous_frame_was_key: false,
            previous_frame_width: 0,
            previous_frame_height: 0,
            previous_frame_x_offset: 0,
            previous_frame_y_offset: 0,
            previous_frame_start: None,
            num_read: 0,
            old_settings: Vec::new(),
            canvas: None,
        }
    }
}

/// The largest size a chunk can have.
const MAX_CHUNK_PAYLOAD: u64 = u32::MAX as u64 - 8 - 1;
const VP8X_CHUNK_SIZE: u64 = 10;
/// The size of the fields of an ANMF chunk, which its image follows.
const ANMF_CHUNK_SIZE: u64 = 16;

/// The fields of an ANMF chunk.
#[derive(Default)]
struct FrameInfo {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    duration: u32,
    blend: bool,
    dispose: bool,
}

impl FrameInfo {
    fn new(fields: &[u8; ANMF_CHUNK_SIZE as usize]) -> Self {
        let field =
            |n: usize| u32::from_le_bytes([fields[3 * n], fields[3 * n + 1], fields[3 * n + 2], 0]);
        FrameInfo {
            x: field(0) * 2,
            y: field(1) * 2,
            width: field(2) + 1,
            height: field(3) + 1,
            duration: field(4),
            blend: fields[15] & 0b10 == 0,
            dispose: fields[15] & 0b01 != 0,
        }
    }
}

/// Where the parts of a frame are.
struct FrameChunks {
    info: FrameInfo,
    /// The data of its ALPH chunk.
    alpha: Option<Range<u64>>,
    /// The kind and size of the image, or what is wrong with the frame.
    image: Result<(WebPRiffChunk, u64), DecodingError>,
    /// Whether there is an ALPH chunk, or the header of a VP8L image says that
    /// its alpha is used. That does not change the pixels.
    uses_alpha: bool,
    /// Where to look for the next frame.
    end: u64,
}

/// Number of times that an animation loops.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum LoopCount {
    /// The animation loops forever.
    Forever,
    /// Each frame of the animation is displayed the specified number of times.
    Times(NonZeroU16),
}

/// WebP decoder configuration options
#[derive(Clone)]
#[non_exhaustive]
pub struct WebPDecodeOptions {
    /// The upsampling method used in conversion from lossy yuv to rgb
    ///
    /// Defaults to `Bilinear`.
    pub lossy_upsampling: UpsamplingMethod,

    /// The layout of the pixels.
    ///
    /// Defaults to `None`, which is [`OutputFormat::Rgba`] if the image
    /// [has alpha](WebPDecoder::has_alpha) and [`OutputFormat::Rgb`] if not. See
    /// [`WebPDecoder::set_output_format`].
    pub output_format: Option<OutputFormat>,

    /// The part of the image to decode.
    ///
    /// Defaults to `None`, which is all of it. See [`WebPDecoder::set_crop`].
    pub crop: Option<Crop>,
}

impl Default for WebPDecodeOptions {
    fn default() -> Self {
        Self {
            lossy_upsampling: UpsamplingMethod::Bilinear,
            output_format: None,
            crop: None,
        }
    }
}

/// Methods for upsampling the chroma values in lossy decoding
///
/// The chroma red and blue planes are encoded in VP8 as half the size of the luma plane
/// Therefore we need to upsample these values up to fit each pixel in the image.
#[derive(Clone, Copy, Default)]
pub enum UpsamplingMethod {
    /// Fancy upsampling
    ///
    /// Does bilinear interpolation using the 4 values nearest to the pixel, weighting based on the distance
    /// from the pixel.
    #[default]
    Bilinear,
    /// Simple upsampling, just uses the closest u/v value to the pixel when upsampling
    ///
    /// Matches the -nofancy option in dwebp.
    /// Should be faster but may lead to slightly jagged edges.
    Simple,
}

/// WebP image format decoder.
pub struct WebPDecoder<R> {
    r: R,
    memory_limit: usize,

    width: u32,
    height: u32,

    kind: ImageKind,
    animation: AnimationState,

    is_lossy: bool,
    has_alpha: bool,
    /// Whether a frame of an animation uses alpha, as far as is known.
    frames_use_alpha: bool,
    num_frames: u32,
    loop_count: LoopCount,
    loop_duration: u64,

    chunks: ChunkRanges,
    /// Where to look for the first frame of an animation.
    first_frame_start: u64,
    /// Where the file ends, as its header says. It can be shorter.
    riff_end: u64,

    webp_decode_options: WebPDecodeOptions,
    /// The part of the image that comes out, as the options say.
    window: Window,
}

impl<R: BufRead + Seek> WebPDecoder<R> {
    /// Create a new `WebPDecoder` from the reader `r`. The decoder performs many small reads, so the
    /// reader should be buffered.
    pub fn new(r: R) -> Result<Self, DecodingError> {
        Self::new_with_options(r, WebPDecodeOptions::default())
    }

    /// Create a new `WebPDecoder` from the reader `r` with the options `WebPDecodeOptions`. The decoder
    /// performs many small reads, so the reader should be buffered.
    pub fn new_with_options(
        r: R,
        webp_decode_options: WebPDecodeOptions,
    ) -> Result<Self, DecodingError> {
        let mut decoder = Self {
            r,
            width: 0,
            height: 0,
            num_frames: 0,
            kind: ImageKind::Lossy,
            chunks: ChunkRanges::default(),
            first_frame_start: 0,
            riff_end: 0,
            animation: Default::default(),
            memory_limit: usize::MAX,
            is_lossy: false,
            has_alpha: false,
            frames_use_alpha: false,
            loop_count: LoopCount::Times(NonZeroU16::new(1).unwrap()),
            loop_duration: 0,
            window: Window::full(0, 0),
            webp_decode_options,
        };
        decoder.read_data()?;
        decoder.check_output_format(decoder.webp_decode_options.output_format)?;
        decoder.window = decoder.window_of(decoder.webp_decode_options.crop)?;
        Ok(decoder)
    }

    fn read_data(&mut self) -> Result<(), DecodingError> {
        let (WebPRiffChunk::RIFF, riff_size, _) = read_chunk_header(&mut self.r)? else {
            return Err(DecodingError::ChunkHeaderInvalid(*b"RIFF"));
        };

        match &read_fourcc(&mut self.r)? {
            WebPRiffChunk::WEBP => {}
            fourcc => return Err(DecodingError::WebpSignatureInvalid(fourcc.to_fourcc())),
        }
        // There has to be room for the signature and the header of a chunk.
        if !(12..=MAX_CHUNK_PAYLOAD).contains(&riff_size) {
            return Err(DecodingError::InvalidChunkSize);
        }

        let (chunk, chunk_size, _) = read_chunk_header(&mut self.r)?;
        let start = self.r.stream_position()?;
        self.riff_end = start + (riff_size - 12);
        if start + chunk_size > self.riff_end {
            return Err(DecodingError::InvalidChunkSize);
        }

        match chunk {
            WebPRiffChunk::VP8 => {
                let tag = self.r.read_u24::<LittleEndian>()?;

                let keyframe = tag & 1 == 0;
                if !keyframe {
                    return Err(DecodingError::UnsupportedFeature(
                        "Non-keyframe frames".to_owned(),
                    ));
                }

                let mut tag = [0u8; 3];
                self.r.read_exact(&mut tag)?;
                if tag != [0x9d, 0x01, 0x2a] {
                    return Err(DecodingError::Vp8MagicInvalid(tag));
                }

                let w = self.r.read_u16::<LittleEndian>()?;
                let h = self.r.read_u16::<LittleEndian>()?;

                self.width = u32::from(w & 0x3FFF);
                self.height = u32::from(h & 0x3FFF);
                if self.width == 0 || self.height == 0 {
                    return Err(DecodingError::InconsistentImageSizes);
                }

                self.chunks
                    .insert_first(WebPRiffChunk::VP8, start..start + chunk_size);
                self.kind = ImageKind::Lossy;
                self.is_lossy = true;
            }
            WebPRiffChunk::VP8L => {
                let signature = self.r.read_u8()?;
                if signature != 0x2f {
                    return Err(DecodingError::LosslessSignatureInvalid(signature));
                }

                let header = self.r.read_u32::<LittleEndian>()?;
                let version = header >> 29;
                if version != 0 {
                    return Err(DecodingError::VersionNumberInvalid(version as u8));
                }

                self.width = (header & 0x3FFF) + 1;
                self.height = ((header >> 14) & 0x3FFF) + 1;
                self.chunks
                    .insert_first(WebPRiffChunk::VP8L, start..start + chunk_size);
                self.kind = ImageKind::Lossless;
                self.has_alpha = (header >> 28) & 1 != 0;
            }
            WebPRiffChunk::VP8X => {
                if chunk_size != VP8X_CHUNK_SIZE {
                    return Err(DecodingError::InvalidChunkSize);
                }
                let mut info = extended::read_extended_header(&mut self.r)?;
                self.width = info.canvas_width;
                self.height = info.canvas_height;

                // NOTE: The flags for metadata are not checked against the chunks there are.
                // Nothing but the metadata depends on them.
                if info.animation {
                    self.scan_animation(start + chunk_size, &mut info)?;
                } else {
                    info.alpha |= self.scan_still(start + chunk_size)?;
                }

                self.has_alpha = info.alpha;
                self.kind = ImageKind::Extended(info);
            }
            _ => return Err(DecodingError::ChunkHeaderInvalid(chunk.to_fourcc())),
        };

        Ok(())
    }

    /// Reads the header of the chunk at `position`, which the reader has to be
    /// at. `None` if the file ends before it does.
    ///
    /// Fails if the chunk goes on after the end of the file that the file's
    /// header gives, or if there is not enough before that for a header.
    fn read_header_at(
        &mut self,
        position: u64,
    ) -> Result<Option<(WebPRiffChunk, u64, u64)>, DecodingError> {
        if position + 8 > self.riff_end {
            return Err(DecodingError::InvalidChunkSize);
        }
        let (chunk, size, size_rounded) = match read_chunk_header(&mut self.r) {
            Ok(header) => header,
            Err(DecodingError::IoError(e)) if e.kind() == io::ErrorKind::UnexpectedEof => {
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        if size > MAX_CHUNK_PAYLOAD || position + 8 + size_rounded > self.riff_end {
            return Err(DecodingError::InvalidChunkSize);
        }
        Ok(Some((chunk, size, size_rounded)))
    }

    /// Finds the chunks of a still image with a VP8X chunk, from `position` on.
    /// Returns whether they say that there is alpha.
    ///
    /// The image is the first chunk of its kind, whatever follows, and its alpha
    /// is in the last ALPH chunk before it.
    fn scan_still(&mut self, mut position: u64) -> Result<bool, DecodingError> {
        let mut alpha = None;
        let mut has_alpha = false;
        let mut image = None;
        while position < self.riff_end {
            let (chunk, size, size_rounded) = match self.read_header_at(position) {
                Ok(Some(header)) => header,
                Ok(None) => break,
                // Of no consequence once the image is known.
                Err(DecodingError::InvalidChunkSize) if image.is_some() => break,
                Err(e) => return Err(e),
            };
            let range = position + 8..position + 8 + size;
            position += 8 + size_rounded;
            match chunk {
                WebPRiffChunk::VP8 | WebPRiffChunk::VP8L if image.is_none() => {
                    image = Some(chunk);
                    self.chunks.insert_first(chunk, range.clone());
                    if chunk == WebPRiffChunk::VP8L {
                        (has_alpha, _) = self.read_alpha_bit(size)?;
                        self.r.seek(io::SeekFrom::Start(position))?;
                        continue;
                    }
                }
                WebPRiffChunk::ALPH if image.is_none() => alpha = Some(range),
                WebPRiffChunk::ICCP | WebPRiffChunk::EXIF | WebPRiffChunk::XMP => {
                    self.chunks.insert_first(chunk, range);
                }
                _ => {}
            }
            self.r.seek_relative(size_rounded as i64)?;
        }
        let image = image.ok_or(DecodingError::ChunkMissing)?;
        self.is_lossy = image == WebPRiffChunk::VP8;
        if let Some(range) = alpha {
            has_alpha = true;
            self.chunks.insert_first(WebPRiffChunk::ALPH, range);
        }
        Ok(has_alpha)
    }

    /// Reads the header of a VP8L chunk of `size` bytes. Returns whether it says
    /// that alpha is used, and how much was read.
    fn read_alpha_bit(&mut self, size: u64) -> Result<(bool, usize), DecodingError> {
        // The signature, two sizes of 14 bits, and the bit for alpha.
        let mut header = Vec::with_capacity(5);
        self.r.by_ref().take(size.min(5)).read_to_end(&mut header)?;
        let uses_alpha = header.get(4).is_some_and(|bits| bits & 0x10 != 0);
        Ok((uses_alpha, header.len()))
    }

    /// Finds the chunks of an animation, from `position` on, and counts its
    /// frames.
    ///
    /// What is wrong inside a frame is an error only when the frame is read.
    fn scan_animation(
        &mut self,
        position: u64,
        info: &mut WebPExtendedInfo,
    ) -> Result<(), DecodingError> {
        self.r.seek(io::SeekFrom::Start(position))?;
        self.first_frame_start = position;
        self.animation = self.first_frame();
        self.frames_use_alpha = info.alpha;
        let mut next = position;
        while let Some(frame) = self.find_frame(next)? {
            self.frames_use_alpha |= frame.uses_alpha;
            self.num_frames += 1;
            self.loop_duration = (self.loop_duration).wrapping_add(u64::from(frame.info.duration));
            // VP8 chunks store lossy data and the spec says that lossless images SHOULD NOT
            // contain ALPH chunks, so we treat both as indicators of lossy images.
            self.is_lossy |= match frame.image {
                Ok((chunk, _)) => chunk == WebPRiffChunk::VP8,
                Err(_) => frame.alpha.is_some(),
            };
            next = frame.end;
            match frame.image {
                Ok((_, size)) => self.r.seek_relative((size + size % 2) as i64)?,
                Err(_) => _ = self.r.seek(io::SeekFrom::Start(next))?,
            }
        }
        if self.num_frames == 0 {
            return Err(DecodingError::ChunkMissing);
        }

        // Decode ANIM chunk.
        let range = self.chunks.get(WebPRiffChunk::ANIM);
        let range = range.ok_or(DecodingError::ChunkMissing)?;
        self.r.seek(io::SeekFrom::Start(range.start))?;
        let mut color = [0; 4];
        self.r.read_exact(&mut color)?;
        info.background_color_hint = Rgba::from_file(color);
        self.loop_count = match NonZeroU16::new(self.r.read_u16::<LittleEndian>()?) {
            None => LoopCount::Forever,
            Some(n) => LoopCount::Times(n),
        };
        Ok(())
    }

    /// Finds the first frame from `position` on, which the reader has to be at,
    /// and notes the chunks before it. `None` if there are no more frames.
    ///
    /// If the frame is good, the reader is left at the data of its image.
    fn find_frame(&mut self, mut position: u64) -> Result<Option<FrameChunks>, DecodingError> {
        while position < self.riff_end {
            let Some((chunk, size, size_rounded)) = self.read_header_at(position)? else {
                break;
            };
            let start = position + 8;
            position = start + size_rounded;
            match chunk {
                WebPRiffChunk::ANMF => {
                    if !self.chunks.contains(WebPRiffChunk::ANIM) {
                        return Err(DecodingError::ChunkMissing);
                    }
                    if size < ANMF_CHUNK_SIZE {
                        return Err(DecodingError::InvalidChunkSize);
                    }
                    match self.read_frame_header(start, position)? {
                        Some(frame) => return Ok(Some(frame)),
                        // There is no image in it, so what follows its fields is
                        // looked at like any other chunk.
                        None => position = start + ANMF_CHUNK_SIZE,
                    }
                    self.r.seek(io::SeekFrom::Start(position))?;
                    continue;
                }
                WebPRiffChunk::ANIM if size_rounded < 6 => {
                    return Err(DecodingError::InvalidChunkSize);
                }
                // The images are in the frames, and the header comes once.
                WebPRiffChunk::VP8
                | WebPRiffChunk::VP8L
                | WebPRiffChunk::ALPH
                | WebPRiffChunk::VP8X => {
                    return Err(DecodingError::ChunkHeaderInvalid(chunk.to_fourcc()));
                }
                _ => self.chunks.insert_first(chunk, start..start + size),
            }
            self.r.seek_relative(size_rounded as i64)?;
        }
        Ok(None)
    }

    /// Reads the fields of the frame whose data is from `start` to `end`, and
    /// finds its image. `None` if it has neither an image nor alpha.
    fn read_frame_header(
        &mut self,
        start: u64,
        end: u64,
    ) -> Result<Option<FrameChunks>, DecodingError> {
        let mut frame = FrameChunks {
            info: FrameInfo::default(),
            alpha: None,
            image: Err(DecodingError::ChunkMissing),
            uses_alpha: false,
            end,
        };
        let mut fields = [0; ANMF_CHUNK_SIZE as usize];
        match self.r.read_exact(&mut fields) {
            Ok(()) => frame.info = FrameInfo::new(&fields),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                frame.image = Err(e.into());
                return Ok(Some(frame));
            }
            Err(e) => return Err(e.into()),
        }

        let mut position = start + ANMF_CHUNK_SIZE;
        loop {
            // An image is found in what follows a frame without one, but not
            // taken from there.
            let (chunk, size, size_rounded) = match self.read_header_at(position) {
                Ok(Some(header)) => header,
                Ok(None) => {
                    frame.image = Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
                    return Ok(Some(frame));
                }
                Err(e @ DecodingError::InvalidChunkSize) => {
                    frame.image = Err(e);
                    return Ok(Some(frame));
                }
                Err(e) => return Err(e),
            };
            let data = position + 8;
            position = data + size_rounded;
            match chunk {
                WebPRiffChunk::ALPH if frame.alpha.is_none() && position <= end => {
                    frame.alpha = Some(data..data + size);
                    frame.uses_alpha = true;
                    self.r.seek_relative(size_rounded as i64)?;
                }
                WebPRiffChunk::VP8 if position <= end => {
                    frame.image = Ok((chunk, size));
                    frame.end = position;
                    return Ok(Some(frame));
                }
                // It has its own alpha.
                WebPRiffChunk::VP8L if position <= end && frame.alpha.is_none() => {
                    let (uses_alpha, len) = self.read_alpha_bit(size)?;
                    self.r.seek_relative(-(len as i64))?;
                    frame.uses_alpha = uses_alpha;
                    frame.image = Ok((chunk, size));
                    frame.end = position;
                    return Ok(Some(frame));
                }
                WebPRiffChunk::VP8 | WebPRiffChunk::VP8L | WebPRiffChunk::ALPH => {
                    frame.image = Err(DecodingError::ChunkHeaderInvalid(chunk.to_fourcc()));
                    return Ok(Some(frame));
                }
                _ => return Ok(frame.alpha.is_some().then_some(frame)),
            }
        }
    }

    /// Sets the maximum amount of memory, in bytes, that the decoder is allowed to allocate at
    /// once. There is no limit by default.
    ///
    /// An image or frame that takes more is refused with [`DecodingError::MemoryLimitExceeded`],
    /// and can be read after the limit is raised. So is a metadata chunk that is larger. The limit
    /// never changes what is decoded.
    ///
    /// Lossy images are refused from their headers, by an estimate that is never too low and
    /// usually close. For lossless images and compressed alpha, what is allocated is counted, and
    /// one that turns out to take too much is refused at that point. Data that the reader does not
    /// have in its buffer as a whole is copied, which is counted as twice its size.
    ///
    /// The buffers that the caller provides are not counted. Their size is
    /// [`output_buffer_size`](Self::output_buffer_size), which is to be checked before one is
    /// allocated. The canvas that is kept between the frames of an animation is counted, and
    /// metadata that was read before is not.
    pub fn set_memory_limit(&mut self, limit: usize) {
        self.memory_limit = limit;
    }

    /// Get the background color specified in the image file. `None` if the image is not animated.
    ///
    /// Frames are composed on a transparent canvas whatever it says, unless
    /// [`set_background_color`](Self::set_background_color) gets it.
    pub fn background_color_hint(&self) -> Option<Rgba> {
        match &self.kind {
            ImageKind::Extended(info) if info.animation => Some(info.background_color_hint),
            _ => None,
        }
    }

    /// Sets the color of the canvas that the frames of an animation are put on, which is
    /// transparent by default.
    ///
    /// Fails with [`DecodingError::InvalidParameter`] if the image is not animated.
    pub fn set_background_color(&mut self, color: Rgba) -> Result<(), DecodingError> {
        self.keep_settings();
        if let ImageKind::Extended(info) = &mut self.kind
            && info.animation
        {
            info.background_color = Some(color);
            Ok(())
        } else {
            Err(DecodingError::InvalidParameter(
                "Background color can only be set on animated webp".to_owned(),
            ))
        }
    }

    /// Sets the layout of the pixels, for everything that is read from now on.
    ///
    /// `None` is the default: [`OutputFormat::Rgba`] if the image
    /// [has alpha](Self::has_alpha) and [`OutputFormat::Rgb`] if not. The pixels are written in
    /// the layout as they are decoded, which takes no more time or memory than the default.
    ///
    /// Alpha that the format leaves out is not decoded, if it is stored apart from the colors.
    /// Then an error in it is not found.
    ///
    /// Fails for an animation if alpha comes first in the format, which libwebp does not have
    /// for them either, with [`DecodingError::UnsupportedFeature`]. It can be changed between two
    /// frames. The canvas is then built again from the frames before.
    ///
    /// ```
    /// use std::io::Cursor;
    /// use webp_turbo::{OutputFormat, WebPDecoder};
    ///
    /// # fn main() -> Result<(), webp_turbo::DecodingError> {
    /// # let file = std::fs::read("tests/images/gallery1/1.webp")?;
    /// let mut decoder = WebPDecoder::new(Cursor::new(file))?;
    /// decoder.set_output_format(Some(OutputFormat::BgraPremultiplied))?;
    /// let mut pixels = vec![0; decoder.output_buffer_size().unwrap()];
    /// decoder.read_image(&mut pixels)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_output_format(&mut self, format: Option<OutputFormat>) -> Result<(), DecodingError> {
        self.check_output_format(format)?;
        let previous = self.output_format();
        self.webp_decode_options.output_format = format;
        if self.is_animated() && self.output_format() != previous {
            // What there is of the canvas has the other layout.
            self.animation = AnimationState {
                num_read: self.animation.num_read.max(self.animation.next_frame),
                old_settings: std::mem::take(&mut self.animation.old_settings),
                ..self.first_frame()
            };
        }
        Ok(())
    }

    /// The layout of the pixels, which was [chosen](Self::set_output_format) or is the default.
    pub fn output_format(&self) -> OutputFormat {
        let default = if self.has_alpha {
            OutputFormat::Rgba
        } else {
            OutputFormat::Rgb
        };
        self.webp_decode_options.output_format.unwrap_or(default)
    }

    fn check_output_format(&self, format: Option<OutputFormat>) -> Result<(), DecodingError> {
        let alpha_first = format.is_some_and(|format| format.layout().alpha_first());
        if self.is_animated() && alpha_first {
            return Err(DecodingError::UnsupportedFeature(
                "Animations with alpha before the colors".to_owned(),
            ));
        }
        Ok(())
    }

    /// Sets the part of the image that [`read_image`](Self::read_image) decodes. `None` is all of
    /// it, which is the default.
    ///
    /// The work for what is outside of it is left out where the format allows that: nothing is
    /// done for the rows below, and what is above and on the sides is decoded, but not made into
    /// pixels.
    ///
    /// For a lossy image, `left` and `top` are rounded down to even numbers. The colors next to
    /// the borders can differ a little from those of the whole image, because they are
    /// interpolated from the inside alone. Both are as in libwebp.
    ///
    /// Fails with [`DecodingError::InvalidParameter`] if the part is empty or not inside the
    /// image, and with [`DecodingError::UnsupportedFeature`] for an animation.
    ///
    /// ```
    /// use std::io::Cursor;
    /// use webp_turbo::{CropRect, WebPDecoder};
    ///
    /// # fn main() -> Result<(), webp_turbo::DecodingError> {
    /// # let file = std::fs::read("tests/images/gallery1/1.webp")?;
    /// let mut decoder = WebPDecoder::new(Cursor::new(file))?;
    /// decoder.set_crop(Some(CropRect::new(100, 50, 64, 64)))?;
    /// assert_eq!(decoder.output_dimensions(), (64, 64));
    /// let mut pixels = vec![0; decoder.output_buffer_size().unwrap()];
    /// decoder.read_image(&mut pixels)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_crop(&mut self, crop: Option<Crop>) -> Result<(), DecodingError> {
        self.window = self.window_of(crop)?;
        self.webp_decode_options.crop = crop;
        Ok(())
    }

    fn window_of(&self, crop: Option<Crop>) -> Result<Window, DecodingError> {
        if self.is_animated() && crop.is_some() {
            return Err(DecodingError::UnsupportedFeature(
                "Decoding a part of an animation".to_owned(),
            ));
        }
        Ok(Window::new(crop, self.width, self.height, self.is_lossy)?)
    }

    /// Returns the (width, height) in pixels of what is written: that of the
    /// [part to decode](Self::set_crop), or of the image.
    pub fn output_dimensions(&self) -> (u32, u32) {
        (self.window.width as u32, self.window.height as u32)
    }

    /// Whether the canvas of an animation has alpha. It has none as long as every frame is
    /// opaque, which makes no difference to what comes out unless that has alpha.
    fn canvas_has_alpha(&self) -> bool {
        self.frames_use_alpha || self.output_format().has_alpha()
    }

    /// The layout of the canvas of an animation. The colors are in the order in which they come
    /// out.
    fn canvas_layout(&self) -> PixelLayout {
        let layout = self.output_format().layout();
        let format = match layout.format {
            format if !self.canvas_has_alpha() => format,
            PixelFormat::Bgr => PixelFormat::Bgra,
            PixelFormat::Rgb => PixelFormat::Rgba,
            format => format,
        };
        PixelLayout { format, ..layout }
    }

    /// Returns the (width, height) of the image in pixels.
    ///
    /// A [part to decode](Self::set_crop) does not change it, unlike
    /// [`output_dimensions`](Self::output_dimensions).
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns whether the image has an alpha channel. If so, the pixel format is Rgba8 and
    /// otherwise Rgb8, unless another was [chosen](Self::set_output_format).
    pub fn has_alpha(&self) -> bool {
        self.has_alpha
    }

    /// Returns true if the image is animated.
    pub fn is_animated(&self) -> bool {
        match &self.kind {
            ImageKind::Lossy | ImageKind::Lossless => false,
            ImageKind::Extended(extended) => extended.animation,
        }
    }

    /// Returns whether the image is lossy. For animated images, this is true if any frame is lossy.
    pub fn is_lossy(&mut self) -> bool {
        self.is_lossy
    }

    /// Returns the number of frames of a single loop of the animation, or zero if the image is not
    /// animated.
    pub fn num_frames(&self) -> u32 {
        self.num_frames
    }

    /// Returns the number of times the animation should loop.
    pub fn loop_count(&self) -> LoopCount {
        self.loop_count
    }

    /// Returns the total duration of one loop through the animation in milliseconds, or zero if the
    /// image is not animated.
    ///
    /// This is the sum of the durations of all individual frames of the image.
    pub fn loop_duration(&self) -> u64 {
        self.loop_duration
    }

    fn read_chunk(
        &mut self,
        chunk: WebPRiffChunk,
        max_size: usize,
    ) -> Result<Option<Vec<u8>>, DecodingError> {
        match self.chunks.get(chunk) {
            Some(range) => {
                if range.end - range.start > max_size as u64 {
                    return Err(DecodingError::MemoryLimitExceeded);
                }

                // The size is not to be trusted, and the file can end before it.
                if range.end > self.r.seek(io::SeekFrom::End(0))? {
                    return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
                }
                self.r.seek(io::SeekFrom::Start(range.start))?;
                let mut data = vec![0; (range.end - range.start) as usize];
                self.r.read_exact(&mut data)?;
                Ok(Some(data))
            }
            None => Ok(None),
        }
    }

    /// Returns the raw bytes of the ICC profile, or None if there is no ICC profile.
    pub fn icc_profile(&mut self) -> Result<Option<Vec<u8>>, DecodingError> {
        self.read_chunk(WebPRiffChunk::ICCP, self.memory_limit)
    }

    /// Returns the raw bytes of the EXIF metadata, or None if there is no EXIF metadata.
    pub fn exif_metadata(&mut self) -> Result<Option<Vec<u8>>, DecodingError> {
        self.read_chunk(WebPRiffChunk::EXIF, self.memory_limit)
    }

    /// Returns the raw bytes of the XMP metadata, or None if there is no XMP metadata.
    pub fn xmp_metadata(&mut self) -> Result<Option<Vec<u8>>, DecodingError> {
        self.read_chunk(WebPRiffChunk::XMP, self.memory_limit)
    }

    /// Returns the number of bytes required to store the image or a single frame, or None if that
    /// would take more than `usize::MAX` bytes.
    ///
    /// It depends on [`output_format`](Self::output_format) and
    /// [`output_dimensions`](Self::output_dimensions).
    pub fn output_buffer_size(&self) -> Option<usize> {
        self.output().len().ok()
    }

    fn output(&self) -> Output {
        Output::new(self.output_format().layout(), self.window)
    }

    fn limits(&self) -> DecodeLimits {
        DecodeLimits::new(u64::MAX).with_max_memory(self.memory_limit as u64)
    }

    /// What the memory limit leaves for decoding the data in `range`, beside
    /// `held` that is in use and a copy of the data, if the reader does not have
    /// it all in its buffer. Fails if that is less than `least`.
    ///
    /// Where the reader is after that is not specified.
    fn budget_for(
        &mut self,
        range: Range<u64>,
        held: u64,
        least: u64,
    ) -> Result<Budget, DecodingError> {
        if self.memory_limit == usize::MAX {
            return Ok(Budget::UNLIMITED);
        }
        let end = self.r.seek(io::SeekFrom::End(0))?;
        let len = range.end.min(end).saturating_sub(range.start);
        self.r.seek(io::SeekFrom::Start(range.start))?;
        let buffered = matches!(self.r.fill_buf(), Ok(data) if data.len() as u64 >= len);
        // Data that is cut short is always copied.
        let copy = if buffered && range.end <= end {
            0
        } else {
            memory::copied_chunk(len)
        };
        Ok(memory::budget(self.limits(), held + copy, least)?)
    }

    /// [`Self::budget_for`] the ALPH chunk whose data is in `range`, if there is
    /// one.
    fn budget_for_alpha(
        &mut self,
        range: Option<Range<u64>>,
        held: u64,
        width: u32,
        height: u32,
    ) -> Result<Budget, DecodingError> {
        let Some(range) = range.filter(|_| self.memory_limit != usize::MAX) else {
            return Ok(Budget::UNLIMITED);
        };
        self.r.seek(io::SeekFrom::Start(range.start))?;
        // Without it nothing is decoded.
        let info = self.r.read_u8().unwrap_or(0);
        self.budget_for(range, held, memory::alpha(width, height, info))
    }

    /// Returns the raw bytes of the image. For animated images, this is the first frame.
    ///
    /// They have the layout of [`output_format`](Self::output_format), and are those of the
    /// [part to decode](Self::set_crop) if one was set.
    ///
    /// Fails with `ImageTooLarge` if `buf` has length different than `output_buffer_size()`, and
    /// with `MemoryLimitExceeded` if the image takes more memory than
    /// [`set_memory_limit`](Self::set_memory_limit) allows. `buf` is unchanged then, except that a
    /// lossy image whose alpha is refused, or an animation, can leave something else in it.
    pub fn read_image(&mut self, buf: &mut [u8]) -> Result<(), DecodingError> {
        if Some(buf.len()) != self.output_buffer_size() {
            return Err(DecodingError::ImageTooLarge);
        }

        if self.is_animated() {
            let first = self.first_frame();
            let saved = std::mem::replace(&mut self.animation, first);
            let canvas = saved.canvas.as_ref().map_or(0, Vec::len);
            let had_alpha = self.canvas_has_alpha();
            let result = self.read_frame_with_limit(buf, Canvas::Drop, canvas);
            // A canvas of the other format is of no use.
            self.animation = if saved.canvas.is_some() && self.canvas_has_alpha() != had_alpha {
                AnimationState {
                    num_read: saved.num_read.max(saved.next_frame),
                    old_settings: saved.old_settings,
                    ..self.first_frame()
                }
            } else {
                saved
            };
            result?;
        } else if let Some(range) = self.chunks.get(WebPRiffChunk::VP8L) {
            let (width, height, output) = (self.width, self.height, self.output());
            let least = memory::lossless(width, output.window.bottom() as u32);
            let memory = self.budget_for(range.clone(), 0, least)?;
            with_range(&mut self.r, range, |data| {
                LosslessDecoder::new(data, memory).decode_frame(width, height, output, buf)
            })?;
        } else {
            let range = self
                .chunks
                .get(WebPRiffChunk::VP8)
                .ok_or(DecodingError::ChunkMissing)?;
            let method = self.webp_decode_options.lossy_upsampling;
            let (width, height, output) = (self.width, self.height, self.output());
            let window = output.window;
            let alpha = self.chunks.get(WebPRiffChunk::ALPH);
            let alpha = alpha.filter(|_| output.layout.bytes() == 4);
            // The two are decoded in turn.
            let least = memory::lossy(width, window.width as u32);
            self.budget_for(range.clone(), 0, least)?;
            let rows = window.bottom() as u32;
            let memory = self.budget_for_alpha(alpha.clone(), 0, width, rows)?;
            with_range(&mut self.r, range, |data| {
                decode_pixels_into(data, width, height, &output, method, buf)
            })?;

            // The file can say that there is alpha and have none. The image is
            // opaque then.
            if let Some(range) = alpha {
                with_range(&mut self.r, range, |data| {
                    decode_alpha_chunk(data, width, height, output, buf, memory)
                })?;
            }
        }

        Ok(())
    }

    /// Reads the next frame of the animation.
    ///
    /// The frame contents are written into `buf` and the method returns the duration of the frame
    /// in milliseconds. If there are no more frames, the method returns
    /// `DecodingError::NoMoreFrames` and `buf` is left unchanged. If the frame is damaged, `buf`
    /// holds the canvas as it was before the frame.
    ///
    /// Fails with `ImageTooLarge` if `buf` has length different than `output_buffer_size()`, and
    /// with `MemoryLimitExceeded` if the frame takes more memory than
    /// [`set_memory_limit`](Self::set_memory_limit) allows. `buf` is unchanged then or holds the
    /// canvas as it was before the frame, and the frame can be read after the limit is raised.
    /// The canvas is not always kept. If the limit is too low for decoding it again, `buf` is blank.
    ///
    /// # Panics
    ///
    /// Panics if the image is not animated.
    pub fn read_frame(&mut self, buf: &mut [u8]) -> Result<u32, DecodingError> {
        assert!(self.is_animated());
        if Some(buf.len()) != self.output_buffer_size() {
            return Err(DecodingError::ImageTooLarge);
        }
        self.read_frame_with_limit(buf, Canvas::KeepIfNeeded, 0)
    }

    /// [`Self::read_next_frame`], after those that have to be read again.
    fn read_frame_with_limit(
        &mut self,
        buf: &mut [u8],
        canvas: Canvas,
        held: usize,
    ) -> Result<u32, DecodingError> {
        loop {
            let again = self.animation.next_frame < self.animation.num_read;
            let canvas = if again { Canvas::KeepIfNeeded } else { canvas };
            match self.read_next_frame(buf, canvas, held)? {
                Some(duration) if !again => return Ok(duration),
                Some(_) => {}
                // This happens once for a file.
                None => {
                    self.frames_use_alpha = true;
                    let num_read = self.animation.num_read.max(self.animation.next_frame);
                    self.animation = AnimationState {
                        num_read,
                        old_settings: std::mem::take(&mut self.animation.old_settings),
                        ..self.first_frame()
                    };
                }
            }
        }
    }

    /// Whether an image takes the place of the whole canvas, which has
    /// `canvas_color` where it is empty.
    fn replaces_canvas(&self, frame: &FrameChunks, canvas_color: [u8; 4]) -> bool {
        let FrameInfo {
            width,
            height,
            blend,
            ..
        } = frame.info;
        let is_vp8 = matches!(frame.image, Ok((WebPRiffChunk::VP8, _)));
        let is_opaque = !self.canvas_has_alpha() || (is_vp8 && !frame.uses_alpha);
        (width, height) == (self.width, self.height)
            && (is_opaque || !blend || (!frame.uses_alpha && canvas_color == [0; 4]))
    }

    fn current_settings(&self) -> FrameSettings {
        FrameSettings {
            canvas_color: match &self.kind {
                ImageKind::Extended(info) => info.background_color.unwrap_or_default().into(),
                _ => [0; 4],
            },
            upsampling: self.webp_decode_options.lossy_upsampling,
        }
    }

    /// The settings that frame `n` is or was read with, with a color that is a
    /// pixel of the canvas.
    fn settings(&self, n: u32) -> FrameSettings {
        let old = &self.animation.old_settings;
        let mut settings = (old.iter())
            .find(|&&(end, _)| n < end)
            .map_or_else(|| self.current_settings(), |&(_, settings)| settings);
        let layout = self.canvas_layout();
        let color = &mut settings.canvas_color;
        if matches!(layout.format, PixelFormat::Bgr | PixelFormat::Bgra) {
            color.swap(0, 2);
        }
        if layout.premultiplied {
            (alpha::kernels().apply_alpha_multiply)(color, false, 1, 1, 4);
        }
        settings
    }

    /// Notes the settings of the frames that were read, before one changes.
    fn keep_settings(&mut self) {
        let settings = self.current_settings();
        let animation = &mut self.animation;
        let end = animation.num_read.max(animation.next_frame);
        let last_end = animation.old_settings.last().map_or(0, |&(end, _)| end);
        if last_end < end {
            animation.old_settings.push((end, settings));
        }
    }

    /// Whether the frame at `position` shows anything of the image before it.
    /// Leaves the reader somewhere else.
    fn needs_canvas(&mut self, position: u64) -> bool {
        let settings = self.settings(self.animation.next_frame + 1);
        let frame = self
            .r
            .seek(io::SeekFrom::Start(position))
            .map_err(DecodingError::from)
            .and_then(|_| self.find_frame(position));
        match frame {
            Ok(Some(frame)) if frame.image.is_ok() => {
                !self.replaces_canvas(&frame, settings.canvas_color)
            }
            // It will not be read, or could be after all.
            _ => true,
        }
    }

    /// Puts the last image back into `buf`. `held` is as for
    /// [`Self::read_next_frame`].
    fn restore(&mut self, buf: &mut [u8], held: usize) {
        if let Some(canvas) = &self.animation.canvas {
            return extended::copy_canvas(canvas, buf);
        }
        if !matches!(
            self.read_previous_frame(buf, Canvas::Drop, held),
            Ok(Some(_))
        ) {
            buf.fill(0);
        }
    }

    /// Reads the previous frame again, which there is no canvas of. With
    /// [`Canvas::Keep`] there is one then. `None` is as for
    /// [`Self::read_next_frame`], or if there is no such frame.
    fn read_previous_frame(
        &mut self,
        buf: &mut [u8],
        canvas: Canvas,
        held: usize,
    ) -> Result<Option<u32>, DecodingError> {
        let Some(start) = self.animation.previous_frame_start else {
            return Ok(None);
        };
        // The image is the previous frame as it is on an empty canvas.
        let previous = AnimationState {
            next_frame: self.animation.next_frame - 1,
            next_frame_start: start,
            dispose_next_frame: true,
            previous_frame_was_key: true,
            old_settings: self.animation.old_settings.clone(),
            ..Default::default()
        };
        let current = std::mem::replace(&mut self.animation, previous);
        let result = self.read_next_frame(buf, canvas, held);
        let previous = std::mem::replace(&mut self.animation, current);
        self.animation.canvas = previous.canvas;
        result
    }

    /// Reads the next frame. The one after it can be read only if the canvas is
    /// not dropped. `held` is memory that is in use besides, which counts towards
    /// the limit.
    ///
    /// `None` if the canvas was RGB and has to be RGBA, for which all frames have
    /// to be read again.
    fn read_next_frame(
        &mut self,
        buf: &mut [u8],
        canvas: Canvas,
        held: usize,
    ) -> Result<Option<u32>, DecodingError> {
        if self.animation.next_frame == self.num_frames {
            return Err(DecodingError::NoMoreFrames);
        }
        let more_follow = canvas != Canvas::Drop && self.animation.next_frame + 1 < self.num_frames;
        let settings = self.settings(self.animation.next_frame);

        self.r
            .seek(io::SeekFrom::Start(self.animation.next_frame_start))?;

        let position = self.animation.next_frame_start;
        let frame = self.find_frame(position)?;
        let mut frame = frame.ok_or(DecodingError::ChunkMissing)?;
        let FrameInfo {
            x: frame_x,
            y: frame_y,
            width: frame_width,
            height: frame_height,
            duration,
            blend: use_alpha_blending,
            dispose,
        } = frame.info;
        let replaces_canvas = self.replaces_canvas(&frame, settings.canvas_color);
        // The size of an image that is missing is of no interest.
        let (chunk, chunk_size) = frame.image?;
        if frame_width > 16384 || frame_height > 16384 {
            return Err(DecodingError::ImageTooLarge);
        }
        if frame_x + frame_width > self.width || frame_y + frame_height > self.height {
            return Err(DecodingError::FrameOutsideImage);
        }
        if frame.uses_alpha && !self.canvas_has_alpha() {
            return Ok(None);
        }

        // The canvas color may have changed since the canvas was dropped.
        let animation = &self.animation;
        if animation.canvas.is_none()
            && animation.next_frame > 0
            && !animation.dispose_next_frame
            && !replaces_canvas
        {
            let start = self.r.stream_position()?;
            if self.read_previous_frame(buf, Canvas::Keep, held)?.is_none() {
                return Ok(None);
            }
            self.r.seek(io::SeekFrom::Start(start))?;
        }

        // The frame is decoded to where the canvas goes in the end, if it fits
        // there. It does unless it has alpha and the file says it has none.
        let output_layout = self.output_format().layout();
        let bytes_per_pixel = output_layout.bytes();
        let canvas_layout = self.canvas_layout();
        let canvas_bytes_per_pixel = canvas_layout.bytes();
        let frame_layout = match (chunk, &frame.alpha) {
            (WebPRiffChunk::VP8, None) => output_layout,
            _ => canvas_layout,
        };
        let frame_bytes_per_pixel = frame_layout.bytes();
        let frame_output = Output::new(frame_layout, Window::full(frame_width, frame_height));
        let frame_len = frame_width as usize * frame_height as usize * frame_bytes_per_pixel;
        let mut separate = (frame_len > buf.len()).then(Vec::new);

        // `IsKeyFrame`: whether all of the canvas that the frame does not cover
        // is empty.
        let animation = &self.animation;
        let canvas_size = (self.width, self.height);
        let is_full = (frame_width, frame_height) == canvas_size;
        let previous_size = (
            animation.previous_frame_width,
            animation.previous_frame_height,
        );
        let is_key = animation.next_frame == 0
            || (is_full && !(frame.uses_alpha && use_alpha_blending))
            || (animation.dispose_next_frame
                && (previous_size == canvas_size || animation.previous_frame_was_key));

        // A frame is not blended with an empty canvas. Its transparent pixels
        // keep their colors then. A canvas with a background color is not empty.
        let background_color = settings.canvas_color;
        let on_empty_canvas = is_key && background_color == [0; 4];
        let blend_alpha = use_alpha_blending && !on_empty_canvas;
        let frame_has_alpha =
            self.canvas_has_alpha() && (chunk == WebPRiffChunk::VP8L || frame.uses_alpha);
        let blend = frame_has_alpha && blend_alpha;
        // A frame that replaces the canvas is what comes out. The canvas is not
        // needed then, unless the next frame is put on top.
        let is_canvas = is_full && !blend && frame_bytes_per_pixel == bytes_per_pixel;
        let keep_canvas = more_follow
            && !(is_canvas && dispose)
            && (canvas == Canvas::Keep || !is_canvas || {
                let start = self.r.stream_position()?;
                let is_needed = self.needs_canvas(frame.end);
                self.r.seek(io::SeekFrom::Start(start))?;
                is_needed
            });

        let (mut color_memory, mut alpha_memory) = (Budget::UNLIMITED, Budget::UNLIMITED);
        if self.memory_limit != usize::MAX {
            let canvas_len =
                u64::from(self.width) * u64::from(self.height) * canvas_bytes_per_pixel as u64;
            let separate_len = separate.as_ref().map_or(0, |_| frame_len as u64);
            let has_canvas = self.animation.canvas.is_some();
            // While the frame is decoded, and when it is put on the canvas.
            let needs_canvas = has_canvas || keep_canvas || !is_canvas;
            let held = held as u64 + separate_len;
            let decoding = held + if has_canvas { canvas_len } else { 0 };
            memory::budget(
                self.limits(),
                held + if needs_canvas { canvas_len } else { 0 },
                0,
            )?;

            // Where the data of the image is, and where the reader has to stay.
            let start = self.r.stream_position()?;
            let least = match chunk {
                WebPRiffChunk::VP8L => memory::lossless(frame_width, frame_height),
                _ => memory::lossy(frame_width, frame_width),
            };
            color_memory = self.budget_for(start..start + chunk_size, decoding, least)?;
            let alpha = frame.alpha.clone();
            alpha_memory = self.budget_for_alpha(alpha, decoding, frame_width, frame_height)?;
            self.r.seek(io::SeekFrom::Start(start))?;
        }

        let method = settings.upsampling;
        let r = &mut self.r;
        // Whether the frame is as opaque as it has to be.
        let decoded = match (chunk, frame.alpha.take()) {
            (WebPRiffChunk::VP8, None) => with_data(r, chunk_size, |data| {
                let frame = &mut buf[..frame_len];
                decode_pixels_into(
                    data,
                    frame_width,
                    frame_height,
                    &frame_output,
                    method,
                    frame,
                )
            })
            .map(|()| true),
            (WebPRiffChunk::VP8L, _) => with_data(r, chunk_size, |data| {
                let mut decoder = LosslessDecoder::new(data, color_memory);
                if frame_bytes_per_pixel == 3 {
                    let frame = &mut buf[..frame_len];
                    let is_opaque = decoder.decode_opaque_frame(
                        frame_width,
                        frame_height,
                        frame_layout,
                        frame,
                    )?;
                    return Ok(is_opaque || !(blend_alpha || keep_canvas));
                }
                let frame = match &mut separate {
                    Some(frame) => {
                        set_len(frame, frame_len)?;
                        &mut frame[..]
                    }
                    None => &mut buf[..frame_len],
                };
                decoder.decode_frame(frame_width, frame_height, frame_output, frame)?;
                Ok(true)
            }),
            (_, Some(alpha)) => read_frame_with_alpha(r, chunk_size, alpha, |data, part| {
                let (width, height, output) = (frame_width, frame_height, frame_output);
                match (part, &mut separate) {
                    (FramePart::Color, Some(frame)) => {
                        decode_pixels(data, width, height, &output, method, frame)
                    }
                    (FramePart::Color, None) => {
                        let frame = &mut buf[..frame_len];
                        decode_pixels_into(data, width, height, &output, method, frame)
                    }
                    (FramePart::Alpha, separate) => {
                        let frame = match separate {
                            Some(frame) => &mut frame[..],
                            None => &mut buf[..frame_len],
                        };
                        decode_alpha_chunk(data, width, height, output, frame, alpha_memory)
                    }
                }
            })
            .map(|()| true),
            _ => return Err(DecodingError::ChunkHeaderInvalid(chunk.to_fourcc())),
        };
        match decoded {
            Ok(true) => {}
            Ok(false) => return Ok(None),
            Err(error) => {
                // Lossless data gets all its memory before the first pixel.
                let is_untouched = chunk == WebPRiffChunk::VP8L
                    && matches!(error, DecodingError::MemoryLimitExceeded);
                if !is_untouched {
                    // In place of the part of the frame that was decoded.
                    drop(separate);
                    self.restore(buf, held);
                }
                return Err(error);
            }
        }

        if keep_canvas || !is_canvas {
            let animation = &mut self.animation;
            // The previous frame's disposal clears its area, whatever this frame holds.
            // A new canvas is clear.
            let clear_color = (animation.dispose_next_frame && animation.canvas.is_some())
                .then_some(background_color);
            let canvas_len = self.width as usize * self.height as usize * canvas_bytes_per_pixel;
            if is_canvas && canvas_len == buf.len() && animation.canvas.is_none() {
                animation.canvas = Some(copied(buf)?);
            } else {
                if animation.canvas.is_none() {
                    let mut canvas = zeros(canvas_len)?;
                    if background_color != [0; 4] {
                        extended::fill(&mut canvas, canvas_bytes_per_pixel, background_color);
                    }
                    animation.canvas = Some(canvas);
                }
                let canvas = animation.canvas.get_or_insert_default();
                let frame = separate.as_deref().unwrap_or_else(|| &buf[..frame_len]);
                extended::composite_frame(
                    canvas,
                    self.width,
                    self.height,
                    canvas_bytes_per_pixel,
                    canvas_layout.premultiplied,
                    clear_color,
                    frame,
                    frame_x,
                    frame_y,
                    frame_width,
                    frame_height,
                    frame_bytes_per_pixel == 4,
                    blend,
                    animation.previous_frame_width,
                    animation.previous_frame_height,
                    animation.previous_frame_x_offset,
                    animation.previous_frame_y_offset,
                );
                if !is_canvas {
                    extended::copy_canvas(canvas, buf);
                }
            }
        }
        if !keep_canvas {
            self.animation.canvas = None;
        }

        self.animation.previous_frame_width = frame_width;
        self.animation.previous_frame_height = frame_height;
        self.animation.previous_frame_x_offset = frame_x;
        self.animation.previous_frame_y_offset = frame_y;
        self.animation.previous_frame_start = Some(position);

        self.animation.dispose_next_frame = dispose;
        self.animation.previous_frame_was_key = is_key;
        self.animation.next_frame_start = frame.end;
        self.animation.next_frame += 1;

        Ok(Some(duration))
    }

    /// An animation that is yet to begin.
    fn first_frame(&self) -> AnimationState {
        AnimationState {
            next_frame_start: self.first_frame_start,
            ..Default::default()
        }
    }

    /// Resets the animation to the first frame.
    ///
    /// # Panics
    ///
    /// Panics if the image is not animated.
    pub fn reset_animation(&mut self) {
        assert!(self.is_animated());

        // Discard the composited canvas and the previous frame's rectangle so that
        // the first frame is decoded onto a freshly initialized canvas again.
        self.animation = self.first_frame();
    }

    /// Sets the upsampling method that is used in lossy decoding
    pub fn set_lossy_upsampling(&mut self, upsampling_method: UpsamplingMethod) {
        self.keep_settings();
        self.webp_decode_options.lossy_upsampling = upsampling_method;
    }
}

/// The two parts of a lossy frame with alpha.
enum FramePart {
    Color,
    Alpha,
}

/// Calls `decode` with the next `color_size` bytes, which are those of the VP8
/// chunk, then with the part of the file in `alpha`, which are those of the
/// ALPH chunk.
fn read_frame_with_alpha<R: BufRead + Seek>(
    r: &mut R,
    color_size: u64,
    alpha: Range<u64>,
    mut decode: impl FnMut(&[u8], FramePart) -> Result<(), DecodeError>,
) -> Result<(), DecodingError> {
    with_data(r, color_size, |data| decode(data, FramePart::Color))?;
    with_range(r, alpha, |data| decode(data, FramePart::Alpha))
}

/// Calls `decode` with the part of the file in `range`, or as much of it as
/// there is.
fn with_range<R: BufRead + Seek, T>(
    r: &mut R,
    range: Range<u64>,
    decode: impl FnOnce(&[u8]) -> Result<T, DecodeError>,
) -> Result<T, DecodingError> {
    r.seek(io::SeekFrom::Start(range.start))?;
    with_data(r, range.end - range.start, decode)
}

/// Calls `decode` with the next `len` bytes, or as many as there are. Where `r`
/// is after that is not specified.
///
/// The bytes are not copied if the reader has them all in its buffer, as one
/// over a file in memory does.
fn with_data<R: BufRead, T>(
    r: &mut R,
    len: u64,
    decode: impl FnOnce(&[u8]) -> Result<T, DecodeError>,
) -> Result<T, DecodingError> {
    // An error here comes again when reading, unless it is worth a retry.
    if let Ok(buffered) = r.fill_buf()
        && let Ok(len) = usize::try_from(len)
        && let Some(data) = buffered.get(..len)
    {
        return Ok(decode(data)?);
    }
    // The length is not to be trusted, so the buffer grows with what is read.
    let mut data = Vec::new();
    r.take(len).read_to_end(&mut data)?;
    Ok(decode(&data)?)
}

pub(crate) fn read_fourcc<R: BufRead>(mut r: R) -> Result<WebPRiffChunk, DecodingError> {
    let mut chunk_fourcc = [0; 4];
    r.read_exact(&mut chunk_fourcc)?;
    Ok(WebPRiffChunk::from_fourcc(chunk_fourcc))
}

pub(crate) fn read_chunk_header<R: BufRead>(
    mut r: R,
) -> Result<(WebPRiffChunk, u64, u64), DecodingError> {
    let chunk = read_fourcc(&mut r)?;
    let chunk_size = r.read_u32::<LittleEndian>()?;
    let chunk_size_rounded = chunk_size.saturating_add(chunk_size & 1);
    Ok((chunk, chunk_size.into(), chunk_size_rounded.into()))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    const RGB_BPP: usize = 3;

    /// What `with_data` gives does not depend on the reader's buffer.
    #[test]
    fn data_is_the_same_borrowed_and_read() {
        let file: Vec<u8> = (0..200).collect();
        for capacity in [1, 7, 64, 500] {
            for (range, expected) in [
                (0..200, &file[..]),
                (30..90, &file[30..90]),
                (150..u64::from(u32::MAX), &file[150..]),
                (200..260, &[]),
                (500..510, &[]),
                (20..20, &[]),
            ] {
                let same = |data: &[u8]| {
                    assert_eq!(data, expected);
                    Ok(())
                };
                let mut memory = Cursor::new(&file);
                with_range(&mut memory, range.clone(), same).unwrap();
                let mut reader = io::BufReader::with_capacity(capacity, Cursor::new(&file));
                with_range(&mut reader, range, same).unwrap();
            }
        }
    }

    /// A frame whose data ends early is an error, and leaves the canvas of the
    /// frame before it.
    #[test]
    fn a_damaged_frame_leaves_the_last_canvas() {
        let mut file = std::fs::read("tests/images/animated/random_lossy.webp").unwrap();
        let mut decoder = WebPDecoder::new(Cursor::new(&file[..])).unwrap();
        let mut first = vec![0; decoder.output_buffer_size().unwrap()];
        decoder.read_frame(&mut first).unwrap();

        // The second frame loses the end of its VP8 chunk, which comes after the
        // frame's chunk header and 16 bytes. The sizes stay consistent.
        let frame = decoder.animation.next_frame_start as usize;
        let read = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap());
        let (riff_size, frame_size, size) = (read(4), read(frame + 4), read(frame + 28));
        let cut = size / 4 * 2;
        let data = frame + 32;
        file.drain(data + (size - cut) as usize..data + size as usize);
        for (at, size) in [(4, riff_size), (frame + 4, frame_size), (frame + 28, size)] {
            file[at..at + 4].copy_from_slice(&(size - cut).to_le_bytes());
        }
        let mut decoder = WebPDecoder::new(Cursor::new(&file[..])).unwrap();
        let mut canvas = vec![0; first.len()];
        decoder.read_frame(&mut canvas).unwrap();
        for _ in 0..2 {
            decoder.read_frame(&mut canvas).unwrap_err();
            assert!(canvas == first);
        }
    }

    /// A red image of 2x2 pixels: the data of its VP8 chunk.
    const RED: [u8; 48] = [
        0xd0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x02, 0x00, 0x02, 0x00, 0x02, 0x00, 0x34, 0x25, 0xa0,
        0x02, 0x74, 0xba, 0x01, 0xf8, 0x00, 0x03, 0xb0, 0x00, 0xfe, 0xf0, 0xc4, 0x0b, 0xff, 0x20,
        0xb9, 0x61, 0x75, 0xc8, 0xd7, 0xff, 0x20, 0x3f, 0xe4, 0x07, 0xfc, 0x80, 0xff, 0xf8, 0xf2,
        0x00, 0x00, 0x00,
    ];

    /// A chunk that says it has `size` bytes.
    fn chunk(name: &[u8; 4], size: u32, data: &[u8]) -> Vec<u8> {
        [&name[..], &size.to_le_bytes(), data].concat()
    }

    /// A file with a canvas of `size` by `size` pixels.
    fn extended_file(riff_size: Option<u32>, animated: bool, size: u8, chunks: &[u8]) -> Vec<u8> {
        let header = [
            u8::from(animated) << 1,
            0,
            0,
            0,
            size - 1,
            0,
            0,
            size - 1,
            0,
            0,
        ];
        let body = [b"WEBP", &chunk(b"VP8X", 10, &header)[..], chunks].concat();
        chunk(b"RIFF", riff_size.unwrap_or(body.len() as u32), &body)
    }

    /// The frame of an animation with [`RED`] in it. `x` is in units of two
    /// pixels.
    fn red_frame(x: u8, size: u8) -> Vec<u8> {
        let fields = [x, 0, 0, 0, 0, 0, size - 1, 0, 0, size - 1, 0, 0, 7, 0, 0, 0];
        let data = [&fields[..], &chunk(b"VP8 ", 48, &RED)].concat();
        chunk(b"ANMF", data.len() as u32, &data)
    }

    fn animation(size: u8, frames: &[u8]) -> WebPDecoder<Cursor<Vec<u8>>> {
        let chunks = [&chunk(b"ANIM", 6, &[0; 6]), frames].concat();
        WebPDecoder::new(Cursor::new(extended_file(None, true, size, &chunks))).unwrap()
    }

    #[test]
    fn a_frame_has_to_be_inside_the_canvas() {
        let mut inside = animation(4, &red_frame(1, 2));
        assert_eq!(inside.read_frame(&mut [0; 48]).unwrap(), 7);
        for (canvas, x) in [(4, 2), (4, 0xff), (2, 1)] {
            let mut decoder = animation(canvas, &red_frame(x, 2));
            let mut buf = vec![9; decoder.output_buffer_size().unwrap()];
            assert!(matches!(
                decoder.read_frame(&mut buf),
                Err(DecodingError::FrameOutsideImage)
            ));
            assert!(buf.iter().all(|&v| v == 9));
        }
        // Nor may it be of another size than its image.
        assert!(
            animation(4, &red_frame(0, 4))
                .read_frame(&mut [0; 48])
                .is_err()
        );
    }

    #[test]
    fn a_buffer_of_another_size_is_an_error() {
        for len in [0, 11, 13, 16] {
            let mut decoder = animation(2, &red_frame(0, 2));
            let mut buf = vec![0; len];
            for result in [
                decoder.read_image(&mut buf),
                decoder.read_frame(&mut buf).map(|_| ()),
            ] {
                assert!(matches!(result, Err(DecodingError::ImageTooLarge)));
            }
            // It can still be read.
            decoder.read_frame(&mut [0; 12]).unwrap();
        }
    }

    #[test]
    fn a_frame_without_an_image_is_not_counted() {
        let empty = chunk(b"ANMF", 16, &[0; 16]);
        let mut decoder = animation(2, &[&empty[..], &empty, &red_frame(0, 2)].concat());
        assert_eq!(decoder.num_frames(), 1);
        decoder.read_frame(&mut [0; 12]).unwrap();
        assert!(matches!(
            decoder.read_frame(&mut [0; 12]),
            Err(DecodingError::NoMoreFrames)
        ));
    }

    /// Metadata that is said to go on after the end of the data.
    #[test]
    fn missing_metadata_is_an_error() {
        const SIZE: u32 = 0x7fff_0000;
        let chunks = [chunk(b"VP8 ", 48, &RED), chunk(b"EXIF", SIZE, b"Exif")].concat();
        let file = extended_file(Some(SIZE + 0x100), false, 2, &chunks);
        let mut decoder = WebPDecoder::new(Cursor::new(file)).unwrap();
        assert!(decoder.exif_metadata().is_err());
        decoder.read_image(&mut [0; 12]).unwrap();
    }

    #[test]
    fn add_with_overflow_size() {
        let bytes = vec![
            0x52, 0x49, 0x46, 0x46, 0xaf, 0x37, 0x80, 0x47, 0x57, 0x45, 0x42, 0x50, 0x6c, 0x64,
            0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xfb, 0x7e, 0x73, 0x00, 0x06, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65,
            0x40, 0xfb, 0xff, 0xff, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65,
            0x00, 0x00, 0x00, 0x00, 0x62, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x49,
            0x49, 0x54, 0x55, 0x50, 0x4c, 0x54, 0x59, 0x50, 0x45, 0x33, 0x37, 0x44, 0x4d, 0x46,
        ];

        let data = std::io::Cursor::new(bytes);

        let _ = WebPDecoder::new(data);
    }

    #[test]
    fn decode_2x2_single_color_image() {
        // Image data created from imagemagick and output of xxd:
        // $ convert -size 2x2 xc:#f00 red.webp
        // $ xxd -g 1 red.webp | head

        const NUM_PIXELS: usize = 2 * 2 * RGB_BPP;
        // 2x2 red pixel image
        let bytes = [
            0x52, 0x49, 0x46, 0x46, 0x3c, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x20, 0x30, 0x00, 0x00, 0x00, 0xd0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x02, 0x00,
            0x02, 0x00, 0x02, 0x00, 0x34, 0x25, 0xa0, 0x02, 0x74, 0xba, 0x01, 0xf8, 0x00, 0x03,
            0xb0, 0x00, 0xfe, 0xf0, 0xc4, 0x0b, 0xff, 0x20, 0xb9, 0x61, 0x75, 0xc8, 0xd7, 0xff,
            0x20, 0x3f, 0xe4, 0x07, 0xfc, 0x80, 0xff, 0xf8, 0xf2, 0x00, 0x00, 0x00,
        ];

        let mut data = [0; NUM_PIXELS];
        let mut decoder = WebPDecoder::new(std::io::Cursor::new(bytes)).unwrap();
        decoder.read_image(&mut data).unwrap();

        // All pixels are the same value
        let first_pixel = &data[..RGB_BPP];
        assert!(data.chunks_exact(3).all(|ch| ch.iter().eq(first_pixel)));
    }

    #[test]
    fn decode_3x3_single_color_image() {
        // Test that any odd pixel "tail" is decoded properly

        const NUM_PIXELS: usize = 3 * 3 * RGB_BPP;
        // 3x3 red pixel image
        let bytes = [
            0x52, 0x49, 0x46, 0x46, 0x3c, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x20, 0x30, 0x00, 0x00, 0x00, 0xd0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x03, 0x00,
            0x03, 0x00, 0x02, 0x00, 0x34, 0x25, 0xa0, 0x02, 0x74, 0xba, 0x01, 0xf8, 0x00, 0x03,
            0xb0, 0x00, 0xfe, 0xf0, 0xc4, 0x0b, 0xff, 0x20, 0xb9, 0x61, 0x75, 0xc8, 0xd7, 0xff,
            0x20, 0x3f, 0xe4, 0x07, 0xfc, 0x80, 0xff, 0xf8, 0xf2, 0x00, 0x00, 0x00,
        ];

        let mut data = [0; NUM_PIXELS];
        let mut decoder = WebPDecoder::new(std::io::Cursor::new(bytes)).unwrap();
        decoder.read_image(&mut data).unwrap();

        // All pixels are the same value
        let first_pixel = &data[..RGB_BPP];
        assert!(data.chunks_exact(3).all(|ch| ch.iter().eq(first_pixel)));
    }
}
