use byteorder_lite::{LittleEndian, ReadBytesExt};
use quick_error::quick_error;

use std::io::{self, BufRead, Cursor, Read, Seek};
use std::num::NonZeroU16;
use std::ops::Range;

use crate::dsp::dec::yuv::PixelFormat;
use crate::extended::{self, WebPExtendedInfo, decode_alpha_chunk};

use super::lossless::LosslessDecoder;
use super::lossy::{decode_pixels, decode_pixels_into};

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
            canvas: None,
        }
    }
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
}

impl Default for WebPDecodeOptions {
    fn default() -> Self {
        Self {
            lossy_upsampling: UpsamplingMethod::Bilinear,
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
    num_frames: u32,
    loop_count: LoopCount,
    loop_duration: u64,

    chunks: ChunkRanges,

    webp_decode_options: WebPDecodeOptions,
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
            animation: Default::default(),
            memory_limit: usize::MAX,
            is_lossy: false,
            has_alpha: false,
            loop_count: LoopCount::Times(NonZeroU16::new(1).unwrap()),
            loop_duration: 0,
            webp_decode_options,
        };
        decoder.read_data()?;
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

        let (chunk, chunk_size, chunk_size_rounded) = read_chunk_header(&mut self.r)?;
        let start = self.r.stream_position()?;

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
                let mut info = extended::read_extended_header(&mut self.r)?;
                self.width = info.canvas_width;
                self.height = info.canvas_height;

                let mut position = start + chunk_size_rounded;
                let max_position = position + riff_size.saturating_sub(12);
                self.r.seek(io::SeekFrom::Start(position))?;

                while position < max_position {
                    match read_chunk_header(&mut self.r) {
                        Ok((chunk, chunk_size, chunk_size_rounded)) => {
                            let range = position + 8..position + 8 + chunk_size;
                            position += 8 + chunk_size_rounded;

                            self.chunks.insert_first(chunk, range);

                            if chunk == WebPRiffChunk::ANMF {
                                self.num_frames += 1;
                                if chunk_size < 24 {
                                    return Err(DecodingError::InvalidChunkSize);
                                }

                                self.r.seek_relative(12)?;
                                let duration = self.r.read_u32::<LittleEndian>()? & 0xffffff;
                                self.loop_duration =
                                    self.loop_duration.wrapping_add(u64::from(duration));

                                // If the image is animated, the image data chunk will be inside the
                                // ANMF chunks, so we must inspect them to determine whether the
                                // image contains any lossy image data. VP8 chunks store lossy data
                                // and the spec says that lossless images SHOULD NOT contain ALPH
                                // chunks, so we treat both as indicators of lossy images.
                                if !self.is_lossy {
                                    let (subchunk, ..) = read_chunk_header(&mut self.r)?;
                                    if let WebPRiffChunk::VP8 | WebPRiffChunk::ALPH = subchunk {
                                        self.is_lossy = true;
                                    }
                                    self.r.seek_relative(chunk_size_rounded as i64 - 24)?;
                                } else {
                                    self.r.seek_relative(chunk_size_rounded as i64 - 16)?;
                                }

                                continue;
                            }

                            self.r.seek_relative(chunk_size_rounded as i64)?;
                        }
                        Err(DecodingError::IoError(e))
                            if e.kind() == io::ErrorKind::UnexpectedEof =>
                        {
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                }
                self.is_lossy = self.is_lossy || self.chunks.contains(WebPRiffChunk::VP8);

                // NOTE: We allow malformed images that have `info.icc_profile` set without a ICCP chunk,
                // because this is relatively common.
                if info.animation
                    && (!self.chunks.contains(WebPRiffChunk::ANIM)
                        || !self.chunks.contains(WebPRiffChunk::ANMF))
                    || info.exif_metadata && !self.chunks.contains(WebPRiffChunk::EXIF)
                    || info.xmp_metadata && !self.chunks.contains(WebPRiffChunk::XMP)
                    || !info.animation
                        && self.chunks.contains(WebPRiffChunk::VP8)
                            == self.chunks.contains(WebPRiffChunk::VP8L)
                {
                    return Err(DecodingError::ChunkMissing);
                }

                // Decode ANIM chunk.
                if info.animation {
                    match self.read_chunk(WebPRiffChunk::ANIM, 6) {
                        Ok(Some(chunk)) => {
                            let mut cursor = Cursor::new(chunk);
                            cursor.read_exact(&mut info.background_color_hint)?;
                            self.loop_count = match cursor.read_u16::<LittleEndian>()? {
                                0 => LoopCount::Forever,
                                n => LoopCount::Times(NonZeroU16::new(n).unwrap()),
                            };
                            self.animation.next_frame_start =
                                self.chunks.get(WebPRiffChunk::ANMF).unwrap().start - 8;
                        }
                        Ok(None) => return Err(DecodingError::ChunkMissing),
                        Err(DecodingError::MemoryLimitExceeded) => {
                            return Err(DecodingError::InvalidChunkSize);
                        }
                        Err(e) => return Err(e),
                    }
                }

                // If the image is animated, the image data chunk will be inside the ANMF chunks. We
                // store the ALPH, VP8, and VP8L chunks (as applicable) of the first frame so that we
                // can read them later.
                if let Some(range) = self.chunks.get(WebPRiffChunk::ANMF) {
                    let mut position = range.start + 16;
                    self.r.seek(io::SeekFrom::Start(position))?;
                    for _ in 0..2 {
                        let (subchunk, subchunk_size, subchunk_size_rounded) =
                            read_chunk_header(&mut self.r)?;
                        let subrange = position + 8..position + 8 + subchunk_size;
                        self.chunks.insert_first(subchunk, subrange);

                        position += 8 + subchunk_size_rounded;
                        if position + 8 > range.end {
                            break;
                        }
                    }
                }

                self.has_alpha = info.alpha;
                self.kind = ImageKind::Extended(info);
            }
            _ => return Err(DecodingError::ChunkHeaderInvalid(chunk.to_fourcc())),
        };

        Ok(())
    }

    /// Sets the maximum amount of memory that the decoder is allowed to allocate at once.
    ///
    /// TODO: Some allocations currently ignore this limit.
    pub fn set_memory_limit(&mut self, limit: usize) {
        self.memory_limit = limit;
    }

    /// Get the background color specified in the image file if the image is extended and animated webp.
    pub fn background_color_hint(&self) -> Option<[u8; 4]> {
        if let ImageKind::Extended(info) = &self.kind {
            Some(info.background_color_hint)
        } else {
            None
        }
    }

    /// Sets the background color if the image is an extended and animated webp.
    pub fn set_background_color(&mut self, color: [u8; 4]) -> Result<(), DecodingError> {
        if let ImageKind::Extended(info) = &mut self.kind {
            info.background_color = Some(color);
            Ok(())
        } else {
            Err(DecodingError::InvalidParameter(
                "Background color can only be set on animated webp".to_owned(),
            ))
        }
    }

    /// Returns the (width, height) of the image in pixels.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns whether the image has an alpha channel. If so, the pixel format is Rgba8 and
    /// otherwise Rgb8.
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
    pub fn output_buffer_size(&self) -> Option<usize> {
        let bytes_per_pixel = if self.has_alpha() { 4 } else { 3 };
        (self.width as usize)
            .checked_mul(self.height as usize)?
            .checked_mul(bytes_per_pixel)
    }

    /// Returns the raw bytes of the image. For animated images, this is the first frame.
    ///
    /// Fails with `ImageTooLarge` if `buf` has length different than `output_buffer_size()`
    pub fn read_image(&mut self, buf: &mut [u8]) -> Result<(), DecodingError> {
        if Some(buf.len()) != self.output_buffer_size() {
            return Err(DecodingError::ImageTooLarge);
        }

        if self.is_animated() {
            let saved = std::mem::take(&mut self.animation);
            self.animation.next_frame_start =
                self.chunks.get(WebPRiffChunk::ANMF).unwrap().start - 8;
            let result = self.read_next_frame(buf, false);
            self.animation = saved;
            result?;
        } else if let Some(range) = self.chunks.get(WebPRiffChunk::VP8L) {
            let (width, height, has_alpha) = (self.width, self.height, self.has_alpha);
            with_range(&mut self.r, range, |data| {
                let mut decoder = LosslessDecoder::new(data);
                if has_alpha {
                    decoder.decode_frame(width, height, false, buf)
                } else {
                    decoder.decode_frame_rgb(width, height, buf)
                }
            })?;
        } else {
            let range = self
                .chunks
                .get(WebPRiffChunk::VP8)
                .ok_or(DecodingError::ChunkMissing)?;
            let method = self.webp_decode_options.lossy_upsampling;
            let (width, height) = (self.width, self.height);
            let format = if self.has_alpha {
                PixelFormat::Rgba
            } else {
                PixelFormat::Rgb
            };
            with_range(&mut self.r, range, |data| {
                decode_pixels_into(data, width, height, format, method, buf)
            })?;

            if self.has_alpha {
                let range = self
                    .chunks
                    .get(WebPRiffChunk::ALPH)
                    .ok_or(DecodingError::ChunkMissing)?;
                with_range(&mut self.r, range, |data| {
                    decode_alpha_chunk(data, width, height, buf)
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
    /// # Panics
    ///
    /// Panics if the image is not animated.
    pub fn read_frame(&mut self, buf: &mut [u8]) -> Result<u32, DecodingError> {
        assert!(self.is_animated());
        assert_eq!(Some(buf.len()), self.output_buffer_size());
        self.read_next_frame(buf, true)
    }

    /// Reads the next frame. The one after it can be read only if
    /// `more_follow`, for which the canvas has to be kept.
    fn read_next_frame(&mut self, buf: &mut [u8], more_follow: bool) -> Result<u32, DecodingError> {
        if self.animation.next_frame == self.num_frames {
            return Err(DecodingError::NoMoreFrames);
        }
        let more_follow = more_follow && self.animation.next_frame + 1 < self.num_frames;

        let ImageKind::Extended(info) = &self.kind else {
            unreachable!()
        };

        self.r
            .seek(io::SeekFrom::Start(self.animation.next_frame_start))?;

        let anmf_size = match read_chunk_header(&mut self.r)? {
            (WebPRiffChunk::ANMF, size, _) if size >= 32 => size,
            _ => return Err(DecodingError::ChunkHeaderInvalid(*b"ANMF")),
        };

        // Read ANMF chunk
        let frame_x = extended::read_3_bytes(&mut self.r)? * 2;
        let frame_y = extended::read_3_bytes(&mut self.r)? * 2;
        let frame_width = extended::read_3_bytes(&mut self.r)? + 1;
        let frame_height = extended::read_3_bytes(&mut self.r)? + 1;
        if frame_width > 16384 || frame_height > 16384 {
            return Err(DecodingError::ImageTooLarge);
        }
        if frame_x + frame_width > self.width || frame_y + frame_height > self.height {
            return Err(DecodingError::FrameOutsideImage);
        }
        let duration = extended::read_3_bytes(&mut self.r)?;
        let frame_info = self.r.read_u8()?;
        let use_alpha_blending = frame_info & 0b00000010 == 0;
        let dispose = frame_info & 0b00000001 != 0;

        // Read normal bitstream now
        let (chunk, chunk_size, chunk_size_rounded) = read_chunk_header(&mut self.r)?;
        if chunk_size_rounded + 24 > anmf_size {
            return Err(DecodingError::ChunkHeaderInvalid(chunk.to_fourcc()));
        }

        // The frame is decoded to where the canvas goes in the end, if it fits
        // there. It does unless it has alpha and the file says it has none.
        let bytes_per_pixel = if self.has_alpha { 4 } else { 3 };
        let frame_bytes_per_pixel = match chunk {
            WebPRiffChunk::VP8 => bytes_per_pixel,
            _ => 4,
        };
        let frame_len = frame_width as usize * frame_height as usize * frame_bytes_per_pixel;
        let mut separate = (frame_len > buf.len()).then(Vec::new);

        let method = self.webp_decode_options.lossy_upsampling;
        let r = &mut self.r;
        let decoded = match chunk {
            WebPRiffChunk::VP8 => with_data(r, chunk_size, |data| {
                let format = if frame_bytes_per_pixel == 4 {
                    PixelFormat::Rgba
                } else {
                    PixelFormat::Rgb
                };
                let frame = &mut buf[..frame_len];
                decode_pixels_into(data, frame_width, frame_height, format, method, frame)
            })
            .map(|()| (false, false)),
            WebPRiffChunk::VP8L => with_data(r, chunk_size, |data| {
                let frame = match &mut separate {
                    Some(frame) => {
                        set_len(frame, frame_len);
                        &mut frame[..]
                    }
                    None => &mut buf[..frame_len],
                };
                LosslessDecoder::new(data).decode_frame(frame_width, frame_height, false, frame)?;
                // The bit of the header that says whether alpha is used. It
                // does not change the pixels.
                Ok((true, data.get(4).is_some_and(|bits| bits & 0x10 != 0)))
            }),
            WebPRiffChunk::ALPH => {
                let sizes = (chunk_size, chunk_size_rounded);
                read_frame_with_alpha(r, sizes, anmf_size, |data, part| {
                    let (width, height, format) = (frame_width, frame_height, PixelFormat::Rgba);
                    match (part, &mut separate) {
                        (FramePart::Color, Some(frame)) => {
                            decode_pixels(data, width, height, format, method, frame)
                        }
                        (FramePart::Color, None) => {
                            let frame = &mut buf[..frame_len];
                            decode_pixels_into(data, width, height, format, method, frame)
                        }
                        (FramePart::Alpha, separate) => {
                            let frame = match separate {
                                Some(frame) => &mut frame[..],
                                None => &mut buf[..frame_len],
                            };
                            decode_alpha_chunk(data, width, height, frame)
                        }
                    }
                })
                .map(|()| (true, true))
            }
            _ => return Err(DecodingError::ChunkHeaderInvalid(chunk.to_fourcc())),
        };
        // Whether there can be alpha in the pixels, and whether the file says so.
        let (frame_has_alpha, alpha_is_used) = match decoded {
            Ok(alpha) => alpha,
            Err(error) => {
                // In place of the part of the frame that was decoded.
                match &self.animation.canvas {
                    Some(canvas) => extended::copy_canvas(canvas, buf, bytes_per_pixel),
                    None => buf.fill(0),
                }
                return Err(error);
            }
        };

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
            || (is_full && !(alpha_is_used && use_alpha_blending))
            || (animation.dispose_next_frame
                && (previous_size == canvas_size || animation.previous_frame_was_key));

        // A frame is not blended with an empty canvas. Its transparent pixels
        // keep their colors then. A canvas with a background color is not empty.
        let background_color = info.background_color.unwrap_or([0; 4]);
        let on_empty_canvas = is_key && background_color == [0; 4];
        let blend = frame_has_alpha && use_alpha_blending && !on_empty_canvas;
        // A frame that replaces the canvas is what comes out.
        let is_canvas = is_full && !blend && frame_bytes_per_pixel == bytes_per_pixel;

        if more_follow || !is_canvas {
            // The previous frame's disposal clears its area, whatever this frame holds.
            // The canvas is always RGBA, so transparent black is used without a background color.
            let clear_color = (self.animation.dispose_next_frame).then_some(background_color);

            // fill starting canvas with clear color
            let canvas = self.animation.canvas.get_or_insert_with(|| {
                let mut canvas = vec![0; self.width as usize * self.height as usize * 4];
                if let Some(color) = info.background_color {
                    canvas.as_chunks_mut().0.fill(color);
                }
                canvas
            });
            let frame = separate.as_deref().unwrap_or_else(|| &buf[..frame_len]);
            extended::composite_frame(
                canvas,
                self.width,
                self.height,
                clear_color,
                frame,
                frame_x,
                frame_y,
                frame_width,
                frame_height,
                frame_bytes_per_pixel == 4,
                blend,
                self.animation.previous_frame_width,
                self.animation.previous_frame_height,
                self.animation.previous_frame_x_offset,
                self.animation.previous_frame_y_offset,
            );
            if !is_canvas {
                extended::copy_canvas(canvas, buf, bytes_per_pixel);
            }
        }
        if !more_follow {
            self.animation.canvas = None;
        }

        self.animation.previous_frame_width = frame_width;
        self.animation.previous_frame_height = frame_height;
        self.animation.previous_frame_x_offset = frame_x;
        self.animation.previous_frame_y_offset = frame_y;

        self.animation.dispose_next_frame = dispose;
        self.animation.previous_frame_was_key = is_key;
        self.animation.next_frame_start += anmf_size + 8;
        self.animation.next_frame += 1;

        Ok(duration)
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
        self.animation = AnimationState {
            next_frame_start: self.chunks.get(WebPRiffChunk::ANMF).unwrap().start - 8,
            ..Default::default()
        };
    }

    /// Sets the upsampling method that is used in lossy decoding
    pub fn set_lossy_upsampling(&mut self, upsampling_method: UpsamplingMethod) {
        self.webp_decode_options.lossy_upsampling = upsampling_method;
    }
}

/// The two parts of a lossy frame with alpha.
enum FramePart {
    Color,
    Alpha,
}

/// Calls `decode` with the VP8 chunk that follows an ALPH chunk, then with the
/// ALPH chunk itself. The reader is at the data of the latter, whose size
/// comes as it is and as rounded up.
fn read_frame_with_alpha<R: BufRead + Seek>(
    r: &mut R,
    (alpha_size, alpha_size_rounded): (u64, u64),
    anmf_size: u64,
    mut decode: impl FnMut(&[u8], FramePart) -> Result<(), DecodingError>,
) -> Result<(), DecodingError> {
    if alpha_size_rounded + 32 > anmf_size {
        return Err(DecodingError::ChunkHeaderInvalid(*b"ALPH"));
    }
    let alpha_start = r.stream_position()?;

    // read opaque
    r.seek(io::SeekFrom::Start(alpha_start + alpha_size_rounded))?;
    let (next_chunk, next_chunk_size, _) = read_chunk_header(&mut *r)?;
    if alpha_size + next_chunk_size + 32 > anmf_size {
        return Err(DecodingError::ChunkHeaderInvalid(next_chunk.to_fourcc()));
    }
    with_data(r, next_chunk_size, |data| decode(data, FramePart::Color))?;

    // read alpha
    with_range(r, alpha_start..alpha_start + alpha_size, |data| {
        decode(data, FramePart::Alpha)
    })
}

/// Calls `decode` with the part of the file in `range`, or as much of it as
/// there is.
fn with_range<R: BufRead + Seek, T>(
    r: &mut R,
    range: Range<u64>,
    decode: impl FnOnce(&[u8]) -> Result<T, DecodingError>,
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
    decode: impl FnOnce(&[u8]) -> Result<T, DecodingError>,
) -> Result<T, DecodingError> {
    // An error here comes again when reading, unless it is worth a retry.
    if let Ok(buffered) = r.fill_buf()
        && let Ok(len) = usize::try_from(len)
        && let Some(data) = buffered.get(..len)
    {
        return decode(data);
    }
    // The length is not to be trusted, so the buffer grows with what is read.
    let mut data = Vec::new();
    r.take(len).read_to_end(&mut data)?;
    decode(&data)
}

/// Sets the length of a buffer whose contents do not matter.
pub(crate) fn set_len(buf: &mut Vec<u8>, len: usize) {
    if buf.capacity() < len {
        // Frees the old one first. Zeros come cheaper from the allocator.
        *buf = Vec::new();
        *buf = vec![0; len];
    } else {
        buf.resize(len, 0);
    }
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

        // The size of the VP8 chunk comes after the frame's chunk header and 16
        // bytes, and the chunk's name.
        let size = decoder.animation.next_frame_start as usize + 28;
        file[size..size + 4].copy_from_slice(&3000u32.to_le_bytes());
        let mut decoder = WebPDecoder::new(Cursor::new(&file[..])).unwrap();
        let mut canvas = vec![0; first.len()];
        decoder.read_frame(&mut canvas).unwrap();
        for _ in 0..2 {
            decoder.read_frame(&mut canvas).unwrap_err();
            assert!(canvas == first);
        }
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
