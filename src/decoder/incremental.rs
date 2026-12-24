//! Decoding a still image while its file arrives.

use std::io;

use super::format::{Output, Window};
use super::memory::{self, Budget};
use super::{DecodingError, MAX_CHUNK_PAYLOAD, OutputFormat, VP8X_CHUNK_SIZE, WebPDecodeOptions};
use crate::decode::DecodeLimits;
use crate::extended::{self, AlphaDecoder};
use crate::lossless::{ChunkData, LosslessImage};
use crate::lossy::{self, LossyImage};

/// Whether an [`IncrementalDecoder`] needs more data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IncrementalStatus {
    /// All that there is was used, and the image is not finished.
    NeedsData,
    /// All rows are decoded. What follows in the file makes no difference.
    Complete,
}

/// Decodes a still image while its file arrives, for example over a network.
///
/// Each piece of the file is given to [`append`](Self::append), in order and of
/// any size. The rows that are finished are in [`rows`](Self::rows) from then on,
/// and do not change any more. Once the image is complete they are those that
/// [`WebPDecoder::read_image`](crate::WebPDecoder::read_image) gives for the whole
/// file.
///
/// If the file is in one buffer that grows, [`update`](Self::update) takes that
/// instead, which saves a copy of what is not used yet.
///
/// The decoder goes on where it stopped, whatever the size of the pieces. It
/// keeps the pixels, what it needs to decode a few rows, and as much of the file
/// as is still needed: for a lossy image a few bytes, or everything from the
/// first unfinished part on if the encoder has split it. Alpha is kept as it is
/// in the file until it is used.
///
/// How soon rows come out depends on the file. In a lossy image the borders
/// between blocks are smoothed and colors interpolated, so that the last rows of
/// what was decoded wait for the next 16. A lossless image begins with tables
/// that apply to all of it, which have to be there first.
///
/// Animations are refused with [`DecodingError::UnsupportedFeature`], as they are
/// by libwebp's incremental decoder. Metadata is passed over.
///
/// ```
/// use std::io::Read;
/// use webp_turbo::{DecodingError, IncrementalDecoder, IncrementalStatus};
///
/// fn show(mut source: impl Read) -> Result<Vec<u8>, DecodingError> {
///     let mut decoder = IncrementalDecoder::new();
///     let mut piece = [0; 4096];
///     let mut shown = 0;
///     loop {
///         let len = source.read(&mut piece)?;
///         if len == 0 {
///             // The file ends before the image does, unless this succeeds.
///             decoder.finish()?;
///             break;
///         }
///         let status = decoder.append(&piece[..len])?;
///         if decoder.num_rows() > shown {
///             // Draw the rows from `shown` on, which are in `decoder.rows()`.
///             shown = decoder.num_rows();
///         }
///         if status == IncrementalStatus::Complete {
///             break;
///         }
///     }
///     Ok(decoder.into_pixels())
/// }
/// # let file = std::fs::File::open("tests/images/gallery1/1.webp")?;
/// # assert_eq!(show(file)?.len(), 550 * 368 * 3);
/// # Ok::<(), DecodingError>(())
/// ```
pub struct IncrementalDecoder {
    options: WebPDecodeOptions,
    memory_limit: usize,
    /// How the data comes, once it has.
    source: Option<Source>,
    /// How much of the file has come.
    len: usize,
    /// The first byte of the file that is still needed. There may be none yet.
    first_byte: usize,
    /// What is kept of the file, of which the first `num_used` bytes are not
    /// needed any more.
    input: Vec<u8>,
    num_used: usize,

    stage: Stage,
    /// The width and height of the image.
    size: Option<(u32, u32)>,
    output: Option<(OutputFormat, Output)>,
    /// All the pixels of the output, once there are any.
    pixels: Vec<u8>,
    num_rows: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Append,
    Update,
}

/// What comes next in the file.
enum Stage {
    /// The headers of the file and of its first chunk.
    Start,
    /// A chunk of a file with a VP8X chunk.
    Chunks {
        riff_end: u64,
        has_alpha: bool,
        alpha: Option<Vec<u8>>,
    },
    /// The rest of an ALPH chunk, of which `data` has the first bytes.
    Alpha {
        riff_end: u64,
        data: Vec<u8>,
        size: usize,
    },
    /// The first bytes of the image's chunk.
    Headers(Chunk),
    Image(Chunk, Image),
    Complete,
    /// After an error.
    Failed,
}

/// The chunk with the image.
struct Chunk {
    is_lossy: bool,
    /// Where its data is in the file.
    start: usize,
    end: usize,
    /// What the VP8X chunk says, or that there is an ALPH chunk.
    has_alpha: bool,
    /// The data of the ALPH chunk.
    alpha: Option<Vec<u8>>,
    /// How much data there has to be to read the headers, as far as is known.
    needed: usize,
    /// The memory that decoding takes, once it started.
    memory: usize,
}

enum Image {
    Lossy(Box<LossyImage>, Option<(Vec<u8>, AlphaDecoder)>),
    Lossless(Box<LosslessImage>),
}

/// The part of the file that is there.
#[derive(Clone, Copy)]
struct Data<'a> {
    bytes: &'a [u8],
    /// Where `bytes` starts in the file.
    base: usize,
    /// Whether the file has no more.
    is_last: bool,
    /// The memory that `bytes` are kept in, if the decoder does that.
    held: usize,
}

impl<'a> Data<'a> {
    const fn end(&self) -> usize {
        self.base + self.bytes.len()
    }

    /// `len` bytes of the file from `start` on, if they are there.
    fn get(&self, start: usize, len: usize) -> Option<&'a [u8]> {
        let start = start.checked_sub(self.base)?;
        self.bytes.get(start..start.checked_add(len)?)
    }

    /// What there is of a chunk.
    fn chunk(&self, start: usize, end: usize) -> ChunkData<'a> {
        let last = self.end().min(end).saturating_sub(self.base);
        let first = start.saturating_sub(self.base).min(last);
        ChunkData {
            bytes: &self.bytes[first..last],
            base: (self.base + first).saturating_sub(start),
        }
    }
}

fn unexpected_end() -> DecodingError {
    io::Error::from(io::ErrorKind::UnexpectedEof).into()
}

/// The name and size of the chunk whose header this is.
fn chunk_header(header: &[u8]) -> ([u8; 4], u64) {
    let (name, size) = header.split_at(4);
    let size = u32::from_le_bytes([size[0], size[1], size[2], size[3]]);
    ([name[0], name[1], name[2], name[3]], size.into())
}

/// A place in the file. Where a `usize` cannot hold it, no data gets there.
fn place(position: u64) -> usize {
    usize::try_from(position).unwrap_or(usize::MAX)
}

impl Default for IncrementalDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl IncrementalDecoder {
    /// A decoder for one file.
    #[must_use]
    pub fn new() -> Self {
        Self::new_with_options(WebPDecodeOptions::default())
    }

    /// A decoder for one file that decodes it as `options` say.
    ///
    /// Whether a [part of the image](WebPDecodeOptions::crop) is inside it is
    /// known once its size is.
    #[must_use]
    pub fn new_with_options(options: WebPDecodeOptions) -> Self {
        Self {
            options,
            memory_limit: usize::MAX,
            source: None,
            len: 0,
            first_byte: 0,
            input: Vec::new(),
            num_used: 0,
            stage: Stage::Start,
            size: None,
            output: None,
            pixels: Vec::new(),
            num_rows: 0,
        }
    }

    /// Sets the most bytes of memory that the decoder may take. There is no
    /// limit by default.
    ///
    /// Everything counts that the decoder holds: the pixels, what it keeps of the
    /// file, and what decoding takes. An image that needs more fails with
    /// [`DecodingError::MemoryLimitExceeded`].
    pub fn set_memory_limit(&mut self, limit: usize) {
        self.memory_limit = limit;
    }

    /// Takes the next piece of the file and decodes as far as possible.
    ///
    /// After an error, which is one that the image has whatever follows, the
    /// decoder takes no more data. The rows that were finished stay.
    pub fn append(&mut self, data: &[u8]) -> Result<IncrementalStatus, DecodingError> {
        self.set_source(Source::Append)?;
        let result = self.append_data(data);
        self.finish_step(result)
    }

    /// Takes all of the file that there is so far, and decodes as far as
    /// possible.
    ///
    /// `data` starts with what it was the last time. It cannot be used together
    /// with [`append`](Self::append), whose errors it has.
    pub fn update(&mut self, data: &[u8]) -> Result<IncrementalStatus, DecodingError> {
        self.set_source(Source::Update)?;
        if data.len() < self.len {
            return Err(DecodingError::InvalidParameter(
                "The file is shorter than it was".to_owned(),
            ));
        }
        self.len = data.len();
        let result = self.advance(Data {
            bytes: data,
            base: 0,
            is_last: false,
            held: 0,
        });
        self.finish_step(result)
    }

    /// Says that there is no more data.
    ///
    /// If the image is not complete, that is an error, unless
    /// [`WebPDecoder`](crate::WebPDecoder) accepts a file that ends here: only
    /// bytes that make no difference may be missing. After
    /// [`update`](Self::update) none may.
    pub fn finish(&mut self) -> Result<(), DecodingError> {
        if matches!(self.stage, Stage::Complete) {
            return Ok(());
        }
        self.check_failed()?;
        let result = if self.source == Some(Source::Update) {
            Err(unexpected_end())
        } else {
            let input = std::mem::take(&mut self.input);
            let bytes = &input[self.num_used..];
            self.advance(Data {
                bytes,
                base: self.len - bytes.len(),
                is_last: true,
                held: input.capacity(),
            })
        };
        match self.finish_step(result)? {
            IncrementalStatus::Complete => Ok(()),
            IncrementalStatus::NeedsData => {
                self.stage = Stage::Failed;
                Err(unexpected_end())
            }
        }
    }

    /// The width and height of the image, once they are known. A
    /// [part to decode](WebPDecodeOptions::crop) does not change them.
    #[must_use]
    pub const fn dimensions(&self) -> Option<(u32, u32)> {
        self.size
    }

    /// The width and height in pixels of what is decoded, the image or
    /// [a part of it](WebPDecodeOptions::crop), once they are known.
    #[must_use]
    pub fn output_dimensions(&self) -> Option<(u32, u32)> {
        let (_, output) = self.output?;
        Some((output.window.width as u32, output.window.height as u32))
    }

    /// The layout of the pixels, once it is known. Unless it was
    /// [chosen](WebPDecodeOptions::output_format), it is [`OutputFormat::Rgba`] if
    /// the image has alpha and [`OutputFormat::Rgb`] if not.
    #[must_use]
    pub fn output_format(&self) -> Option<OutputFormat> {
        self.output.map(|(format, _)| format)
    }

    /// How many rows are finished, from the top.
    #[must_use]
    pub const fn num_rows(&self) -> u32 {
        self.num_rows as u32
    }

    /// The pixels of the rows that are finished, without padding.
    #[must_use]
    pub fn rows(&self) -> &[u8] {
        &self.pixels[..self.len_of_rows()]
    }

    /// The pixels of the rows that are finished, which is all of them if the image
    /// is complete.
    #[must_use]
    pub fn into_pixels(mut self) -> Vec<u8> {
        self.pixels.truncate(self.len_of_rows());
        self.pixels
    }

    fn len_of_rows(&self) -> usize {
        self.output
            .map_or(0, |(_, output)| self.num_rows * output.stride())
    }

    fn check_failed(&self) -> Result<(), DecodingError> {
        if matches!(self.stage, Stage::Failed) {
            return Err(DecodingError::InvalidParameter(
                "There was an error before".to_owned(),
            ));
        }
        Ok(())
    }

    fn set_source(&mut self, source: Source) -> Result<(), DecodingError> {
        self.check_failed()?;
        if *self.source.get_or_insert(source) != source {
            return Err(DecodingError::InvalidParameter(
                "Data was both appended and updated".to_owned(),
            ));
        }
        Ok(())
    }

    /// Frees what is not needed any more after the last step or an error.
    fn finish_step(
        &mut self,
        result: Result<(), DecodingError>,
    ) -> Result<IncrementalStatus, DecodingError> {
        if result.is_err() {
            self.stage = Stage::Failed;
        }
        if matches!(self.stage, Stage::Failed | Stage::Complete) {
            self.input = Vec::new();
            self.num_used = 0;
        }
        result?;
        Ok(match self.stage {
            Stage::Complete => IncrementalStatus::Complete,
            _ => IncrementalStatus::NeedsData,
        })
    }

    fn append_data(&mut self, data: &[u8]) -> Result<(), DecodingError> {
        if matches!(self.stage, Stage::Complete) {
            return Ok(());
        }
        let base = self.len;
        self.len = base
            .checked_add(data.len())
            .ok_or(DecodingError::ImageTooLarge)?;
        if self.input.is_empty() {
            // Most of it may not have to be kept.
            self.advance(Data {
                bytes: data,
                base,
                is_last: false,
                held: 0,
            })?;
            if matches!(self.stage, Stage::Complete) {
                return Ok(());
            }
            let used = self.first_byte.saturating_sub(base).min(data.len());
            return self.keep(&data[used..]);
        }

        self.keep(data)?;
        let input = std::mem::take(&mut self.input);
        let bytes = &input[self.num_used..];
        let base = self.len - bytes.len();
        let result = self.advance(Data {
            bytes,
            base,
            is_last: false,
            held: input.capacity(),
        });
        let used = self.first_byte.saturating_sub(base).min(bytes.len());
        if used < bytes.len() {
            self.num_used += used;
            self.input = input;
        } else {
            self.num_used = 0;
        }
        result
    }

    /// Adds to what is kept of the file.
    fn keep(&mut self, data: &[u8]) -> Result<(), DecodingError> {
        let (len, capacity) = (self.input.len(), self.input.capacity());
        if data.len() > capacity - len {
            // Only once half of it is free, so that a byte is moved rarely.
            if self.num_used >= len - self.num_used {
                self.input.drain(..self.num_used);
                self.num_used = 0;
            }
            let least = self.input.len() + data.len();
            if least > capacity {
                let left = self.memory_limit.saturating_sub(self.memory_held());
                // The old one is there until its bytes are moved.
                if least > left {
                    return Err(DecodingError::MemoryLimitExceeded);
                }
                let new = least.max(2 * capacity).min(left);
                self.input
                    .try_reserve_exact(new - self.input.len())
                    .map_err(|_| DecodingError::MemoryLimitExceeded)?;
            }
        }
        self.input.extend_from_slice(data);
        Ok(())
    }

    /// The memory that is taken now, or was promised to a decoder, but for what
    /// a stage has that is not in its place at the moment.
    fn memory_held(&self) -> usize {
        let alpha = |alpha: &Option<Vec<u8>>| alpha.as_ref().map_or(0, Vec::capacity);
        let decoding = match &self.stage {
            Stage::Chunks { alpha: data, .. } => alpha(data),
            Stage::Alpha { data, .. } => data.capacity(),
            Stage::Headers(chunk) => alpha(&chunk.alpha),
            Stage::Image(chunk, _) => chunk.memory,
            Stage::Start | Stage::Complete | Stage::Failed => 0,
        };
        self.input
            .capacity()
            .saturating_add(self.pixels.capacity())
            .saturating_add(decoding)
    }

    /// Does all that can be done with the data there is.
    fn advance(&mut self, data: Data<'_>) -> Result<(), DecodingError> {
        loop {
            // An error leaves this.
            self.stage = match std::mem::replace(&mut self.stage, Stage::Failed) {
                Stage::Start => match self.read_start(&data)? {
                    Some(stage) => stage,
                    None => return self.wait(Stage::Start, &data),
                },
                Stage::Chunks {
                    riff_end,
                    has_alpha,
                    alpha,
                } => match self.read_chunk(riff_end, has_alpha, alpha, &data)? {
                    (stage, true) => stage,
                    (stage, false) => return self.wait(stage, &data),
                },
                Stage::Alpha {
                    riff_end,
                    data: alpha,
                    size,
                } => match self.read_alpha(riff_end, alpha, size, &data)? {
                    stage @ Stage::Alpha { .. } => return self.wait(stage, &data),
                    stage => stage,
                },
                Stage::Headers(chunk) => match self.read_headers(chunk, &data)? {
                    stage @ Stage::Headers(_) => return self.wait(stage, &data),
                    stage => stage,
                },
                Stage::Image(chunk, image) => {
                    self.stage = self.decode(chunk, image, &data)?;
                    return Ok(());
                }
                stage => {
                    self.stage = stage;
                    return Ok(());
                }
            }
        }
    }

    /// Goes on with `stage` when there is more data.
    fn wait(&mut self, stage: Stage, data: &Data<'_>) -> Result<(), DecodingError> {
        if data.is_last {
            return Err(match stage {
                Stage::Chunks { .. } | Stage::Alpha { .. } => DecodingError::ChunkMissing,
                _ => unexpected_end(),
            });
        }
        self.stage = stage;
        Ok(())
    }

    /// Reads the headers of the file and its first chunk, and all of a VP8X chunk.
    /// `None` if they are not there yet.
    fn read_start(&mut self, data: &Data<'_>) -> Result<Option<Stage>, DecodingError> {
        let Some(header) = data.get(0, 12) else {
            return Ok(None);
        };
        let (name, riff_size) = chunk_header(header);
        if name != *b"RIFF" {
            return Err(DecodingError::ChunkHeaderInvalid(name));
        }
        if header[8..] != *b"WEBP" {
            let name = [header[8], header[9], header[10], header[11]];
            return Err(DecodingError::WebpSignatureInvalid(name));
        }
        // There has to be room for the signature and the header of a chunk.
        if !(12..=MAX_CHUNK_PAYLOAD).contains(&riff_size) {
            return Err(DecodingError::InvalidChunkSize);
        }
        let Some(header) = data.get(12, 8) else {
            return Ok(None);
        };
        let (name, size) = chunk_header(header);
        let start = 20;
        let riff_end = 8 + riff_size;
        if start + size > riff_end {
            return Err(DecodingError::InvalidChunkSize);
        }
        match &name {
            b"VP8 " | b"VP8L" => {
                self.first_byte = place(start);
                Ok(Some(Stage::Headers(Chunk {
                    is_lossy: name == *b"VP8 ",
                    start: place(start),
                    end: place(start + size),
                    has_alpha: false,
                    alpha: None,
                    needed: 0,
                    memory: 0,
                })))
            }
            b"VP8X" => {
                if size != VP8X_CHUNK_SIZE {
                    return Err(DecodingError::InvalidChunkSize);
                }
                let Some(mut fields) = data.get(place(start), size as usize) else {
                    return Ok(None);
                };
                let info = extended::read_extended_header(&mut fields)?;
                if info.animation {
                    return Err(DecodingError::UnsupportedFeature(
                        "Incremental decoding of animations".to_owned(),
                    ));
                }
                self.size = Some((info.canvas_width, info.canvas_height));
                self.first_byte = place(start + size);
                Ok(Some(Stage::Chunks {
                    riff_end,
                    has_alpha: info.alpha,
                    alpha: None,
                }))
            }
            _ => Err(DecodingError::ChunkHeaderInvalid(name)),
        }
    }

    /// Reads the header of the chunk at `first_byte`.
    /// Returns whether it was there, and what comes next.
    fn read_chunk(
        &mut self,
        riff_end: u64,
        has_alpha: bool,
        alpha: Option<Vec<u8>>,
        data: &Data<'_>,
    ) -> Result<(Stage, bool), DecodingError> {
        let position = self.first_byte as u64;
        if position >= riff_end {
            return Err(DecodingError::ChunkMissing);
        }
        if position + 8 > riff_end {
            return Err(DecodingError::InvalidChunkSize);
        }
        let mut stage = Stage::Chunks {
            riff_end,
            has_alpha,
            alpha,
        };
        let Some(header) = data.get(self.first_byte, 8) else {
            return Ok((stage, false));
        };
        let (name, size) = chunk_header(header);
        let start = position + 8;
        let next = start + size + size % 2;
        if size > MAX_CHUNK_PAYLOAD || next > riff_end {
            return Err(DecodingError::InvalidChunkSize);
        }
        let is_image = matches!(&name, b"VP8 " | b"VP8L");
        // Alpha is not read if the pixels have none.
        let reads_alpha = self
            .options
            .output_format
            .is_none_or(OutputFormat::has_alpha);
        if name == *b"ALPH" && reads_alpha {
            self.first_byte = place(start);
            // The last one counts.
            stage = Stage::Alpha {
                riff_end,
                data: Vec::new(),
                size: place(size),
            };
            return Ok((stage, true));
        } else if is_image
            && let Stage::Chunks {
                alpha, has_alpha, ..
            } = stage
        {
            self.first_byte = place(start);
            stage = Stage::Headers(Chunk {
                is_lossy: name == *b"VP8 ",
                start: place(start),
                end: place(start + size),
                has_alpha,
                // A lossless image has its own.
                alpha: alpha.filter(|_| name == *b"VP8 "),
                needed: 0,
                memory: 0,
            });
            return Ok((stage, true));
        }
        self.first_byte = place(next);
        Ok((stage, true))
    }

    /// Copies what there is of an ALPH chunk behind what `alpha` has. Returns
    /// [`Stage::Alpha`] if that is not all.
    fn read_alpha(
        &mut self,
        riff_end: u64,
        mut alpha: Vec<u8>,
        size: usize,
        data: &Data<'_>,
    ) -> Result<Stage, DecodingError> {
        let left = size - alpha.len();
        let end = self.first_byte.saturating_add(left);
        let bytes = data.chunk(self.first_byte, end).bytes;
        let least = alpha.len() + bytes.len();
        if least > alpha.capacity() {
            // The size is not to be trusted, so the buffer grows with what comes.
            let new = least.max(2 * alpha.capacity()).min(size);
            let held = self.memory_held().saturating_add(data.held);
            let left = self.memory_limit.saturating_sub(held);
            if new > left.saturating_sub(alpha.capacity()) {
                return Err(DecodingError::MemoryLimitExceeded);
            }
            alpha
                .try_reserve_exact(new - alpha.len())
                .map_err(|_| DecodingError::MemoryLimitExceeded)?;
        }
        alpha.extend_from_slice(bytes);
        self.first_byte += bytes.len();
        if alpha.len() < size {
            return Ok(Stage::Alpha {
                riff_end,
                data: alpha,
                size,
            });
        }
        self.first_byte = self.first_byte.saturating_add(size % 2);
        Ok(Stage::Chunks {
            riff_end,
            has_alpha: true,
            alpha: Some(alpha),
        })
    }

    /// Reads what is in front of the pixels in the chunk of the image. Returns
    /// [`Stage::Headers`] if that is not there yet.
    fn read_headers(&mut self, mut chunk: Chunk, data: &Data<'_>) -> Result<Stage, DecodingError> {
        let len = chunk.end - chunk.start;
        let bytes = data.chunk(chunk.start, chunk.end).bytes;
        let is_complete = data.is_last || bytes.len() == len;
        if !is_complete && bytes.len() < chunk.needed {
            return Ok(Stage::Headers(chunk));
        }

        let output = match self.output {
            Some((_, output)) => output,
            None => {
                let least = if chunk.is_lossy { 10 } else { 5 };
                if !is_complete && bytes.len() < least {
                    return Ok(Stage::Headers(chunk));
                }
                self.read_size(&chunk, bytes)?
            }
        };
        let (width, height) = self.size.ok_or(DecodingError::InconsistentImageSizes)?;
        let output_len = output.len()?;

        // What is left for decoding.
        let (rows, window) = (output.window.bottom() as u32, output.window);
        let least = if chunk.is_lossy {
            let alpha = (chunk.alpha.as_ref()).map_or(0, |data| {
                memory::alpha(width, rows, data.first().copied().unwrap_or(0))
            });
            let frame = size_of::<LossyImage>() + size_of::<AlphaDecoder>();
            memory::lossy(width, window.width as u32) + frame as u64 + alpha
        } else {
            memory::lossless(width, rows) + size_of::<LosslessImage>() as u64
        };
        let alpha_len = chunk.alpha.as_ref().map_or(0, Vec::capacity);
        let held = (self.memory_held() as u64)
            .saturating_add((data.held + alpha_len) as u64)
            .saturating_add(output_len as u64);
        let limit = self.memory_limit;
        let mut budget = if limit == usize::MAX {
            Budget::UNLIMITED
        } else {
            memory::budget(
                DecodeLimits::new(u64::MAX).with_max_memory(limit as u64),
                held,
                least,
            )?
        };
        let before = budget.left();

        let image = if chunk.is_lossy {
            let method = self.options.lossy_upsampling;
            let Some(image) = LossyImage::new(bytes, len, width, height, &output, method)? else {
                return Ok(Stage::Headers(chunk));
            };
            budget.take::<LossyImage>(1)?;
            budget.take::<u8>(memory::lossy(width, window.width as u32) as usize)?;
            budget.take::<u8>(image.copied())?;
            let alpha = match chunk.alpha.take() {
                Some(data) => {
                    let decoder = AlphaDecoder::new(&data, width, height, output, budget)?;
                    budget = decoder.memory_left();
                    Some((data, decoder))
                }
                None => None,
            };
            Image::Lossy(Box::new(image), alpha)
        } else {
            // The codes have to be there as a whole, and nothing says how long
            // they are. An eighth of the data has to come first, as in libwebp,
            // and then an eighth more for each new try, so that all of them
            // together take a time proportional to the data.
            let have = bytes.len();
            if !is_complete && have < (len / 8).max(8) {
                chunk.needed = (len / 8).max(8);
                return Ok(Stage::Headers(chunk));
            }
            budget.take::<LosslessImage>(1)?;
            let image = LosslessImage::new(bytes, is_complete, width, height, output, budget)?;
            let Some(image) = image else {
                chunk.needed = have + (have / 8).max(1);
                return Ok(Stage::Headers(chunk));
            };
            budget = image.memory_left();
            Image::Lossless(Box::new(image))
        };
        // From here on, what decoding takes.
        chunk.memory = (before - budget.left()).saturating_add(alpha_len);
        memory::set_len(&mut self.pixels, output_len)?;
        Ok(Stage::Image(chunk, image))
    }

    /// Finds out what the output is from the start of the image.
    fn read_size(&mut self, chunk: &Chunk, bytes: &[u8]) -> Result<Output, DecodingError> {
        let mut has_alpha = chunk.has_alpha;
        let size = if chunk.is_lossy {
            lossy::frame_size(bytes)?
        } else {
            let (&[signature, a, b, c, d], _) = bytes
                .split_first_chunk::<5>()
                .ok_or(DecodingError::BitStreamError)?;
            if signature != 0x2f {
                return Err(DecodingError::LosslessSignatureInvalid(signature));
            }
            let header = u32::from_le_bytes([a, b, c, d]);
            has_alpha |= (header >> 28) & 1 != 0;
            ((header & 0x3fff) + 1, ((header >> 14) & 0x3fff) + 1)
        };
        // The size of a VP8X chunk comes first.
        let (width, height) = *self.size.get_or_insert(size);
        if (width, height) != size {
            return Err(DecodingError::InconsistentImageSizes);
        }
        let default = if has_alpha {
            OutputFormat::Rgba
        } else {
            OutputFormat::Rgb
        };
        let format = self.options.output_format.unwrap_or(default);
        let window = Window::new(self.options.crop, width, height, chunk.is_lossy)?;
        let output = Output::new(format.layout(), window);
        self.output = Some((format, output));
        Ok(output)
    }

    /// Decodes the rows there is data for.
    fn decode(
        &mut self,
        chunk: Chunk,
        mut image: Image,
        data: &Data<'_>,
    ) -> Result<Stage, DecodingError> {
        let bytes = data.chunk(chunk.start, chunk.end);
        let is_complete = data.is_last || data.end() >= chunk.end;
        let first_byte = match &mut image {
            Image::Lossy(image, alpha) => {
                image.decode(&bytes, is_complete, &mut self.pixels)?;
                let num_rows = image.num_rows();
                if let (Some((data, decoder)), true) = (alpha, num_rows > self.num_rows) {
                    decoder.decode_rows(data, num_rows, &mut self.pixels)?;
                }
                self.num_rows = num_rows;
                image.first_byte()
            }
            Image::Lossless(image) => {
                let result = image.decode(&bytes, is_complete, &mut self.pixels);
                self.num_rows = image.num_rows();
                result?;
                image.first_byte()
            }
        };
        let height = self.output.map_or(0, |(_, output)| output.window.height);
        if self.num_rows == height {
            return Ok(Stage::Complete);
        }
        self.first_byte = self.first_byte.max(chunk.start + first_byte);
        Ok(Stage::Image(chunk, image))
    }
}
