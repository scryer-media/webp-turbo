//! Decoding a still picture while its file arrives.

use std::fmt;
use std::ops::Range;

use crate::decode::format::{Band, Output};
use crate::decode::memory;
use crate::error::{DecodeError, FourCc, Malformed, Unsupported};
use crate::extended::AlphaDecoder;
use crate::lossless::{ChunkData, LosslessImage, LosslessOutput};
use crate::lossy::{self, LossyImage};

use super::file::{self, ALPH, Canvas, MAX_CHUNK_PAYLOAD, VP8, VP8L, VP8X, VP8X_CHUNK_SIZE};
use super::image::room_len;
use super::rows::{PixelRows, TakeRows};
#[cfg(test)]
use super::work;
use super::{DecodeLimits, DecodeOptions, OutputSize};

/// Whether an [`IncrementalDecoder`] needs more data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Progress {
    /// All that there is was used, and the image is not finished.
    NeedsData,
    /// All rows are decoded. What follows in the file makes no difference.
    Complete,
}

/// Decodes a still picture while its file arrives, for example over a network.
///
/// Each piece of the file is given to [`push`](Self::push), in order and of any
/// size. The rows that are finished are in [`rows`](Self::rows) from then on, and do
/// not change any more. Once the picture is complete they are what
/// [`Image::to_pixels`](crate::Image::to_pixels) gives for the whole file.
///
/// If the file is in one buffer that grows, [`update`](Self::update) takes that
/// instead, which saves a copy of what is not used yet.
///
/// The decoder goes on where it stopped, whatever the size of the pieces. It keeps
/// the pixels, what it needs to decode a few rows, and as much of the file as is
/// still needed: for a lossy picture a few bytes, or everything from the first
/// unfinished part on if the encoder has split it. Alpha is kept as it is in the
/// file until the last row.
///
/// How soon rows come out depends on the file. In a lossy picture the borders
/// between blocks are smoothed and colours interpolated, so that the last rows of
/// what was decoded wait for the next 16. A lossless picture begins with tables that
/// apply to all of it, which have to be there first.
///
/// Animations are [`Unsupported::IncrementalAnimation`], as they are for libwebp's
/// incremental decoder. Metadata is passed over.
///
/// [`decode_from`](crate::decode_from) does the reading for a source that is a
/// [`Read`](std::io::Read), if the rows are not needed before the picture is complete.
///
/// ```
/// use std::io::Read;
/// use webp_turbo::{DecodeLimits, DecodeOptions, IncrementalDecoder, PixelFormat, Progress};
///
/// fn show(mut source: impl Read) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
///     let options = DecodeOptions::new(PixelFormat::Rgba8);
///     let mut decoder = IncrementalDecoder::new(DecodeLimits::default(), &options);
///     let mut piece = [0; 4096];
///     let mut shown = 0;
///     loop {
///         let len = source.read(&mut piece)?;
///         if len == 0 {
///             // The file ends before the picture does, unless this succeeds.
///             decoder.finish()?;
///             break;
///         }
///         let progress = decoder.push(&piece[..len])?;
///         if decoder.num_rows() > shown {
///             // Draw the rows from `shown` on, which are in `decoder.rows()`.
///             shown = decoder.num_rows();
///         }
///         if progress == Progress::Complete {
///             break;
///         }
///     }
///     Ok(decoder.into_pixels())
/// }
/// # let file = std::fs::File::open("tests/images/gallery1/1.webp")?;
/// # assert_eq!(show(file)?.len(), 550 * 368 * 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct IncrementalDecoder {
    limits: DecodeLimits,
    options: DecodeOptions,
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
    /// The width and height of the picture.
    size: Option<(u32, u32)>,
    output: Option<Output>,
    /// All the pixels of the output, once there are any. With [`Destination::Rows`] only
    /// room for a few rows.
    pixels: Vec<u8>,
    num_rows: usize,
    /// Memory that the caller holds and that counts towards the limit.
    beside: usize,
    /// Whether nobody looks at the rows before the picture is complete.
    is_unseen: bool,
    /// What went wrong, after which nothing more is decoded.
    error: Option<DecodeError>,
}

impl fmt::Debug for IncrementalDecoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IncrementalDecoder")
            .field("size", &self.size)
            .field("num_rows", &self.num_rows)
            .field("is_complete", &matches!(self.stage, Stage::Complete))
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Push,
    Update,
}

/// What comes next in the file.
enum Stage {
    /// The headers of the file and of its first chunk.
    Start,
    /// A chunk of a file with a VP8X chunk.
    Chunks {
        riff_end: u64,
        alpha: Option<Alpha>,
    },
    /// The rest of an ALPH chunk, of which `data` has the first bytes.
    Alpha {
        riff_end: u64,
        data: Alpha,
        size: usize,
    },
    /// The first bytes of the image's chunk.
    Headers(Chunk),
    Image(Chunk, Image),
    Complete,
    /// After an error, and while another stage is worked on.
    Stopped,
}

/// The data of an ALPH chunk, all of which is needed until the last row.
enum Alpha {
    /// A copy, because pieces of the file do not stay.
    Kept(Vec<u8>),
    /// Where it is in the file, all of which the caller has.
    InFile(Range<usize>),
}

impl Alpha {
    /// The memory that it takes.
    const fn memory(&self) -> usize {
        match self {
            Self::Kept(data) => data.capacity(),
            Self::InFile(_) => 0,
        }
    }

    /// Its bytes, of which there are none if the file does not have them.
    fn bytes<'a>(&'a self, file: &Data<'a>) -> &'a [u8] {
        match self {
            Self::Kept(data) => data,
            Self::InFile(range) => file.get(range.start, range.len()).unwrap_or(&[]),
        }
    }
}

/// The chunk with the image.
struct Chunk {
    is_lossy: bool,
    /// Where its data is in the file.
    start: usize,
    end: usize,
    /// The data of the ALPH chunk.
    alpha: Option<Alpha>,
    /// How much data there has to be to read the headers, as far as is known.
    needed: usize,
    /// The memory that decoding takes, once it started.
    memory: usize,
}

impl Chunk {
    const fn kind(&self) -> FourCc {
        if self.is_lossy { VP8 } else { VP8L }
    }
}

/// Whether the file ends in a chunk.
struct ChunkEnd {
    kind: FourCc,
    is_cut: bool,
}

impl ChunkEnd {
    fn new(chunk: &Chunk, data: &Data<'_>) -> Self {
        Self {
            kind: chunk.kind(),
            is_cut: data.is_last && data.end() < chunk.end,
        }
    }

    /// The error for the chunk that decoding its data gave.
    fn error(&self, error: DecodeError) -> DecodeError {
        if self.is_cut {
            file::cut_error(self.kind, error)
        } else {
            error
        }
    }
}

/// Where the pixels go.
pub(super) enum Destination<'a, 'b> {
    /// To those of the decoder.
    Kept,
    /// To a buffer for all of them, which is the caller's.
    Buffer(&'a mut [u8]),
    /// A few rows at a time to a function. The decoder has no [rows](IncrementalDecoder::rows)
    /// then.
    Rows(&'a mut TakeRows<'b>),
}

enum Image {
    Lossy(Box<LossyImage>, Option<(Alpha, AlphaDecoder)>),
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

/// The file ends where another chunk is needed.
const CUT: DecodeError = DecodeError::Truncated { within: None };

/// The name and size of the chunk whose header this is.
fn chunk_header(header: &[u8]) -> (FourCc, u64) {
    let (name, size) = header.split_at(4);
    let size = u32::from_le_bytes([size[0], size[1], size[2], size[3]]);
    (FourCc([name[0], name[1], name[2], name[3]]), size.into())
}

/// A place in the file. Where a `usize` cannot hold it, no data gets there.
fn place(position: u64) -> usize {
    usize::try_from(position).unwrap_or(usize::MAX)
}

impl IncrementalDecoder {
    /// A decoder for one file.
    ///
    /// Whether the picture is within the limits, and the options go with it, is known
    /// once its size is.
    #[must_use]
    pub fn new(limits: impl Into<DecodeLimits>, options: &DecodeOptions) -> Self {
        Self {
            limits: limits.into(),
            options: *options,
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
            beside: 0,
            is_unseen: false,
            error: None,
        }
    }

    /// For a caller that holds `memory`, which counts towards the limit, and does not look
    /// at [`rows`](Self::rows) before the picture is complete. There may be fewer of them,
    /// for the sake of memory.
    pub(super) fn for_reader(mut self, memory: usize) -> Self {
        self.beside = memory;
        self.is_unseen = true;
        self
    }

    /// Takes the next piece of the file and decodes as far as possible.
    ///
    /// Memory counts towards [the limit](DecodeLimits::with_max_memory) for all that
    /// the decoder holds: the pixels, what it keeps of the file, and what decoding
    /// takes.
    ///
    /// # Errors
    ///
    /// What is wrong with the file, or with the options for it, as far as it shows.
    /// That does not change with what follows, so the decoder takes no more data then
    /// and gives the same error again. The rows that were finished stay.
    ///
    /// [`InputMode`](DecodeError::InputMode) after [`update`](Self::update), which
    /// changes nothing.
    pub fn push(&mut self, data: &[u8]) -> Result<Progress, DecodeError> {
        self.push_to(data, &mut Destination::Kept)
    }

    /// Does what [`push`](Self::push) does, with pixels that go to `out`. That has to be the
    /// same each time, and for [`finish_to`](Self::finish_to).
    pub(super) fn push_to(
        &mut self,
        data: &[u8],
        out: &mut Destination<'_, '_>,
    ) -> Result<Progress, DecodeError> {
        self.set_source(Source::Push)?;
        let result = self.push_data(data, out);
        self.finish_step(result)
    }

    /// Takes all of the file that there is so far, and decodes as far as possible.
    ///
    /// `file` starts with what it was the last time, but can be at another address: it
    /// is borrowed for the call only. Of the file, only the headers of a lossy image are
    /// copied. This cannot be used together with [`push`](Self::push).
    ///
    /// # Errors
    ///
    /// Those of [`push`](Self::push), with
    /// [`InputMode`](DecodeError::InputMode) after that or if `file` is shorter than
    /// it was.
    pub fn update(&mut self, file: &[u8]) -> Result<Progress, DecodeError> {
        self.set_source(Source::Update)?;
        if file.len() < self.len {
            return Err(DecodeError::InputMode);
        }
        self.len = file.len();
        let data = Data {
            bytes: file,
            base: 0,
            is_last: false,
            held: 0,
        };
        let result = self.advance(data, &mut Destination::Kept);
        self.finish_step(result)
    }

    /// Says that there is no more data. There is no need to if the picture is
    /// [complete](Progress::Complete).
    ///
    /// # Errors
    ///
    /// [`Truncated`](DecodeError::Truncated) if the picture is not complete, unless
    /// it is decoded from a slice that ends here, too: only bytes that make no
    /// difference may be missing. After [`update`](Self::update) none may.
    pub fn finish(&mut self) -> Result<(), DecodeError> {
        self.finish_to(&mut Destination::Kept)
    }

    /// Does what [`finish`](Self::finish) does after [`push_to`](Self::push_to).
    pub(super) fn finish_to(&mut self, out: &mut Destination<'_, '_>) -> Result<(), DecodeError> {
        if matches!(self.stage, Stage::Complete) {
            return Ok(());
        }
        self.check()?;
        let result = if self.source == Some(Source::Update) {
            Err(match &self.stage {
                Stage::Headers(chunk) | Stage::Image(chunk, _) => DecodeError::Truncated {
                    within: Some(chunk.kind()),
                },
                _ => CUT,
            })
        } else {
            let input = std::mem::take(&mut self.input);
            let bytes = &input[self.num_used..];
            let data = Data {
                bytes,
                base: self.len - bytes.len(),
                is_last: true,
                held: input.capacity(),
            };
            self.advance(data, out)
        };
        match self.finish_step(result)? {
            Progress::Complete => Ok(()),
            Progress::NeedsData => self.finish_step(Err(CUT)).map(|_| ()),
        }
    }

    /// The width and height of the picture, once they are known. A
    /// [crop](DecodeOptions::with_crop) does not change them.
    #[must_use]
    pub const fn dimensions(&self) -> Option<(u32, u32)> {
        self.size
    }

    /// The size of what is decoded, once it is known.
    #[must_use]
    pub fn output_size(&self) -> Option<OutputSize> {
        OutputSize::of(self.output.as_ref()?).ok()
    }

    /// How many rows are finished, from the top.
    #[must_use]
    pub const fn num_rows(&self) -> u32 {
        self.num_rows as u32
    }

    /// The rows that are finished.
    #[must_use]
    pub fn rows(&self) -> &[u8] {
        &self.pixels[..self.len_of_rows()]
    }

    /// The rows that are finished, which is all of them if the picture is complete.
    #[must_use]
    pub fn into_pixels(mut self) -> Vec<u8> {
        self.pixels.truncate(self.len_of_rows());
        self.pixels
    }

    fn len_of_rows(&self) -> usize {
        // There are as many pixels as that.
        self.output
            .and_then(|output| output.len_of(self.num_rows).ok())
            .unwrap_or(0)
    }

    /// The memory that can still be allocated beside `held` bytes.
    fn left_beside(&self, held: usize) -> usize {
        usize::try_from(self.limits.max_memory())
            .unwrap_or(usize::MAX)
            .saturating_sub(held)
    }

    fn too_much(&self, held: usize, more: usize) -> DecodeError {
        DecodeError::TooMuchMemory {
            estimate: held.saturating_add(more) as u64,
            limits: self.limits,
        }
    }

    /// Notes the size of the picture, which has to be within the limits.
    fn set_size(&mut self, width: u32, height: u32) -> Result<(), DecodeError> {
        if !self.limits.allow(width, height) {
            return Err(DecodeError::TooLarge {
                width,
                height,
                limits: self.limits,
            });
        }
        self.size = Some((width, height));
        Ok(())
    }

    /// Whether nothing went wrong so far.
    fn check(&self) -> Result<(), DecodeError> {
        self.error.map_or(Ok(()), Err)
    }

    fn set_source(&mut self, source: Source) -> Result<(), DecodeError> {
        self.check()?;
        if *self.source.get_or_insert(source) != source {
            return Err(DecodeError::InputMode);
        }
        Ok(())
    }

    /// Frees what is not needed any more after the last step or an error.
    fn finish_step(&mut self, result: Result<(), DecodeError>) -> Result<Progress, DecodeError> {
        if let Err(error) = result {
            self.error = Some(error);
            self.stage = Stage::Stopped;
        }
        if matches!(self.stage, Stage::Stopped | Stage::Complete) {
            self.input = Vec::new();
            self.num_used = 0;
        }
        result?;
        Ok(match self.stage {
            Stage::Complete => Progress::Complete,
            _ => Progress::NeedsData,
        })
    }

    fn push_data(&mut self, data: &[u8], out: &mut Destination<'_, '_>) -> Result<(), DecodeError> {
        if matches!(self.stage, Stage::Complete) {
            return Ok(());
        }
        let base = self.len;
        self.len = base
            .checked_add(data.len())
            .ok_or(DecodeError::OutOfMemory)?;
        if self.input.is_empty() {
            // Most of it may not have to be kept.
            let all = Data {
                bytes: data,
                base,
                is_last: false,
                held: 0,
            };
            self.advance(all, out)?;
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
        let all = Data {
            bytes,
            base,
            is_last: false,
            held: input.capacity(),
        };
        let result = self.advance(all, out);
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
    fn keep(&mut self, data: &[u8]) -> Result<(), DecodeError> {
        let (len, capacity) = (self.input.len(), self.input.capacity());
        if data.len() > capacity - len {
            // Only once half of it is free, so that a byte is moved rarely.
            if self.num_used >= len - self.num_used {
                #[cfg(test)]
                work::add_bytes(len - self.num_used);
                self.input.drain(..self.num_used);
                self.num_used = 0;
            }
            let least = self.input.len() + data.len();
            if least > capacity {
                let held = self.memory_held();
                let left = self.left_beside(held);
                // The old one is there until its bytes are moved.
                if least > left {
                    return Err(self.too_much(held, least));
                }
                #[cfg(test)]
                work::add_bytes(self.input.len());
                let new = least.max(2 * capacity).min(left);
                self.input
                    .try_reserve_exact(new - self.input.len())
                    .map_err(|_| DecodeError::OutOfMemory)?;
            }
        }
        self.input.extend_from_slice(data);
        Ok(())
    }

    /// The memory that is taken now, also by the caller, or was promised to a decoder, but for what
    /// a stage has that is not in its place at the moment.
    fn memory_held(&self) -> usize {
        let alpha = |alpha: &Option<Alpha>| alpha.as_ref().map_or(0, Alpha::memory);
        let decoding = match &self.stage {
            Stage::Chunks { alpha: data, .. } => alpha(data),
            Stage::Alpha { data, .. } => data.memory(),
            Stage::Headers(chunk) => alpha(&chunk.alpha),
            Stage::Image(chunk, _) => chunk.memory,
            Stage::Start | Stage::Complete | Stage::Stopped => 0,
        };
        self.beside
            .saturating_add(self.input.capacity())
            .saturating_add(self.pixels.capacity())
            .saturating_add(decoding)
    }

    /// Does all that can be done with the data there is.
    fn advance(
        &mut self,
        data: Data<'_>,
        out: &mut Destination<'_, '_>,
    ) -> Result<(), DecodeError> {
        loop {
            // An error leaves this.
            self.stage = match std::mem::replace(&mut self.stage, Stage::Stopped) {
                Stage::Start => match self.read_start(&data)? {
                    Some(stage) => stage,
                    None => return self.wait(Stage::Start, &data),
                },
                Stage::Chunks { riff_end, alpha } => {
                    match self.read_chunk(riff_end, alpha, &data)? {
                        (stage, true) => stage,
                        (stage, false) => return self.wait(stage, &data),
                    }
                }
                Stage::Alpha {
                    riff_end,
                    data: alpha,
                    size,
                } => match self.read_alpha(riff_end, alpha, size, &data)? {
                    stage @ Stage::Alpha { .. } => return self.wait(stage, &data),
                    stage => stage,
                },
                Stage::Headers(chunk) => {
                    let end = ChunkEnd::new(&chunk, &data);
                    let stage = self.read_headers(chunk, &data, out);
                    let stage = stage.map_err(|e| end.error(e))?;
                    if matches!(stage, Stage::Headers(_)) {
                        return self.wait(stage, &data);
                    }
                    stage
                }
                Stage::Image(chunk, image) => {
                    let end = ChunkEnd::new(&chunk, &data);
                    let stage = self.decode(chunk, image, &data, out);
                    self.stage = stage.map_err(|e| end.error(e))?;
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
    fn wait(&mut self, stage: Stage, data: &Data<'_>) -> Result<(), DecodeError> {
        if data.is_last {
            return Err(match stage {
                Stage::Headers(chunk) => DecodeError::Truncated {
                    within: Some(chunk.kind()),
                },
                Stage::Alpha { .. } => DecodeError::Truncated { within: Some(ALPH) },
                _ => CUT,
            });
        }
        self.stage = stage;
        Ok(())
    }

    /// Reads the headers of the file and its first chunk, and all of a VP8X chunk.
    /// `None` if they are not there yet.
    fn read_start(&mut self, data: &Data<'_>) -> Result<Option<Stage>, DecodeError> {
        // Nothing was used yet, so this is the start of the file.
        let Some(riff_end) = file::riff_end(data.bytes)? else {
            return Ok(None);
        };
        let Some(header) = data.get(12, 8) else {
            return Ok(None);
        };
        let (kind, size) = chunk_header(header);
        let start = 20;
        // The image of a file with nothing else does not need its padding.
        if size > MAX_CHUNK_PAYLOAD || start + size > riff_end {
            return Err(Malformed::ChunkSize(kind).into());
        }
        match kind {
            VP8 | VP8L => {
                self.first_byte = place(start);
                Ok(Some(Stage::Headers(Chunk {
                    is_lossy: kind == VP8,
                    start: place(start),
                    end: place(start + size),
                    alpha: None,
                    needed: 0,
                    memory: 0,
                })))
            }
            VP8X => {
                if size != VP8X_CHUNK_SIZE {
                    return Err(Malformed::ChunkSize(kind).into());
                }
                let fields = data.get(place(start), size as usize);
                let Some(fields) = fields.and_then(|fields| fields.first_chunk()) else {
                    return Ok(None);
                };
                let canvas = Canvas::new(fields)?;
                if canvas.is_animated {
                    return Err(Unsupported::IncrementalAnimation.into());
                }
                self.set_size(canvas.width, canvas.height)?;
                self.first_byte = place(start + size);
                Ok(Some(Stage::Chunks {
                    riff_end,
                    alpha: None,
                }))
            }
            _ => Err(Malformed::MisplacedChunk(kind).into()),
        }
    }

    /// Reads the header of the chunk at `first_byte`.
    /// Returns whether it was there, and what comes next.
    fn read_chunk(
        &mut self,
        riff_end: u64,
        alpha: Option<Alpha>,
        data: &Data<'_>,
    ) -> Result<(Stage, bool), DecodeError> {
        let position = self.first_byte as u64;
        if position >= riff_end {
            return Err(Malformed::MissingImage.into());
        }
        if position + 8 > riff_end {
            return Err(Malformed::FileSize.into());
        }
        let mut stage = Stage::Chunks { riff_end, alpha };
        let Some(header) = data.get(self.first_byte, 8) else {
            return Ok((stage, false));
        };
        let (kind, size) = chunk_header(header);
        let start = position + 8;
        let next = start + size + size % 2;
        if size > MAX_CHUNK_PAYLOAD || next > riff_end {
            return Err(Malformed::ChunkSize(kind).into());
        }
        let is_image = matches!(kind, VP8 | VP8L);
        // Alpha is not read if the pixels have none.
        if kind == ALPH && self.options.format().has_alpha() {
            self.first_byte = place(start);
            // The last one counts.
            stage = Stage::Alpha {
                riff_end,
                data: match self.source {
                    Some(Source::Update) => Alpha::InFile(place(start)..place(start + size)),
                    _ => Alpha::Kept(Vec::new()),
                },
                size: place(size),
            };
            return Ok((stage, true));
        } else if is_image && let Stage::Chunks { alpha, .. } = stage {
            self.first_byte = place(start);
            stage = Stage::Headers(Chunk {
                is_lossy: kind == VP8,
                start: place(start),
                end: place(start + size),
                // A lossless image has its own.
                alpha: alpha.filter(|_| kind == VP8),
                needed: 0,
                memory: 0,
            });
            return Ok((stage, true));
        }
        self.first_byte = place(next);
        Ok((stage, true))
    }

    /// Copies what there is of an ALPH chunk behind what `alpha` has, unless the file
    /// keeps it. Returns [`Stage::Alpha`] if that is not all.
    fn read_alpha(
        &mut self,
        riff_end: u64,
        alpha: Alpha,
        size: usize,
        data: &Data<'_>,
    ) -> Result<Stage, DecodeError> {
        let mut alpha = match alpha {
            Alpha::InFile(range) if data.end() < range.end => {
                return Ok(Stage::Alpha {
                    riff_end,
                    data: Alpha::InFile(range),
                    size,
                });
            }
            Alpha::InFile(range) => {
                self.first_byte = range.end.saturating_add(size % 2);
                return Ok(Stage::Chunks {
                    riff_end,
                    alpha: Some(Alpha::InFile(range)),
                });
            }
            Alpha::Kept(alpha) => alpha,
        };
        let left = size - alpha.len();
        let end = self.first_byte.saturating_add(left);
        let bytes = data.chunk(self.first_byte, end).bytes;
        let least = alpha.len() + bytes.len();
        if least > alpha.capacity() {
            // The size is not to be trusted, so the buffer grows with what comes.
            let new = least.max(2 * alpha.capacity()).min(size);
            let held = self.memory_held().saturating_add(data.held);
            let held = held.saturating_add(alpha.capacity());
            if new > self.left_beside(held) {
                return Err(self.too_much(held, new));
            }
            alpha
                .try_reserve_exact(new - alpha.len())
                .map_err(|_| DecodeError::OutOfMemory)?;
        }
        alpha.extend_from_slice(bytes);
        self.first_byte += bytes.len();
        if alpha.len() < size {
            return Ok(Stage::Alpha {
                riff_end,
                data: Alpha::Kept(alpha),
                size,
            });
        }
        self.first_byte = self.first_byte.saturating_add(size % 2);
        Ok(Stage::Chunks {
            riff_end,
            alpha: Some(Alpha::Kept(alpha)),
        })
    }

    /// Reads what is in front of the pixels in the chunk of the image. Returns
    /// [`Stage::Headers`] if that is not there yet.
    fn read_headers(
        &mut self,
        mut chunk: Chunk,
        data: &Data<'_>,
        out: &mut Destination<'_, '_>,
    ) -> Result<Stage, DecodeError> {
        let len = chunk.end - chunk.start;
        let bytes = data.chunk(chunk.start, chunk.end).bytes;
        let is_complete = data.is_last || bytes.len() == len;
        if !is_complete && bytes.len() < chunk.needed {
            return Ok(Stage::Headers(chunk));
        }

        let output = match self.output {
            Some(output) => output,
            None => {
                let least = if chunk.is_lossy { 10 } else { 5 };
                if !is_complete && bytes.len() < least {
                    return Ok(Stage::Headers(chunk));
                }
                self.read_size(&chunk, bytes)?
            }
        };
        let (width, height) = self.size.ok_or(Malformed::ImageSize)?;
        // What is allocated for the pixels.
        let pixels_len = match out {
            Destination::Kept => output.len()?,
            Destination::Buffer(buffer) => {
                output.part_of(buffer)?;
                0
            }
            Destination::Rows(_) => room_len(&output, !chunk.is_lossy)?,
        };

        // What is left for decoding.
        let (rows, window) = (output.window.bottom() as u32, output.window);
        let least = if chunk.is_lossy {
            let alpha = (chunk.alpha.as_ref()).map_or(0, |alpha| {
                let info = alpha.bytes(data).first().copied().unwrap_or(0);
                memory::alpha(width, rows, info)
            });
            let frame = size_of::<LossyImage>() + size_of::<AlphaDecoder>();
            memory::lossy(width, window.width as u32) + frame as u64 + alpha
        } else {
            memory::lossless(width, rows) + size_of::<LosslessImage>() as u64
        };
        let alpha_len = chunk.alpha.as_ref().map_or(0, Alpha::memory);
        let held = (self.memory_held() as u64)
            .saturating_add((data.held + alpha_len) as u64)
            .saturating_add(pixels_len as u64);
        let mut budget = memory::budget(self.limits, held, least)?;
        let before = budget.left();

        let image = if chunk.is_lossy {
            let upsampling = self.options.upsampling();
            let Some(image) = LossyImage::new(bytes, len, width, height, &output, upsampling)?
            else {
                return Ok(Stage::Headers(chunk));
            };
            budget.take::<LossyImage>(1)?;
            budget.take::<u8>(memory::lossy(width, window.width as u32) as usize)?;
            budget.take::<u8>(image.copied())?;
            let alpha = match chunk.alpha.take() {
                Some(alpha) => {
                    let bytes = alpha.bytes(data);
                    let decoder = AlphaDecoder::new(bytes, width, height, output, budget)?;
                    budget = decoder.memory_left();
                    Some((alpha, decoder))
                }
                None => None,
            };
            memory::set_len(&mut self.pixels, pixels_len)?;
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
            #[cfg(test)]
            work::add_bytes(have);
            budget.take::<LosslessImage>(1)?;
            let image = LosslessImage::new(bytes, is_complete, width, height, output, budget)?;
            let Some(mut image) = image else {
                chunk.needed = have + (have / 8).max(1);
                return Ok(Stage::Headers(chunk));
            };
            memory::set_len(&mut self.pixels, pixels_len)?;
            image.start(match out {
                Destination::Kept if self.is_unseen => Some(&mut self.pixels),
                Destination::Buffer(buffer) => Some(output.part_of(buffer)?),
                _ => None,
            })?;
            budget = image.memory_left();
            Image::Lossless(Box::new(image))
        };
        // From here on, what decoding takes.
        chunk.memory = (before - budget.left()).saturating_add(alpha_len);
        Ok(Stage::Image(chunk, image))
    }

    /// Finds out what the output is from the start of the image.
    fn read_size(&mut self, chunk: &Chunk, bytes: &[u8]) -> Result<Output, DecodeError> {
        let size = if chunk.is_lossy {
            lossy::frame_size(bytes)?
        } else {
            let (width, height, _) = file::lossless_header(bytes)?;
            (width, height)
        };
        // The size of a VP8X chunk comes first.
        if self.size.is_none() {
            self.set_size(size.0, size.1)?;
        } else if self.size != Some(size) {
            return Err(Malformed::ImageSize.into());
        }
        let (width, height) = size;
        let output = self.options.output(width, height, chunk.is_lossy)?;
        self.output = Some(output);
        Ok(output)
    }

    /// Decodes the rows there is data for.
    fn decode(
        &mut self,
        chunk: Chunk,
        mut image: Image,
        data: &Data<'_>,
        out: &mut Destination<'_, '_>,
    ) -> Result<Stage, DecodeError> {
        // It is known from the headers on.
        let output = self.output.ok_or(Malformed::ImageSize)?;
        let (pixels, take) = match out {
            Destination::Kept => (&mut self.pixels[..], None),
            Destination::Buffer(buffer) => (output.part_of(buffer)?, None),
            Destination::Rows(take) => (&mut self.pixels[..], Some(take)),
        };
        let mut take = take.map(|take| |band: Band<'_>| take(&PixelRows::new(&output, band)));
        let bytes = data.chunk(chunk.start, chunk.end);
        let is_complete = data.is_last || data.end() >= chunk.end;
        let first_byte = match &mut image {
            Image::Lossy(image, alpha) => {
                match &mut take {
                    Some(take) => {
                        image.decode_bands(&bytes, is_complete, pixels, &mut |band| {
                            let Band { first_row, pixels } = band;
                            if let Some((alpha, decoder)) = alpha {
                                let band = Band {
                                    first_row,
                                    pixels: &mut *pixels,
                                };
                                let end = first_row + output.rows_in(band.pixels.len());
                                decoder.decode_rows(alpha.bytes(data), end, band)?;
                            }
                            take(Band { first_row, pixels })
                        })?;
                    }
                    None => {
                        image.decode(&bytes, is_complete, pixels)?;
                        let num_rows = image.num_rows();
                        if let (Some((alpha, decoder)), true) = (alpha, num_rows > self.num_rows) {
                            let band = Band::whole(pixels);
                            decoder.decode_rows(alpha.bytes(data), num_rows, band)?;
                        }
                    }
                }
                self.num_rows = image.num_rows();
                image.first_byte()
            }
            Image::Lossless(image) => {
                let out = match &mut take {
                    Some(take) => LosslessOutput::Bands(pixels, take),
                    None => LosslessOutput::Whole(pixels),
                };
                let result = image.decode(&bytes, is_complete, out);
                self.num_rows = image.num_rows();
                result?;
                image.first_byte()
            }
        };
        if self.num_rows == output.window.height {
            return Ok(Stage::Complete);
        }
        self.first_byte = self.first_byte.max(chunk.start + first_byte);
        Ok(Stage::Image(chunk, image))
    }
}
