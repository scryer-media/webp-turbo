//! The chunks of a file.
//!
//! What a file is accepted with is what libwebp's demuxer accepts. A chunk that
//! goes on after the end of the file is cut there, and decoded as far as it goes.

use crate::error::{DecodeError, FourCc, LosslessError, Malformed, Vp8Error};
use crate::lossy;
use crate::pixel::Rgba;

use super::{Compression, LoopCount};

pub(super) const VP8: FourCc = FourCc(*b"VP8 ");
pub(super) const VP8L: FourCc = FourCc(*b"VP8L");
pub(super) const VP8X: FourCc = FourCc(*b"VP8X");
pub(super) const ALPH: FourCc = FourCc(*b"ALPH");
const ANIM: FourCc = FourCc(*b"ANIM");
const ANMF: FourCc = FourCc(*b"ANMF");
const ICCP: FourCc = FourCc(*b"ICCP");
const EXIF: FourCc = FourCc(*b"EXIF");
const XMP: FourCc = FourCc(*b"XMP ");

/// The largest size of a chunk: `MAX_CHUNK_PAYLOAD`.
pub(super) const MAX_CHUNK_PAYLOAD: u64 = u32::MAX as u64 - 8 - 1;
/// The bytes of a VP8X chunk.
pub(super) const VP8X_CHUNK_SIZE: u64 = 10;
/// The bytes of an ANMF chunk before the image.
const ANMF_CHUNK_SIZE: usize = 16;

/// Where the data of a chunk is in the file, or as much as there is.
#[derive(Clone, Copy)]
pub(super) struct Chunk {
    pub(super) kind: FourCc,
    start: usize,
    end: usize,
    /// Whether the file ends before the chunk.
    pub(super) is_cut: bool,
}

impl Chunk {
    /// The data, from the bytes that the headers were read from.
    pub(super) fn data<'a>(&self, file: &'a [u8]) -> &'a [u8] {
        file.get(self.start..self.end).unwrap_or_default()
    }

    /// The error for the chunk that decoding its data gave.
    pub(super) fn error(&self, error: DecodeError) -> DecodeError {
        if self.is_cut {
            cut_error(self.kind, error)
        } else {
            error
        }
    }
}

/// The error for a chunk that the file ends in, for one that decoding what there
/// is of it gave.
pub(super) fn cut_error(kind: FourCc, error: DecodeError) -> DecodeError {
    let can_be_the_end = match error {
        DecodeError::Malformed(Malformed::Vp8(error)) => {
            kind == VP8
                && matches!(
                    error,
                    Vp8Error::TooShort | Vp8Error::Header | Vp8Error::Data
                )
        }
        DecodeError::Malformed(Malformed::Lossless(error)) => {
            kind != VP8 && !matches!(error, LosslessError::Signature | LosslessError::Version)
        }
        DecodeError::Malformed(Malformed::Alpha) => kind == ALPH,
        _ => false,
    };
    if can_be_the_end {
        return DecodeError::Truncated { within: Some(kind) };
    }
    error
}

/// The header of a chunk, and where the chunk is.
struct Header {
    kind: FourCc,
    size: u64,
    start: u64,
    /// Where the next chunk is.
    next: u64,
}

/// Where the first chunk is, after `RIFF`, a size and `WEBP`.
const FIRST_CHUNK: u64 = 12;

/// The bytes that a file has, and where it says it ends.
#[derive(Clone, Copy)]
struct Bytes<'a> {
    bytes: &'a [u8],
    end: u64,
}

impl<'a> Bytes<'a> {
    fn get<const N: usize>(&self, position: u64) -> Option<&'a [u8; N]> {
        let start = usize::try_from(position).ok()?;
        self.bytes.get(start..)?.first_chunk()
    }

    /// The header of the chunk at `position`. `None` if there are no bytes for it.
    ///
    /// Fails if the chunk goes on after the end that the file gives, or if there
    /// is not enough before that for a header. As in libwebp, the byte that pads a
    /// chunk to an even size has to be there too, but not after the first chunk.
    /// That is the image, in a file with nothing else.
    fn header(&self, position: u64) -> Result<Option<Header>, DecodeError> {
        let start = position + 8;
        if start > self.end {
            return Err(Malformed::FileSize.into());
        }
        let Some(&[a, b, c, d, size @ ..]) = self.get::<8>(position) else {
            return Ok(None);
        };
        let kind = FourCc([a, b, c, d]);
        let size = u64::from(u32::from_le_bytes(size));
        let next = start + size + size % 2;
        let end = if position == FIRST_CHUNK {
            start + size
        } else {
            next
        };
        if size > MAX_CHUNK_PAYLOAD || end > self.end {
            return Err(Malformed::ChunkSize(kind).into());
        }
        Ok(Some(Header {
            kind,
            size,
            start,
            next,
        }))
    }

    fn chunk(&self, header: &Header) -> Chunk {
        let place = |position| usize::try_from(position).unwrap_or(usize::MAX);
        let end = place(header.start + header.size);
        let last = end.min(self.bytes.len());
        Chunk {
            kind: header.kind,
            start: place(header.start).min(last),
            end: last,
            is_cut: end > last,
        }
    }
}

/// Chunks beside those of images: the first of each kind.
#[derive(Clone, Copy, Default)]
pub(super) struct Extras {
    pub(super) icc_profile: Option<Chunk>,
    pub(super) exif: Option<Chunk>,
    pub(super) xmp: Option<Chunk>,
    /// Where the data of the ANIM chunk is.
    anim: Option<u64>,
}

impl Extras {
    fn note(&mut self, bytes: &Bytes<'_>, header: &Header) {
        let place = match header.kind {
            ICCP => &mut self.icc_profile,
            EXIF => &mut self.exif,
            XMP => &mut self.xmp,
            ANIM => {
                self.anim.get_or_insert(header.start);
                return;
            }
            _ => return,
        };
        place.get_or_insert_with(|| bytes.chunk(header));
    }
}

/// What the headers of a file say. It holds places in the file, not its bytes.
#[derive(Clone, Copy)]
pub(super) struct File {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) has_alpha: bool,
    pub(super) compression: Compression,
    pub(super) extras: Extras,
    pub(super) content: Content,
}

#[derive(Clone, Copy)]
pub(super) enum Content {
    Still(Still),
    Animation(Frames),
}

/// The chunks of an image.
#[derive(Clone, Copy)]
pub(super) struct Still {
    /// VP8 or VP8L.
    pub(super) image: Chunk,
    /// Alpha for a VP8 chunk.
    pub(super) alpha: Option<Chunk>,
}

/// The frames of an animation, and what the file says about all of them.
#[derive(Clone, Copy)]
pub(super) struct Frames {
    /// Where the file says it ends.
    file_end: u64,
    extras: Extras,
    /// Where to look for the first frame.
    pub(super) start: u64,
    pub(super) num_frames: u32,
    pub(super) loop_count: LoopCount,
    pub(super) duration_ms: u64,
    pub(super) background: Rgba,
    /// Whether the file or any frame says that it has alpha.
    pub(super) use_alpha: bool,
}

/// A frame, as it is in the file.
pub(super) struct Frame {
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) duration_ms: u32,
    pub(super) blend: bool,
    pub(super) dispose: bool,
    pub(super) alpha: Option<Chunk>,
    /// The chunk of the image, or what is wrong with the frame.
    pub(super) image: Result<Chunk, DecodeError>,
    /// Whether there is an ALPH chunk, or the header of a VP8L image says that
    /// its alpha is used. That does not change the pixels.
    pub(super) uses_alpha: bool,
    /// Where to look for the next frame.
    pub(super) end: u64,
}

/// Whether the header of a VP8L chunk says that alpha is used.
fn lossless_uses_alpha(data: &[u8]) -> bool {
    // After the signature and two sizes of 14 bits.
    data.get(4).is_some_and(|bits| bits & 0x10 != 0)
}

/// The size of the picture in a VP8L chunk, and whether it uses alpha.
pub(super) fn lossless_header(data: &[u8]) -> Result<(u32, u32, bool), DecodeError> {
    let (&[signature, a, b, c, d], _) = data.split_first_chunk::<5>().ok_or(LosslessError::Data)?;
    if signature != 0x2f {
        return Err(LosslessError::Signature.into());
    }
    let header = u32::from_le_bytes([a, b, c, d]);
    if header >> 29 != 0 {
        return Err(LosslessError::Version.into());
    }
    let (width, height) = ((header & 0x3fff) + 1, ((header >> 14) & 0x3fff) + 1);
    Ok((width, height, (header >> 28) & 1 != 0))
}

/// What a VP8X chunk says.
pub(super) struct Canvas {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) has_alpha: bool,
    pub(super) is_animated: bool,
}

impl Canvas {
    pub(super) fn new(data: &[u8; VP8X_CHUNK_SIZE as usize]) -> Result<Self, DecodeError> {
        let [flags, _, _, _, size @ ..] = data;
        let side = |at| u24(size, at) + 1;
        let (width, height) = (side(0), side(3));
        if width.checked_mul(height).is_none() {
            return Err(Malformed::CanvasSize.into());
        }
        Ok(Self {
            width,
            height,
            has_alpha: flags & 0b1_0000 != 0,
            is_animated: flags & 0b10 != 0,
        })
    }
}

fn u24(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], 0])
}

/// Whether `bytes` are the first of `expected`, or begin with it.
fn agrees(bytes: &[u8], expected: &[u8]) -> bool {
    bytes.iter().zip(expected).all(|(a, b)| a == b)
}

/// Reads the size in the header of a file, at which it ends. `None` if there
/// is not all of the header.
pub(super) fn riff_end(bytes: &[u8]) -> Result<Option<u64>, DecodeError> {
    if !agrees(bytes, b"RIFF") || !agrees(bytes.get(8..).unwrap_or_default(), b"WEBP") {
        return Err(DecodeError::NotWebP);
    }
    let Some(&[_, _, _, _, a, b, c, d, ..]) = bytes.first_chunk::<12>() else {
        return Ok(None);
    };
    let size = u64::from(u32::from_le_bytes([a, b, c, d]));
    // There has to be room for the signature and the header of a chunk.
    if !(12..=MAX_CHUNK_PAYLOAD).contains(&size) {
        return Err(Malformed::FileSize.into());
    }
    Ok(Some(8 + size))
}

/// Whether the first bytes of a file are enough for [`canvas`], or show that there
/// is no VP8X chunk or something wrong with the file.
pub(super) fn has_canvas_header(bytes: &[u8]) -> bool {
    match riff_end(bytes) {
        Err(_) => true,
        Ok(end) => {
            bytes.len() >= (FIRST_CHUNK + 8 + VP8X_CHUNK_SIZE) as usize
                || end.is_some_and(|end| bytes.len() as u64 >= end)
                || (bytes.get(12..16)).is_some_and(|kind| kind != VP8X.0)
        }
    }
}

/// What the VP8X chunk at the start of a file says, if there is a valid one.
pub(super) fn canvas(bytes: &[u8]) -> Option<Canvas> {
    let end = riff_end(bytes).ok()??;
    let bytes = Bytes { bytes, end };
    let header = bytes.header(FIRST_CHUNK).ok()??;
    if header.kind != VP8X || header.size != VP8X_CHUNK_SIZE {
        return None;
    }
    Canvas::new(bytes.get(header.start)?).ok()
}

/// Reads all headers. Those inside a frame are looked at, but what is wrong with
/// them is an error only when the frame is decoded.
pub(super) fn parse(bytes: &[u8]) -> Result<File, DecodeError> {
    const CUT: DecodeError = DecodeError::Truncated { within: None };
    let end = riff_end(bytes)?.ok_or(CUT)?;
    let bytes = Bytes { bytes, end };
    let header = bytes.header(FIRST_CHUNK)?.ok_or(CUT)?;
    let chunk = bytes.chunk(&header);
    let still = |width, height, has_alpha, compression| File {
        width,
        height,
        has_alpha,
        compression,
        extras: Extras::default(),
        content: Content::Still(Still {
            image: chunk,
            alpha: None,
        }),
    };
    match chunk.kind {
        VP8 => {
            let (width, height) =
                lossy::frame_size(chunk.data(bytes.bytes)).map_err(|e| chunk.error(e))?;
            Ok(still(width, height, false, Compression::Lossy))
        }
        VP8L => {
            let (width, height, has_alpha) =
                lossless_header(chunk.data(bytes.bytes)).map_err(|e| chunk.error(e))?;
            Ok(still(width, height, has_alpha, Compression::Lossless))
        }
        VP8X => {
            if header.size != VP8X_CHUNK_SIZE {
                return Err(Malformed::ChunkSize(VP8X).into());
            }
            let data = bytes
                .get(header.start)
                .ok_or(DecodeError::Truncated { within: Some(VP8X) })?;
            let canvas = Canvas::new(data)?;
            // The flags for metadata are not checked against the chunks there are.
            // Nothing but the metadata depends on them.
            if canvas.is_animated {
                parse_animation(bytes, header.next, &canvas)
            } else {
                parse_still(bytes, header.next, &canvas)
            }
        }
        kind => Err(Malformed::MisplacedChunk(kind).into()),
    }
}

/// Finds the chunks of a still picture, from `position` on.
///
/// The image is the first chunk of its kind, whatever follows, and its alpha is
/// in the last ALPH chunk before it.
fn parse_still(bytes: Bytes<'_>, mut position: u64, canvas: &Canvas) -> Result<File, DecodeError> {
    let mut extras = Extras::default();
    let (mut image, mut alpha) = (None::<Chunk>, None);
    while position < bytes.end {
        let header = match bytes.header(position) {
            Ok(Some(header)) => header,
            Ok(None) if image.is_none() => return Err(DecodeError::Truncated { within: None }),
            // What follows is of no consequence once the image is known.
            Err(error) if image.is_none() => return Err(error),
            _ => break,
        };
        position = header.next;
        let chunk = bytes.chunk(&header);
        match chunk.kind {
            VP8 | VP8L if image.is_none() => image = Some(chunk),
            ALPH if image.is_none() => alpha = Some(chunk),
            _ => extras.note(&bytes, &header),
        }
    }
    let image = image.ok_or(Malformed::MissingImage)?;
    let is_lossy = image.kind == VP8;
    let has_alpha = canvas.has_alpha
        || alpha.is_some()
        || (!is_lossy && lossless_uses_alpha(image.data(bytes.bytes)));
    Ok(File {
        width: canvas.width,
        height: canvas.height,
        has_alpha,
        compression: if is_lossy {
            Compression::Lossy
        } else {
            Compression::Lossless
        },
        extras,
        content: Content::Still(Still {
            image,
            // A lossless image has its own.
            alpha: alpha.filter(|_| is_lossy),
        }),
    })
}

/// Finds the chunks of an animation, from `position` on, and counts its frames.
fn parse_animation(bytes: Bytes<'_>, position: u64, canvas: &Canvas) -> Result<File, DecodeError> {
    let mut extras = Extras::default();
    let mut frames = Frames {
        file_end: bytes.end,
        extras,
        start: position,
        num_frames: 0,
        loop_count: LoopCount::Forever,
        duration_ms: 0,
        background: Rgba::TRANSPARENT,
        use_alpha: canvas.has_alpha,
    };
    let (mut has_lossy, mut has_lossless) = (false, false);
    let mut next = position;
    while let Some(frame) = find_frame(&bytes, next, &mut extras)? {
        frames.use_alpha |= frame.uses_alpha;
        frames.num_frames += 1;
        frames.duration_ms += u64::from(frame.duration_ms);
        // Only a lossy image has an ALPH chunk.
        match frame.image {
            Ok(image) if image.kind == VP8L => has_lossless = true,
            Err(_) if frame.alpha.is_none() => {}
            _ => has_lossy = true,
        }
        next = frame.end;
    }
    if frames.num_frames == 0 {
        // It could be in what is missing.
        return Err(if (bytes.bytes.len() as u64) < bytes.end {
            DecodeError::Truncated { within: None }
        } else {
            Malformed::MissingChunk(ANMF).into()
        });
    }

    let anim = extras.anim.ok_or(Malformed::MissingChunk(ANIM))?;
    let Some(&[b, g, r, a, low, high]) = bytes.get(anim) else {
        return Err(DecodeError::Truncated { within: Some(ANIM) });
    };
    frames.background = Rgba::from_file([b, g, r, a]);
    frames.loop_count = LoopCount::from_file(u16::from_le_bytes([low, high]));
    frames.extras = extras;
    Ok(File {
        width: canvas.width,
        height: canvas.height,
        has_alpha: canvas.has_alpha,
        compression: match (has_lossy, has_lossless) {
            (true, true) => Compression::Mixed,
            (true, false) => Compression::Lossy,
            _ => Compression::Lossless,
        },
        extras,
        content: Content::Animation(frames),
    })
}

impl Frames {
    /// The first frame from `position` on, in the bytes of the file.
    pub(super) fn find(&self, file: &[u8], position: u64) -> Result<Option<Frame>, DecodeError> {
        let bytes = Bytes {
            bytes: file,
            end: self.file_end,
        };
        find_frame(&bytes, position, &mut { self.extras })
    }
}

/// Finds the first frame from `position` on, and notes the chunks before it.
/// `None` if there are no more frames.
fn find_frame(
    bytes: &Bytes<'_>,
    mut position: u64,
    extras: &mut Extras,
) -> Result<Option<Frame>, DecodeError> {
    while position < bytes.end {
        let Some(header) = bytes.header(position)? else {
            break;
        };
        position = header.next;
        match header.kind {
            ANMF => {
                if extras.anim.is_none() {
                    return Err(Malformed::MissingChunk(ANIM).into());
                }
                if header.size < ANMF_CHUNK_SIZE as u64 {
                    return Err(Malformed::ChunkSize(ANMF).into());
                }
                if let Some(frame) = parse_frame(bytes, header.start, header.next) {
                    return Ok(Some(frame));
                }
                // There is no image in it, so what follows its fields is looked at
                // like any other chunk.
                position = header.start + ANMF_CHUNK_SIZE as u64;
            }
            ANIM if header.size < 5 => return Err(Malformed::ChunkSize(ANIM).into()),
            // The images are in the frames, and the header comes once.
            kind @ (VP8 | VP8L | ALPH | VP8X) => {
                return Err(Malformed::MisplacedChunk(kind).into());
            }
            _ => extras.note(bytes, &header),
        }
    }
    Ok(None)
}

/// Reads the fields of the frame whose data is from `start` to `end`, and finds
/// its image. `None` if it has neither an image nor alpha.
fn parse_frame(bytes: &Bytes<'_>, start: u64, end: u64) -> Option<Frame> {
    let mut frame = Frame {
        x: 0,
        y: 0,
        width: 0,
        height: 0,
        duration_ms: 0,
        blend: false,
        dispose: false,
        alpha: None,
        image: Err(DecodeError::Truncated { within: Some(ANMF) }),
        uses_alpha: false,
        end,
    };
    let Some(fields) = bytes.get::<ANMF_CHUNK_SIZE>(start) else {
        return Some(frame);
    };
    frame.x = u24(fields, 0) * 2;
    frame.y = u24(fields, 3) * 2;
    frame.width = u24(fields, 6) + 1;
    frame.height = u24(fields, 9) + 1;
    frame.duration_ms = u24(fields, 12);
    frame.blend = fields[15] & 0b10 == 0;
    frame.dispose = fields[15] & 0b01 != 0;

    let mut position = start + ANMF_CHUNK_SIZE as u64;
    loop {
        // An image is found in what follows a frame without one, but not taken
        // from there.
        let header = match bytes.header(position) {
            Ok(Some(header)) => header,
            Ok(None) => return Some(frame),
            Err(error) => {
                frame.image = Err(error);
                return Some(frame);
            }
        };
        position = header.next;
        let chunk = bytes.chunk(&header);
        match chunk.kind {
            ALPH if frame.alpha.is_none() && position <= end => {
                frame.alpha = Some(chunk);
                frame.uses_alpha = true;
            }
            VP8 if position <= end => {
                frame.image = Ok(chunk);
                frame.end = position;
                return Some(frame);
            }
            // It has its own alpha.
            VP8L if position <= end && frame.alpha.is_none() => {
                frame.uses_alpha = lossless_uses_alpha(chunk.data(bytes.bytes));
                frame.image = Ok(chunk);
                frame.end = position;
                return Some(frame);
            }
            VP8 | VP8L | ALPH => {
                frame.image = Err(Malformed::MisplacedChunk(chunk.kind).into());
                return Some(frame);
            }
            _ => {
                frame.image = Err(Malformed::MissingImage.into());
                return frame.alpha.is_some().then_some(frame);
            }
        }
    }
}
