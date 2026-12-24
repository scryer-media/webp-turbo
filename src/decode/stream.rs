//! Reading a file from a reader.

use std::fmt;
use std::io::{ErrorKind, Read};

use crate::decode::memory;
use crate::error::{DecodeError, ReadError};

use super::file::{self, Canvas, File};
use super::image::{self, check_animation_options};
use super::{DecodeLimits, DecodeOptions, Image, IncrementalDecoder, OutputSize, Progress};

/// How much is read at once.
const PIECE_LEN: usize = 16 * 1024;

const ENDS_EARLY: DecodeError = DecodeError::Truncated { within: None };

/// A picture that [`decode_from`] read, in the layout that was asked for.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodedPixels {
    /// The width and height in pixels, of the crop if there is one, and the length
    /// of `pixels`.
    pub size: OutputSize,
    /// The rows from top to bottom.
    pub pixels: Vec<u8>,
}

impl fmt::Debug for DecodedPixels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecodedPixels")
            .field("size", &self.size)
            .finish_non_exhaustive()
    }
}

/// Decodes a picture from a reader, such as a file or a socket.
///
/// The pixels are those that [`read`](crate::read) and
/// [`Image::to_pixels`] give for the same bytes.
///
/// A still picture is decoded while it is read, in pieces of up to 16 KiB. No more of
/// the file is kept than an [`IncrementalDecoder`] needs. Reading stops when the picture is
/// complete, without waiting for what follows it in the file.
///
/// The bytes of an animation are needed all at once, so they are collected up to the
/// end that the file gives. As with [`Image::to_pixels`], its first frame comes out. For
/// the others there is [`read_from`].
///
/// Up to 16 KiB more than was needed may have been taken from the reader. If it is needed
/// afterwards, it can be passed as `&mut reader`. A
/// [`BufReader`](std::io::BufReader) around it is of no use.
///
/// For a file that is in memory already, [`read`](crate::read) takes less time and
/// memory. To use rows as soon as they are finished, or if the data does not come from a
/// [`Read`], use an [`IncrementalDecoder`].
///
/// # Errors
///
/// [`ReadError::Io`] with the error of the reader, except that
/// [`Interrupted`](ErrorKind::Interrupted) has it try again.
///
/// [`ReadError::Decode`] for all else. If the reader ends before the picture does, or
/// before the end that an animation gives, that is
/// [`Truncated`](DecodeError::Truncated). The
/// [limit for memory](DecodeLimits::with_max_memory) holds for everything that is
/// allocated here: the pixels, the buffer of 16 KiB, what is kept of the file, and what
/// decoding takes. An animation that says it is larger than that is refused before it
/// is read.
///
/// # Examples
///
/// ```
/// use std::fs::File;
/// use std::io::Read;
/// use webp_turbo::{DecodeLimits, DecodeOptions, PixelFormat, ReadError, decode_from};
///
/// let options = DecodeOptions::new(PixelFormat::Rgba8);
/// let file = File::open("tests/images/gallery1/1.webp")?;
/// let picture = decode_from(file, DecodeLimits::default(), &options)?;
/// assert_eq!((picture.size.width, picture.size.height), (550, 368));
///
/// // Nothing but `Read` is asked for, so a `TcpStream` will do.
/// fn receive(stream: impl Read) -> Result<Vec<u8>, ReadError> {
///     let limits = DecodeLimits::new(16_000_000).with_max_memory(100 << 20);
///     let options = DecodeOptions::new(PixelFormat::Rgba8);
///     Ok(decode_from(stream, limits, &options)?.pixels)
/// }
/// # assert!(receive(File::open("tests/images/gallery1/1.webp")?)? == picture.pixels);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn decode_from(
    mut reader: impl Read,
    limits: impl Into<DecodeLimits>,
    options: &DecodeOptions,
) -> Result<DecodedPixels, ReadError> {
    let limits = limits.into();
    let (mut piece, mut len) = read_start(&mut reader, limits)?;
    let canvas = file::canvas(&piece[..len]);
    if let Some(canvas) = canvas.filter(|canvas| canvas.is_animated) {
        check_size(&canvas, limits)?;
        check_animation_options(options)?;
        let bytes = read_rest(&mut reader, piece, len, limits)?;
        let image = Image::new(&bytes, bytes.capacity() as u64, limits)?;
        return Ok(DecodedPixels {
            size: image.output_size(options)?,
            pixels: image.to_pixels(options)?,
        });
    }

    let mut decoder = IncrementalDecoder::new(limits, options).beside(piece.capacity());
    while decoder.push(&piece[..len])? != Progress::Complete {
        len = read_some(&mut reader, &mut piece)?;
        if len == 0 {
            decoder.finish()?;
            break;
        }
    }
    let size = decoder.output_size().ok_or(ENDS_EARLY)?;
    let pixels = decoder.into_pixels();
    Ok(DecodedPixels { size, pixels })
}

/// Reads a whole WebP file, still or animated, and its headers. Nothing is decoded.
///
/// This is [`read`](crate::read) for a file that is not in memory yet. It is what to use
/// for the frames of an animation, or for metadata. For the pixels of a still picture there
/// is [`decode_from`], which does not keep the file.
///
/// The file is read up to the end that it gives. Up to 16 KiB more may have been taken
/// from the reader.
///
/// ```
/// use std::fs::File;
/// use webp_turbo::{DecodeLimits, DecodeOptions, PixelFormat, read_from};
///
/// let limits = DecodeLimits::default().with_max_memory(200 << 20);
/// let file = read_from(File::open("tests/images/animated/random_lossy.webp")?, limits)?;
/// let mut animation = file.image().animation(&DecodeOptions::new(PixelFormat::Rgba8))?;
/// let mut canvas = vec![0; animation.output_size().len];
/// while let Some(frame) = animation.next_frame(&mut canvas)? {
///     println!("at {} ms for {} ms", frame.timestamp_ms, frame.duration_ms);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`ReadError::Io`] with the error of the reader, except that
/// [`Interrupted`](ErrorKind::Interrupted) has it try again.
///
/// [`ReadError::Decode`] with the errors of [`read`](crate::read), of which those that the
/// start of the file shows come before the rest is read. A reader that ends before the
/// end that the file gives is [`Truncated`](DecodeError::Truncated), also where the
/// picture is complete. The bytes count towards the
/// [limit for memory](DecodeLimits::with_max_memory), and a file that says it is larger is
/// refused before it is read. While they are collected, up to twice as much can be needed.
/// Without a limit a file can take 4 GiB, if that much arrives.
pub fn read_from(
    mut reader: impl Read,
    limits: impl Into<DecodeLimits>,
) -> Result<OwnedImage, ReadError> {
    let limits = limits.into();
    let (start, len) = read_start(&mut reader, limits)?;
    if let Some(canvas) = file::canvas(&start[..len]) {
        check_size(&canvas, limits)?;
    }
    match image::headers(&start[..len], limits) {
        // What is missing can still come.
        Ok(_) | Err(DecodeError::Truncated { .. }) => {}
        Err(error) => return Err(error.into()),
    }
    let mut bytes = read_rest(&mut reader, start, len, limits)?;
    bytes.shrink_to_fit();
    let file = image::headers(&bytes, limits)?;
    Ok(OwnedImage {
        bytes,
        file,
        limits,
    })
}

/// A WebP file that [`read_from`] read, with its bytes.
///
/// [`image`](Self::image) has what can be done with it. The bytes are the only thing
/// that is allocated. They count towards the
/// [limit for memory](DecodeLimits::with_max_memory) in all that is decoded from them,
/// but not in [`Image::memory_estimate`].
#[derive(Clone)]
pub struct OwnedImage {
    bytes: Vec<u8>,
    file: File,
    limits: DecodeLimits,
}

impl OwnedImage {
    /// The image, which borrows the bytes. This costs nothing.
    #[must_use]
    pub fn image(&self) -> Image<'_> {
        let held = self.bytes.capacity() as u64;
        Image::with_headers(&self.bytes, held, self.file, self.limits)
    }

    /// The bytes of the file.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

impl fmt::Debug for OwnedImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnedImage")
            .field("len", &self.bytes.len())
            .field("image", &self.image())
            .finish()
    }
}

/// Reads what is there, at most the length of `buffer`. 0 at the end.
fn read_some(reader: &mut impl Read, buffer: &mut [u8]) -> Result<usize, ReadError> {
    loop {
        return match reader.read(buffer) {
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            // More than there is room for is an error in the reader.
            Ok(len) if len > buffer.len() => Err(ReadError::Io(ErrorKind::InvalidData.into())),
            result => Ok(result?),
        };
    }
}

/// Reads until it is known whether the file is an animation, or there is no more.
/// Gives a buffer and how much of it is filled.
fn read_start(reader: &mut impl Read, limits: DecodeLimits) -> Result<(Vec<u8>, usize), ReadError> {
    memory::budget(limits, 0, PIECE_LEN as u64)?;
    let mut buffer = memory::zeros(PIECE_LEN)?;
    let mut len = 0;
    while !file::has_canvas_header(&buffer[..len]) {
        match read_some(reader, &mut buffer[len..])? {
            0 => break,
            more => len += more,
        }
    }
    Ok((buffer, len))
}

/// Reads the rest of the file, whose first `len` bytes are in `buffer`.
fn read_rest(
    reader: &mut impl Read,
    mut buffer: Vec<u8>,
    mut len: usize,
    limits: DecodeLimits,
) -> Result<Vec<u8>, ReadError> {
    let end = file::riff_end(&buffer[..len])?.ok_or(ENDS_EARLY)?;
    // All of it is needed. If it is not there, that costs no more than what is.
    memory::budget(limits, 0, end)?;
    let end = usize::try_from(end).map_err(|_| DecodeError::OutOfMemory)?;
    while len < end {
        if len == buffer.len() {
            grow(&mut buffer, end, limits)?;
        }
        match read_some(reader, &mut buffer[len..])? {
            0 => return Err(ENDS_EARLY.into()),
            more => len += more,
        }
    }
    buffer.truncate(end);
    Ok(buffer)
}

/// Makes a full buffer up to twice as long, but not longer than `end`.
fn grow(buffer: &mut Vec<u8>, end: usize, limits: DecodeLimits) -> Result<(), DecodeError> {
    let len = buffer.len();
    // The old one is there until its bytes are moved.
    let left = memory::budget(limits, buffer.capacity() as u64, len as u64 + 1)?.left();
    let new = len.saturating_mul(2).min(end).min(left);
    buffer
        .try_reserve_exact(new - len)
        .map_err(|_| DecodeError::OutOfMemory)?;
    buffer.resize(new, 0);
    Ok(())
}

fn check_size(canvas: &Canvas, limits: DecodeLimits) -> Result<(), DecodeError> {
    let (width, height) = (canvas.width, canvas.height);
    if limits.allow(width, height) {
        return Ok(());
    }
    Err(DecodeError::TooLarge {
        width,
        height,
        limits,
    })
}
