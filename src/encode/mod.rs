//! Encoding of WebP files.

mod animation;
mod error;
mod pixels;
mod planar;
mod rows;
mod settings;
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;

use std::borrow::Cow;
use std::fmt;

pub use animation::{AnimationEncoder, AnimationOptions};
pub use error::{EncodeError, Setting};
pub use pixels::Pixels;
pub use planar::{InputPlane, PlanarImage};
pub use rows::RowEncoder;
pub use settings::{Coding, LoopFilter, Lossless, Lossy, Target};

use crate::enc::{self, Config, Picture};
use crate::pixel::PixelFormat;

/// The largest width and height of a picture, in pixels.
///
/// The canvas of an animation can be larger, but not the part of it that a frame
/// changes.
pub const MAX_DIMENSION: u32 = 16_383;

/// How to encode a picture: the compression, the threads to use, and the metadata
/// that goes into the file.
///
/// ```
/// use webp_turbo::{EncodeOptions, Lossy};
///
/// let profile = [0; 128];
/// let options = EncodeOptions::new(Lossy::new(80.0).with_method(6))
///     .with_threads(2)
///     .with_icc_profile(&profile);
/// ```
#[derive(Clone, Copy)]
#[must_use]
pub struct EncodeOptions<'a> {
    coding: Coding,
    threads: u16,
    metadata: Metadata<'a>,
}

/// The parts of a file that are not pixels. Empty ones are left out.
#[derive(Clone, Copy, Default)]
struct Metadata<'a> {
    icc: &'a [u8],
    exif: &'a [u8],
    xmp: &'a [u8],
}

impl<'a> EncodeOptions<'a> {
    /// Encodes with these settings, which are of [`Lossy`] or [`Lossless`].
    pub fn new(coding: impl Into<Coding>) -> Self {
        Self::with_coding(coding.into())
    }

    /// Lossy compression, from 0, the smallest file, to 100, the best picture:
    /// [`Lossy::new`].
    pub const fn lossy(quality: f32) -> Self {
        Self::with_coding(Coding::Lossy(Lossy::new(quality)))
    }

    /// Lossless compression with the default settings: [`Lossless::new`].
    pub const fn lossless() -> Self {
        Self::with_coding(Coding::Lossless(Lossless::new()))
    }

    const fn with_coding(coding: Coding) -> Self {
        Self {
            coding,
            threads: 1,
            metadata: Metadata {
                icc: &[],
                exif: &[],
                xmp: &[],
            },
        }
    }

    /// Encodes on up to `threads` threads. The file is the same for any number.
    ///
    /// With 1, which is the default and what 0 means too, all of the work is done on
    /// the calling thread. With more, a second one is started where there is work
    /// for it, which takes less time and more memory. Numbers above 2 make no
    /// difference yet, and none does on WebAssembly.
    ///
    /// A lossy picture is analysed in two parts, and its alpha is compressed next to
    /// its colours. For a lossless one the combinations of transforms that are tried
    /// are shared out, of which there are several only at the highest
    /// [levels](Lossless::with_level).
    pub const fn with_threads(mut self, threads: u16) -> Self {
        self.threads = threads;
        self
    }

    /// Attaches an ICC profile, as it is; an empty one is left out.
    pub const fn with_icc_profile(mut self, icc: &'a [u8]) -> Self {
        self.metadata.icc = icc;
        self
    }

    /// Attaches Exif metadata, as it is; an empty one is left out.
    pub const fn with_exif(mut self, exif: &'a [u8]) -> Self {
        self.metadata.exif = exif;
        self
    }

    /// Attaches an XMP packet, as it is; an empty one is left out.
    pub const fn with_xmp(mut self, xmp: &'a [u8]) -> Self {
        self.metadata.xmp = xmp;
        self
    }
}

impl fmt::Debug for EncodeOptions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncodeOptions")
            .field("coding", &self.coding)
            .field("threads", &self.threads)
            .field("metadata", &self.metadata)
            .finish()
    }
}

impl fmt::Debug for Metadata<'_> {
    /// The number of bytes of each.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Metadata")
            .field("icc", &self.icc.len())
            .field("exif", &self.exif.len())
            .field("xmp", &self.xmp.len())
            .finish()
    }
}

/// Encodes RGBA8 pixels (row by row, no padding, colour not multiplied by alpha) as
/// a WebP file.
///
/// `rgba` may be borrowed or owned. An owned buffer is freed once its pixels are
/// converted, before the encode takes most of its memory. The file is the same
/// either way, and is the one libwebp writes with the same settings.
///
/// ```
/// use webp_turbo::{EncodeOptions, encode_rgba8};
///
/// let pixels = [200, 40, 40, 255].repeat(32 * 16);
/// let options = EncodeOptions::lossy(80.0);
/// let kept = encode_rgba8(&pixels, 32, 16, &options)?;
/// let given = encode_rgba8(pixels, 32, 16, &options)?;
/// assert_eq!(kept, given);
/// # Ok::<(), webp_turbo::EncodeError>(())
/// ```
///
/// # Errors
///
/// Refuses dimensions, a buffer length or a setting outside what is allowed, and
/// reports a picture that does not fit the format; see [`EncodeError`].
pub fn encode_rgba8<'a>(
    rgba: impl Into<Cow<'a, [u8]>>,
    width: u32,
    height: u32,
    options: &EncodeOptions<'_>,
) -> Result<Vec<u8>, EncodeError> {
    encode(
        Pixels::new(rgba, width, height, PixelFormat::Rgba8),
        options,
    )
}

/// Encodes pixels of any format as a WebP file.
///
/// It does what [`encode_rgba8`] does. The file does not depend on the format:
/// pixels that are the same colours give the same file, also grey ones and opaque
/// ones without an alpha channel.
///
/// ```
/// use webp_turbo::{EncodeOptions, Lossless, PixelFormat, Pixels, encode};
///
/// let bgra = [40, 40, 200, 255].repeat(32 * 16);
/// let options = EncodeOptions::new(Lossless::new().with_level(9));
/// let file = encode(Pixels::new(&bgra, 32, 16, PixelFormat::Bgra8), &options)?;
///
/// let grey = Pixels::luma8(vec![128; 32 * 16], 32, 16);
/// let file = encode(grey, &options)?;
/// # Ok::<(), webp_turbo::EncodeError>(())
/// ```
///
/// # Errors
///
/// Those of [`encode_rgba8`], and a stride that is too short.
pub fn encode(pixels: Pixels<'_>, options: &EncodeOptions<'_>) -> Result<Vec<u8>, EncodeError> {
    let size = pixels.size();
    check_size(size)?;
    pixels.check()?;
    let config = options.coding.config(options.threads)?;
    // libwebp converts from an ARGB picture when the conversion has settings.
    // Converting the caller's pixels gives the same planes for less memory.
    let conversion = (!config.lossless).then(|| config.yuv_conversion());
    let picture = pixels.import(conversion)?;
    encode_picture(&config, picture, size, &options.metadata)
}

/// Encodes 4:2:0 planes, such as those of a video frame or a JPEG file, as a lossy
/// WebP file.
///
/// The samples go to the encoder as they are, which spares a conversion to RGB and
/// back, and the loss of it.
///
/// The planes are read where they are. Those of colour are copied if the picture is
/// transparent somewhere, so that what is not seen can be made to take less, unless
/// [`Lossy::with_exact`] is set. Cb and Cr are copied if their strides differ.
///
/// ```
/// use webp_turbo::{EncodeOptions, InputPlane, PlanarImage, encode_planes};
///
/// let luma = vec![120; 64 * 48];
/// let chroma = vec![128; 32 * 24];
/// let planes = [
///     InputPlane::new(&luma, 64),
///     InputPlane::new(&chroma, 32),
///     InputPlane::new(&chroma, 32),
/// ];
/// let image = PlanarImage::new(64, 48, planes);
/// let file = encode_planes(&image, &EncodeOptions::lossy(80.0))?;
/// # Ok::<(), webp_turbo::EncodeError>(())
/// ```
///
/// # Errors
///
/// Refuses what [`encode_rgba8`] refuses, planes that do not have the samples they
/// should, and [`Lossless`] settings; see [`EncodeError`].
pub fn encode_planes(
    image: &PlanarImage<'_>,
    options: &EncodeOptions<'_>,
) -> Result<Vec<u8>, EncodeError> {
    let size = image.size();
    check_size(size)?;
    let config = options.coding.config(options.threads)?;
    if config.lossless {
        return Err(EncodeError::PlanesNeedLossy);
    }
    let picture = image.import()?;
    encode_picture(&config, picture, size, &options.metadata)
}

fn check_size((width, height): (u32, u32)) -> Result<(), EncodeError> {
    let allowed = 1..=MAX_DIMENSION;
    if allowed.contains(&width) && allowed.contains(&height) {
        Ok(())
    } else {
        Err(EncodeError::Dimensions { width, height })
    }
}

fn encode_picture(
    config: &Config,
    picture: Picture<'_>,
    size: (u32, u32),
    metadata: &Metadata<'_>,
) -> Result<Vec<u8>, EncodeError> {
    let file = enc::encode_owned(config, picture)?;
    if metadata.icc.is_empty() && metadata.exif.is_empty() && metadata.xmp.is_empty() {
        return Ok(file);
    }
    let still = StillFile::parse(&file, size).ok_or(EncodeError::Internal)?;
    still.with(metadata)
}

/// A file of the encoder's, taken apart to be written with metadata. A
/// [`Mux`](crate::mux::Mux) gives the same file, but holds two more copies of the
/// image.
struct StillFile<'a> {
    size: (u32, u32),
    has_alpha: bool,
    /// The chunks of the image, each with its header and padding.
    chunks: &'a [u8],
}

impl<'a> StillFile<'a> {
    /// `None` if `file` is not a complete WebP file.
    fn parse(file: &'a [u8], size: (u32, u32)) -> Option<Self> {
        const ALPHA_FLAG: u8 = 0x10;
        let chunks = file.strip_prefix(b"RIFF")?.get(4..)?;
        let chunks = chunks.strip_prefix(b"WEBP")?;
        // The payload of the first chunk follows eight bytes of header.
        let (has_alpha, chunks) = match chunks.get(..4)? {
            b"VP8X" => (chunks.get(8)? & ALPHA_FLAG != 0, chunks.get(18..)?),
            // The flag follows a signature byte and 28 bits of size.
            b"VP8L" => (chunks.get(12)? & 0x10 != 0, chunks),
            _ => (false, chunks),
        };
        Some(StillFile {
            size,
            has_alpha,
            chunks,
        })
    }

    /// The file with the metadata that is not empty.
    fn with(&self, metadata: &Metadata<'_>) -> Result<Vec<u8>, EncodeError> {
        let &Metadata { icc, exif, xmp } = metadata;
        let mut flags = 0_u32;
        for (present, flag) in [
            (!icc.is_empty(), 0x20),
            (self.has_alpha, 0x10),
            (!exif.is_empty(), 0x08),
            (!xmp.is_empty(), 0x04),
        ] {
            if present {
                flags |= flag;
            }
        }

        let padded = |data: &[u8]| data.len() as u64 + data.len() as u64 % 2;
        let mut size = 12 + 18 + self.chunks.len() as u64;
        for data in [icc, exif, xmp] {
            if !data.is_empty() {
                size += 8 + padded(data);
            }
        }
        // The file, and so each chunk, has to fit 32 bits with its header.
        let size = u32::try_from(size).map_err(|_| EncodeError::FileTooLarge)?;

        let mut file = Vec::new();
        file.try_reserve_exact(size as usize)
            .map_err(|_| EncodeError::OutOfMemory)?;
        file.extend_from_slice(b"RIFF");
        file.extend_from_slice(&(size - 8).to_le_bytes());
        file.extend_from_slice(b"WEBPVP8X");
        file.extend_from_slice(&10_u32.to_le_bytes());
        file.extend_from_slice(&flags.to_le_bytes());
        file.extend_from_slice(&(self.size.0 - 1).to_le_bytes()[..3]);
        file.extend_from_slice(&(self.size.1 - 1).to_le_bytes()[..3]);

        let push_chunk = |file: &mut Vec<u8>, fourcc: &[u8; 4], data: &[u8]| {
            if data.is_empty() {
                return;
            }
            file.extend_from_slice(fourcc);
            file.extend_from_slice(&(data.len() as u32).to_le_bytes());
            file.extend_from_slice(data);
            if !data.len().is_multiple_of(2) {
                file.push(0);
            }
        };
        push_chunk(&mut file, b"ICCP", icc);
        file.extend_from_slice(self.chunks);
        push_chunk(&mut file, b"EXIF", exif);
        push_chunk(&mut file, b"XMP ", xmp);
        debug_assert_eq!(file.len(), size as usize);
        Ok(file)
    }
}
