//! Pictures that are handed out a few rows at a time, and those that stay planes.

use std::fmt;
use std::ops::Range;

use crate::decode::format::{Band, Output};
use crate::encode::{InputPlane, PlanarImage};
use crate::error::DecodeError;
use crate::lossy;
use crate::pixel::Channel;

/// Some finished rows of a picture, in the layout that was asked for.
///
/// [`Image::decode_pixel_rows`](crate::Image::decode_pixel_rows) and
/// [`decode_pixel_rows_from`](crate::decode_pixel_rows_from) hand them out.
#[derive(Clone, Copy)]
pub struct PixelRows<'a> {
    width: u32,
    height: u32,
    first_row: u32,
    num_rows: u32,
    row_len: usize,
    stride: usize,
    pixels: &'a [u8],
}

impl<'a> PixelRows<'a> {
    pub(super) fn new(output: &Output, band: Band<'a>) -> Self {
        Self {
            width: output.window.width as u32,
            height: output.window.height as u32,
            first_row: band.first_row as u32,
            num_rows: output.rows_in(band.pixels.len()) as u32,
            row_len: output.row_len(),
            stride: output.stride,
            pixels: band.pixels,
        }
    }

    /// The width in pixels of all that is decoded, which is that of the crop if there is
    /// one.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// The number of rows of all that is decoded. The end of the last rows is this.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Which rows these are. There is at least one, and the next ones begin where these end.
    #[must_use]
    pub const fn rows(&self) -> Range<u32> {
        self.first_row..self.first_row + self.num_rows
    }

    /// The number of bytes from the start of one row to that of the next. There is nothing
    /// between them unless the options have a [stride](crate::DecodeOptions::with_stride).
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// The bytes of all these rows, from the first to the end of the last one. What is
    /// between two of them means nothing.
    #[must_use]
    pub const fn pixels(&self) -> &'a [u8] {
        self.pixels
    }

    /// The bytes of row `y` of the picture, without what follows them. `None` unless it is in
    /// [`rows`](Self::rows).
    #[must_use]
    pub fn row(&self, y: u32) -> Option<&'a [u8]> {
        if !self.rows().contains(&y) {
            return None;
        }
        let start = (y - self.first_row) as usize * self.stride;
        self.pixels.get(start..start + self.row_len)
    }
}

impl fmt::Debug for PixelRows<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PixelRows")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("rows", &self.rows())
            .finish_non_exhaustive()
    }
}

/// Takes rows until it fails.
pub(super) type TakeRows<'a> = dyn FnMut(&PixelRows<'_>) -> Result<(), DecodeError> + 'a;

/// What a decoder is stopped with when the caller wants no more. The caller's own error
/// comes out in its place.
const STOPPED: DecodeError = DecodeError::InputMode;

/// Keeps the error of the caller in `reason`, and gives one to stop the decoder with.
pub(super) fn or_stop<E>(result: Result<(), E>, reason: &mut Option<E>) -> Result<(), DecodeError> {
    result.map_err(|error| {
        *reason = Some(error);
        STOPPED
    })
}

/// Runs a decoder that puts the error of the caller in what it is given, with
/// [`or_stop`]. That error comes before its own.
pub(super) fn until_stopped<T, E, F: From<E>>(
    decode: impl FnOnce(&mut Option<F>) -> Result<T, E>,
) -> Result<T, F> {
    let mut reason = None;
    let result = decode(&mut reason);
    match reason {
        Some(error) => Err(error),
        None => Ok(result?),
    }
}

/// Some rows of the planes of a lossy picture, as the file has them.
/// [`Image::decode_rows`](crate::Image::decode_rows) hands them out.
///
/// The samples are those of BT.601 in limited range, where luma goes from 16 to 235.
/// Cb and Cr have one for each two by two pixels. Alpha goes from 0 to 255.
///
/// A decoder may hand out the colours first and alpha after them, or both together, and
/// says which. This one always has alpha in the same `CodedRows` as the colours of its
/// rows. What needs pixels with their alpha, from a decoder of either kind, uses the rows
/// in a pixel format, which here is
/// [`Image::decode_pixel_rows`](crate::Image::decode_pixel_rows).
#[derive(Clone, Copy)]
pub struct CodedRows<'a> {
    width: u32,
    height: u32,
    rows: (u32, u32),
    planes: [PlaneRows<'a>; 4],
    num_planes: usize,
}

/// What planes with no rows have.
const NO_ROWS: PlaneRows<'static> = PlaneRows {
    channel: Channel::Alpha,
    width: 0,
    rows: (0, 0),
    stride: 0,
    samples: &[],
};

impl<'a> CodedRows<'a> {
    /// `rows` are of a picture of this size, and `alpha` has those that are in it.
    /// `None` if there are none.
    pub(super) fn new(
        (width, height): (u32, u32),
        rows: &lossy::Rows<'a>,
        alpha: Option<&'a [u8]>,
    ) -> Option<Self> {
        let first = rows.top as u32;
        let end = height.min(first + rows.height as u32);
        if first >= end {
            return None;
        }
        let chroma = (first / 2, end.div_ceil(2));
        let plane = |channel, width: u32, rows: (u32, u32), samples: &'a [u8], stride: usize| {
            let len = (rows.1 - rows.0 - 1) as usize * stride + width as usize;
            PlaneRows {
                channel,
                width,
                rows,
                stride,
                samples: &samples[..len],
            }
        };
        let (y, uv, uv_width) = (rows.y_stride, rows.uv_stride, width.div_ceil(2));
        Some(Self {
            width,
            height,
            rows: (first, end),
            planes: [
                plane(Channel::Luma, width, (first, end), rows.y, y),
                plane(Channel::Cb, uv_width, chroma, rows.u, uv),
                plane(Channel::Cr, uv_width, chroma, rows.v, uv),
                match alpha {
                    Some(alpha) => {
                        plane(Channel::Alpha, width, (first, end), alpha, width as usize)
                    }
                    None => NO_ROWS,
                },
            ],
            num_planes: if alpha.is_some() { 4 } else { 3 },
        })
    }

    /// The width of the picture in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// The height of the picture in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Which rows of the picture these are, and so of luma and alpha. They are counted in
    /// the picture as it is in the file, before any [crop](crate::Crop). There is at least
    /// one. The first is even, and the end is even or the height of the picture, so that
    /// no row of chroma is shared with the next ones.
    #[must_use]
    pub const fn rows(&self) -> Range<u32> {
        self.rows.0..self.rows.1
    }

    /// The number of bits of a sample, which is 8 in every WebP file.
    #[must_use]
    pub const fn bit_depth(&self) -> u8 {
        8
    }

    /// Whether the colours have the full range of their bits. They never do in WebP.
    #[must_use]
    pub const fn is_full_range(&self) -> bool {
        false
    }

    /// Whether these are rows of alpha alone. They never are, because alpha comes with
    /// the colours.
    #[must_use]
    pub const fn is_alpha(&self) -> bool {
        false
    }

    /// The rows of one plane. `None` for alpha if the file has none.
    #[must_use]
    pub fn plane(&self, channel: Channel) -> Option<&PlaneRows<'a>> {
        self.planes().iter().find(|plane| plane.channel == channel)
    }

    /// The rows of every plane: luma, Cb and Cr, and then alpha if the file has it.
    #[must_use]
    pub fn planes(&self) -> &[PlaneRows<'a>] {
        &self.planes[..self.num_planes]
    }
}

impl fmt::Debug for CodedRows<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CodedRows")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("rows", &self.rows())
            .field("planes", &self.planes())
            .finish()
    }
}

/// The rows of one plane of [`CodedRows`], a byte for each sample.
#[derive(Clone, Copy)]
pub struct PlaneRows<'a> {
    channel: Channel,
    width: u32,
    rows: (u32, u32),
    stride: usize,
    samples: &'a [u8],
}

impl<'a> PlaneRows<'a> {
    /// Which plane these rows are of.
    #[must_use]
    pub const fn channel(&self) -> Channel {
        self.channel
    }

    /// The number of samples in a row. For Cb and Cr it is half the width of the picture,
    /// rounded up.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Which rows of the plane these are. The next ones begin where these end.
    #[must_use]
    pub const fn rows(&self) -> Range<u32> {
        self.rows.0..self.rows.1
    }

    /// The number of samples from the start of one row to that of the next.
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// The samples of all these rows, from the first to the end of the last one. What is
    /// between two of them means nothing.
    #[must_use]
    pub const fn samples(&self) -> &'a [u8] {
        self.samples
    }

    /// Row `y` of the plane. `None` unless it is in [`rows`](Self::rows).
    #[must_use]
    pub fn row(&self, y: u32) -> Option<&'a [u8]> {
        if !self.rows().contains(&y) {
            return None;
        }
        let start = (y - self.rows.0) as usize * self.stride;
        self.samples.get(start..start + self.width as usize)
    }
}

impl fmt::Debug for PlaneRows<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlaneRows")
            .field("channel", &self.channel)
            .field("width", &self.width)
            .field("rows", &self.rows())
            .field("stride", &self.stride)
            .finish_non_exhaustive()
    }
}

/// The planes of a lossy picture, as the file has them, in rows without padding.
/// [`Image::decode_planes`](crate::Image::decode_planes) gives them.
///
/// The samples are those of BT.601 in limited range, where luma goes from 16 to 235.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlanarPicture {
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
    /// Luma, a byte for each pixel.
    pub luma: Vec<u8>,
    /// Cb, a byte for each two by two pixels. Its width and height are those of the
    /// picture, halved and rounded up.
    pub cb: Vec<u8>,
    /// Cr, the same.
    pub cr: Vec<u8>,
    /// Alpha, a byte for each pixel. The colours are not multiplied by it. `None` if the
    /// file has none.
    pub alpha: Option<Vec<u8>>,
}

impl PlanarPicture {
    /// The planes for [`encode_planes`](crate::encode_planes), which borrows them.
    pub fn as_image(&self) -> PlanarImage<'_> {
        let (width, uv_width) = (self.width as usize, self.width.div_ceil(2) as usize);
        let planes = [
            InputPlane::new(&self.luma, width),
            InputPlane::new(&self.cb, uv_width),
            InputPlane::new(&self.cr, uv_width),
        ];
        let image = PlanarImage::new(self.width, self.height, planes);
        match &self.alpha {
            Some(alpha) => image.with_alpha(InputPlane::new(alpha, width)),
            None => image,
        }
    }
}

impl fmt::Debug for PlanarPicture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlanarPicture")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("has_alpha", &self.alpha.is_some())
            .finish_non_exhaustive()
    }
}
