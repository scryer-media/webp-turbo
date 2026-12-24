use std::default::Default;
use std::io::Read;
use std::marker::PhantomData;

use crate::decoder::{DecodingError, UpsamplingMethod};
use crate::dsp::dec::yuv::PixelFormat;

#[cfg(test)]
mod arithmetic_decoder;
mod arithmetic_encoder;
mod bit_reader;
mod common;
pub(crate) mod encoder;
mod frame;
mod io;
mod prediction;
mod quant;
mod transform;
mod tree;
mod vp8;
mod yuv;

/// A Representation of the last decoded video frame
#[derive(Default, Debug, Clone)]
pub struct Frame {
    /// The width of the luma plane
    pub width: u16,

    /// The height of the luma plane
    pub height: u16,

    /// The luma plane of the frame
    pub ybuf: Vec<u8>,

    /// The blue plane of the frame
    pub ubuf: Vec<u8>,

    /// The red plane of the frame
    pub vbuf: Vec<u8>,

    pub(crate) version: u8,

    /// Indicates whether this frame is a keyframe
    // TODO: Remove in the next API breaking release
    pub keyframe: bool,

    /// Indicates whether this frame is intended for display
    pub for_display: bool,

    // Section 9.2
    /// The pixel type of the frame as defined by Section 9.2
    /// of the VP8 Specification
    pub pixel_type: u8,

    // Section 9.4 and 15
    pub(crate) filter_type: bool, //if true uses simple filter // if false uses normal filter
    pub(crate) filter_level: u8,
    pub(crate) sharpness_level: u8,
}

impl Frame {
    /// Gets the buffer size
    #[must_use]
    pub fn get_buf_size(&self) -> usize {
        self.ybuf.len() * 3
    }
}

/// VP8 Decoder
///
/// Only decodes keyframes
pub struct Vp8Decoder<R> {
    reader: PhantomData<R>,
}

impl<R: Read> Vp8Decoder<R> {
    /// Decodes the current frame
    pub fn decode_frame(r: R) -> Result<Frame, DecodingError> {
        let data = read_all(r)?;
        let headers = vp8::get_headers(&data)?;
        let mut frame = Frame {
            width: headers.width,
            height: headers.height,
            version: headers.profile,
            keyframe: true,
            for_display: true,
            pixel_type: u8::from(headers.clamp_type),
            filter_type: headers.filter_hdr.simple,
            filter_level: headers.filter_hdr.level as u8,
            sharpness_level: headers.filter_hdr.sharpness as u8,
            ..Frame::default()
        };
        let mut planes = io::PlaneSink::default();
        vp8::parse_frame(headers, &mut planes)?;
        frame.ybuf = planes.y;
        frame.ubuf = planes.u;
        frame.vbuf = planes.v;
        Ok(frame)
    }
}

/// Decodes a frame of `width` by `height` pixels.
///
/// Fails if the frame has another size. The pixels are allocated once the
/// frame's header has been found good.
pub(crate) fn decode_pixels(
    r: impl Read,
    width: u32,
    height: u32,
    format: PixelFormat,
    method: UpsamplingMethod,
) -> Result<Vec<u8>, DecodingError> {
    let data = read_all(r)?;
    let headers = get_headers_for(&data, width, height)?;
    let len = usize::from(headers.width) * usize::from(headers.height) * format.bytes();
    let mut buf = vec![0; len];
    decode_rows(headers, format, method, &mut buf)?;
    Ok(buf)
}

/// Decodes a frame of `width` by `height` pixels into `buf`.
///
/// Fails if the frame has another size, before anything is written, or if
/// `buf` is not exactly large enough. The first rows can have been written when
/// a later error is found.
pub(crate) fn decode_pixels_into(
    r: impl Read,
    width: u32,
    height: u32,
    format: PixelFormat,
    method: UpsamplingMethod,
    buf: &mut [u8],
) -> Result<(), DecodingError> {
    let data = read_all(r)?;
    let headers = get_headers_for(&data, width, height)?;
    decode_rows(headers, format, method, buf)
}

/// Reads what there is, which can be less than the chunk's header claims.
fn read_all(mut r: impl Read) -> Result<Vec<u8>, DecodingError> {
    let mut data = Vec::new();
    r.read_to_end(&mut data)?;
    Ok(data)
}

fn get_headers_for(
    data: &[u8],
    width: u32,
    height: u32,
) -> Result<vp8::Headers<'_>, DecodingError> {
    let headers = vp8::get_headers(data)?;
    if u32::from(headers.width) != width || u32::from(headers.height) != height {
        return Err(DecodingError::InconsistentImageSizes);
    }
    Ok(headers)
}

fn decode_rows(
    headers: vp8::Headers<'_>,
    format: PixelFormat,
    method: UpsamplingMethod,
    buf: &mut [u8],
) -> Result<(), DecodingError> {
    let (width, height) = (usize::from(headers.width), usize::from(headers.height));
    if buf.len() != width * height * format.bytes() {
        return Err(DecodingError::ImageTooLarge);
    }
    let mut sink = io::PixelSink::new(width, height, format, method, buf);
    vp8::parse_frame(headers, &mut sink)
}
