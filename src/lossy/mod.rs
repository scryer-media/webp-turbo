use std::default::Default;
use std::io::Read;
use std::marker::PhantomData;

use crate::decoder::format::{Output, Window};
use crate::decoder::memory::set_len;
use crate::decoder::{DecodingError, UpsamplingMethod};
use crate::error::{DecodeError, Malformed, Vp8Error};
use crate::lossless::ChunkData;

#[cfg(test)]
mod arithmetic_decoder;
mod bit_reader;
mod common;
mod frame;
mod io;
mod quant;
mod tree;
mod vp8;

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

    /// Indicates whether this frame is a keyframe
    // TODO: Remove in the next API breaking release
    pub keyframe: bool,

    /// Indicates whether this frame is intended for display
    pub for_display: bool,

    // Section 9.2
    /// The pixel type of the frame as defined by Section 9.2
    /// of the VP8 Specification
    pub pixel_type: u8,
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
    pub fn decode_frame(mut r: R) -> Result<Frame, DecodingError> {
        // There can be less than the chunk's header claims.
        let mut data = Vec::new();
        r.read_to_end(&mut data)?;
        let headers = vp8::get_headers(&data, data.len())?;
        let params = &headers.params;
        let window = Window::full(params.width.into(), params.height.into());
        let mut frame = Frame {
            width: params.width,
            height: params.height,
            keyframe: true,
            for_display: true,
            pixel_type: u8::from(params.clamp_type),
            ..Frame::default()
        };
        let mut planes = io::PlaneSink::default();
        vp8::parse_frame(headers, &data, &window, &mut planes)?;
        frame.ybuf = planes.y;
        frame.ubuf = planes.u;
        frame.vbuf = planes.v;
        Ok(frame)
    }
}

/// Decodes a frame of `width` by `height` pixels, or the part of it that
/// `output` says, into `buf`, whatever its length was. All pixels are opaque.
///
/// Fails if the frame has another size. The pixels are allocated once the
/// frame's header has been found good.
pub(crate) fn decode_pixels(
    data: &[u8],
    width: u32,
    height: u32,
    output: &Output,
    method: UpsamplingMethod,
    buf: &mut Vec<u8>,
) -> Result<(), DecodeError> {
    let headers = get_headers_for(data, data.len(), width, height)?;
    set_len(buf, output.len()?)?;
    decode_rows(headers, data, output, method, buf)
}

/// Decodes a frame of `width` by `height` pixels, or the part of it that
/// `output` says, into `buf`. All pixels are opaque.
///
/// Fails if the frame has another size, before anything is written, or if
/// `buf` is not exactly large enough. The first rows can have been written when
/// a later error is found.
pub(crate) fn decode_pixels_into(
    data: &[u8],
    width: u32,
    height: u32,
    output: &Output,
    method: UpsamplingMethod,
    buf: &mut [u8],
) -> Result<(), DecodeError> {
    let headers = get_headers_for(data, data.len(), width, height)?;
    decode_rows(headers, data, output, method, buf)
}

fn get_headers_for(
    data: &[u8],
    len: usize,
    width: u32,
    height: u32,
) -> Result<vp8::Headers<'_>, DecodeError> {
    let headers = vp8::get_headers(data, len)?;
    if (
        u32::from(headers.params.width),
        u32::from(headers.params.height),
    ) != (width, height)
    {
        return Err(Malformed::ImageSize.into());
    }
    Ok(headers)
}

fn decode_rows(
    headers: vp8::Headers<'_>,
    data: &[u8],
    output: &Output,
    method: UpsamplingMethod,
    buf: &mut [u8],
) -> Result<(), DecodeError> {
    let (expected, actual) = (output.len()?, buf.len());
    if actual != expected {
        return Err(DecodeError::BufferLength { expected, actual });
    }
    let mut writer = io::PixelWriter::new(output.window, output.layout.format, method)?;
    let mut sink = io::PixelSink {
        writer: &mut writer,
        dst: buf,
    };
    vp8::parse_frame(headers, data, &output.window, &mut sink)
}

/// The width and height of the frame that starts with `data`.
pub(crate) fn frame_size(data: &[u8]) -> Result<(u32, u32), DecodeError> {
    let (width, height, _) = vp8::get_size(data)?;
    Ok((width.into(), height.into()))
}

/// A frame that is decoded to pixels as far as there is data.
pub(crate) struct LossyImage {
    frame: vp8::PartialFrame,
    writer: io::PixelWriter,
}

impl LossyImage {
    /// Reads the headers of a frame of `len` bytes, which has to have this size,
    /// from the first of them. `None` if more are needed.
    ///
    /// Besides a few rows, it takes the memory for the first partition. That is
    /// less than `data` has.
    pub(crate) fn new(
        data: &[u8],
        len: usize,
        width: u32,
        height: u32,
        output: &Output,
        method: UpsamplingMethod,
    ) -> Result<Option<Self>, DecodeError> {
        let headers = match get_headers_for(data, len, width, height) {
            Err(DecodeError::Malformed(Malformed::Vp8(Vp8Error::TooShort))) if data.len() < len => {
                return Ok(None);
            }
            result => result?,
        };
        Ok(Some(Self {
            frame: vp8::PartialFrame::new(headers, &output.window)?,
            writer: io::PixelWriter::new(output.window, output.layout.format, method)?,
        }))
    }

    /// Decodes what there is in `data`, which starts at
    /// [`first_byte`](Self::first_byte) of the frame or before. `is_complete`
    /// says that there will not be more. `pixels` are those of the output.
    pub(crate) fn decode(
        &mut self,
        data: &ChunkData<'_>,
        is_complete: bool,
        pixels: &mut [u8],
    ) -> Result<(), DecodeError> {
        let mut sink = io::PixelSink {
            writer: &mut self.writer,
            dst: pixels,
        };
        self.frame.decode(data, is_complete, &mut sink)
    }

    /// The first byte of the frame that is still needed.
    pub(crate) fn first_byte(&self) -> usize {
        self.frame.first_byte()
    }

    /// How many rows of the output have their colors.
    pub(crate) const fn num_rows(&self) -> usize {
        self.writer.num_final()
    }

    /// The memory that the first partition takes.
    pub(crate) const fn copied(&self) -> usize {
        self.frame.copied()
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::WebPDecoder;

    /// A picture whose token partition, at `TOKENS`, starts with 0xff. No encoder
    /// writes that: the value of the bit reader is over its range from the start.
    #[rustfmt::skip]
    const VALUE_OVER_RANGE: [u8; 100] = [
        0x52, 0x49, 0x46, 0x46, 0x5c, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50,
        0x56, 0x50, 0x38, 0x20, 0x50, 0x00, 0x00, 0x00, 0xf4, 0x04, 0x00, 0x9d,
        0x01, 0x2a, 0x3d, 0x00, 0x29, 0x00, 0x3e, 0x6d, 0x30, 0x92, 0x49, 0x02,
        0x2a, 0x00, 0x00, 0xd8, 0x96, 0x70, 0x62, 0x80, 0x7e, 0xff, 0x91, 0x38,
        0x70, 0x07, 0xe0, 0x07, 0xe0, 0x00, 0x25, 0xb9, 0x8e, 0x19, 0x75, 0xcc,
        0x6c, 0xa3, 0x64, 0x10, 0x00, 0xfe, 0xee, 0x5e, 0x3f, 0xff, 0xdd, 0x3d,
        0x21, 0x03, 0x47, 0xfc, 0xc1, 0xff, 0xff, 0x3d, 0x28, 0x98, 0xfe, 0x7c,
        0xcc, 0xf7, 0x2b, 0x78, 0x90, 0x97, 0xd8, 0x38, 0xfc, 0x8f, 0xa5, 0x07,
        0xb8, 0x00, 0x00, 0x00,
    ];
    const TOKENS: usize = 69;

    fn assert_same_as_libwebp(file: &[u8], name: &str) -> bool {
        let expected = libwebp_oracle::decode_rgba(file);
        let mut decoder = WebPDecoder::new(Cursor::new(file)).unwrap();
        let mut rgb = vec![0; decoder.output_buffer_size().unwrap()];
        let res = decoder.read_image(&mut rgb);
        assert_eq!(res.is_ok(), expected.is_some(), "{name}");
        let Some(expected) = expected else {
            return false;
        };
        let expected = expected.data.as_chunks::<4>().0;
        let same = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .zip(expected)
            .all(|(a, b)| a == &b[..3]);
        assert!(same, "{name}");
        true
    }

    #[test]
    fn a_value_over_the_range_is_read_as_libwebp_reads_it() {
        let mut file = VALUE_OVER_RANGE;
        assert_eq!(file[TOKENS], 0xff);
        assert!(assert_same_as_libwebp(&file, "original"));

        // Other data after the same start.
        let mut x = 0x2545_f491_u32;
        let mut accepted = 0;
        for round in 0..256 {
            for byte in &mut file[TOKENS + 1..] {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                *byte = (x >> 11) as u8;
            }
            accepted += u32::from(assert_same_as_libwebp(&file, &format!("round {round}")));
        }
        assert!(accepted > 0);
    }
}
