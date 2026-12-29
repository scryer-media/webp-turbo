use crate::decode::Upsampling;
use crate::decode::format::{Output, TakeBand, Window};
use crate::decode::memory::{self, Budget, set_len};
use crate::error::{DecodeError, Malformed, Vp8Error};
use crate::lossless::ChunkData;

#[cfg(test)]
mod arithmetic_decoder;
mod bit_reader;
mod common;
mod frame;
mod io;
mod quant;
pub(crate) mod tree;
mod vp8;

pub(crate) use io::{MAX_ROWS, Rows};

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
    upsampling: Upsampling,
    buf: &mut Vec<u8>,
) -> Result<(), DecodeError> {
    let headers = get_headers_for(data, data.len(), width, height)?;
    set_len(buf, output.len()?)?;
    decode_rows(headers, data, output, upsampling, buf)
}

/// Decodes a frame of `width` by `height` pixels, or the part of it that
/// `output` says, into `buf`. All pixels are opaque.
///
/// Fails if the frame has another size, before anything is written, or if
/// `buf` is not large enough. The first rows can have been written when
/// a later error is found.
pub(crate) fn decode_pixels_into(
    data: &[u8],
    width: u32,
    height: u32,
    output: &Output,
    upsampling: Upsampling,
    buf: &mut [u8],
) -> Result<(), DecodeError> {
    let headers = get_headers_for(data, data.len(), width, height)?;
    decode_rows(headers, data, output, upsampling, buf)
}

/// Decodes a frame of `width` by `height` pixels, or the part of it that `output` says,
/// a few rows at a time. `room` has the length of [`MAX_ROWS`] rows, or of all if there
/// are fewer, and is where they are when `take` gets them. All pixels are opaque.
pub(crate) fn decode_bands(
    data: &[u8],
    width: u32,
    height: u32,
    output: &Output,
    upsampling: Upsampling,
    room: &mut [u8],
    take: &mut TakeBand<'_>,
) -> Result<(), DecodeError> {
    let headers = get_headers_for(data, data.len(), width, height)?;
    let mut writer = io::PixelWriter::new(output, upsampling)?;
    let mut sink = io::BandSink {
        writer: &mut writer,
        room,
        take,
    };
    vp8::parse_frame(headers, data, &output.window, &mut sink)
}

/// Decodes a frame of `width` by `height` pixels to the samples it has, a few rows at a
/// time. The first of them is even.
pub(crate) fn decode_samples(
    data: &[u8],
    width: u32,
    height: u32,
    take: &mut dyn FnMut(&Rows<'_>) -> Result<(), DecodeError>,
) -> Result<(), DecodeError> {
    let headers = get_headers_for(data, data.len(), width, height)?;
    let window = Window::full(width, height);
    vp8::parse_frame(headers, data, &window, &mut io::SampleSink(take))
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
    upsampling: Upsampling,
    buf: &mut [u8],
) -> Result<(), DecodeError> {
    let (expected, actual) = (output.len()?, buf.len());
    if actual < expected {
        return Err(DecodeError::BufferLength { expected, actual });
    }
    let mut writer = io::PixelWriter::new(output, upsampling)?;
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
    /// Besides itself and a few rows, it takes the memory for the first partition.
    /// That is less than `data` has. All of it comes out of `memory`.
    pub(crate) fn new(
        data: &[u8],
        len: usize,
        width: u32,
        height: u32,
        output: &Output,
        upsampling: Upsampling,
        memory: &mut Budget,
    ) -> Result<Option<Self>, DecodeError> {
        let headers = match get_headers_for(data, len, width, height) {
            Err(DecodeError::Malformed(Malformed::Vp8(Vp8Error::TooShort))) if data.len() < len => {
                return Ok(None);
            }
            result => result?,
        };
        memory.take::<Self>(1)?;
        memory.take::<u8>(memory::lossy(width, output.window.width as u32) as usize)?;
        Ok(Some(Self {
            frame: vp8::PartialFrame::new(headers, &output.window, memory)?,
            writer: io::PixelWriter::new(output, upsampling)?,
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

    /// Decodes what there is as [`decode`](Self::decode) does, and passes the finished
    /// rows on as [`decode_bands`] does.
    pub(crate) fn decode_bands(
        &mut self,
        data: &ChunkData<'_>,
        is_complete: bool,
        room: &mut [u8],
        take: &mut TakeBand<'_>,
    ) -> Result<(), DecodeError> {
        let mut sink = io::BandSink {
            writer: &mut self.writer,
            room,
            take,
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
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::decode::{DecodeLimits, DecodeOptions, read};
    use crate::enc::{Config, test_util};
    use crate::pixel::PixelFormat;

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
        let image = read(file, DecodeLimits::default()).unwrap();
        let rgb = image.to_pixels(&DecodeOptions::new(PixelFormat::Rgb8));
        assert_eq!(rgb.is_ok(), expected.is_some(), "{name}");
        let Some(expected) = expected else {
            return false;
        };
        let expected = expected.data.as_chunks::<4>().0;
        let same = rgb
            .unwrap()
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

    /// The first partition counts before it is copied, on top of the image and its rows.
    #[test]
    fn a_partial_image_takes_its_memory_from_the_budget() {
        let data = &VALUE_OVER_RANGE[20..];
        let (width, height) = frame_size(data).unwrap();
        let options = DecodeOptions::new(PixelFormat::Rgb8);
        let output = options.output(width, height, true).unwrap();
        let unread = vp8::get_headers(data, data.len()).unwrap().br.unread();
        assert!(!unread.is_empty());
        let rows = memory::lossy(width, width) as usize;
        let needed = size_of::<LossyImage>() + rows + unread.len();

        let new = |data: &[u8], len, max_memory: usize| {
            let limits = DecodeLimits::default().with_max_memory(max_memory as u64);
            let mut budget = memory::budget(limits, 0, 0).unwrap();
            let upsampling = Upsampling::default();
            let image =
                LossyImage::new(data, len, width, height, &output, upsampling, &mut budget)?;
            Ok((image.is_some(), budget.left()))
        };
        assert_eq!(new(data, data.len(), needed), Ok((true, 0)));
        assert_eq!(new(data, data.len(), needed + 1000), Ok((true, 1000)));
        // Nothing is taken before the headers are there.
        assert_eq!(new(&data[..30], data.len(), needed), Ok((false, needed)));
        for max_memory in [0, rows, needed - unread.len(), needed - 1] {
            let result = new(data, data.len(), max_memory);
            assert!(
                matches!(result, Err(DecodeError::TooMuchMemory { .. })),
                "{max_memory} of {needed} bytes: {result:?}"
            );
        }
    }

    #[test]
    fn planes_match_libwebp() {
        let sizes = [
            (1, 1),
            (2, 3),
            (8, 9),
            (16, 16),
            (17, 15),
            (31, 33),
            (100, 7),
            (5, 130),
            (131, 77),
        ];
        for (n, (width, height)) in (0u8..).zip(sizes) {
            let what = format!("{width}x{height}");
            let config = Config {
                quality: f32::from(5 + 11 * n),
                method: n % 7,
                partitions: n % 4,
                filter_sharpness: n % 8,
                ..Config::default()
            };
            let rgb = test_util::rgb((width, height));
            let config = test_util::to_libwebp(&config);
            let source = libwebp_oracle::Source::Rgb(&rgb);
            let file = libwebp_oracle::encode(&config, width, height, source).unwrap();
            let theirs = libwebp_oracle::decode_yuv(&file).unwrap();

            let data = &file[20..];
            let headers = vp8::get_headers(data, data.len()).unwrap();
            let mut ours = io::PlaneSink::default();
            vp8::parse_frame(headers, data, &Window::full(width, height), &mut ours).unwrap();

            let (stride, rows) = (width.next_multiple_of(16), height.next_multiple_of(16));
            let uv = (width.div_ceil(2), height.div_ceil(2));
            for (ours, theirs, (stride, rows), (width, height)) in [
                (&ours.y, &theirs.y, (stride, rows), (width, height)),
                (&ours.u, &theirs.u, (stride / 2, rows / 2), uv),
                (&ours.v, &theirs.v, (stride / 2, rows / 2), uv),
            ] {
                assert_eq!(ours.len(), (stride * rows) as usize, "{what}");
                let rows = ours.chunks(stride as usize).take(height as usize);
                let ours: Vec<u8> = rows
                    .flat_map(|row| &row[..width as usize])
                    .copied()
                    .collect();
                assert!(ours == *theirs, "{what}");
            }
        }
    }
}
