use super::lossless::AlphaImage;
use crate::Rgba;
use crate::decoder::DecodingError;
use crate::decoder::format::Output;
use crate::decoder::memory::Budget;
use byteorder_lite::ReadBytesExt;
use std::io::{self, Read};

use crate::{
    dsp::anim,
    dsp::picture::{
        alpha,
        filters::{self, FilterType},
    },
};

#[derive(Debug, Clone)]
pub(crate) struct WebPExtendedInfo {
    pub(crate) alpha: bool,

    pub(crate) canvas_width: u32,
    pub(crate) canvas_height: u32,

    pub(crate) animation: bool,

    pub(crate) background_color: Option<Rgba>,
    pub(crate) background_color_hint: Rgba,
}

/// Composites a frame onto a canvas.
///
/// Starts by filling the rectangle occupied by the previous frame with the background
/// color, if provided. Then copies or blends the frame onto the canvas.
///
/// As in libwebp, nothing is blended with what was cleared to transparent
/// black: the pixels of the frame are taken as they are there.
///
/// The canvas has `canvas_bytes` per pixel, 4, or 3 if everything is opaque. So
/// has the frame, which can have 3 on a canvas with 4, too. The colors are in the
/// same order. In both, or in neither, they are `premultiplied` by alpha, which
/// is the last byte. `clear_color` is a pixel of the canvas.
#[allow(clippy::too_many_arguments)]
pub(crate) fn composite_frame(
    canvas: &mut [u8],
    canvas_width: u32,
    canvas_height: u32,
    canvas_bytes: usize,
    premultiplied: bool,
    clear_color: Option<[u8; 4]>,
    frame: &[u8],
    frame_offset_x: u32,
    frame_offset_y: u32,
    frame_width: u32,
    frame_height: u32,
    frame_has_alpha: bool,
    frame_use_alpha_blending: bool,
    previous_frame_width: u32,
    previous_frame_height: u32,
    previous_frame_offset_x: u32,
    previous_frame_offset_y: u32,
) {
    let kernels = anim::kernels();
    let blend_row = if premultiplied {
        kernels.blend_row_premultiplied
    } else {
        kernels.blend_row
    };
    let frame_is_full_size = frame_offset_x == 0
        && frame_offset_y == 0
        && frame_width == canvas_width
        && frame_height == canvas_height;

    let frame_bytes = if frame_has_alpha { 4 } else { 3 };
    if frame_is_full_size && !frame_use_alpha_blending {
        if frame_bytes == canvas_bytes {
            canvas.copy_from_slice(frame);
        } else {
            (kernels.rgb_to_rgba)(frame, canvas);
        }
        return;
    }

    // Clear rectangle occupied by previous frame, whatever the format of this one.
    if let Some(clear_color) = clear_color {
        let start = previous_frame_offset_x as usize * canvas_bytes;
        let len = previous_frame_width as usize * canvas_bytes;
        let rows = canvas
            .chunks_exact_mut(canvas_width as usize * canvas_bytes)
            .skip(previous_frame_offset_y as usize)
            .take(previous_frame_height as usize);
        for row in rows {
            fill(&mut row[start..][..len], canvas_bytes, clear_color);
        }
    }

    let width = frame_width.min(canvas_width.saturating_sub(frame_offset_x)) as usize;
    let height = frame_height.min(canvas_height.saturating_sub(frame_offset_y)) as usize;

    if frame_has_alpha && frame_use_alpha_blending {
        // The columns of the frame that were cleared, in the rows that were.
        // `FindBlendRangeAtRow` gives the others.
        let column = |x: u32| (x.saturating_sub(frame_offset_x) as usize).min(width);
        let cleared_columns = column(previous_frame_offset_x)
            ..column(previous_frame_offset_x.saturating_add(previous_frame_width));
        let cleared_rows = if clear_color == Some([0; 4]) {
            previous_frame_offset_y..previous_frame_offset_y.saturating_add(previous_frame_height)
        } else {
            0..0
        };
        for y in 0..height {
            let frame_index = (y * frame_width as usize) * 4;
            let canvas_y = y + frame_offset_y as usize;
            let canvas_index = (frame_offset_x as usize + canvas_y * canvas_width as usize) * 4;
            let frame = &frame[frame_index..][..width * 4];
            let canvas = &mut canvas[canvas_index..][..width * 4];

            if cleared_rows.contains(&(canvas_y as u32)) {
                let (start, end) = (cleared_columns.start * 4, cleared_columns.end * 4);
                blend_row(&frame[..start], &mut canvas[..start]);
                canvas[start..end].copy_from_slice(&frame[start..end]);
                blend_row(&frame[end..], &mut canvas[end..]);
            } else {
                blend_row(frame, canvas);
            }
        }
    } else if frame_bytes == canvas_bytes {
        for y in 0..height {
            let frame_index = y * frame_width as usize * frame_bytes;
            let canvas_index = (frame_offset_x as usize
                + (y + frame_offset_y as usize) * canvas_width as usize)
                * canvas_bytes;

            canvas[canvas_index..][..width * canvas_bytes]
                .copy_from_slice(&frame[frame_index..][..width * frame_bytes]);
        }
    } else {
        for y in 0..height {
            let index = (y * frame_width as usize) * 3;
            let canvas_index = (frame_offset_x as usize
                + (y + frame_offset_y as usize) * canvas_width as usize)
                * 4;
            let input = &frame[index..][..width * 3];
            (kernels.rgb_to_rgba)(input, &mut canvas[canvas_index..][..width * 4]);
        }
    }
}

/// Fills pixels of `bytes_per_pixel`, 4 or 3, with a color, which has 4.
pub(crate) fn fill(pixels: &mut [u8], bytes_per_pixel: usize, color: [u8; 4]) {
    if bytes_per_pixel == 4 {
        pixels.as_chunks_mut().0.fill(color);
    } else {
        let [first, second, third, _] = color;
        pixels.as_chunks_mut().0.fill([first, second, third]);
    }
}

/// Copies the pixels of a canvas to as many of the same format, or without the
/// alpha, which is the last of 4 bytes.
pub(crate) fn copy_canvas(canvas: &[u8], buf: &mut [u8]) {
    if buf.len() == canvas.len() {
        buf.copy_from_slice(canvas);
    } else {
        (anim::kernels().rgba_to_rgb)(canvas, buf);
    }
}

pub(crate) fn read_extended_header<R: Read>(
    reader: &mut R,
) -> Result<WebPExtendedInfo, DecodingError> {
    let chunk_flags = reader.read_u8()?;

    let alpha = chunk_flags & 0b00010000 != 0;
    let animation = chunk_flags & 0b00000010 != 0;

    // reserved bytes are ignored
    let _reserved_bytes = read_3_bytes(reader)?;

    let canvas_width = read_3_bytes(reader)? + 1;
    let canvas_height = read_3_bytes(reader)? + 1;

    //product of canvas dimensions cannot be larger than u32 max
    if u32::checked_mul(canvas_width, canvas_height).is_none() {
        return Err(DecodingError::ImageTooLarge);
    }

    let info = WebPExtendedInfo {
        alpha,
        animation,
        canvas_width,
        canvas_height,
        background_color_hint: Rgba::TRANSPARENT,
        background_color: None,
    };

    Ok(info)
}

pub(crate) fn read_3_bytes<R: Read>(reader: &mut R) -> Result<u32, DecodingError> {
    let mut buffer: [u8; 3] = [0; 3];
    reader.read_exact(&mut buffer)?;
    let value: u32 =
        (u32::from(buffer[2]) << 16) | (u32::from(buffer[1]) << 8) | u32::from(buffer[0]);
    Ok(value)
}

/// How many rows of alpha that is not compressed are decoded at a time.
const RAW_ROWS: usize = 16;

/// Decodes an ALPH chunk into the alpha channel of pixels, a few rows at a time.
///
/// The filter of all rows down to the window's last is undone, as each is
/// predicted from the one before.
pub(crate) struct AlphaDecoder {
    filter: FilterType,
    width: usize,
    output: Output,
    /// The last row, which predicts the next one.
    previous: Vec<u8>,
    source: AlphaSource,
    /// What is left of it.
    memory: Budget,
}

enum AlphaSource {
    Raw {
        next_row: usize,
        /// The filter is undone in a copy of a few rows.
        rows: Vec<u8>,
    },
    Compressed(Box<AlphaImage>),
}

/// What an [`AlphaDecoder`] is made of beside the source of its rows.
struct AlphaSink<'a> {
    filter: FilterType,
    width: usize,
    output: &'a Output,
    previous: &'a mut Vec<u8>,
    pixels: &'a mut [u8],
}

impl AlphaSink<'_> {
    /// Takes the next `rows`, which are changed in place, for the pixels from
    /// `first_row` on.
    fn put(&mut self, first_row: usize, rows: &mut [u8]) {
        let width = self.width;
        if self.filter != FilterType::None {
            let kernels = filters::kernels();
            let mut previous = (first_row > 0).then_some(&self.previous[..]);
            for row in rows.chunks_exact_mut(width) {
                kernels.unfilter(self.filter, previous, row);
                previous = Some(row);
            }
            if let Some(last) = rows.chunks_exact(width).next_back() {
                self.previous.clear();
                self.previous.extend_from_slice(last);
            }
        }
        let Output { layout, window } = self.output;
        let (above, height) = window.clip_rows(first_row, rows.len() / width);
        if height == 0 {
            return;
        }
        let kernels = alpha::kernels();
        let stride = self.output.stride();
        let rows = &rows[above * width + window.left..];
        let pixels = &mut self.pixels[(first_row + above - window.top) * stride..];
        let alpha = &mut pixels[layout.alpha_offset()..];
        let is_transparent =
            (kernels.dispatch_alpha)(rows, width, window.width, height, alpha, stride);
        if is_transparent && layout.premultiplied {
            let alpha_first = layout.alpha_first();
            (kernels.apply_alpha_multiply)(pixels, alpha_first, window.width, height, stride);
        }
    }
}

impl AlphaDecoder {
    /// Reads the headers of a chunk with this `data`, for an image of `width` by
    /// `height` pixels, neither of them 0.
    pub(crate) fn new(
        data: &[u8],
        width: u32,
        height: u32,
        output: Output,
        mut memory: Budget,
    ) -> Result<Self, DecodingError> {
        let (&info_byte, data) = data
            .split_first()
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;

        let preprocessing = (info_byte & 0b00110000) >> 4;
        let filtering = (info_byte & 0b00001100) >> 2;
        let compression = info_byte & 0b00000011;

        if preprocessing > 1 {
            return Err(DecodingError::InvalidAlphaPreprocessing);
        }
        let filter = match filtering {
            1 => FilterType::Horizontal,
            2 => FilterType::Vertical,
            3 => FilterType::Gradient,
            _ => FilterType::None,
        };
        if compression > 1 {
            return Err(DecodingError::InvalidCompressionMethod);
        }

        let mut previous = Vec::new();
        if filter != FilterType::None {
            memory.reserve(&mut previous, width as usize)?;
        }
        let bottom = output.window.bottom();
        let source = if compression == 1 {
            memory.take::<AlphaImage>(1)?;
            let image = AlphaImage::new(data, width, height, bottom, memory)?;
            memory = image.memory_left();
            AlphaSource::Compressed(Box::new(image))
        } else {
            if data.len() < width as usize * height as usize {
                return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
            }
            let mut rows = Vec::new();
            memory.reserve(&mut rows, width as usize * RAW_ROWS.min(bottom))?;
            AlphaSource::Raw { next_row: 0, rows }
        };
        Ok(Self {
            filter,
            width: width as usize,
            output,
            previous,
            source,
            memory,
        })
    }

    /// Decodes the first `num_rows` rows of the output, but for those that were
    /// decoded before, as [`decode`](Self::decode) does.
    pub(crate) fn decode_rows(
        &mut self,
        data: &[u8],
        num_rows: usize,
        pixels: &mut [u8],
    ) -> Result<(), DecodingError> {
        self.decode(data, self.output.window.top + num_rows, pixels)
    }

    /// What is left of the memory it was given.
    pub(crate) const fn memory_left(&self) -> Budget {
        self.memory
    }

    /// Decodes the rows before `stop_row` of the image that were not yet,
    /// from the same `data`. `pixels` are all those of the output, of which these
    /// rows have their colors, and no alpha yet.
    pub(crate) fn decode(
        &mut self,
        data: &[u8],
        stop_row: usize,
        pixels: &mut [u8],
    ) -> Result<(), DecodingError> {
        let data = data.get(1..).unwrap_or_default();
        let width = self.width;
        let mut sink = AlphaSink {
            filter: self.filter,
            width,
            output: &self.output,
            previous: &mut self.previous,
            pixels,
        };
        match &mut self.source {
            AlphaSource::Raw { next_row, rows } => {
                while *next_row < stop_row {
                    let end = (*next_row + RAW_ROWS).min(stop_row);
                    rows.clear();
                    rows.extend_from_slice(&data[*next_row * width..end * width]);
                    sink.put(*next_row, rows);
                    *next_row = end;
                }
                Ok(())
            }
            AlphaSource::Compressed(image) => {
                image.decode(data, stop_row, &mut |first_row, rows| {
                    sink.put(first_row, rows);
                })
            }
        }
    }
}

/// Decodes an ALPH chunk into the alpha channel of the pixels of `output`, which
/// are opaque so far. The colors are left alone, or are multiplied if the layout
/// says so. The first rows can have been written when a later error is found, but
/// not when it takes more than `memory`.
pub(crate) fn decode_alpha_chunk(
    data: &[u8],
    width: u32,
    height: u32,
    output: Output,
    pixels: &mut [u8],
    memory: Budget,
) -> Result<(), DecodingError> {
    if output.len().is_none_or(|len| pixels.len() < len) {
        return Err(DecodingError::ImageTooLarge);
    }
    if width == 0 || height == 0 {
        return Ok(());
    }
    AlphaDecoder::new(data, width, height, output, memory)?.decode(
        data,
        output.window.bottom(),
        pixels,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::format::Window;
    use crate::dsp::dec::yuv::PixelLayout;

    fn decode_alpha(
        data: &[u8],
        width: u32,
        height: u32,
        rgba: &mut [u8],
    ) -> Result<(), DecodingError> {
        let output = Output::new(PixelLayout::RGBA, Window::full(width, height));
        decode_alpha_chunk(data, width, height, output, rgba, Budget::UNLIMITED)
    }

    /// The prediction written out from the format's description, one value at
    /// a time.
    fn unfilter_reference(filter: u8, width: usize, data: &[u8]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        for (i, &v) in data.iter().enumerate() {
            let (x, y) = (i % width, i / width);
            let at = |dx: usize, dy: usize| i32::from(out[i - dx - dy * width]);
            let predictor = match (filter, x, y) {
                (0, _, _) | (_, 0, 0) => 0,
                (_, 0, _) => at(0, 1),
                (_, _, 0) | (1, _, _) => at(1, 0),
                (2, _, _) => at(0, 1),
                _ => (at(1, 0) + at(0, 1) - at(1, 1)).clamp(0, 255),
            };
            out.push(v.wrapping_add(predictor as u8));
        }
        out
    }

    #[test]
    fn raw_alpha_is_unfiltered() {
        let data: Vec<u8> = (0..35 * 90)
            .map(|i: u32| ((i * i * 37) >> 3) as u8)
            .collect();
        for filter in 0..4 {
            for width in [1, 5, 35] {
                let height = data.len() / width;
                let mut file = vec![filter << 2];
                file.extend_from_slice(&data);
                let mut rgba = vec![200; 4 * data.len()];
                decode_alpha(&file, width as u32, height as u32, &mut rgba).unwrap();
                let expected = unfilter_reference(filter, width, &data);
                for (i, (pixel, &alpha)) in rgba.chunks_exact(4).zip(&expected).enumerate() {
                    let expected = [200, 200, 200, alpha];
                    assert_eq!(pixel, expected, "filter {filter}, width {width}, pixel {i}");
                }

                // Neither a short chunk nor a short buffer will do.
                let (width, height) = (width as u32, height as u32);
                let short = &file[..file.len() - 1];
                assert!(decode_alpha(short, width, height, &mut rgba).is_err());
                let len = rgba.len() - 4;
                assert!(decode_alpha(&file, width, height, &mut rgba[..len]).is_err());
            }
        }
    }

    #[test]
    fn a_bad_alpha_header_is_an_error() {
        let mut rgba = [200; 4];
        for info in [2, 3, 2 << 4, 3 << 4] {
            assert!(decode_alpha(&[info, 1], 1, 1, &mut rgba).is_err());
        }
        assert!(decode_alpha(&[], 1, 1, &mut rgba).is_err());
        assert_eq!(rgba, [200; 4]);
    }

    #[test]
    fn an_empty_alpha_plane_is_not_a_panic() {
        let file = [3 << 2, 1, 2, 3];
        for (width, height) in [(0, 3), (3, 0)] {
            decode_alpha(&file, width, height, &mut []).unwrap();
        }
    }

    /// Disposing of a frame clears its own rectangle, also when the next one
    /// covers the canvas.
    #[test]
    fn a_fullsize_blended_frame_keeps_the_rest_of_the_canvas() {
        let mut canvas = [7; 4 * 3 * 4];
        let frame = [0; 4 * 3 * 4];
        composite_frame(
            &mut canvas,
            4,
            3,
            4,
            false,
            Some([0; 4]),
            &frame,
            0,
            0,
            4,
            3,
            true,
            true,
            2,
            1,
            1,
            2,
        );
        for (i, pixel) in canvas.chunks_exact(4).enumerate() {
            let cleared = i / 4 == 2 && (1..3).contains(&(i % 4));
            assert_eq!(pixel, [if cleared { 0 } else { 7 }; 4], "pixel {i}");
        }
    }

    /// Regression test: clearing the canvas for a non-alpha frame used 3-byte
    /// stride on the always-RGBA canvas, corrupting pixel alignment.
    #[test]
    fn dispose_clear_fullsize_rgb_frame() {
        let w = 4u32;
        let h = 4u32;
        let mut canvas = vec![0xAA_u8; (w * h * 4) as usize];
        let frame = vec![0xFF_u8; (w * h * 3) as usize];

        composite_frame(
            &mut canvas,
            w,
            h,
            4,
            false,
            Some([0, 0, 0, 0]),
            &frame,
            0,
            0,
            w,
            h,
            false, // frame_has_alpha
            true,  // frame_use_alpha_blending (forces slow path)
            w,
            h,
            0,
            0,
        );

        for (i, pixel) in canvas.chunks_exact(4).enumerate() {
            assert_eq!(
                pixel,
                [0xFF, 0xFF, 0xFF, 0xFF],
                "pixel {i} corrupted: {pixel:?}"
            );
        }
    }

    /// Regression test: sub-frame clear used 3-byte indexing on RGBA canvas.
    #[test]
    fn dispose_clear_subframe_rgb_frame() {
        let canvas_w = 8u32;
        let canvas_h = 8u32;
        let mut canvas = vec![0xAA_u8; (canvas_w * canvas_h * 4) as usize];

        let prev_x = 2u32;
        let prev_y = 2u32;
        let prev_w = 4u32;
        let prev_h = 4u32;

        let frame_w = 4u32;
        let frame_h = 4u32;
        let frame = vec![0xFF_u8; (frame_w * frame_h * 3) as usize];

        composite_frame(
            &mut canvas,
            canvas_w,
            canvas_h,
            4,
            false,
            Some([0, 0, 0, 0]),
            &frame,
            0,
            0,
            frame_w,
            frame_h,
            false,
            true,
            prev_w,
            prev_h,
            prev_x,
            prev_y,
        );

        let stride = canvas_w as usize * 4;

        // Previous-frame rectangle should be cleared to [0,0,0,0].
        // Only check the region cleared but NOT overwritten by the new frame.
        for y in prev_y as usize..(prev_y + prev_h) as usize {
            for x in prev_x as usize..(prev_x + prev_w) as usize {
                let idx = y * stride + x * 4;
                let pixel = &canvas[idx..idx + 4];
                if x >= frame_w as usize || y >= frame_h as usize {
                    assert_eq!(
                        pixel,
                        [0, 0, 0, 0],
                        "prev-frame pixel ({x},{y}) not cleared: {pixel:?}"
                    );
                }
            }
        }

        // New frame region should be opaque white from RGB→RGBA.
        for y in 0..frame_h as usize {
            for x in 0..frame_w as usize {
                let idx = y * stride + x * 4;
                let pixel = &canvas[idx..idx + 4];
                assert_eq!(
                    pixel,
                    [0xFF, 0xFF, 0xFF, 0xFF],
                    "new-frame pixel ({x},{y}) wrong: {pixel:?}"
                );
            }
        }

        // Pixels outside both rectangles should be untouched.
        let pixel = &canvas[7 * 4..7 * 4 + 4];
        assert_eq!(pixel, [0xAA, 0xAA, 0xAA, 0xAA], "untouched pixel modified");
    }
}
