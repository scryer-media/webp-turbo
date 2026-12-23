use super::lossless::LosslessDecoder;
use crate::decoder::DecodingError;
use byteorder_lite::ReadBytesExt;
use std::io::{BufRead, Read};

use crate::{
    alpha_blending::blend_row,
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

    #[allow(unused)]
    pub(crate) icc_profile: bool,
    pub(crate) exif_metadata: bool,
    pub(crate) xmp_metadata: bool,
    pub(crate) animation: bool,

    pub(crate) background_color: Option<[u8; 4]>,
    pub(crate) background_color_hint: [u8; 4],
}

/// Composites a frame onto a canvas.
///
/// Starts by filling the rectangle occupied by the previous frame with the background
/// color, if provided. Then copies or blends the frame onto the canvas.
#[allow(clippy::too_many_arguments)]
pub(crate) fn composite_frame(
    canvas: &mut [u8],
    canvas_width: u32,
    canvas_height: u32,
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
    let frame_is_full_size = frame_offset_x == 0
        && frame_offset_y == 0
        && frame_width == canvas_width
        && frame_height == canvas_height;

    if frame_is_full_size && !frame_use_alpha_blending {
        if frame_has_alpha {
            canvas.copy_from_slice(frame);
        } else {
            for (input, output) in frame.chunks_exact(3).zip(canvas.chunks_exact_mut(4)) {
                output[..3].copy_from_slice(input);
                output[3] = 255;
            }
        }
        return;
    }

    // Clear rectangle occupied by previous frame.
    // The canvas is always RGBA (4 bytes/pixel) regardless of whether the
    // current frame carries alpha, so we always clear with 4-byte pixels.
    if let Some(clear_color) = clear_color {
        if frame_is_full_size {
            for pixel in canvas.chunks_exact_mut(4) {
                pixel.copy_from_slice(&clear_color);
            }
        } else {
            for y in 0..previous_frame_height as usize {
                for x in 0..previous_frame_width as usize {
                    let canvas_index = ((x + previous_frame_offset_x as usize)
                        + (y + previous_frame_offset_y as usize) * canvas_width as usize)
                        * 4;

                    let output = &mut canvas[canvas_index..][..4];
                    output.copy_from_slice(&clear_color);
                }
            }
        }
    }

    let width = frame_width.min(canvas_width.saturating_sub(frame_offset_x)) as usize;
    let height = frame_height.min(canvas_height.saturating_sub(frame_offset_y)) as usize;

    if frame_has_alpha && frame_use_alpha_blending {
        for y in 0..height {
            let frame_index = (y * frame_width as usize) * 4;
            let canvas_index = (frame_offset_x as usize
                + (y + frame_offset_y as usize) * canvas_width as usize)
                * 4;

            blend_row(
                &frame[frame_index..][..width * 4],
                &mut canvas[canvas_index..][..width * 4],
            );
        }
    } else if frame_has_alpha {
        for y in 0..height {
            let frame_index = (y * frame_width as usize) * 4;
            let canvas_index = (frame_offset_x as usize
                + (y + frame_offset_y as usize) * canvas_width as usize)
                * 4;

            canvas[canvas_index..][..width * 4].copy_from_slice(&frame[frame_index..][..width * 4]);
        }
    } else {
        for y in 0..height {
            let index = (y * frame_width as usize) * 3;
            let canvas_index = (frame_offset_x as usize
                + (y + frame_offset_y as usize) * canvas_width as usize)
                * 4;
            let input = &frame[index..][..width * 3];
            let output = &mut canvas[canvas_index..][..width * 4];

            for (input, output) in input.chunks_exact(3).zip(output.chunks_exact_mut(4)) {
                output[..3].copy_from_slice(input);
                output[3] = 255;
            }
        }
    }
}

/// What to add to a value of [`AlphaChunk::data`]: nothing, since
/// [`read_alpha_chunk`] has undone the prediction.
pub(crate) fn get_alpha_predictor(
    _x: usize,
    _y: usize,
    _width: usize,
    _filtering_method: FilteringMethod,
    _image_slice: &[u8],
) -> u8 {
    0
}

pub(crate) fn read_extended_header<R: Read>(
    reader: &mut R,
) -> Result<WebPExtendedInfo, DecodingError> {
    let chunk_flags = reader.read_u8()?;

    let icc_profile = chunk_flags & 0b00100000 != 0;
    let alpha = chunk_flags & 0b00010000 != 0;
    let exif_metadata = chunk_flags & 0b00001000 != 0;
    let xmp_metadata = chunk_flags & 0b00000100 != 0;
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
        icc_profile,
        alpha,
        exif_metadata,
        xmp_metadata,
        animation,
        canvas_width,
        canvas_height,
        background_color_hint: [0; 4],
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

#[derive(Debug)]
pub(crate) struct AlphaChunk {
    _preprocessing: bool,
    pub(crate) filtering_method: FilteringMethod,
    /// The alpha values, `width` of them for each row.
    pub(crate) data: Vec<u8>,
}

impl AlphaChunk {
    /// Stores the values in the alpha channel of rows of `width` RGBA pixels.
    // `WebPDecoder` still does this one pixel at a time.
    #[allow(dead_code)]
    pub(crate) fn apply(&self, width: usize, rgba: &mut [u8]) {
        if width == 0 || rgba.len() < 4 {
            return;
        }
        let height = (rgba.len() / 4 / width).min(self.data.len() / width);
        let dispatch = alpha::kernels().dispatch_alpha;
        dispatch(&self.data, width, width, height, &mut rgba[3..], 4 * width);
    }
}

/// The filter still to undo. There is none: [`read_alpha_chunk`] does it.
#[derive(Debug, Copy, Clone)]
pub(crate) enum FilteringMethod {
    None,
}

/// Turns prediction errors back into alpha values, in place.
fn unfilter(filter: FilterType, width: usize, data: &mut [u8]) {
    if filter == FilterType::None || width == 0 {
        return;
    }
    let kernels = filters::kernels();
    let mut prev: Option<&[u8]> = None;
    for row in data.chunks_exact_mut(width) {
        kernels.unfilter(filter, prev, row);
        prev = Some(row);
    }
}

pub(crate) fn read_alpha_chunk<R: BufRead>(
    reader: &mut R,
    width: u16,
    height: u16,
) -> Result<AlphaChunk, DecodingError> {
    let info_byte = reader.read_u8()?;

    let preprocessing = (info_byte & 0b00110000) >> 4;
    let filtering = (info_byte & 0b00001100) >> 2;
    let compression = info_byte & 0b00000011;

    let preprocessing = match preprocessing {
        0 => false,
        1 => true,
        _ => return Err(DecodingError::InvalidAlphaPreprocessing),
    };

    let filter = match filtering {
        1 => FilterType::Horizontal,
        2 => FilterType::Vertical,
        3 => FilterType::Gradient,
        _ => FilterType::None,
    };

    let lossless_compression = match compression {
        0 => false,
        1 => true,
        _ => return Err(DecodingError::InvalidCompressionMethod),
    };

    let (width, height) = (usize::from(width), usize::from(height));
    let mut data = if lossless_compression {
        let mut decoder = LosslessDecoder::new(reader);

        let mut data = vec![0; width * height * 4];
        decoder.decode_frame(width as u32, height as u32, true, &mut data)?;

        let mut green = vec![0; width * height];
        if !green.is_empty() {
            let extract = alpha::kernels().extract_alpha;
            extract(&data[1..], 4 * width, width, height, &mut green, width);
        }
        green
    } else {
        let mut framedata = vec![0; width * height];
        reader.read_exact(&mut framedata)?;
        framedata
    };
    unfilter(filter, width, &mut data);

    let chunk = AlphaChunk {
        _preprocessing: preprocessing,
        filtering_method: FilteringMethod::None,
        data,
    };

    Ok(chunk)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let data: Vec<u8> = (0..35 * 9).map(|i: u32| (i * i * 37 >> 3) as u8).collect();
        for filter in 0..4 {
            for width in [1_u16, 5, 35] {
                let height = (data.len() / usize::from(width)) as u16;
                let mut file = vec![filter << 2];
                file.extend_from_slice(&data);
                let chunk = read_alpha_chunk(&mut &file[..], width, height).unwrap();
                let expected = unfilter_reference(filter, width.into(), &data);
                assert_eq!(chunk.data, expected, "filter {filter}, width {width}");
            }
        }
    }

    #[test]
    fn alpha_is_applied_to_the_fourth_channel() {
        let chunk = AlphaChunk {
            _preprocessing: false,
            filtering_method: FilteringMethod::None,
            data: (1..=35 * 3).collect(),
        };
        let mut rgba = vec![200; 35 * 3 * 4];
        chunk.apply(35, &mut rgba);
        for (pixel, &alpha) in rgba.chunks_exact(4).zip(&chunk.data) {
            assert_eq!(pixel, [200, 200, 200, alpha]);
        }
        // Buffers that do not match are filled as far as they go.
        chunk.apply(35, &mut rgba[..35 * 4 + 7]);
        chunk.apply(0, &mut rgba);
        chunk.apply(200, &mut rgba);
    }

    #[test]
    fn an_empty_alpha_plane_is_not_a_panic() {
        let file = [3 << 2, 1, 2, 3];
        for (width, height) in [(0, 3), (3, 0)] {
            let chunk = read_alpha_chunk(&mut &file[..], width, height).unwrap();
            assert!(chunk.data.is_empty());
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
