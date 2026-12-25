//! The animation kernels without vector intrinsics, written so that the
//! compiler can vectorise most of the work.

use super::AnimKernels;
use crate::alpha_blending::{do_alpha_blending, do_alpha_blending_premultiplied};

pub(super) static KERNELS: AnimKernels = AnimKernels {
    blend_row,
    blend_row_premultiplied,
    rgb_to_rgba,
    rgba_to_rgb,
};

/// Blends pixels over opaque ones. Gives what [`do_alpha_blending`] does, in a
/// form that suits vector instructions.
fn blend_over_opaque<const N: usize>(frame: &[[u8; 4]; N], canvas: &mut [[u8; 4]; N]) {
    for (input, output) in frame.iter().zip(canvas) {
        let alpha = u16::from(input[3]);
        // The scale for a sum of 255 is rounded down, which turns the exact
        // quotients into the next lower ones. An opaque or a transparent pixel
        // is taken whole.
        let less = u16::from(alpha != 0 && alpha != 255);
        for channel in 0..3 {
            let sum =
                u16::from(input[channel]) * alpha + u16::from(output[channel]) * (255 - alpha);
            let sum = sum.saturating_sub(less);
            // Division by 255, rounding down.
            output[channel] = ((sum + 1 + (sum >> 8)) >> 8) as u8;
        }
        output[3] = 255;
    }
}

/// The bits that are set in the alpha of all pixels, and in that of any.
fn alpha_bits(pixels: &[[u8; 4]]) -> (u8, u8) {
    let bits = pixels.iter().fold((!0, 0), |(all, any), &pixel| {
        let pixel = u32::from_le_bytes(pixel);
        (all & pixel, any | pixel)
    });
    ((bits.0 >> 24) as u8, (bits.1 >> 24) as u8)
}

/// Blends a row of RGBA pixels over another of the same length.
fn blend_row(frame: &[u8], canvas: &mut [u8]) {
    /// How many pixels are looked at together. Most often they are alike.
    const BLOCK: usize = 16;
    let (frame, frame_rest) = frame.as_chunks::<4>().0.as_chunks::<BLOCK>();
    let (canvas, canvas_rest) = canvas.as_chunks_mut::<4>().0.as_chunks_mut::<BLOCK>();
    for (input, output) in frame.iter().zip(canvas) {
        match alpha_bits(input) {
            (255, _) => *output = *input,
            (_, 0) => {}
            _ if alpha_bits(output).0 == 255 => blend_over_opaque(input, output),
            _ => blend_pixels(input, output),
        }
    }
    blend_pixels(frame_rest, canvas_rest);
}

/// Blends a row of pixels over another of the same length, both multiplied by
/// alpha. Other levels compile this for themselves.
#[inline(always)]
pub(super) fn blend_row_premultiplied(frame: &[u8], canvas: &mut [u8]) {
    let (frame, canvas) = (frame.as_chunks::<4>().0, canvas.as_chunks_mut::<4>().0);
    for (input, output) in frame.iter().zip(canvas) {
        *output = do_alpha_blending_premultiplied(*input, *output);
    }
}

fn blend_pixels(frame: &[[u8; 4]], canvas: &mut [[u8; 4]]) {
    for (input, output) in frame.iter().zip(canvas) {
        *output = do_alpha_blending(*input, *output);
    }
}

fn rgb_to_rgba(rgb: &[u8], rgba: &mut [u8]) {
    let (rgb, rgba) = (rgb.as_chunks::<3>().0, rgba.as_chunks_mut::<4>().0);
    for (&[r, g, b], rgba) in rgb.iter().zip(rgba) {
        *rgba = [r, g, b, 255];
    }
}

fn rgba_to_rgb(rgba: &[u8], rgb: &mut [u8]) {
    let (rgba, rgb) = (rgba.as_chunks::<4>().0, rgb.as_chunks_mut::<3>().0);
    for (&[r, g, b, _], rgb) in rgba.iter().zip(rgb) {
        *rgb = [r, g, b];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every colour over every opaque colour, with every alpha.
    #[test]
    fn blending_over_opaque_is_exact() {
        for alpha in 0..=255 {
            for color in 0..=255 {
                let frame = [[color, color ^ 0x55, !color, alpha]; 256];
                let mut canvas: [[u8; 4]; 256] =
                    std::array::from_fn(|i| [i as u8, i as u8, i as u8, 255]);
                let expected = canvas.map(|pixel| do_alpha_blending(frame[0], pixel));
                blend_over_opaque(&frame, &mut canvas);
                assert!(canvas == expected, "colour {color}, alpha {alpha}");
            }
        }
    }
}
