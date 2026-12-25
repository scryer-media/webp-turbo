// Ported from libwebp 1.6.0 (4fa2191): src/demux/anim_decode.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the division that gives the
// scale is looked up in a table; opaque pixels are handled here and not by the
// caller.

//! Blending of single pixels, as `WebPAnimDecoder` does it.

/// `BlendChannelNonPremult`: blends a single channel of `src` over `dst`, given
/// their alpha channel values. Neither is premultiplied by alpha.
fn blend_channel_nonpremult(src: u8, src_a: u8, dst: u8, dst_a: u8, scale: u32) -> u8 {
    let blend_unscaled = u32::from(src) * u32::from(src_a) + u32::from(dst) * u32::from(dst_a);
    debug_assert!(blend_unscaled.checked_mul(scale).is_some());
    ((blend_unscaled * scale) >> 24) as u8
}

/// `BlendPixelNonPremult`, and the test for opaque pixels that
/// `BlendPixelRowNonPremult` makes before it: blends one RGBA pixel over
/// another.
pub(crate) fn do_alpha_blending(src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
    let src_a = src[3];
    if src_a == 255 {
        return src;
    }
    if src_a == 0 {
        return dst;
    }
    // An approximation of dst_a * (255 - src_a) / 255.
    let dst_factor_a = ((u32::from(dst[3]) * (256 - u32::from(src_a))) >> 8) as u8;
    // At most 255, since the factor is at most 255 - src_a.
    let blend_a = src_a + dst_factor_a;
    let scale = SCALES[usize::from(blend_a)];
    let blend = |i: usize| blend_channel_nonpremult(src[i], src_a, dst[i], dst_factor_a, scale);
    [blend(0), blend(1), blend(2), blend_a]
}

/// `BlendPixelPremult`: blends one pixel over another, both multiplied by
/// alpha, which is the last byte.
#[inline(always)]
pub(crate) fn do_alpha_blending_premultiplied(src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
    const MASK: u32 = 0x00FF_00FF;
    let (src, dst) = (u32::from_le_bytes(src), u32::from_le_bytes(dst));
    // 1 for an opaque pixel, which leaves nothing of the other.
    let scale = 256 - (src >> 24);
    let even = (((dst & MASK) * scale) >> 8) & MASK;
    let odd = (((dst >> 8) & MASK) * scale) & !MASK;
    // No colour is above its alpha, so that no sum is above 255.
    src.wrapping_add(even | odd).to_le_bytes()
}

/// What brings a sum of channels weighted by alpha back to 8 bits, times 2^24,
/// for each sum of the weights but 0, which does not come up.
///
/// It is rounded down, so that a sum which is a multiple of the weights gives
/// one less than the quotient, unless the weights are a power of two.
const SCALES: [u32; 256] = {
    let mut scales = [0; 256];
    let mut alpha = 1;
    while alpha < 256 {
        scales[alpha] = (1 << 24) / alpha as u32;
        alpha += 1;
    }
    scales
};

#[cfg(test)]
mod tests {
    use super::*;

    fn do_alpha_blending_reference(buffer: [u8; 4], canvas: [u8; 4]) -> [u8; 4] {
        let canvas_alpha = f64::from(canvas[3]);
        let buffer_alpha = f64::from(buffer[3]);
        let blend_alpha_f64 = buffer_alpha + canvas_alpha * (1.0 - buffer_alpha / 255.0);
        //value should be between 0 and 255, this truncates the fractional part
        let blend_alpha: u8 = blend_alpha_f64 as u8;

        let blend_rgb: [u8; 3] = if blend_alpha == 0 {
            [0, 0, 0]
        } else {
            let mut rgb = [0u8; 3];
            for i in 0..3 {
                let canvas_f64 = f64::from(canvas[i]);
                let buffer_f64 = f64::from(buffer[i]);

                let val = (buffer_f64 * buffer_alpha
                    + canvas_f64 * canvas_alpha * (1.0 - buffer_alpha / 255.0))
                    / blend_alpha_f64;
                //value should be between 0 and 255, this truncates the fractional part
                rgb[i] = val as u8;
            }

            rgb
        };

        [blend_rgb[0], blend_rgb[1], blend_rgb[2], blend_alpha]
    }

    #[test]
    #[ignore] // takes too long to run on CI. Run this locally when changing the function.
    fn alpha_blending_optimization() {
        for r1 in 0..u8::MAX {
            for a1 in 11..u8::MAX {
                for r2 in 0..u8::MAX {
                    for a2 in 11..u8::MAX {
                        let opt = do_alpha_blending([r1, 0, 0, a1], [r2, 0, 0, a2]);
                        let slow = do_alpha_blending_reference([r1, 0, 0, a1], [r2, 0, 0, a2]);
                        // The weight of the canvas and the scale are both rounded down, as in
                        // libwebp, which is coarse where the alphas are low.
                        for (o, s) in opt.iter().zip(slow.iter()) {
                            assert!(
                                o.abs_diff(*s) <= 6,
                                "Mismatch in results! opt: {opt:?}, slow: {slow:?}, blended values: [{r1}, 0, 0, {a1}], [{r2}, 0, 0, {a2}]"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn opaque_source_is_preserved() {
        for c in 0..=255 {
            assert_eq!(
                do_alpha_blending([c, c, c, 255], [0, 0, 0, 0]),
                [c, c, c, 255]
            );
            assert_eq!(
                do_alpha_blending([c, c, c, 255], [1, 2, 3, 255]),
                [c, c, c, 255]
            );
        }
    }
}
