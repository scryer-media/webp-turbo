//! Kernels for putting the frames of an animation on its canvas.

use std::sync::OnceLock;

use crate::dsp::cpu::{self, CpuFeatures};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
mod portable;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse2;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse41;

/// The kernels for one instruction set. The two arguments of each hold the same
/// number of pixels.
pub(crate) struct AnimKernels {
    /// Blends pixels with alpha last over others, neither multiplied by alpha, with
    /// libwebp's rounding.
    pub(crate) blend_row: fn(frame: &[u8], canvas: &mut [u8]),
    /// The same for pixels that are multiplied by alpha.
    pub(crate) blend_row_premultiplied: fn(frame: &[u8], canvas: &mut [u8]),
    /// Copies RGB pixels, making them opaque.
    pub(crate) rgb_to_rgba: fn(rgb: &[u8], rgba: &mut [u8]),
    /// Copies RGBA pixels without their alpha.
    pub(crate) rgba_to_rgb: fn(rgba: &[u8], rgb: &mut [u8]),
}

/// The kernels for the running CPU.
pub(crate) fn kernels() -> &'static AnimKernels {
    static KERNELS: OnceLock<&'static AnimKernels> = OnceLock::new();
    KERNELS.get_or_init(|| select(cpu::features()))
}

fn select(features: CpuFeatures) -> &'static AnimKernels {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if features.neon {
        return &neon::KERNELS;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if features.avx512 {
            return &avx512::KERNELS;
        }
        if features.avx2 {
            return &avx2::KERNELS;
        }
        if features.sse41 {
            return &sse41::KERNELS;
        }
        if features.sse2 {
            return &sse2::KERNELS;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if features.simd128 {
        return &sse41::KERNELS;
    }
    let _ = features;
    &portable::KERNELS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alpha_blending::{do_alpha_blending, do_alpha_blending_premultiplied};
    use crate::dsp::picture::test_util::{Random, WIDTHS};

    /// The kernels of every level the CPU has, with their names.
    fn tables() -> Vec<(&'static str, &'static AnimKernels)> {
        let features = cpu::features();
        let mut tables = vec![("portable", &portable::KERNELS)];
        let mut add = |name, has, only| {
            if has {
                tables.push((name, select(only)));
            }
        };
        let mut only = CpuFeatures {
            neon: features.neon,
            simd128: features.simd128,
            ..CpuFeatures::default()
        };
        add("neon", features.neon, only);
        add("simd128", features.simd128, only);
        only.sse2 = true;
        add("sse2", features.sse2, only);
        only.sse41 = true;
        add("sse4.1", features.sse41, only);
        only.avx2 = true;
        add("avx2", features.avx2, only);
        only.avx512 = true;
        add("avx512", features.avx512, only);
        tables
    }

    /// Every pair of alphas, with colours that change from pair to pair.
    #[test]
    fn every_pair_of_alphas_blends_as_single_pixels_do() {
        let mut random = Random::new(4);
        for alpha in 0..=255 {
            let (mut frame, mut canvas) = (random.bytes(4 * 256), random.bytes(4 * 256));
            let pixels = frame.as_chunks_mut::<4>().0.iter_mut();
            for (i, (input, output)) in pixels.zip(canvas.as_chunks_mut::<4>().0).enumerate() {
                input[3] = alpha;
                output[3] = i as u8;
            }
            let expected: Vec<u8> = (frame.as_chunks().0.iter())
                .zip(canvas.as_chunks().0)
                .flat_map(|(&input, &output)| do_alpha_blending(input, output))
                .collect();
            for (name, kernels) in tables() {
                let mut canvas = canvas.clone();
                (kernels.blend_row)(&frame, &mut canvas);
                assert!(canvas == expected, "{name}, alpha {alpha}");
            }
        }
    }

    /// Every pair of alphas, with every colour that a pixel of it can have.
    #[test]
    fn premultiplied_pixels_blend_as_single_ones_do() {
        for alpha in 0..=255_u8 {
            let mut frame = Vec::new();
            let mut canvas = Vec::new();
            for below in 0..=255_u8 {
                let color = |i: u8| i.wrapping_mul(below).wrapping_add(i);
                let of = |alpha: u8, i| (u32::from(color(i)) * u32::from(alpha) / 255) as u8;
                frame.extend([of(alpha, 7), of(alpha, 255), of(alpha, 90), alpha]);
                canvas.extend([of(below, 31), of(below, 1), of(below, 255), below]);
            }
            let expected: Vec<u8> = (frame.as_chunks().0.iter())
                .zip(canvas.as_chunks().0)
                .flat_map(|(&input, &output)| do_alpha_blending_premultiplied(input, output))
                .collect();
            for (name, kernels) in tables() {
                for width in [1, 15, 17, 256] {
                    let mut out = canvas.clone();
                    let (frame, row) = (&frame[..4 * width], &mut out[..4 * width]);
                    (kernels.blend_row_premultiplied)(frame, row);
                    assert!(row == &expected[..4 * width], "{name}, alpha {alpha}");
                }
            }
        }
        // An opaque pixel replaces one, and an empty one leaves it.
        for (frame, expected) in [
            ([1, 2, 3, 255], [1, 2, 3, 255]),
            ([0; 4], [9, 8, 7, 100]),
            // 9 * 128 / 256 is 4.
            ([5, 6, 7, 128], [9, 10, 10, 178]),
        ] {
            let blended = do_alpha_blending_premultiplied(frame, [9, 8, 7, 100]);
            assert_eq!(blended, expected);
        }
    }

    /// The blocks of a row, whatever they hold, against single pixels.
    #[test]
    fn a_row_is_blended_as_its_pixels() {
        let mut random = Random::new(3);
        for width in (0..200).chain([255]) {
            for kind in 0..16 {
                // Fully transparent, fully opaque, or anything.
                let mut pixels = |kind| -> Vec<u8> {
                    let mut bytes = random.bytes(4 * width);
                    for alpha in bytes.iter_mut().skip(3).step_by(4) {
                        *alpha = match kind {
                            0 => 0,
                            1 => 255,
                            2 => *alpha | 1,
                            _ => *alpha,
                        };
                    }
                    bytes
                };
                let (frame, mut canvas) = (pixels(kind / 4), pixels(kind % 4));
                let expected: Vec<u8> = (frame.as_chunks().0.iter())
                    .zip(canvas.as_chunks().0)
                    .flat_map(|(&input, &output)| do_alpha_blending(input, output))
                    .collect();
                let before = canvas.clone();
                for (name, kernels) in tables() {
                    canvas.copy_from_slice(&before);
                    (kernels.blend_row)(&frame, &mut canvas);
                    assert!(canvas == expected, "{name}, width {width}, kind {kind}");
                }
            }
        }
    }

    /// Pixels worked out by hand from libwebp's formula.
    #[test]
    fn rounding_is_that_of_libwebp() {
        for (frame, canvas, expected) in [
            // Equal colours come out one lower, but black does not.
            ([9, 0, 255, 128], [9, 0, 255, 255], [8, 0, 254, 255]),
            // Weights of 1 and (254 * 255) >> 8 = 253.
            ([0, 254, 1, 1], [254, 0, 1, 254], [252, 0, 0, 254]),
            // Weights that add up to a power of two divide exactly.
            ([7, 0, 255, 64], [1, 2, 3, 0], [7, 0, 255, 64]),
            // The same over an empty canvas, with any other alpha.
            ([7, 0, 255, 65], [1, 2, 3, 0], [6, 0, 254, 65]),
            // Pixels that are taken whole.
            ([7, 0, 255, 255], [1, 2, 3, 4], [7, 0, 255, 255]),
            ([7, 0, 255, 0], [1, 2, 3, 4], [1, 2, 3, 4]),
            ([7, 0, 255, 0], [1, 2, 3, 0], [1, 2, 3, 0]),
        ] {
            for (name, kernels) in tables() {
                let mut out = canvas.repeat(67);
                (kernels.blend_row)(&frame.repeat(67), &mut out);
                assert_eq!(
                    out,
                    expected.repeat(67),
                    "{name}, {frame:?} over {canvas:?}"
                );
            }
        }
    }

    #[test]
    fn alpha_is_added_and_dropped() {
        let mut random = Random::new(5);
        for &width in WIDTHS {
            let rgb = random.bytes(3 * width);
            let expected: Vec<u8> = (rgb.as_chunks().0.iter())
                .flat_map(|&[r, g, b]| [r, g, b, 255])
                .collect();
            for (name, kernels) in tables() {
                let mut rgba = vec![7; 4 * width];
                (kernels.rgb_to_rgba)(&rgb, &mut rgba);
                assert!(rgba == expected, "{name}, width {width}");

                for alpha in rgba.iter_mut().skip(3).step_by(4) {
                    *alpha = random.below(256) as u8;
                }
                let mut back = vec![7; 3 * width];
                (kernels.rgba_to_rgb)(&rgba, &mut back);
                assert!(back == rgb, "{name}, width {width}");
            }
        }
    }

    /// A few blocks of each kind, so that this can run under Miri.
    #[test]
    fn the_portable_kernels_agree_with_single_pixels() {
        const WIDTH: usize = 6 * 16 + 3;
        let kernels = &portable::KERNELS;
        let mut random = Random::new(6);
        let (mut frame, mut canvas) = (random.bytes(4 * WIDTH), random.bytes(4 * WIDTH));
        let pixels = frame.as_chunks_mut::<4>().0.iter_mut();
        for (x, (input, output)) in pixels.zip(canvas.as_chunks_mut::<4>().0).enumerate() {
            // Blocks that are copied, left out and blended over opaque ones,
            // and then blocks and a rest of any alpha.
            match x / 16 {
                0 => input[3] = 255,
                1 => input[3] = 0,
                2 => (input[3], output[3]) = (100, 255),
                _ => {}
            }
        }
        let expected: Vec<u8> = (frame.as_chunks().0.iter())
            .zip(canvas.as_chunks().0)
            .flat_map(|(&input, &output)| do_alpha_blending(input, output))
            .collect();
        (kernels.blend_row)(&frame, &mut canvas);
        assert_eq!(canvas, expected);

        let mut rgba = [7; 8];
        (kernels.rgb_to_rgba)(&[1, 2, 3, 4, 5, 6], &mut rgba);
        assert_eq!(rgba, [1, 2, 3, 255, 4, 5, 6, 255]);
        let mut rgb = [7; 6];
        (kernels.rgba_to_rgb)(&rgba, &mut rgb);
        assert_eq!(rgb, [1, 2, 3, 4, 5, 6]);
    }
}
