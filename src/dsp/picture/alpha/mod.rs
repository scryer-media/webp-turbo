//! Alpha channel kernels: premultiplication and its inverse, moving alpha in
//! and out of packed pixels, and transparency checks.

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

/// The alpha kernels for one instruction set.
///
/// Where a kernel takes one channel of packed pixels as bytes, the slice
/// starts at that channel of the first pixel and may end right after that
/// channel of the last one.
pub(crate) struct AlphaKernels {
    /// Multiplies R, G and B by alpha, or with `inverse` divides them by it.
    /// Fully transparent pixels become zero either way.
    pub(crate) mult_argb_row: fn(row: &mut [u32], inverse: bool),
    /// The same for one plane, with alpha in another.
    pub(crate) mult_row: fn(row: &mut [u8], alpha: &[u8], inverse: bool),
    /// Premultiplies 4-byte pixels whose alpha is the first byte or the last.
    pub(crate) apply_alpha_multiply:
        fn(rgba: &mut [u8], alpha_first: bool, width: usize, height: usize, stride: usize),
    /// Premultiplies pixels of four 4-bit channels, R and G in the first byte.
    pub(crate) apply_alpha_multiply_4444:
        fn(rgba4444: &mut [u8], width: usize, height: usize, stride: usize),
    /// Stores an alpha plane into every fourth byte of `dst`. Returns whether
    /// any value was not opaque.
    #[allow(
        clippy::type_complexity,
        reason = "the type is the signature of the kernel"
    )]
    pub(crate) dispatch_alpha: fn(
        alpha: &[u8],
        alpha_stride: usize,
        width: usize,
        height: usize,
        dst: &mut [u8],
        dst_stride: usize,
    ) -> bool,
    /// Stores an alpha plane into the green channel of `dst`, with the other
    /// channels zero.
    pub(crate) dispatch_alpha_to_green: fn(
        alpha: &[u8],
        alpha_stride: usize,
        width: usize,
        height: usize,
        dst: &mut [u32],
        dst_stride: usize,
    ),
    /// Copies every fourth byte of `argb` to an alpha plane. Returns whether
    /// every value was opaque.
    #[allow(
        clippy::type_complexity,
        reason = "the type is the signature of the kernel"
    )]
    pub(crate) extract_alpha: fn(
        argb: &[u8],
        argb_stride: usize,
        width: usize,
        height: usize,
        alpha: &mut [u8],
        alpha_stride: usize,
    ) -> bool,
    /// Copies the green channel of one pixel for each byte of `alpha`.
    pub(crate) extract_green: fn(argb: &[u32], alpha: &mut [u8]),
    /// Whether any byte is not 0xff.
    pub(crate) has_alpha_8b: fn(src: &[u8]) -> bool,
    /// Whether any of the first `length` fourth bytes is not 0xff.
    pub(crate) has_alpha_32b: fn(src: &[u8], length: usize) -> bool,
    /// Replaces fully transparent pixels with `color`.
    pub(crate) alpha_replace: fn(row: &mut [u32], color: u32),
    /// Makes an opaque pixel of three bytes of R, G and B for each value of
    /// `out`.
    pub(crate) pack_rgb24: fn(rgb: &[u8], out: &mut [u32]),
}

/// The kernels for the running CPU.
pub(crate) fn kernels() -> &'static AlphaKernels {
    static KERNELS: OnceLock<&'static AlphaKernels> = OnceLock::new();
    KERNELS.get_or_init(|| select(cpu::features()))
}

fn select(features: CpuFeatures) -> &'static AlphaKernels {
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

/// Applies [`AlphaKernels::mult_argb_row`] to each row.
pub(crate) fn mult_argb_rows(
    argb: &mut [u32],
    stride: usize,
    width: usize,
    height: usize,
    inverse: bool,
) {
    let mult_argb_row = kernels().mult_argb_row;
    for row in argb.chunks_mut(stride).take(height) {
        mult_argb_row(&mut row[..width], inverse);
    }
}

/// Applies [`AlphaKernels::mult_row`] to each row.
pub(crate) fn mult_rows(
    plane: &mut [u8],
    stride: usize,
    alpha: &[u8],
    alpha_stride: usize,
    width: usize,
    height: usize,
    inverse: bool,
) {
    let mult_row = kernels().mult_row;
    let rows = plane.chunks_mut(stride).zip(alpha.chunks(alpha_stride));
    for (row, alpha) in rows.take(height) {
        mult_row(&mut row[..width], &alpha[..width], inverse);
    }
}

/// Packs opaque pixels from three channels, each `step` bytes from one pixel
/// to the next.
pub(crate) fn pack_rgb(r: &[u8], g: &[u8], b: &[u8], step: usize, out: &mut [u32]) {
    let channels = r
        .iter()
        .step_by(step)
        .zip(g.iter().step_by(step))
        .zip(b.iter().step_by(step));
    for (out, ((&r, &g), &b)) in out.iter_mut().zip(channels) {
        *out = u32::from_be_bytes([0xFF, r, g, b]);
    }
}

#[cfg(test)]
mod tests {
    #[cfg(not(target_family = "wasm"))]
    use libwebp_oracle::{lossless_dec, picture as oracle};
    #[cfg(target_family = "wasm")]
    mod oracle;
    #[cfg(target_family = "wasm")]
    use oracle as lossless_dec;

    use super::*;
    use crate::dsp::picture::test_util::{Random, WIDTHS};

    /// Every table the CPU can run, the portable one included.
    fn tables() -> Vec<&'static AlphaKernels> {
        let features = cpu::features();
        vec![
            &portable::KERNELS,
            select(CpuFeatures {
                sse41: false,
                avx2: false,
                avx512: false,
                ..features
            }),
            select(CpuFeatures {
                avx2: false,
                avx512: false,
                ..features
            }),
            select(CpuFeatures {
                avx512: false,
                ..features
            }),
            select(features),
        ]
    }

    #[test]
    fn premultiplication_matches_libwebp() {
        let mut random = Random::new(1);
        for &width in WIDTHS {
            let argb = random.argb(width);
            let (row, alpha) = (random.bytes(width), random.bytes(width));
            for inverse in [false, true] {
                // The inverse is defined for premultiplied values, which do
                // not exceed alpha.
                let mut argb = argb.clone();
                let mut row = row.clone();
                if inverse {
                    (portable::KERNELS.mult_argb_row)(&mut argb, false);
                    (portable::KERNELS.mult_row)(&mut row, &alpha, false);
                }
                let expected_argb = oracle::mult_argb_row(&argb, inverse);
                let expected_row = oracle::mult_row(&row, &alpha, inverse);
                for table in tables() {
                    let mut out = argb.clone();
                    (table.mult_argb_row)(&mut out, inverse);
                    assert_eq!(out, expected_argb, "width {width}, inverse {inverse}");
                    let mut out = row.clone();
                    (table.mult_row)(&mut out, &alpha, inverse);
                    assert_eq!(out, expected_row, "width {width}, inverse {inverse}");
                }
            }
        }
    }

    /// Rounding differs from one pair of value and alpha to the next, so all of
    /// them are tried. The rows are long enough for a full step of any kernel.
    #[test]
    fn every_value_and_alpha_is_multiplied_alike() {
        let values: Vec<u8> = (0..=255).collect();
        for a in 0..=255u8 {
            let alpha = [a; 256];
            let argb: Vec<u32> = values
                .iter()
                .map(|&v| u32::from_be_bytes([a, v, !v, v ^ 0x55]))
                .collect();
            for inverse in [false, true] {
                // As above, the inverse is for values up to alpha.
                let (mut row, mut argb) = (values.clone(), argb.clone());
                if inverse {
                    row.iter_mut().for_each(|v| *v = (*v).min(a));
                    for p in &mut argb {
                        *p = u32::from_be_bytes(p.to_be_bytes().map(|v| v.min(a)));
                    }
                }
                let (mut expected_row, mut expected_argb) = (row.clone(), argb.clone());
                (portable::KERNELS.mult_row)(&mut expected_row, &alpha, inverse);
                (portable::KERNELS.mult_argb_row)(&mut expected_argb, inverse);
                for table in tables() {
                    let mut out = row.clone();
                    (table.mult_row)(&mut out, &alpha, inverse);
                    assert_eq!(out, expected_row, "alpha {a}, inverse {inverse}");
                    let mut out = argb.clone();
                    (table.mult_argb_row)(&mut out, inverse);
                    assert_eq!(out, expected_argb, "alpha {a}, inverse {inverse}");
                }
            }
            for alpha_first in [false, true] {
                let pixels: Vec<u8> = values
                    .iter()
                    .flat_map(|&v| {
                        let rgb = [v, !v, v ^ 0x55];
                        if alpha_first {
                            [a, rgb[0], rgb[1], rgb[2]]
                        } else {
                            [rgb[0], rgb[1], rgb[2], a]
                        }
                    })
                    .collect();
                let mut expected = pixels.clone();
                (portable::KERNELS.apply_alpha_multiply)(&mut expected, alpha_first, 256, 1, 1024);
                for table in tables() {
                    let mut out = pixels.clone();
                    (table.apply_alpha_multiply)(&mut out, alpha_first, 256, 1, 1024);
                    assert_eq!(out, expected, "alpha {a}, first {alpha_first}");
                }
            }
        }
    }

    #[test]
    fn premultiplied_output_modes_match_libwebp() {
        let mut random = Random::new(2);
        let height = 3;
        for &width in WIDTHS {
            let stride = 4 * width + 3;
            let rgba = random.bytes(stride * height);
            for alpha_first in [false, true] {
                let expected =
                    oracle::apply_alpha_multiply(&rgba, alpha_first, width, height, stride);
                for table in tables() {
                    let mut out = rgba.clone();
                    (table.apply_alpha_multiply)(&mut out, alpha_first, width, height, stride);
                    assert_eq!(out, expected, "width {width}, alpha first {alpha_first}");
                }
            }
            let expected = oracle::apply_alpha_multiply_4444(&rgba, width, height, stride);
            for table in tables() {
                let mut out = rgba.clone();
                (table.apply_alpha_multiply_4444)(&mut out, width, height, stride);
                assert_eq!(out, expected, "width {width}, 4444");
            }
        }
    }

    /// An alpha plane with no padding: opaque, or with one translucent sample.
    fn planes(random: &mut Random, width: usize, height: usize) -> Vec<Vec<u8>> {
        let mut planes = vec![vec![0xFF; width * height], random.bytes(width * height)];
        for _ in 0..4 {
            let mut plane = vec![0xFF; width * height];
            plane[random.below((width * height) as u32) as usize] = 0xFE;
            planes.push(plane);
        }
        planes
    }

    #[test]
    fn alpha_moves_as_in_libwebp() {
        let mut random = Random::new(3);
        let height = 3;
        for &width in WIDTHS {
            for alpha in planes(&mut random, width, height) {
                // Alpha is the last byte of each pixel, so nothing follows the
                // last sample.
                let dst = random.bytes(4 * width * height);
                let (expected, expected_mask) =
                    oracle::dispatch_alpha(&alpha, width, height, &dst[3..]);
                let expected_green = oracle::dispatch_alpha_to_green(&alpha, width, height);
                for table in tables() {
                    let mut out = dst.clone();
                    let mask = (table.dispatch_alpha)(
                        &alpha,
                        width,
                        width,
                        height,
                        &mut out[3..],
                        4 * width,
                    );
                    assert_eq!(out[3..], expected, "width {width}");
                    assert_eq!(mask, expected_mask, "width {width}");

                    let mut extracted = vec![0; width * height];
                    let opaque = (table.extract_alpha)(
                        &out[3..],
                        4 * width,
                        width,
                        height,
                        &mut extracted,
                        width,
                    );
                    assert_eq!(extracted, alpha, "width {width}");
                    assert_eq!(opaque, !mask, "width {width}");
                    assert_eq!((table.has_alpha_8b)(&alpha), mask, "width {width}");
                    assert_eq!(
                        (table.has_alpha_32b)(&out[3..], width * height),
                        mask,
                        "width {width}"
                    );

                    let mut green = vec![1; width * height];
                    (table.dispatch_alpha_to_green)(
                        &alpha, width, width, height, &mut green, width,
                    );
                    assert_eq!(green, expected_green, "width {width}");
                    let mut extracted = vec![0; width * height];
                    (table.extract_green)(&green, &mut extracted);
                    assert_eq!(extracted, alpha, "width {width}");
                }
            }
        }
    }

    #[test]
    fn green_is_extracted_as_in_libwebp() {
        let mut random = Random::new(5);
        for &width in WIDTHS {
            let argb = random.argb(width);
            let expected = lossless_dec::extract_green(&argb);
            for table in tables() {
                let mut out = vec![0; width];
                (table.extract_green)(&argb, &mut out);
                assert_eq!(out, expected, "width {width}");
            }
        }
    }

    #[test]
    fn packed_pixels_are_opaque_and_in_order() {
        let mut random = Random::new(6);
        for &width in WIDTHS {
            let rgb = random.bytes(3 * width);
            let pixels = rgb.chunks_exact(3);
            let expected = pixels.map(|p| u32::from_be_bytes([0xFF, p[0], p[1], p[2]]));
            let expected: Vec<u32> = expected.collect();
            for table in tables() {
                let mut out = vec![0; width];
                (table.pack_rgb24)(&rgb, &mut out);
                assert_eq!(out, expected, "width {width}");
            }
        }
    }

    #[test]
    fn transparent_pixels_are_replaced_as_in_libwebp() {
        let mut random = Random::new(4);
        for &width in WIDTHS {
            let argb = random.argb(width);
            let expected = oracle::alpha_replace(&argb, 0x1234_5678);
            for table in tables() {
                let mut out = argb.clone();
                (table.alpha_replace)(&mut out, 0x1234_5678);
                assert_eq!(out, expected, "width {width}");
            }
        }
    }

    /// Values worked out by hand, so that this runs without libwebp.
    #[test]
    fn the_portable_kernels_give_known_values() {
        let table = &portable::KERNELS;
        // An alpha of 51 is a fifth.
        let mut argb = [0x00FF_FFFF, 0x33FF_00FF, 0xFF12_3456];
        (table.mult_argb_row)(&mut argb, false);
        assert_eq!(argb, [0, 0x3333_0033, 0xFF12_3456]);
        (table.mult_argb_row)(&mut argb, true);
        assert_eq!(argb, [0, 0x33FF_00FF, 0xFF12_3456]);
        let mut row = [255; 3];
        (table.mult_row)(&mut row, &[0, 51, 255], false);
        assert_eq!(row, [0, 51, 255]);
        (table.mult_row)(&mut row, &[0, 51, 255], true);
        assert_eq!(row, [0, 255, 255]);
        let mut rgba = [255, 0, 255, 51];
        (table.apply_alpha_multiply)(&mut rgba, false, 1, 1, 4);
        assert_eq!(rgba, [51, 0, 51, 51]);
        let mut argb = [51, 255, 0, 255];
        (table.apply_alpha_multiply)(&mut argb, true, 1, 1, 4);
        assert_eq!(argb, [51, 51, 0, 51]);
        let mut rgba4444 = [0xAB, 0xCF, 0xAB, 0xC0];
        (table.apply_alpha_multiply_4444)(&mut rgba4444, 2, 1, 4);
        assert_eq!(rgba4444, [0xAB, 0xCF, 0, 0]);

        // Three by two samples, four to a row. The last row ends with them.
        let alpha = [1, 2, 3, 0, 4, 5, 6];
        let mut pixels = [9; 24];
        assert!((table.dispatch_alpha)(&alpha, 4, 3, 2, &mut pixels, 12));
        assert_eq!(pixels[..8], [1, 9, 9, 9, 2, 9, 9, 9]);
        let mut plane = [0; 7];
        assert!(!(table.extract_alpha)(&pixels, 12, 3, 2, &mut plane, 4));
        assert_eq!(plane, alpha);
        let mut green = [0; 6];
        (table.dispatch_alpha_to_green)(&alpha, 4, 3, 2, &mut green, 3);
        assert_eq!(green, [0x100, 0x200, 0x300, 0x400, 0x500, 0x600]);
        let mut back = [0; 6];
        (table.extract_green)(&green, &mut back);
        assert_eq!(back, [1, 2, 3, 4, 5, 6]);

        assert!((table.has_alpha_8b)(&[255, 254]) && !(table.has_alpha_8b)(&[255; 5]));
        let last = [255, 0, 0, 0, 254];
        assert!((table.has_alpha_32b)(&last, 2) && !(table.has_alpha_32b)(&last, 1));
        let mut argb = [0x0012_3456, 0x0112_3456];
        (table.alpha_replace)(&mut argb, 7);
        assert_eq!(argb, [7, 0x0112_3456]);

        let (rgb, mut packed) = ([1, 2, 3, 4, 5, 6], [0; 2]);
        (table.pack_rgb24)(&rgb, &mut packed);
        assert_eq!(packed, [0xFF01_0203, 0xFF04_0506]);
        pack_rgb(&rgb[2..], &rgb[1..], &rgb, 3, &mut packed);
        assert_eq!(packed, [0xFF03_0201, 0xFF06_0504]);
    }
}
