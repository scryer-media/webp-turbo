//! The inner loops of the sharp RGB to YUV conversion.

use std::sync::OnceLock;

use crate::dsp::cpu::{self, CpuFeatures};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod gray_sse2;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
mod portable;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse2;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

pub(crate) use portable::{chroma_row, import_row, luma_row};

/// The conversion kernels for one instruction set. The samples of the first
/// three have at most 14 bits.
pub(crate) struct SharpYuvKernels {
    /// Adds `reference - src` to each value of `dst`, clipped to `bit_depth`
    /// bits. Returns the sum of the absolute differences.
    pub(crate) update_y: fn(reference: &[u16], src: &[u16], dst: &mut [u16], bit_depth: u32) -> u64,
    /// Adds `reference - src` to each value of `dst`.
    pub(crate) update_rgb: fn(reference: &[i16], src: &[i16], dst: &mut [i16]),
    /// Interpolates a row at twice the width from the nearer row `a` and the
    /// farther row `b`, and adds `best_y`, clipped to `bit_depth` bits. `out`
    /// has two values for each pair of neighbours in `a`.
    #[allow(
        clippy::type_complexity,
        reason = "the type is the signature of the kernel"
    )]
    pub(crate) filter_row:
        fn(a: &[i16], b: &[i16], best_y: &[u16], out: &mut [u16], bit_depth: u32),
    /// The luma of a row of RGB, whose three channels follow each other in
    /// `rgb`, each as long as `y`. Values of any size.
    pub(crate) gray: fn(rgb: &[u16], y: &mut [u16]),
    /// The rounded average of each 2x2 block of two rows of values of any
    /// size, one for each value of `out`.
    pub(crate) average: fn(rows: [&[u16]; 2], out: &mut [u16]),
    /// Each channel less the luma, modulo 2^16. The channels follow each other
    /// in both `rgb` and `dst`.
    pub(crate) subtract_gray: fn(rgb: &[u16], dst: &mut [i16]),
    /// Replaces each value with one between two entries of a table: the upper 9
    /// of its 16 bits choose an entry, whose lower 8 bits times the lower 7 of
    /// the value are added to the entry's upper 24, all shifted down by 7. No
    /// result has more than 15 bits.
    pub(crate) interpolate: fn(table: &[u32; 512], values: &mut [u16]),
    /// Shifts samples up by `shift` that are `step` apart, one for each value
    /// of `dst`, which has at least one. The last one ends `src`.
    pub(crate) import_bytes: fn(src: &[u8], step: usize, dst: &mut [u16], shift: u32),
    /// Luma from an approximation of it and the differences of the three
    /// channels from that, one for two pixels: the dot product with the first
    /// three coefficients plus the fourth, shifted down by `descale` with
    /// rounding and clipped.
    #[allow(
        clippy::type_complexity,
        reason = "the type is the signature of the kernel"
    )]
    pub(crate) luma_bytes:
        fn(luma: &[u16], chroma: [&[i16]; 3], coeffs: &[i32; 4], descale: u32, dst: &mut [u8]),
    /// U and V from the differences, likewise.
    #[allow(
        clippy::type_complexity,
        reason = "the type is the signature of the kernel"
    )]
    pub(crate) chroma_bytes:
        fn(chroma: [&[i16]; 3], coeffs: [&[i32; 4]; 2], descale: u32, dst: [&mut [u8]; 2]),
}

/// The kernels for the running CPU.
pub(crate) fn kernels() -> &'static SharpYuvKernels {
    static KERNELS: OnceLock<&'static SharpYuvKernels> = OnceLock::new();
    KERNELS.get_or_init(|| select(cpu::features()))
}

fn select(features: CpuFeatures) -> &'static SharpYuvKernels {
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
        if features.sse2 {
            return &sse2::KERNELS;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if features.simd128 {
        return &wasm::KERNELS;
    }
    let _ = features;
    &portable::KERNELS
}

#[cfg(test)]
mod tests {
    #[cfg(not(target_family = "wasm"))]
    use libwebp_oracle::picture as oracle;
    #[cfg(target_family = "wasm")]
    mod oracle;

    use super::*;
    use crate::dsp::picture::test_util::{Random, WIDTHS};

    /// Every table the CPU can run, the portable one included.
    fn tables() -> [&'static SharpYuvKernels; 4] {
        let features = cpu::features();
        [
            &portable::KERNELS,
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

    fn samples(random: &mut Random, len: usize, bit_depth: u32) -> Vec<u16> {
        let max = (1 << bit_depth) - 1;
        (0..len)
            .map(|_| match random.below(8) {
                0 => 0,
                1 => max as u16,
                _ => random.below(max + 1) as u16,
            })
            .collect()
    }

    /// Differences of two samples.
    fn differences(random: &mut Random, len: usize, bit_depth: u32) -> Vec<i16> {
        let a = samples(random, len, bit_depth);
        let b = samples(random, len, bit_depth);
        a.iter().zip(b).map(|(&a, b)| a as i16 - b as i16).collect()
    }

    #[test]
    fn kernels_match_libwebp() {
        let mut random = Random::new(1);
        for bit_depth in [10, 12, 14] {
            for &width in WIDTHS {
                let reference = samples(&mut random, width, bit_depth);
                let src = samples(&mut random, width, bit_depth);
                let dst = samples(&mut random, width, bit_depth);
                let expected = oracle::sharp_yuv_update_y(&reference, &src, &dst, bit_depth);
                for table in tables() {
                    let mut out = dst.clone();
                    let diff = (table.update_y)(&reference, &src, &mut out, bit_depth);
                    assert_eq!((out, diff), expected, "{bit_depth} bits, width {width}");
                }

                // Differences here stay within the range of the output, as
                // they do in the conversion.
                let reference = differences(&mut random, width, bit_depth - 1);
                let src = differences(&mut random, width, bit_depth - 1);
                let dst = differences(&mut random, width, bit_depth - 1);
                let expected = oracle::sharp_yuv_update_rgb(&reference, &src, &dst);
                for table in tables() {
                    let mut out = dst.clone();
                    (table.update_rgb)(&reference, &src, &mut out);
                    assert_eq!(out, expected, "{bit_depth} bits, width {width}");
                }

                let a = differences(&mut random, width + 1, bit_depth);
                let b = differences(&mut random, width + 1, bit_depth);
                let best_y = samples(&mut random, 2 * width, bit_depth);
                let expected = oracle::sharp_yuv_filter_row(&a, &b, &best_y, bit_depth);
                for table in tables() {
                    let mut out = vec![0; 2 * width];
                    (table.filter_row)(&a, &b, &best_y, &mut out, bit_depth);
                    assert_eq!(out, expected, "{bit_depth} bits, width {width}");
                }
            }
        }
    }

    /// Values of 16 bits, many of them at the ends of the range or of a half
    /// of it, where signed arithmetic turns.
    fn values(random: &mut Random, len: usize) -> Vec<u16> {
        (0..len)
            .map(|_| match random.below(10) {
                0 => 0,
                1 => u16::MAX,
                2 => 0x7FFF,
                3 => 0x8000,
                _ => random.next() as u16,
            })
            .collect()
    }

    #[test]
    fn linear_rows_match_the_formulas() {
        let mut random = Random::new(2);
        for &width in WIDTHS {
            let noise = values(&mut random, 3 * width);
            for rgb in [noise, vec![0; 3 * width], vec![u16::MAX; 3 * width]] {
                let gray = |i: usize| {
                    let [r, g, b] = [0, 1, 2].map(|c| u64::from(rgb[c * width + i]));
                    (13933 * r + 46871 * g + 4732 * b + 32768) >> 16
                };
                let expected_y: Vec<u16> = (0..width).map(|i| gray(i) as u16).collect();
                let expected_rgb: Vec<i16> = (0..3 * width)
                    .map(|i| rgb[i].wrapping_sub(expected_y[i % width]) as i16)
                    .collect();
                for table in tables() {
                    let mut y = vec![0; width];
                    (table.gray)(&rgb, &mut y);
                    assert_eq!(y, expected_y, "width {width}");
                    let mut out = vec![0; 3 * width];
                    (table.subtract_gray)(&rgb, &mut out);
                    assert_eq!(out, expected_rgb, "width {width}");
                }
            }

            let noise = [(); 2].map(|()| values(&mut random, 2 * width));
            let full = [(); 2].map(|()| vec![u16::MAX; 2 * width]);
            for [row0, row1] in [noise, full] {
                let expected: Vec<u16> = (0..width)
                    .map(|i| {
                        let block = [row0[2 * i], row0[2 * i + 1], row1[2 * i], row1[2 * i + 1]];
                        ((block.map(u32::from).iter().sum::<u32>() + 2) >> 2) as u16
                    })
                    .collect();
                for table in tables() {
                    let mut out = vec![0; width];
                    (table.average)([&row0, &row1], &mut out);
                    assert_eq!(out, expected, "width {width}");
                }
            }
        }
    }

    #[test]
    fn values_are_interpolated_as_the_formula_says() {
        let mut random = Random::new(4);
        // The first bits of an entry, less those that a result has no room for.
        let table: [u32; 512] = std::array::from_fn(|i| match i {
            0 => 0,
            511 => ((1 << 22) - 1 - 255 * 127) << 8 | 255,
            _ => random.next() as u32 >> 3,
        });
        for &width in WIDTHS {
            let noise = values(&mut random, width);
            let expected: Vec<u16> = noise
                .iter()
                .map(|&v| {
                    let entry = table[usize::from(v / 128)];
                    ((entry / 256 + entry % 256 * u32::from(v % 128)) / 128) as u16
                })
                .collect();
            for kernels in tables() {
                let mut out = noise.clone();
                (kernels.interpolate)(&table, &mut out);
                assert_eq!(out, expected, "width {width}");
            }
        }
    }

    #[test]
    fn bytes_are_read_and_written_as_the_formulas_say() {
        // The matrix that WebP uses, with the offsets for two more bits.
        const Y: [i32; 4] = [16839, 33059, 6420, 16 << 18];
        const U: [i32; 4] = [-9719, -19081, 28800, 128 << 18];
        const V: [i32; 4] = [28800, -24116, -4684, 128 << 18];
        let component = |rgb: [i64; 3], coeffs: [i32; 4]| {
            let sum: i64 = rgb
                .into_iter()
                .zip(coeffs)
                .map(|(v, c)| v * i64::from(c))
                .sum();
            ((sum + i64::from(coeffs[3]) + (1 << 17)) >> 18).clamp(0, 255) as u8
        };
        let mut random = Random::new(3);
        for &width in WIDTHS {
            for step in 1..=5 {
                let src = random.bytes((width - 1) * step + 1);
                let expected: Vec<u16> = (0..width).map(|i| 4 * u16::from(src[i * step])).collect();
                for table in tables() {
                    let mut out = vec![0; width];
                    (table.import_bytes)(&src, step, &mut out, 2);
                    assert_eq!(out, expected, "width {width}, step {step}");
                }
            }

            let uv_width = width.div_ceil(2);
            let luma = samples(&mut random, 2 * uv_width, 10);
            let chroma = [(); 3].map(|()| differences(&mut random, uv_width, 10));
            let rgb = |i: usize| [0, 1, 2].map(|c: usize| i64::from(chroma[c][i]));
            let expected_y: Vec<u8> = (0..width)
                .map(|i| component(rgb(i / 2).map(|v| v + i64::from(luma[i])), Y))
                .collect();
            let [expected_u, expected_v] =
                [U, V].map(|coeffs| (0..uv_width).map(|i| component(rgb(i), coeffs)).collect());
            let expected_uv: [Vec<u8>; 2] = [expected_u, expected_v];
            let chroma = chroma.each_ref().map(|channel| &channel[..]);
            for table in tables() {
                let mut y = vec![0; width];
                (table.luma_bytes)(&luma, chroma, &Y, 18, &mut y);
                assert_eq!(y, expected_y, "width {width}");
                let mut uv = [vec![0; uv_width], vec![0; uv_width]];
                let [u, v] = &mut uv;
                (table.chroma_bytes)(chroma, [&U, &V], 18, [u, v]);
                assert_eq!(uv, expected_uv, "width {width}");
            }
        }
    }

    /// Values worked out by hand, so that this runs without libwebp.
    #[test]
    fn the_portable_kernels_give_known_values() {
        let table = &portable::KERNELS;
        let mut luma = [1000, 5, 7];
        let diff = (table.update_y)(&[500, 10, 3], &[400, 20, 2], &mut luma, 10);
        assert_eq!((luma, diff), ([1023, 0, 8], 111));
        let mut rgb = [10, -10, 0];
        (table.update_rgb)(&[5, 5, -7], &[2, 9, 0], &mut rgb);
        assert_eq!(rgb, [13, -14, -7]);
        let mut out = [0; 4];
        (table.filter_row)(&[16; 3], &[16; 3], &[0, 1000, 1023, 7], &mut out, 10);
        assert_eq!(out, [16, 1016, 1023, 23]);
        let mut gray = [0; 2];
        (table.gray)(&[65535, 0, 65535, 100, 65535, 0], &mut gray);
        assert_eq!(gray, [65535, 72]);
        let mut average = [0];
        (table.average)([&[1, 2], &[3, 4]], &mut average);
        assert_eq!(average, [3]);

        // The luma is 13933 for the first pixel and 100 for the second.
        let mut rgb = [0; 6];
        (table.subtract_gray)(&[65535, 100, 0, 100, 0, 100], &mut rgb);
        assert_eq!(rgb, [-13934, 0, -13933, 0, -13933, 0]);
        for (src, step) in [
            (&[1, 2, 3][..], 1),
            (&[1, 9, 9, 2, 9, 9, 3], 3),
            (&[1, 9, 9, 9, 2, 9, 9, 9, 3], 4),
        ] {
            let mut samples = [0; 3];
            (table.import_bytes)(src, step, &mut samples, 2);
            assert_eq!(samples, [4, 8, 12], "step {step}");
        }
        // A quarter of each channel, with blue counted twice.
        let chroma: [&[i16]; 3] = [&[4, -400], &[4, 0], &[4, 0]];
        let mut y = [7; 3];
        (table.luma_bytes)(&[10, 20, 300], chroma, &[1, 1, 2, 0], 2, &mut y);
        assert_eq!(y, [14, 24, 200]);
        // Red as it is, and red with an offset.
        let (mut u, mut v) = ([7; 2], [7; 2]);
        let coeffs = [&[4, 0, 0, 0], &[4, 0, 0, 1024]];
        (table.chroma_bytes)(chroma, coeffs, 2, [&mut u, &mut v]);
        assert_eq!((u, v), ([4, 0], [255, 0]));
    }
}
