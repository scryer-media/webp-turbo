//! The inner loops of the sharp RGB to YUV conversion.

use std::sync::OnceLock;

use crate::dsp::cpu::{self, CpuFeatures};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
mod portable;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod sse2;

/// The conversion kernels for one instruction set. Samples have at most 14
/// bits.
pub(crate) struct SharpYuvKernels {
    /// Adds `reference - src` to each value of `dst`, clipped to `bit_depth`
    /// bits. Returns the sum of the absolute differences.
    pub(crate) update_y: fn(reference: &[u16], src: &[u16], dst: &mut [u16], bit_depth: u32) -> u64,
    /// Adds `reference - src` to each value of `dst`.
    pub(crate) update_rgb: fn(reference: &[i16], src: &[i16], dst: &mut [i16]),
    /// Interpolates a row at twice the width from the nearer row `a` and the
    /// farther row `b`, and adds `best_y`, clipped to `bit_depth` bits. `out`
    /// has two values for each pair of neighbours in `a`.
    pub(crate) filter_row:
        fn(a: &[i16], b: &[i16], best_y: &[u16], out: &mut [u16], bit_depth: u32),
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
        if features.avx2 {
            return &avx2::KERNELS;
        }
        if features.sse2 {
            return &sse2::KERNELS;
        }
    }
    let _ = features;
    &portable::KERNELS
}

#[cfg(test)]
mod tests {
    use libwebp_oracle::picture as oracle;

    use super::*;
    use crate::dsp::picture::test_util::{Random, WIDTHS};

    /// Every table the CPU can run, the portable one included.
    fn tables() -> [&'static SharpYuvKernels; 3] {
        let features = cpu::features();
        [
            &portable::KERNELS,
            select(CpuFeatures {
                avx2: false,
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
    }
}
