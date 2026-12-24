//! RGB to YUV conversion of rows.

use std::sync::OnceLock;

use crate::dsp::cpu::{self, CpuFeatures};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
mod portable;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod sse2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod sse41;

pub(crate) use portable::{rgb_to_u, rgb_to_v, rgb_to_y};

/// Fixed-point precision of the conversion.
pub(crate) const YUV_FIX: u32 = 16;
/// One half in that precision.
pub(crate) const YUV_HALF: i32 = 1 << (YUV_FIX - 1);

/// The conversion kernels for one instruction set.
pub(crate) struct YuvKernels {
    /// Luma of packed 3-byte R, G, B pixels, one for each byte of `y`.
    pub(crate) rgb24_to_y: fn(rgb: &[u8], y: &mut [u8]),
    /// Luma of packed 3-byte B, G, R pixels, one for each byte of `y`.
    pub(crate) bgr24_to_y: fn(bgr: &[u8], y: &mut [u8]),
    /// Luma of `0xAARRGGBB` pixels, one for each byte of `y`.
    pub(crate) argb_to_y: fn(argb: &[u32], y: &mut [u8]),
    /// Chroma of one row of pixels, each sample covering two of them. With
    /// `do_store` false the result is averaged into what `u` and `v` hold,
    /// which is how the second row of a pair is added.
    pub(crate) argb_to_uv: fn(argb: &[u32], u: &mut [u8], v: &mut [u8], do_store: bool),
    /// Chroma of pixels that are already the sum of four, held as R, G, B, A
    /// 16-bit values. One for each byte of `u`.
    pub(crate) rgba32_to_uv: fn(rgba: &[u16], u: &mut [u8], v: &mut [u8]),
}

/// The kernels for the running CPU.
pub(crate) fn kernels() -> &'static YuvKernels {
    static KERNELS: OnceLock<&'static YuvKernels> = OnceLock::new();
    KERNELS.get_or_init(|| select(cpu::features()))
}

fn select(features: CpuFeatures) -> &'static YuvKernels {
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
    let _ = features;
    &portable::KERNELS
}

#[cfg(test)]
mod tests {
    use libwebp_oracle::picture as oracle;

    use super::*;
    use crate::dsp::picture::test_util::{Random, WIDTHS};

    /// Every table the CPU can run, the portable one included.
    fn tables() -> Vec<&'static YuvKernels> {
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
    fn luma_rows_match_libwebp() {
        let mut random = Random::new(1);
        for &width in WIDTHS {
            let rgb = random.bytes(3 * width);
            let argb = random.argb(width);
            for table in tables() {
                let mut y = vec![0; width];
                (table.rgb24_to_y)(&rgb, &mut y);
                assert_eq!(y, oracle::rgb24_to_y(&rgb, width), "RGB, width {width}");
                (table.bgr24_to_y)(&rgb, &mut y);
                assert_eq!(y, oracle::bgr24_to_y(&rgb, width), "BGR, width {width}");
                (table.argb_to_y)(&argb, &mut y);
                assert_eq!(y, oracle::argb_to_y(&argb), "ARGB, width {width}");
            }
        }
    }

    #[test]
    fn chroma_rows_match_libwebp() {
        let mut random = Random::new(2);
        for &width in WIDTHS {
            let uv_width = width.div_ceil(2);
            let argb = random.argb(width);
            let (u0, v0) = (random.bytes(uv_width), random.bytes(uv_width));
            for do_store in [true, false] {
                let (mut expected_u, mut expected_v) = (u0.clone(), v0.clone());
                oracle::argb_to_uv(&argb, &mut expected_u, &mut expected_v, do_store);
                for table in tables() {
                    let (mut u, mut v) = (u0.clone(), v0.clone());
                    (table.argb_to_uv)(&argb, &mut u, &mut v, do_store);
                    assert_eq!(u, expected_u, "U, width {width}, store {do_store}");
                    assert_eq!(v, expected_v, "V, width {width}, store {do_store}");
                }
            }
        }
    }

    #[test]
    fn accumulated_chroma_rows_match_libwebp() {
        let mut random = Random::new(3);
        for &width in WIDTHS {
            let rgba: Vec<u16> = (0..4 * width)
                .map(|_| match random.below(8) {
                    0 => 0,
                    1 => 4 * 255,
                    _ => random.below(4 * 255 + 1) as u16,
                })
                .collect();
            let (expected_u, expected_v) = oracle::rgba32_to_uv(&rgba, width);
            for table in tables() {
                let (mut u, mut v) = (vec![0; width], vec![0; width]);
                (table.rgba32_to_uv)(&rgba, &mut u, &mut v);
                assert_eq!(u, expected_u, "U, width {width}");
                assert_eq!(v, expected_v, "V, width {width}");
            }
        }
    }

    /// Values worked out by hand, so that this runs without libwebp.
    #[test]
    fn the_portable_kernels_give_known_values() {
        let table = &portable::KERNELS;
        // Black, white and red.
        let rgb = [0, 0, 0, 255, 255, 255, 255, 0, 0];
        let mut y = [0; 3];
        (table.rgb24_to_y)(&rgb, &mut y);
        assert_eq!(y, [16, 235, 82]);
        (table.bgr24_to_y)(&[0, 0, 0, 255, 255, 255, 0, 0, 255], &mut y);
        assert_eq!(y, [16, 235, 82]);
        (table.argb_to_y)(&[0xFF00_0000, 0xFFFF_FFFF, 0xFFFF_0000], &mut y);
        assert_eq!(y, [16, 235, 82]);

        // A grey has no colour.
        let (mut u, mut v) = ([0; 2], [0; 2]);
        let greys = [0xFF00_0000, 0xFF80_8080, 0xFFFF_FFFF];
        (table.argb_to_uv)(&greys, &mut u, &mut v, true);
        assert_eq!((u, v), ([128; 2], [128; 2]));
        (u, v) = ([0; 2], [255; 2]);
        (table.argb_to_uv)(&greys, &mut u, &mut v, false);
        assert_eq!((u, v), ([64; 2], [192; 2]));
        let sums = [0, 0, 0, 9, 400, 400, 400, 9];
        (table.rgba32_to_uv)(&sums, &mut u, &mut v);
        assert_eq!((u, v), ([128; 2], [128; 2]));
    }
}
