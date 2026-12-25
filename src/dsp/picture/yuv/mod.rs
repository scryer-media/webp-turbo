//! RGB to YUV conversion of rows.

use std::sync::OnceLock;

use crate::dsp::cpu::{self, CpuFeatures};

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod alpha_x86;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512;
mod gamma;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
mod portable;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod rows_avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod rows_avx512;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod rows_sse2;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod rows_sse41;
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
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

pub(crate) use gamma::GammaTables;
pub(crate) use portable::{rgb_to_u, rgb_to_v, rgb_to_y};

/// Fixed-point precision of the conversion.
pub(crate) const YUV_FIX: u32 = 16;
/// One half in that precision.
pub(crate) const YUV_HALF: i32 = 1 << (YUV_FIX - 1);

/// The bytes of a pixel in memory. The fourth one is not used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PixelBytes {
    Rgb,
    Bgr,
    Rgbx,
    Bgrx,
}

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
    /// The sums of R, G, B and alpha over each 2x2 block of two rows of 4-byte
    /// pixels, four for each block, which is what `rgba32_to_uv` takes. R, G and
    /// B are weighted by alpha and averaged in linear light. `channels` has the
    /// places of R, G, B and alpha in a pixel. Alpha that is all 0 or all 255
    /// has no weight.
    #[allow(
        clippy::type_complexity,
        reason = "the type is the signature of the kernel"
    )]
    pub(crate) accumulate_rgba:
        fn(rows: [&[u8]; 2], channels: [usize; 4], gamma: &GammaTables, sums: &mut [u16]),
    /// Luma of two rows of pixels and their chroma, which is averaged in
    /// linear light. Converts as many pixels from the left as suit the
    /// instruction set, a multiple of 16 and maybe none, and returns their
    /// number. Each luma row is as wide as the picture.
    #[allow(
        clippy::type_complexity,
        reason = "the type is the signature of the kernel"
    )]
    pub(crate) convert_rows: fn(
        rows: [&[u8]; 2],
        bytes: PixelBytes,
        gamma: &GammaTables,
        y: [&mut [u8]; 2],
        u: &mut [u8],
        v: &mut [u8],
    ) -> usize,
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
    fn pairs_of_rows_match_single_kernels() {
        let gamma = GammaTables::get();
        let mut random = Random::new(4);
        for &width in WIDTHS {
            for (bytes, step, [r, g, b]) in [
                (PixelBytes::Rgb, 3, [0, 1, 2]),
                (PixelBytes::Bgr, 3, [2, 1, 0]),
                (PixelBytes::Rgbx, 4, [0, 1, 2]),
                (PixelBytes::Bgrx, 4, [2, 1, 0]),
            ] {
                let noise = [(); 2].map(|()| random.bytes(step * width));
                let base = random.below(256) as u8;
                let smooth = noise.clone().map(|row| {
                    let smooth = row.into_iter().map(|v| base.saturating_add(v / 32));
                    smooth.collect::<Vec<u8>>()
                });
                let extremes = noise.clone().map(|row| {
                    let extremes = row.into_iter().map(|v| if v < 128 { 0 } else { 255 });
                    extremes.collect::<Vec<u8>>()
                });
                for rows in [noise, smooth, extremes] {
                    for table in tables() {
                        let mut y = [vec![0; width], vec![0; width]];
                        let mut uv = [vec![0; width / 2], vec![0; width / 2]];
                        let [y0, y1] = &mut y;
                        let [u, v] = &mut uv;
                        let [row0, row1] = &rows;
                        let done = (table.convert_rows)([row0, row1], bytes, gamma, [y0, y1], u, v);
                        assert!(done <= width && done % 16 == 0);
                        // Or else a kernel that does nothing would pass.
                        if !std::ptr::eq(table, &portable::KERNELS) && width >= 32 {
                            assert_eq!(done, width & !15, "{bytes:?}, width {width}");
                        }
                        for (row, y) in rows.iter().zip(&y) {
                            for (p, &y) in row.chunks(step).zip(y).take(done) {
                                let [r, g, b] = [r, g, b].map(|i| i32::from(p[i]));
                                assert_eq!(y, rgb_to_y(r, g, b, YUV_HALF), "{bytes:?}");
                            }
                        }
                        #[allow(
                            clippy::needless_range_loop,
                            reason = "the index is used for several arrays in step"
                        )]
                        for i in 0..done / 2 {
                            let [r, g, b] = [r, g, b].map(|c| {
                                let at = 2 * i * step + c;
                                let block = [row0[at], row0[at + step], row1[at], row1[at + step]];
                                i32::from(gamma.sum_4(block))
                            });
                            assert_eq!(uv[0][i], rgb_to_u(r, g, b, YUV_HALF << 2), "{bytes:?}");
                            assert_eq!(uv[1][i], rgb_to_v(r, g, b, YUV_HALF << 2), "{bytes:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sums_weighted_by_alpha_match_the_formula() {
        let gamma = GammaTables::get();
        let mut random = Random::new(5);
        let check = |rows: [&[u8]; 2], channels: [usize; 4], name: &str| {
            let blocks = rows[0].len() / 8;
            let expected: Vec<u16> = (0..blocks)
                .flat_map(|i| {
                    let block = |c: usize| {
                        let at = 8 * i + c;
                        [rows[0][at], rows[0][at + 4], rows[1][at], rows[1][at + 4]]
                    };
                    let [r, g, b, a] = channels.map(block);
                    let total: u32 = a.iter().map(|&a| u32::from(a)).sum();
                    let sum = |v: [u8; 4]| match total {
                        0 | 1020 => gamma.sum_4(v),
                        _ => gamma.sum_4_weighted(v, a, total),
                    };
                    [sum(r), sum(g), sum(b), total as u16]
                })
                .collect();
            for table in tables() {
                let mut sums = vec![0; 4 * blocks];
                (table.accumulate_rgba)(rows, channels, gamma, &mut sums);
                assert_eq!(sums, expected, "{name}, {blocks} blocks");
            }
        };

        for &width in WIDTHS {
            for channels in [[0, 1, 2, 3], [2, 1, 0, 3], [1, 2, 3, 0], [3, 2, 1, 0]] {
                let mut rows = [(); 2].map(|()| random.bytes(8 * (width / 2)));
                // Every other block has the same alpha everywhere, often an
                // extreme one.
                for block in (0..width / 2).step_by(2) {
                    let alpha = [0, 255, random.below(256) as u8][random.below(3) as usize];
                    for row in &mut rows {
                        row[8 * block + channels[3]] = alpha;
                        row[8 * block + 4 + channels[3]] = alpha;
                    }
                }
                check([&rows[0], &rows[1]], channels, "noise");
            }
        }

        // Every sum of alpha, with the values that make the largest products,
        // and with others.
        for noise in [false, true] {
            let mut rows = [vec![255; 8 * 1021], vec![255; 8 * 1021]];
            if noise {
                rows = rows.map(|row| random.bytes(row.len()));
            }
            for total in 0..1021 {
                for i in 0..4 {
                    rows[i / 2][8 * total + 4 * (i % 2) + 3] = ((total + i) / 4) as u8;
                }
            }
            check([&rows[0], &rows[1]], [0, 1, 2, 3], "all sums");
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

        // Four equal values add up to four times one, or close to it.
        let gamma = GammaTables::get();
        for value in [0, 1, 100, 254, 255] {
            let expected = 4 * u16::from(value);
            let sum = gamma.sum_4([value; 4]);
            assert!(sum.abs_diff(expected) <= 4, "{value}: {sum}");
            let sum = gamma.sum_4_weighted([value; 4], [255, 0, 1, 9], 265);
            assert!(sum.abs_diff(expected) <= 4, "{value}: {sum}, weighted");
        }

        // Pixels without alpha have no weight, unless they all are.
        let row0 = [255, 0, 9, 128, 7, 7, 7, 0, 255, 0, 0, 0, 255, 0, 0, 0];
        let row1 = [255, 0, 9, 128, 7, 7, 7, 0, 255, 0, 0, 0, 255, 0, 0, 0];
        let mut sums = [0; 8];
        (table.accumulate_rgba)([&row0, &row1], [0, 1, 2, 3], gamma, &mut sums);
        assert_eq!((sums[0], sums[1], sums[3]), (4 * 255, 0, 256));
        assert_eq!(sums[4..], [4 * 255, 0, 0, 0]);
    }
}
