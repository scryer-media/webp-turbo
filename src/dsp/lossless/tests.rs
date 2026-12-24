//! Each kernel against libwebp's, and each vector kernel against the portable
//! one.

use libwebp_oracle::lossless_dec as oracle;

use super::*;

/// A fixed-seed generator: xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }

    /// Pixels of one flavour: any value, components near 0 and 255, or small
    /// residuals.
    fn pixels(&mut self, n: usize, flavour: usize) -> Vec<u32> {
        (0..n)
            .map(|_| match flavour {
                0 => self.next(),
                1 => {
                    let edges = [0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff];
                    u32::from_be_bytes([0; 4].map(|_| edges[self.next() as usize % 6]))
                }
                _ => self.next() & 0x0303_0303,
            })
            .collect()
    }
}

/// Widths that leave every possible tail after 4, 8 and 16-pixel blocks, and
/// for the 64-pixel ones no block, one and two, with several tails.
const LENGTHS: [usize; 34] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 23, 24, 25, 31, 32, 33, 47, 48,
    63, 64, 65, 79, 100, 127, 128, 150,
];

/// Every table this CPU can run, the portable one first.
fn tables() -> Vec<Kernels> {
    let f = cpu::features();
    let up_to = |sse2, sse41, avx2, avx512, neon| {
        Kernels::select(CpuFeatures {
            sse2: f.sse2 && sse2,
            sse41: f.sse41 && sse41,
            avx2: f.avx2 && avx2,
            avx512: f.avx512 && avx512,
            neon: f.neon && neon,
            ..CpuFeatures::default()
        })
    };
    vec![
        Kernels::PORTABLE,
        up_to(true, false, false, false, false),
        up_to(true, true, false, false, false),
        up_to(true, true, true, false, false),
        up_to(true, true, true, true, true),
    ]
}

#[test]
fn predictors_match_libwebp() {
    let mut rng = Rng(1);
    for kernels in tables() {
        for mode in 0..16 {
            for n in LENGTHS {
                for flavour in 0..3 {
                    let residuals = rng.pixels(n, flavour);
                    let upper = rng.pixels(n + 2, flavour.min(1));
                    let left = rng.next();
                    let expected = oracle::predictor_add(mode, &residuals, &upper, left);

                    let mut out = vec![0; n + 1];
                    out[0] = left;
                    // SAFETY: `upper` has a pixel on each side of the `n`,
                    // `out` has one before them, and nothing overlaps.
                    unsafe {
                        (kernels.predictors_add[mode])(
                            residuals.as_ptr(),
                            upper.as_ptr().add(1),
                            n,
                            out.as_mut_ptr().add(1),
                        );
                    }
                    assert_eq!(out[1..], expected, "mode {mode}, {n} pixels");

                    // With the residuals already where the pixels go.
                    out[1..].copy_from_slice(&residuals);
                    let at = out.as_mut_ptr();
                    // SAFETY: as above, with `input` the same range as `out`.
                    unsafe {
                        (kernels.predictors_add[mode])(
                            at.add(1),
                            upper.as_ptr().add(1),
                            n,
                            at.add(1),
                        );
                    }
                    assert_eq!(out[1..], expected, "mode {mode}, {n} pixels in place");
                }
            }
        }
    }
}

#[test]
fn pixel_kernels_match_libwebp() {
    let mut rng = Rng(2);
    for kernels in tables() {
        for n in LENGTHS {
            for flavour in 0..3 {
                let src = rng.pixels(n, flavour);

                let mut rgb = vec![0; 3 * n];
                convert_bgra_to_rgb(&kernels, &src, &mut rgb);
                assert_eq!(rgb, oracle::convert_bgra_to_rgb(&src), "{n} pixels");

                let mut rgba = vec![0; 4 * n];
                convert_bgra_to_rgba(&kernels, &src, &mut rgba);
                assert_eq!(rgba, oracle::convert_bgra_to_rgba(&src), "{n} pixels");
            }
        }
    }
}

/// Runs a transform over the whole image in batches of `batch` rows, from
/// separate rows and in place, and compares every batch with libwebp.
fn check_transform(kernels: &Kernels, transform: &Transform, pixels: &[u32], batch: usize) {
    let width = transform.xsize;
    let in_width = pixels.len() / transform.ysize;
    let mut top = vec![0x1234_5678; width];
    let mut start = 0;
    while start < transform.ysize {
        let end = (start + batch).min(transform.ysize);
        let input = &pixels[start * in_width..end * in_width];
        for in_place in [false, true] {
            let mut expected = top.clone();
            expected.resize(width * (end - start + 1), 0);
            let mut actual = expected.clone();
            if in_place {
                actual[width..][..input.len()].copy_from_slice(input);
            }
            oracle::inverse_transform(
                &oracle::Transform {
                    kind: transform.kind as u32,
                    bits: transform.bits,
                    xsize: width,
                    ysize: transform.ysize,
                    data: &transform.data,
                },
                start,
                end,
                input,
                in_place,
                &mut expected,
            );
            let source = if in_place {
                Source::InPlace
            } else {
                Source::Rows(input)
            };
            inverse_transform(kernels, transform, start, end, source, &mut actual, width);
            assert_eq!(
                actual, expected,
                "{:?} bits {} width {width} rows {start}..{end} in place {in_place}",
                transform.kind, transform.bits
            );
            if in_place {
                top.copy_from_slice(&expected[..width]);
            }
        }
        start = end;
    }
}

#[test]
fn row_transforms_match_libwebp() {
    let mut rng = Rng(3);
    let kinds = [
        TransformType::Predictor,
        TransformType::CrossColor,
        TransformType::SubtractGreen,
    ];
    for kernels in tables() {
        for kind in kinds {
            for bits in [2, 3, 5] {
                for width in [1, 2, 4, 5, 9, 33, 70] {
                    let ysize = 21;
                    let tiles = sub_sample_size(width, bits) * sub_sample_size(ysize, bits);
                    let data = if kind == TransformType::SubtractGreen {
                        Vec::new()
                    } else {
                        rng.pixels(tiles, 0)
                    };
                    let transform = Transform {
                        kind,
                        bits,
                        xsize: width,
                        ysize,
                        data,
                    };
                    let pixels = rng.pixels(width * ysize, bits as usize % 3);
                    check_transform(&kernels, &transform, &pixels, 16);
                    check_transform(&kernels, &transform, &pixels, 5);
                }
            }
        }
    }
}

#[test]
fn color_indexing_matches_libwebp() {
    let mut rng = Rng(4);
    for bits in 0..=3 {
        for width in [1, 2, 7, 8, 9, 33, 70] {
            let ysize = 7;
            let transform = Transform {
                kind: TransformType::ColorIndexing,
                bits,
                xsize: width,
                ysize,
                data: rng.pixels(1 << (8 >> bits), 0),
            };
            let packed = rng.pixels(sub_sample_size(width, bits) * ysize, 0);
            check_transform(&Kernels::PORTABLE, &transform, &packed, 3);

            let bytes: Vec<u8> = packed.iter().map(|p| (p >> 8) as u8).collect();
            let mut alpha = vec![0; width * ysize];
            color_index_inverse_transform_alpha(&transform, ysize, &bytes, &mut alpha);
            let expected = oracle::color_index_inverse_transform_alpha(
                bits,
                width,
                ysize,
                &transform.data,
                &bytes,
            );
            assert_eq!(alpha, expected, "bits {bits} width {width}");
        }
    }
}
