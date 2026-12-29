//! Each kernel against libwebp's, and each vector kernel against the portable
//! one.

use std::slice;

#[cfg(not(target_family = "wasm"))]
use libwebp_oracle::{decode::Mode, lossless_dec as oracle};
#[cfg(target_family = "wasm")]
mod oracle;
#[cfg(target_family = "wasm")]
use oracle::Mode;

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

/// Widths that leave every possible tail after no block of 4, 8, 16, 32 and 64
/// pixels, after one and after two.
const LENGTHS: std::ops::Range<usize> = 1..192;

/// Every layout the decoder writes.
const LAYOUTS: [PixelLayout; 8] = [
    PixelLayout::straight(PixelFormat::Rgb),
    PixelLayout::straight(PixelFormat::Bgr),
    PixelLayout::straight(PixelFormat::Rgba),
    PixelLayout::straight(PixelFormat::Bgra),
    PixelLayout::straight(PixelFormat::Argb),
    PixelLayout::premultiplied(PixelFormat::Rgba),
    PixelLayout::premultiplied(PixelFormat::Bgra),
    PixelLayout::premultiplied(PixelFormat::Argb),
];

/// `VP8LConvertFromBGRA`.
fn converted_by_libwebp(layout: PixelLayout, pixels: &[u32]) -> Vec<u8> {
    let mode = match (layout.format, layout.premultiplied) {
        (PixelFormat::Rgb, _) => Mode::Rgb,
        (PixelFormat::Bgr, _) => Mode::Bgr,
        (PixelFormat::Rgba, false) => Mode::Rgba,
        (PixelFormat::Bgra, false) => Mode::Bgra,
        (PixelFormat::Argb, false) => Mode::Argb,
        (PixelFormat::Rgba, true) => Mode::RgbaPremultiplied,
        (PixelFormat::Bgra, true) => Mode::BgraPremultiplied,
        (PixelFormat::Argb, true) => Mode::ArgbPremultiplied,
    };
    oracle::convert_from_bgra(pixels, mode)
}

/// Every table this CPU can run, the portable one first.
fn tables() -> Vec<Kernels> {
    let f = cpu::features();
    let up_to = |sse2, sse41, avx2| {
        Kernels::select(CpuFeatures {
            sse2: f.sse2 && sse2,
            sse41: f.sse41 && sse41,
            avx2: f.avx2 && avx2,
            ..CpuFeatures::default()
        })
    };
    vec![
        Kernels::PORTABLE,
        up_to(true, false, false),
        up_to(true, true, false),
        up_to(true, true, true),
        Kernels::select(f),
    ]
}

#[test]
fn predictors_match_libwebp() {
    let mut rng = Rng(1);
    for kernels in tables() {
        for mode in 0..16 {
            for n in LENGTHS {
                // The last has rows so alike that the costs of the select
                // predictor are often equal.
                for (flavour, upper) in [(0, 0), (1, 1), (2, 1), (2, 2)] {
                    let residuals = rng.pixels(n, flavour);
                    let upper = rng.pixels(n + 2, upper);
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

/// What the vector versions of predictors 12 and 13 calculate for a byte, here
/// and in the encoder, is what the format defines.
#[test]
fn predictors_12_and_13_work_on_bytes() {
    let half = |a: u8, b: u8| ((i16::from(a) - i16::from(b)) >> 1) as i8;
    for l in 0..=255u8 {
        // For 13 this is the average of the left and the top.
        for tl in 0..=255u8 {
            let expected = i32::from(l) + (i32::from(l) - i32::from(tl)) / 2;
            let expected = expected.clamp(0, 255) as u8;
            let up = l.saturating_add(l.saturating_sub(tl) >> 1);
            assert_eq!(up.saturating_sub(tl.saturating_sub(l) >> 1), expected);
            let less = if tl > l {
                half(l, tl.wrapping_sub(1))
            } else {
                half(l, tl)
            };
            assert_eq!(l.saturating_add_signed(less), expected);

            for t in 0..=255u8 {
                let expected = i32::from(l) + i32::from(t) - i32::from(tl);
                let expected = expected.clamp(0, 255) as u8;
                let (above, below) = (t.saturating_sub(tl), tl.saturating_sub(t));
                let saturated = l.saturating_add(above).saturating_sub(below);
                let held = l.min(!above).max(below);
                let clamped = held.wrapping_add(t.wrapping_sub(tl));
                assert!(saturated == expected && clamped == expected);
            }
        }
    }
}

/// What the SSE2 predictors calculate for inverted bytes: an average that rounds
/// up is the inverse of the one that rounds down, and predictor 13 follows from
/// the averages.
#[test]
fn averages_work_on_inverted_bytes() {
    let average_up = |a: u8, b: u8| ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let down = ((u16::from(a) + u16::from(b)) >> 1) as u8;
            assert_eq!(!average_up(!a, !b), down);

            // Here `a` is the average of the left and the top, `b` the top-left.
            let expected = i32::from(a) + (i32::from(a) - i32::from(b)) / 2;
            let (avg, tl) = (!a, !b);
            let less = average_up(tl.saturating_sub(1).saturating_sub(avg), 0);
            let more = average_up(avg.saturating_sub(tl.saturating_add(1)), 0);
            let res = avg.saturating_add(more).saturating_sub(less);
            assert_eq!(!res, expected.clamp(0, 255) as u8);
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

                for layout in LAYOUTS {
                    let mut out = vec![0; layout.bytes() * n];
                    convert_bgra(&kernels, layout, &src, &mut out);
                    assert_eq!(out, converted_by_libwebp(layout, &src), "{n} {layout:?}");

                    if layout.bytes() == 4 {
                        let mut pixels = vec![0; n];
                        convert_bgra_pixels(&kernels, layout, &src, &mut pixels);
                        let bytes = pixels.iter().flat_map(|pixel| pixel.to_ne_bytes());
                        assert!(bytes.eq(out), "{n} {layout:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn bytes_are_pixels_if_they_are_aligned() {
    let mut pixels = [0u32; 4];
    // SAFETY: any four bytes are a `u32`, and the other way around.
    let bytes = unsafe { pixels.align_to_mut::<u8>().1 };
    assert_eq!(as_pixels(bytes).unwrap().len(), 4);
    assert_eq!(as_pixels(&mut bytes[4..12]).unwrap().len(), 2);
    for range in [1..13, 2..14, 0..15, 4..5] {
        assert!(as_pixels(&mut bytes[range]).is_none());
    }
    as_pixels(bytes).unwrap()[1] = u32::from_ne_bytes([1, 2, 3, 4]);
    assert_eq!(bytes[4..8], [1, 2, 3, 4]);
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

/// Tiles whose predictors are done in several rows at once, wide enough for that
/// and next to others that are not.
#[test]
fn predictors_in_blocks_match_libwebp() {
    let mut rng = Rng(5);
    // Without the top-right pixel.
    let modes = [0, 1, 2, 4, 6, 7, 8, 11, 12, 13];
    for kernels in tables() {
        for only in [Some(6), Some(7), Some(11), Some(12), Some(13), None] {
            for (bits, width) in [(4, 47), (5, 17), (5, 66), (6, 67), (6, 200), (7, 133)] {
                let ysize = 43;
                let tiles = sub_sample_size(width, bits) * sub_sample_size(ysize, bits);
                let data = (0..tiles)
                    .map(|_| only.unwrap_or_else(|| modes[rng.next() as usize % 10]) << 8)
                    .collect();
                let transform = Transform {
                    kind: TransformType::Predictor,
                    bits,
                    xsize: width,
                    ysize,
                    data,
                };
                for flavour in 0..3 {
                    let pixels = rng.pixels(width * ysize, flavour);
                    check_transform(&kernels, &transform, &pixels, 16);
                    check_transform(&kernels, &transform, &pixels, 13);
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
            AlphaUnpacker::new(&transform).unpack(ysize, &bytes, &mut alpha);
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

/// Straight from the packed indices to bytes in their final order.
#[test]
fn palettes_match_two_steps_of_libwebp() {
    fn check<const BYTES: usize>(transform: &Transform, packed: &[u32], layout: PixelLayout) {
        let (bits, width) = (transform.bits, transform.xsize);
        // After room for a row, which only the predictor transform needs.
        let mut pixels = vec![0; width * (1 + transform.ysize)];
        oracle::inverse_transform(
            &oracle::Transform {
                kind: transform.kind as u32,
                bits,
                xsize: width,
                ysize: transform.ysize,
                data: &transform.data,
            },
            0,
            transform.ysize,
            packed,
            false,
            &mut pixels,
        );
        let pixels = &pixels[width..];
        let palette = Palette::<BYTES>::new(slice::from_ref(transform), layout)
            .expect("it is the only transform");
        let bytes: Vec<u8> = packed.iter().map(|p| (p >> 8) as u8).collect();
        let mut out = vec![0; BYTES * pixels.len()];
        palette.unpack(&bytes, &mut out);
        assert_eq!(
            out,
            converted_by_libwebp(layout, pixels),
            "bits {bits} width {width} {layout:?}"
        );
    }
    let mut rng = Rng(5);
    for bits in 0..=3 {
        for width in [1, 2, 7, 8, 9, 33, 70] {
            let transform = Transform {
                kind: TransformType::ColorIndexing,
                bits,
                xsize: width,
                ysize: 7,
                data: rng.pixels(1 << (8 >> bits), 0),
            };
            let packed = rng.pixels(sub_sample_size(width, bits) * 7, 0);
            for layout in LAYOUTS {
                match layout.bytes() {
                    3 => check::<3>(&transform, &packed, layout),
                    _ => check::<4>(&transform, &packed, layout),
                }
            }
        }
    }
}

/// Indices that no colour was given for are transparent black.
#[test]
fn a_palette_has_the_converted_colours() {
    fn check<const BYTES: usize>(transform: &Transform, layout: PixelLayout) {
        let colors = &transform.data;
        let mut expected = vec![0; BYTES * 256];
        convert_bgra(&Kernels::PORTABLE, layout, colors, &mut expected);
        let palette = Palette::<BYTES>::new(slice::from_ref(transform), layout)
            .expect("it is the only transform");
        let indices: Vec<u8> = (0..=255).collect();
        let mut out = vec![1; BYTES * 256];
        palette.unpack(&indices, &mut out);
        assert_eq!(out, expected, "{} colours, {layout:?}", colors.len());
        for index in indices {
            let color = colors.get(usize::from(index)).copied().unwrap_or(0);
            assert_eq!(palette.is_opaque(&[index]), color >> 24 == 0xff);
        }
    }
    let mut rng = Rng(7);
    for num_colors in [256, 255, 17, 1] {
        let transform = Transform {
            kind: TransformType::ColorIndexing,
            bits: 0,
            xsize: 256,
            ysize: 1,
            data: rng.pixels(num_colors, 0),
        };
        for layout in LAYOUTS {
            match layout.bytes() {
                3 => check::<3>(&transform, layout),
                _ => check::<4>(&transform, layout),
            }
        }
    }
}

/// With any number of colours, the others being 0.
#[test]
fn colours_are_looked_up_as_by_the_portable_kernel() {
    let mut rng = Rng(6);
    // Miri is slow, and has only the portable kernels, four pixels at a time.
    let longest = if cfg!(miri) { 14 } else { 70 };
    for num_colors in [1, 16, 32, 33, 64, 65, 128, 129, 256] {
        let colors = rng.pixels(num_colors, 0);
        let color = |index: usize| colors.get(index).copied().unwrap_or(0).to_le_bytes();
        let table = Colors::new(color);
        let without_alpha = Colors::new(|index| {
            let [r, g, b, _] = color(index);
            [r, g, b, 0]
        });
        for n in 1..longest {
            let src: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
            let rgba: Vec<[u8; 4]> = src.iter().map(|&i| color(i.into())).collect();
            let rgb = rgba.iter().flat_map(|color| color[..3].to_vec());
            let expected: Vec<u8> = rgb.collect();
            for kernels in tables() {
                let mut rgb = vec![0; 3 * n];
                without_alpha.look_up::<3>(&kernels, &src, &mut rgb);
                assert_eq!(rgb, expected, "{num_colors} colours, {n} pixels");
                let mut out = vec![0; 4 * n];
                table.look_up::<4>(&kernels, &src, &mut out);
                assert_eq!(out, rgba.as_flattened(), "{num_colors} colours, {n} pixels");
            }
        }
    }
}

/// The portable kernels take pointers. This runs them without libwebp, on
/// buffers of the exact size, against values worked out by hand.
#[test]
fn the_portable_kernels_give_known_pixels() {
    const PIXEL: u32 = 0x1020_3040;
    let kernels = &Kernels::PORTABLE;
    // Adds nothing to what is predicted from equal neighbours.
    for mode in 0..16 {
        let expected = if matches!(mode, 0 | 14 | 15) {
            portable::ARGB_BLACK
        } else {
            PIXEL
        };
        let (n, upper) = (5, [PIXEL; 7]);
        let mut out = [0; 6];
        out[0] = PIXEL;
        let at = out.as_mut_ptr();
        // SAFETY: `upper` has a pixel on each side of the `n`, `out` has one
        // before them, and `input` is the same range as `out`.
        unsafe {
            (kernels.predictors_add[mode])(at.add(1), upper.as_ptr().add(1), n, at.add(1));
        }
        assert_eq!(out[1..], [expected; 5], "mode {mode}");
    }

    let check = |transform: &Transform, packed: &[u32], expected: &[u32]| {
        let width = transform.xsize;
        let in_width = packed.len() / transform.ysize;
        let mut top = vec![0; width];
        for start in (0..transform.ysize).step_by(2) {
            let end = (start + 2).min(transform.ysize);
            let input = &packed[start * in_width..end * in_width];
            let mut rows = [top.clone(), top];
            for (in_place, buffer) in [false, true].into_iter().zip(&mut rows) {
                buffer.resize((end - start + 1) * width, 0);
                let source = if in_place {
                    buffer[width..][..input.len()].copy_from_slice(input);
                    Source::InPlace
                } else {
                    Source::Rows(input)
                };
                inverse_transform(kernels, transform, start, end, source, buffer, width);
                assert_eq!(
                    buffer[width..],
                    expected[start * width..end * width],
                    "{:?} rows {start}..{end} in place {in_place}",
                    transform.kind
                );
            }
            let [_, mut buffer] = rows;
            buffer.truncate(width);
            top = buffer;
        }
    };
    let transform = |kind, bits, xsize, data| Transform {
        kind,
        bits,
        xsize,
        ysize: 3,
        data,
    };

    let green = transform(TransformType::SubtractGreen, 0, 5, Vec::new());
    check(&green, &[PIXEL; 15], &[0x1050_3070; 15]);
    // 32 in 3.5-bit fixed point adds the whole of green to red.
    let color = transform(TransformType::CrossColor, 2, 5, vec![32; 2]);
    check(&color, &[PIXEL; 15], &[0x1050_3040; 15]);
    // A first pixel, and nothing to add to the prediction of the others.
    let mut residuals = [0; 15];
    residuals[0] = 0x0001_0203;
    for mode in 1..14 {
        let predictor = transform(TransformType::Predictor, 2, 5, vec![mode << 8; 2]);
        check(&predictor, &residuals, &[0xff01_0203; 15]);
    }

    // Ten one-bit indices in a row, the first in the lowest bit.
    let colors = vec![0x0102_0304, 0x0506_0708];
    let indexing = transform(TransformType::ColorIndexing, 3, 10, colors.clone());
    let bytes = [0b1011_0001, 0b01, 0b0000_1111, 0b10, 0b1000_0000, 0b11];
    let packed = bytes.map(|byte: u32| byte << 8);
    let expected: Vec<u32> = bytes
        .chunks(2)
        .flat_map(|row| (0..10).map(|x| colors[(row[x / 8] >> (x % 8) & 1) as usize]))
        .collect();
    check(&indexing, &packed, &expected);
    let mut alpha = [0; 30];
    AlphaUnpacker::new(&indexing).unpack(3, &bytes.map(|byte| byte as u8), &mut alpha);
    let expected: Vec<u8> = expected.iter().map(|color| (color >> 8) as u8).collect();
    assert_eq!(alpha[..], expected);

    for (layout, expected) in LAYOUTS.iter().zip([
        &[0x20, 0x30, 0x40][..],
        &[0x40, 0x30, 0x20],
        &[0x20, 0x30, 0x40, 0x10],
        &[0x40, 0x30, 0x20, 0x10],
        &[0x10, 0x20, 0x30, 0x40],
        &[0x02, 0x03, 0x04, 0x10],
        &[0x04, 0x03, 0x02, 0x10],
        &[0x10, 0x02, 0x03, 0x04],
    ]) {
        let mut out = vec![0; 3 * expected.len()];
        convert_bgra(kernels, *layout, &[PIXEL; 3], &mut out);
        assert_eq!(out, expected.repeat(3), "{layout:?}");
    }

    // The same to bytes that are used as pixels.
    let mut pixels = [0u32; 4];
    // SAFETY: any four bytes are a `u32`, and the other way around.
    let bytes = unsafe { pixels.align_to_mut::<u8>().1 };
    assert!(as_pixels(&mut bytes[1..13]).is_none());
    let out = as_pixels(&mut bytes[4..]).unwrap();
    convert_bgra_pixels(kernels, PixelLayout::RGBA, &[PIXEL; 5], out);
    assert_eq!(bytes[..4], [0; 4]);
    assert_eq!(bytes[4..], [0x20, 0x30, 0x40, 0x10].repeat(3));
}
