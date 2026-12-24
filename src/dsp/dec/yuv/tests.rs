//! The YUV to RGB kernels against libwebp's, and the vector ones against the
//! portable ones.

#[cfg(not(target_family = "wasm"))]
use libwebp_oracle::lossy_dec as oracle;
#[cfg(target_family = "wasm")]
mod oracle;

use super::*;

/// The tables this CPU can run, the portable one first.
fn tables() -> Vec<(&'static str, YuvDsp)> {
    let all = cpu::features();
    let mut tables = vec![("portable", YuvDsp::for_features(CpuFeatures::default()))];
    if all.neon {
        tables.push(("neon", YuvDsp::for_features(all)));
    }
    if all.simd128 {
        tables.push(("simd128", YuvDsp::for_features(all)));
    }
    if all.sse2 {
        let sse2 = CpuFeatures {
            sse2: true,
            ..CpuFeatures::default()
        };
        tables.push(("sse2", YuvDsp::for_features(sse2)));
    }
    if all.sse41 {
        let sse41 = CpuFeatures {
            avx2: false,
            avx512: false,
            ..all
        };
        tables.push(("sse41", YuvDsp::for_features(sse41)));
    }
    if all.avx2 {
        let avx2 = CpuFeatures {
            avx512: false,
            ..all
        };
        tables.push(("avx2", YuvDsp::for_features(avx2)));
    }
    if all.avx512 {
        tables.push(("avx512", YuvDsp::for_features(all)));
    }
    tables
}

fn row(len: usize, seed: &mut u32) -> Vec<u8> {
    let extremes = seed.is_multiple_of(3);
    (0..len)
        .map(|_| {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = (*seed >> 24) as u8;
            if extremes { 255 * (v & 1) } else { v }
        })
        .collect()
}

/// Each format with the one to ask libwebp for. BGRA is compared with RGBA
/// after [`reorder`].
const FORMATS: [(PixelFormat, oracle::Layout); 3] = [
    (PixelFormat::Rgb, oracle::Layout::Rgb),
    (PixelFormat::Rgba, oracle::Layout::Rgba),
    (PixelFormat::Bgra, oracle::Layout::Rgba),
];

/// Turns libwebp's pixels into `format`: swaps red and blue for BGRA.
fn reorder(format: PixelFormat, mut pixels: Vec<u8>) -> Vec<u8> {
    if format == PixelFormat::Bgra {
        pixels.chunks_exact_mut(4).for_each(|p| p.swap(0, 2));
    }
    pixels
}

#[test]
fn rows_of_every_length_match_libwebp() {
    for (name, dsp) in tables() {
        let mut seed = 1;
        for len in (1..=140_usize).chain([255, 256, 257, 1023]) {
            let half = len.div_ceil(2);
            let (top_y, bottom_y) = (row(len, &mut seed), row(len, &mut seed));
            let (top_u, top_v) = (row(half, &mut seed), row(half, &mut seed));
            let (cur_u, cur_v) = (row(half, &mut seed), row(half, &mut seed));
            for (format, layout) in FORMATS {
                let case = format!("{name} {format:?}, {len} pixels");
                let size = len * format.bytes();
                let uv = ChromaRows {
                    top_u: &top_u,
                    top_v: &top_v,
                    cur_u: &cur_u,
                    cur_v: &cur_v,
                };

                let (mut top, mut bottom) = (vec![1; size], vec![1; size]);
                dsp.upsample_line_pair(
                    format,
                    RowPair {
                        y: &top_y,
                        dst: &mut top,
                    },
                    Some(RowPair {
                        y: &bottom_y,
                        dst: &mut bottom,
                    }),
                    uv,
                    len,
                );
                let expected = oracle::upsample_line_pair(
                    layout,
                    &top_y,
                    Some(&bottom_y),
                    &top_u,
                    &top_v,
                    &cur_u,
                    &cur_v,
                );
                assert_eq!(top, reorder(format, expected.0), "{case}, a pair");
                assert_eq!(bottom, reorder(format, expected.1), "{case}, a pair");

                let mut single = vec![1; size];
                dsp.upsample_line_pair(
                    format,
                    RowPair {
                        y: &top_y,
                        dst: &mut single,
                    },
                    None,
                    uv,
                    len,
                );
                let expected = oracle::upsample_line_pair(
                    layout, &top_y, None, &top_u, &top_v, &cur_u, &cur_v,
                );
                assert_eq!(single, reorder(format, expected.0), "{case}, one row");

                let mut sampled = vec![1; size];
                dsp.sample_row(format, &top_y, &top_u, &top_v, &mut sampled, len);
                let expected = oracle::sample_row(layout, &top_y, &top_u, &top_v);
                assert_eq!(sampled, reorder(format, expected), "{case}, sampled");
            }
        }
    }
}

/// Every luma with a grid of chroma, so that both ends of each clip are
/// reached.
#[test]
fn every_colour_converts_as_in_libwebp() {
    let y: Vec<u8> = (0..=255).collect();
    let grid = (0..=255u8).step_by(15);
    for (name, dsp) in tables() {
        for u in grid.clone() {
            for v in grid.clone() {
                let (us, vs) = ([u; 128], [v; 128]);
                let mut ours = [0; 256 * 3];
                dsp.sample_row(PixelFormat::Rgb, &y, &us, &vs, &mut ours, 256);
                let expected = oracle::sample_row(oracle::Layout::Rgb, &y, &us, &vs);
                assert_eq!(ours[..], expected[..], "{name} u {u} v {v}");

                let mut ours = [0; 256 * 3];
                let uv = ChromaRows {
                    top_u: &us,
                    top_v: &vs,
                    cur_u: &us,
                    cur_v: &vs,
                };
                let top = RowPair {
                    y: &y,
                    dst: &mut ours,
                };
                dsp.upsample_line_pair(PixelFormat::Rgb, top, None, uv, 256);
                assert_eq!(ours[..], expected[..], "{name} upsampled, u {u} v {v}");
            }
        }
    }
}

/// Values worked out by hand, so that this runs without libwebp.
#[test]
fn the_portable_kernels_give_known_colours() {
    let dsp = YuvDsp::for_features(CpuFeatures::default());
    let cases = [
        (16, 128, 128, [0, 0, 0]),
        (235, 128, 128, [255, 255, 255]),
        (16, 128, 255, [203, 0, 0]),
    ];
    for (y, u, v, [r, g, b]) in cases {
        for len in [1usize, 2, 5] {
            // Every slice is as short as it may be.
            let luma = vec![y; len];
            let (us, vs) = (vec![u; len.div_ceil(2)], vec![v; len.div_ceil(2)]);
            for (format, pixel) in [
                (PixelFormat::Rgb, vec![r, g, b]),
                (PixelFormat::Rgba, vec![r, g, b, 255]),
                (PixelFormat::Bgra, vec![b, g, r, 255]),
            ] {
                let expected = pixel.repeat(len);
                let mut rows = [vec![1; expected.len()], vec![1; expected.len()]];
                let [top, bottom] = &mut rows;
                let uv = ChromaRows {
                    top_u: &us,
                    top_v: &vs,
                    cur_u: &us,
                    cur_v: &vs,
                };
                dsp.upsample_line_pair(
                    format,
                    RowPair { y: &luma, dst: top },
                    Some(RowPair {
                        y: &luma,
                        dst: bottom,
                    }),
                    uv,
                    len,
                );
                assert_eq!(rows[0], expected, "{format:?}, {len} pixels, top");
                assert_eq!(rows[1], expected, "{format:?}, {len} pixels, bottom");
                let mut sampled = vec![1; expected.len()];
                dsp.sample_row(format, &luma, &us, &vs, &mut sampled, len);
                assert_eq!(sampled, expected, "{format:?}, {len} pixels, sampled");
            }
        }
    }
}
