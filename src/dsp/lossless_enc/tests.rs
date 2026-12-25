//! The kernels against libwebp's own.

#[cfg(not(target_family = "wasm"))]
use libwebp_oracle::lossless_enc as oracle;

use super::*;

/// A fixed-seed generator (xorshift).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }

    /// Pixels: noise, few distinct values, or extremes.
    fn pixels(&mut self, len: usize) -> Vec<u32> {
        let kind = self.below(4);
        (0..len)
            .map(|_| {
                let value = self.next();
                match kind {
                    0 => value,
                    1 => value & 0x0303_0303,
                    2 => [0, u32::MAX, 0xFF00_0000, 0x7F80_807F][value as usize % 4],
                    _ => 0xFF80_7F81 ^ (value & 0x0707_0707),
                }
            })
            .collect()
    }

    /// A histogram: sparse, small or large counts, and runs of equal ones.
    fn histogram(&mut self, len: usize) -> Vec<u32> {
        let limit = [2, 5, 300, 70_000][self.below(4) as usize];
        let zeros = self.below(4);
        let mut histogram = Vec::with_capacity(len);
        while histogram.len() < len {
            let value = if self.below(4) < zeros {
                0
            } else {
                self.below(limit)
            };
            let run = 1 + self.below(12) as usize;
            for _ in 0..run.min(len - histogram.len()) {
                histogram.push(value);
            }
        }
        histogram
    }
}

/// The kernels to test: the portable ones and those selected for each
/// instruction set this CPU has.
fn tables() -> Vec<LosslessEncDsp> {
    let all = cpu::features();
    let sse2 = CpuFeatures {
        sse2: all.sse2,
        ..CpuFeatures::default()
    };
    let sse41 = CpuFeatures {
        sse41: all.sse41,
        ..sse2
    };
    let popcnt = CpuFeatures {
        popcnt: all.popcnt,
        ..sse41
    };
    let avx2 = CpuFeatures {
        avx2: all.avx2,
        ..popcnt
    };
    let avx512 = CpuFeatures {
        avx512: all.avx512,
        ..avx2
    };
    let mut sets = vec![
        CpuFeatures::default(),
        sse2,
        sse41,
        popcnt,
        avx2,
        avx512,
        all,
    ];
    sets.dedup();
    sets.into_iter().map(LosslessEncDsp::select).collect()
}

#[cfg(not(target_family = "wasm"))]
fn same_entropy(ours: (BitEntropy, Streaks), theirs: (oracle::BitEntropy, oracle::Streaks)) {
    assert_eq!(entropy_fields(ours.0), theirs.0);
    assert_eq!(
        (ours.1.counts, ours.1.streaks),
        (theirs.1.counts, theirs.1.streaks)
    );
}

#[cfg(not(target_family = "wasm"))]
fn entropy_fields(ours: BitEntropy) -> oracle::BitEntropy {
    oracle::BitEntropy {
        entropy: ours.entropy,
        sum: ours.sum,
        nonzeros: ours.nonzeros,
        max_val: ours.max_val,
        nonzero_code: ours.nonzero_code,
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn logarithms_match_libwebp() {
    let mut rng = Rng(0x1234_5678);
    let small = 0..70_000;
    let large = (0..40_000).map(|_| 65_536 + rng.below(1 << 28));
    for v in small.chain(large) {
        assert_eq!(fast_log2(v), oracle::fast_log2(v), "log2({v})");
        assert_eq!(fast_slog2(v), oracle::fast_slog2(v), "slog2({v})");
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn prefix_codes_match_libwebp() {
    for distance in 0..512 {
        let (code, extra_bits, value) = oracle::prefix_encode_entry(distance);
        assert_eq!(
            prefix_encode(distance as u32),
            (code as u32, extra_bits as u32, u32::from(value))
        );
    }
    // Past the table, the code's base plus the extra bits is the distance.
    for distance in 512..5000 {
        let (code, extra_bits, value) = prefix_encode(distance);
        assert_eq!(extra_bits, (code - 2) >> 1);
        assert_eq!(((2 + (code & 1)) << extra_bits) + value + 1, distance);
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn entropies_match_libwebp() {
    let mut rng = Rng(0xABCD_EF01);
    for _ in 0..300 {
        let x: [u32; 256] = rng.histogram(256).try_into().unwrap();
        let y: [u32; 256] = rng.histogram(256).try_into().unwrap();
        for dsp in tables() {
            let slog2_y = y.map(fast_slog2);
            let sum_x = x.iter().fold(0u32, |sum, &x| sum.wrapping_add(x));
            let sum_xy = y.iter().fold(sum_x, |sum, &y| sum.wrapping_add(y));
            assert_eq!(
                fast_slog2(sum_x)
                    .wrapping_add(fast_slog2(sum_xy))
                    .wrapping_sub(slog2_y.iter().sum())
                    .wrapping_sub((dsp.added_slog2)(&x, &y, &slog2_y)),
                oracle::combined_shannon_entropy(&x, &y)
            );
            for len in [1, 2, 14, 19, 24, 40, 256] {
                let (x, y) = (&x[..len], &y[..len]);
                assert_eq!((dsp.shannon_entropy)(x), oracle::shannon_entropy(x));
                let mut entropy = BitEntropy::default();
                let mut streaks = Streaks::default();
                (dsp.get_entropy_unrefined)(x, &mut entropy, &mut streaks);
                same_entropy((entropy, streaks), oracle::get_entropy_unrefined(x));
                (dsp.get_combined_entropy_unrefined)(x, y, &mut entropy, &mut streaks);
                same_entropy(
                    (entropy, streaks),
                    oracle::get_combined_entropy_unrefined(x, y),
                );
                assert_eq!(
                    entropy_fields(bits_entropy_unrefined(x)),
                    oracle::bits_entropy_unrefined(x)
                );
            }
            for len in [24, 40] {
                assert_eq!((dsp.extra_cost)(&x[..len]), oracle::extra_cost(&x[..len]));
            }
        }
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn colour_transforms_match_libwebp() {
    let mut rng = Rng(0x0BAD_CAFE);
    for round in 0..200 {
        let len = round % 41;
        let pixels = rng.pixels(len);
        let [green_to_red, green_to_blue, red_to_blue, _] = rng.next().to_le_bytes();
        let m = Multipliers {
            green_to_red,
            green_to_blue,
            red_to_blue,
        };
        let mut expected_green = pixels.clone();
        oracle::subtract_green(&mut expected_green);
        let mut expected_color = pixels.clone();
        oracle::transform_color(
            oracle::Multipliers {
                green_to_red,
                green_to_blue,
                red_to_blue,
            },
            &mut expected_color,
        );
        for dsp in tables() {
            let mut out = pixels.clone();
            (dsp.subtract_green)(&mut out);
            assert_eq!(out, expected_green);
            let mut out = pixels.clone();
            (dsp.transform_color)(&m, &mut out);
            assert_eq!(out, expected_color);
        }

        let (width, height) = (1 + round % 35, 1 + round % 5);
        let stride = width + round % 3;
        // The last row ends with the tile, as it does at an image's edge.
        let pixels = rng.pixels((height - 1) * stride + width);
        let first = rng.below(160) as i32 - 80;
        let second = rng.below(160) as i32 - 80;
        let mut expected_blue = [0; 256];
        oracle::collect_color_blue(
            &pixels,
            stride,
            width,
            height,
            first,
            second,
            &mut expected_blue,
        );
        let mut expected_red = [0; 256];
        oracle::collect_color_red(&pixels, stride, width, height, first, &mut expected_red);
        for dsp in tables() {
            let mut histo = [0; 256];
            (dsp.collect_color_blue)(&pixels, stride, width, height, first, second, &mut histo);
            assert_eq!(histo, expected_blue);
            let mut histo = [0; 256];
            (dsp.collect_color_red)(&pixels, stride, width, height, first, &mut histo);
            assert_eq!(histo, expected_red);
        }
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn predictors_match_libwebp() {
    let mut rng = Rng(0x5EED_5EED);
    for round in 0..120 {
        let len = round % 40;
        let input = rng.pixels(len + 1);
        let upper = rng.pixels(len + 2);
        for mode in 0..16 {
            let expected = oracle::predictor_sub(mode, &input, &upper);
            for dsp in tables() {
                let mut out = vec![0; len];
                (dsp.predictors_sub[mode])(&input, &upper, &mut out);
                assert_eq!(out, expected, "mode {mode}, {len} pixels");
            }
            for x in 0..len {
                let pred = predict(mode, input[x], upper[x], upper[x + 1], upper[x + 2]);
                assert_eq!(sub_pixels(input[x + 1], pred), expected[x]);
                assert_eq!(add_pixels(expected[x], pred), input[x + 1]);
            }
        }
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn vector_helpers_match_libwebp() {
    let mut rng = Rng(0xF00D);
    for round in 0..300 {
        let len = round % 70;
        let a = rng.pixels(len);
        let mut b = a.clone();
        if len > 0 && round % 5 != 0 {
            b[rng.below(len as u32) as usize] ^= 1 << rng.below(32);
        }
        let expected = oracle::vector_mismatch(&a, &b);
        assert_eq!(vector_mismatch(&a, &b), expected);
        let b = rng.pixels(len);
        let sum: Vec<u32> = a.iter().zip(&b).map(|(&a, &b)| a.wrapping_add(b)).collect();
        for dsp in tables() {
            let mut c = a.clone();
            if expected < len {
                c[expected] ^= 1;
            }
            assert_eq!((dsp.vector_mismatch)(&a, &c), expected);
            let mut out = vec![0; len];
            (dsp.add_vector)(&a, &b, &mut out);
            assert_eq!(out, sum);
            let mut out = b.clone();
            (dsp.add_vector_eq)(&a, &mut out);
            assert_eq!(out, sum);
        }

        let xbits = rng.below(4);
        let depth = 8 >> xbits;
        let row: Vec<u8> = (0..len).map(|_| rng.below(1 << depth) as u8).collect();
        let expected = oracle::bundle_color_map(&row, xbits);
        for dsp in tables() {
            let mut out = vec![0; expected.len()];
            (dsp.bundle_color_map)(&row, xbits, &mut out);
            assert_eq!(out, expected);
        }
    }
}

/// Values worked out by hand, so that this runs without libwebp.
#[test]
fn the_portable_kernels_give_known_values() {
    let dsp = &portable::DSP;
    let mut pixels = [0x1050_3070; 5];
    (dsp.subtract_green)(&mut pixels);
    assert_eq!(pixels, [0x1020_3040; 5]);
    // 32 in 3.5-bit fixed point takes the whole of green from red.
    let m = Multipliers {
        green_to_red: 32,
        ..Multipliers::default()
    };
    let mut pixels = [0x1050_3040; 5];
    (dsp.transform_color)(&m, &mut pixels);
    assert_eq!(pixels, [0x1020_3040; 5]);
    // Three by two pixels, four to a row. The last row ends with the tile.
    let tile = [0x1020_3040; 7];
    let (mut blue, mut red) = ([0; 256], [0; 256]);
    (dsp.collect_color_blue)(&tile, 4, 3, 2, 0, 0, &mut blue);
    (dsp.collect_color_red)(&tile, 4, 3, 2, 0, &mut red);
    assert_eq!((blue[0x40], blue.iter().sum()), (6, 6));
    assert_eq!((red[0x20], red.iter().sum()), (6, 6));

    let mut rng = Rng(1);
    let (input, upper) = (rng.pixels(6), rng.pixels(7));
    for mode in 0..16 {
        let mut out = [0; 5];
        (dsp.predictors_sub[mode])(&input, &upper, &mut out);
        for (x, &residual) in out.iter().enumerate() {
            let pred = predict(mode, input[x], upper[x], upper[x + 1], upper[x + 2]);
            assert_eq!(add_pixels(residual, pred), input[x + 1], "mode {mode}");
        }
    }

    // Two symbols, four times each: one bit for each of the eight.
    let mut histogram = [0; 256];
    histogram[3] = 4;
    histogram[9] = 4;
    let bits = |n: u64| n << LOG_2_PRECISION_BITS;
    assert_eq!((dsp.shannon_entropy)(&histogram), bits(8));
    let mut entropy = (BitEntropy::default(), Streaks::default());
    (dsp.get_entropy_unrefined)(&histogram, &mut entropy.0, &mut entropy.1);
    assert_eq!(
        entropy.0,
        BitEntropy {
            entropy: bits(8),
            sum: 8,
            nonzeros: 2,
            max_val: 4,
            nonzero_code: 9,
        }
    );
    let mut combined = (BitEntropy::default(), Streaks::default());
    (dsp.get_combined_entropy_unrefined)(&histogram, &[0; 256], &mut combined.0, &mut combined.1);
    assert_eq!(combined, entropy);
    // Codes 4 and 5 have one extra bit, and each two after them one more.
    assert_eq!((dsp.extra_cost)(&[1; 24]), 2 * (1..=10).sum::<u32>());

    let (a, b) = ([1, 2, 3, 4, 5], [1, 2, 3, 9, 5]);
    assert_eq!((dsp.vector_mismatch)(&a, &b), 3);
    let mut sum = [0; 5];
    (dsp.add_vector)(&a, &b, &mut sum);
    assert_eq!(sum, [2, 4, 6, 13, 10]);
    (dsp.add_vector_eq)(&a, &mut sum);
    assert_eq!(sum, [3, 6, 9, 17, 15]);
    // One bit for each index, the first in the lowest.
    let mut packed = [0; 2];
    (dsp.bundle_color_map)(&[1, 0, 1, 1, 0, 0, 0, 1, 1], 3, &mut packed);
    assert_eq!(packed, [0xFF00_8D00, 0xFF00_0100]);
}

/// Counts at the limits of what fits in fewer bits, with or without a sign, in
/// runs of all lengths.
fn extreme_histogram(rng: &mut Rng, len: usize) -> Vec<u32> {
    const COUNTS: [u32; 12] = [
        0,
        0,
        1,
        0x7F,
        0x80,
        0x7FFF,
        0x8000,
        0xFFFF,
        0x1_0000,
        i32::MAX as u32,
        1 << 31,
        u32::MAX,
    ];
    let longest = [1, 5, 40][rng.below(3) as usize];
    let mut histogram = Vec::with_capacity(len);
    while histogram.len() < len {
        let run = 1 + rng.below(longest) as usize;
        let value = COUNTS[rng.below(12) as usize];
        histogram.extend(std::iter::repeat_n(value, run.min(len - histogram.len())));
    }
    histogram
}

/// The kernels of each instruction set against the plain code, for all lengths
/// of the last vector and counts that libwebp's own do not all handle.
#[test]
fn entropies_match_plain_code() {
    let mut rng = Rng(0x0123_4567_89AB);
    let tables = tables();
    let plain = &portable::DSP;
    let runs = |dsp: &LosslessEncDsp, x: &[u32], y: &[u32]| {
        let mut results = [(BitEntropy::default(), Streaks::default()); 2];
        let [single, combined] = &mut results;
        // Something to be replaced.
        single.0.sum = 7;
        combined.1.counts[1] = 7;
        (dsp.get_entropy_unrefined)(x, &mut single.0, &mut single.1);
        (dsp.get_combined_entropy_unrefined)(x, y, &mut combined.0, &mut combined.1);
        results
    };
    for len in (0..=200).chain([256, 280, 281, 282, 296, 1304, 2328]) {
        for round in 0..6 {
            let histogram = if round < 3 {
                extreme_histogram
            } else {
                Rng::histogram
            };
            let mut x = histogram(&mut rng, len);
            let mut y = histogram(&mut rng, len);
            match round {
                // One run in the sum only.
                0 => {
                    let sum = rng.next();
                    y = x.iter().map(|&x| sum.wrapping_sub(x)).collect();
                }
                // One count.
                3 if len > 0 => {
                    x.fill(0);
                    x[rng.below(len as u32) as usize] = 1 + rng.below(9);
                }
                _ => {}
            }
            let expected = runs(plain, &x, &y);
            let expected_shannon = (plain.shannon_entropy)(&x);
            for dsp in &tables {
                assert_eq!(runs(dsp, &x, &y), expected, "{len} counts");
                assert_eq!((dsp.shannon_entropy)(&x), expected_shannon);
            }
        }
    }
    for round in 0..200 {
        let x: [u32; 256] = extreme_histogram(&mut rng, 256).try_into().unwrap();
        let y: [u32; 256] = if round % 2 == 0 {
            extreme_histogram(&mut rng, 256).try_into().unwrap()
        } else {
            rng.histogram(256).try_into().unwrap()
        };
        let slog2_y = y.map(fast_slog2);
        for dsp in &tables {
            assert_eq!(
                (dsp.added_slog2)(&x, &y, &slog2_y),
                (plain.added_slog2)(&x, &y, &slog2_y)
            );
            for len in [24, 40] {
                assert_eq!((dsp.extra_cost)(&x[..len]), (plain.extra_cost)(&x[..len]));
            }
        }
    }
}

#[test]
fn pixel_kernels_match_plain_code() {
    let mut rng = Rng(0x7E57_AB1E);
    let tables = tables();
    let plain = &portable::DSP;
    // All lengths of the last vector after none, one and more whole ones.
    for len in 0..=140 {
        for round in 0..4 {
            let pixels = rng.pixels(len);
            let mut multiplier = || [0x80, 0x7F, 0xFF, rng.next() as u8][rng.below(4) as usize];
            let m = Multipliers {
                green_to_red: multiplier(),
                green_to_blue: multiplier(),
                red_to_blue: multiplier(),
            };
            let transformed = |dsp: &LosslessEncDsp| {
                let mut out = [pixels.clone(), pixels.clone()];
                (dsp.subtract_green)(&mut out[0]);
                (dsp.transform_color)(&m, &mut out[1]);
                out
            };
            let expected = transformed(plain);
            for dsp in &tables {
                assert_eq!(transformed(dsp), expected, "{len} pixels, {m:?}");
            }

            let input = rng.pixels(len + 1);
            let mut upper = rng.pixels(len + 2);
            if round == 0 {
                // Close to the row below, for ties and differences of one.
                for (upper, input) in upper.iter_mut().zip(&input) {
                    *upper = input ^ (*upper & 0x0101_0101);
                }
            }
            for mode in 0..16 {
                let upper = if (2..14).contains(&mode) {
                    &upper[..]
                } else {
                    &[]
                };
                let mut expected = vec![0; len];
                (plain.predictors_sub[mode])(&input, upper, &mut expected);
                for dsp in &tables {
                    let mut out = vec![0; len];
                    (dsp.predictors_sub[mode])(&input, upper, &mut out);
                    assert_eq!(out, expected, "mode {mode}, {len} pixels");
                }
            }
        }
    }
}

#[test]
fn colour_histograms_match_plain_code() {
    let mut rng = Rng(0xC0_10E5);
    let tables = tables();
    let plain = &portable::DSP;
    // Tiles on both sides of 256 and of 1024 pixels, where the way to count
    // changes.
    let sizes = (1..=70).flat_map(|width| [(width, 2), (width, 11), (width, 33)]);
    let sizes = sizes.chain([(16, 16), (15, 17), (32, 32), (31, 33), (256, 1), (512, 4)]);
    for (round, (width, height)) in sizes.enumerate() {
        let stride = width + round % 4;
        // The last row ends with the tile, as it does at an image's edge.
        let mut pixels = rng.pixels((height - 1) * stride + width);
        if round % 5 == 0 {
            let pixel = pixels[0];
            pixels.fill(pixel);
        }
        for _ in 0..3 {
            let mut multiplier =
                || [-128, 127, 0, rng.below(256) as i32 - 128][rng.below(4) as usize];
            let (first, second) = (multiplier(), multiplier());
            let histograms = |dsp: &LosslessEncDsp| {
                // Added to what is there.
                let (mut blue, mut red) = ([3; 256], [5; 256]);
                (dsp.collect_color_blue)(&pixels, stride, width, height, first, second, &mut blue);
                (dsp.collect_color_red)(&pixels, stride, width, height, first, &mut red);
                (blue, red)
            };
            let expected = histograms(plain);
            for dsp in &tables {
                assert!(
                    histograms(dsp) == expected,
                    "{width} by {height} pixels, multipliers {first} and {second}"
                );
            }
        }
    }
}

#[test]
fn vector_helpers_match_plain_code() {
    let mut rng = Rng(0xFACE_FEED);
    let tables = tables();
    for len in 0..=200 {
        let a = rng.pixels(len);
        let b = rng.pixels(len);
        let sum: Vec<u32> = a.iter().zip(&b).map(|(&a, &b)| a.wrapping_add(b)).collect();
        for dsp in &tables {
            let mut out = vec![0; len];
            (dsp.add_vector)(&a, &b, &mut out);
            assert_eq!(out, sum);
            let mut out = b.clone();
            (dsp.add_vector_eq)(&a, &mut out);
            assert_eq!(out, sum);
            // Each place for the first difference, with others after it.
            for expected in 0..=len {
                let mut c = a.clone();
                if expected < len {
                    c[expected] ^= 1 << rng.below(32);
                    let other = rng.below(len as u32) as usize;
                    if other > expected {
                        c[other] ^= 1;
                    }
                }
                assert_eq!((dsp.vector_mismatch)(&a, &c), expected);
                assert_eq!(vector_mismatch(&a, &c), expected);
            }
        }
        for xbits in 0..4 {
            let highest = ((1u32 << (8 >> xbits)) - 1) as u8;
            for mask in [highest, 0] {
                // Any indices, then the highest one everywhere.
                let row: Vec<u8> = (0..len)
                    .map(|_| (rng.next() as u8 | !mask) & highest)
                    .collect();
                let size = len.div_ceil(1 << xbits);
                let mut expected = vec![0; size];
                portable::bundle_color_map(&row, xbits, &mut expected);
                for dsp in &tables {
                    let mut out = vec![0; size];
                    (dsp.bundle_color_map)(&row, xbits, &mut out);
                    assert_eq!(out, expected, "{len} indices, xbits {xbits}");
                }
            }
        }
    }
}

#[test]
fn tag_searches_match_plain_code() {
    // The first and last differences for each number of bytes in common, and
    // those on both sides of the highest bit.
    const DIFFERENCES: [u32; 11] = [
        0,
        1,
        0xFF,
        0x100,
        0xFFFF,
        0x1_0000,
        0xFF_FFFF,
        0x100_0000,
        i32::MAX as u32,
        1 << 31,
        u32::MAX,
    ];
    let mut rng = Rng(0x7A65_0001);
    let tables = tables();
    for round in 0..3000 {
        let len = round % 90;
        let tag = rng.next();
        // Positions from the start on, or up to the largest there may be.
        let first = [0, (1 << 28) - 1000][round / 90 % 2];
        let mut position = first;
        let mut positions = Vec::new();
        let tags: Vec<u32> = (0..len)
            .map(|_| {
                position += 1 + rng.below(9);
                positions.push(position);
                if rng.below(4) == 0 {
                    return tag ^ DIFFERENCES[rng.below(11) as usize];
                }
                let same_bytes = rng.below(6).min(4);
                let change = 0x0101_0101 | rng.next();
                tag ^ change.checked_shr(8 * same_bytes).unwrap_or(0)
            })
            .collect();
        let min_position = match rng.below(16) {
            0 => 1 << 31,
            1 => u32::MAX,
            _ => first + rng.below(position - first + 2),
        };
        let same = tags.iter().take(64).enumerate();
        let same = same.fold(0, |bits, (i, &value)| bits | u64::from(value == tag) << i);
        assert_eq!(same_tags(&tags, tag), same);
        assert_eq!(portable::same_tags(&tags, tag), same);
        let expected = tags
            .iter()
            .zip(&positions)
            .filter(|&(_, &position)| position >= min_position)
            .map(|(value, position)| (((value ^ tag).leading_zeros() / 8) << 28) | position)
            .max()
            .unwrap_or(0);
        assert_eq!(closest_tag(&tags, &positions, tag, min_position), expected);
        for dsp in &tables {
            assert_eq!(
                (dsp.closest_tag)(&tags, &positions, tag, min_position),
                expected
            );
        }
        for limit in DIFFERENCES {
            let expected = tags.iter().rposition(|value| value ^ tag <= limit);
            assert_eq!(find_last_tag(&tags, tag, limit), expected);
            for dsp in &tables {
                assert_eq!((dsp.find_last_tag)(&tags, tag, limit), expected);
            }
            // The same with only the first ones close, for the search to go far.
            let end = len.min(1 + round % 7);
            let mut far = tags.clone();
            far[end..].fill(!tag);
            let expected = far.iter().rposition(|value| value ^ tag <= limit);
            assert_eq!(find_last_tag(&far, tag, limit), expected);
            for dsp in &tables {
                assert_eq!((dsp.find_last_tag)(&far, tag, limit), expected);
            }
        }
    }
}

#[test]
fn combined_streaks_match_plain_code() {
    let mut rng = Rng(0x7A65_0002);
    let tables = tables();
    for round in 0..3000 {
        let len = [0, 1, 3, 40, 63, 64, 65, 128, 256, 280, 1304][round % 11];
        let (x, y) = (rng.histogram(len), rng.histogram(len));
        let y = match round % 4 {
            0 => x.clone(),
            // Sums that are zero, one, or that have only the highest bit.
            1 => {
                let sums = extreme_histogram(&mut rng, len);
                (sums.iter().zip(&x))
                    .map(|(&sum, &x)| (sum & 0x8000_0001).wrapping_sub(x))
                    .collect()
            }
            _ => y,
        };
        let expected = portable::combined_streaks(&x, &y);
        assert_eq!(combined_streaks(&x, &y), expected, "{x:?} {y:?}");
        for dsp in &tables {
            assert_eq!((dsp.combined_streaks)(&x, &y), expected, "{x:?} {y:?}");
        }
    }
}

/// Values worked out by hand, so that this runs without libwebp.
#[test]
fn the_portable_searches_and_sums_give_known_values() {
    let dsp = &portable::DSP;
    let bits = |n: u64| n << LOG_2_PRECISION_BITS;
    let (mut x, mut y) = ([0; 256], [0; 256]);
    (x[3], x[9], y[3]) = (4, 4, 4);
    // 4 * log2(4) + 8 * log2(8) - 4 * log2(4), and twice 4 * log2(4).
    let sum = (dsp.added_slog2)(&x, &y, &y.map(fast_slog2));
    assert_eq!(sum, bits(24 + 16));
    let entropy = bits_entropy_unrefined(&x);
    assert_eq!((entropy.entropy, entropy.sum), (bits(8), 8));
    assert_eq!((entropy.nonzeros, entropy.nonzero_code), (2, 9));

    let tag = 0x1234_5678;
    let tags = [tag, tag ^ 1, tag ^ 0x100, !tag];
    let closest = |min| portable::closest_tag(&tags, &[1, 2, 3, 4], tag, min);
    let expected = [4 << 28 | 1, 3 << 28 | 2, 2 << 28 | 3, 4, 0];
    assert_eq!([1, 2, 3, 4, 5].map(closest), expected);
    assert_eq!(portable::same_tags(&tags, tag), 1);
    let mut tags = [tag; 64];
    tags[1] = tag ^ 1;
    assert_eq!(portable::same_tags(&tags, tag), !2);
    assert_eq!(portable::same_tags(&tags[1..2], tag), 0);
    assert_eq!(portable::same_tags(&[], tag), 0);

    // Values in the first ones, which are searched last, and in a whole block.
    let mut tags = [0; 20];
    tags[1] = tag;
    assert_eq!(portable::find_last_tag(&tags, tag, 0), Some(1));
    tags[10] = tag ^ 1;
    assert_eq!(portable::find_last_tag(&tags, tag, 0), Some(1));
    assert_eq!(portable::find_last_tag(&tags, tag, 1), Some(10));
    assert_eq!(portable::find_last_tag(&tags, 1, 0), None);

    // Five zeros, three ones and 62 twos, the last of them in another block.
    let x: [u32; 70] = std::array::from_fn(|i| u32::from(i >= 5) + u32::from(i >= 8));
    let expected = Streaks {
        counts: [1, 1],
        streaks: [[0, 5], [3, 62]],
    };
    assert_eq!(portable::combined_streaks(&x, &[0; 70]), expected);
    #[cfg(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    ))]
    {
        // What the vector kernels share, with plain comparisons.
        let streaks = run_counter::streaks_of_sums(&x, &[0; 70], 0, |x, y, last| {
            let (mut same, mut nonzero) = (0, 0);
            for (i, (x, y)) in x.iter().zip(y).enumerate() {
                let sum = x + y;
                same |= u64::from(sum == *last) << i;
                nonzero |= u64::from(sum != 0) << i;
                *last = sum;
            }
            (same, nonzero)
        });
        assert_eq!(streaks, expected);
    }
}
