//! The kernels against libwebp's own.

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
    let mut sets = vec![CpuFeatures::default(), sse2, sse41, all];
    sets.dedup();
    sets.into_iter().map(LosslessEncDsp::select).collect()
}

fn same_entropy(ours: (BitEntropy, Streaks), theirs: (oracle::BitEntropy, oracle::Streaks)) {
    assert_eq!(entropy_fields(ours.0), theirs.0);
    assert_eq!(
        (ours.1.counts, ours.1.streaks),
        (theirs.1.counts, theirs.1.streaks)
    );
}

fn entropy_fields(ours: BitEntropy) -> oracle::BitEntropy {
    oracle::BitEntropy {
        entropy: ours.entropy,
        sum: ours.sum,
        nonzeros: ours.nonzeros,
        max_val: ours.max_val,
        nonzero_code: ours.nonzero_code,
    }
}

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
