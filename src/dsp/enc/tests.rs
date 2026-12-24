//! The kernels against libwebp's own, and the vector kernels against the
//! portable ones.

use super::*;
use crate::dsp::dec::DecDsp;
use libwebp_oracle::lossy_enc as oracle;

/// A small generator with a fixed seed (xorshift).
pub(crate) struct Rng(u32);

impl Rng {
    pub(crate) fn new(seed: u32) -> Self {
        Rng(seed.wrapping_mul(0x9e37_79b9) | 1)
    }

    pub(crate) fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    pub(crate) fn below(&mut self, n: u32) -> u32 {
        (self.next() >> 8) % n
    }
}

const ROUNDS: u32 = 64;
const AREA: usize = 20 * BPS;

/// Two blocks: unrelated noise, noise around a common base, or extremes.
fn pair(rng: &mut Rng, round: u32) -> ([u8; AREA], [u8; AREA]) {
    let mut a = [0; AREA];
    let mut b = [0; AREA];
    let base = rng.below(256) as i32;
    for (a, b) in a.iter_mut().zip(&mut b) {
        match round % 4 {
            0 => {
                *a = rng.next() as u8;
                *b = (rng.next() >> 9) as u8;
            }
            1 => {
                let v = base + rng.below(24) as i32;
                *a = v.clamp(0, 255) as u8;
                *b = (v + rng.below(9) as i32 - 4).clamp(0, 255) as u8;
            }
            2 => {
                *a = if rng.below(2) == 0 { 0 } else { 255 };
                *b = if rng.below(2) == 0 { 0 } else { 255 };
            }
            _ => {
                *a = 255;
                *b = rng.below(2) as u8;
            }
        }
    }
    (a, b)
}

/// The tables to compare: the portable one, the one this CPU gets, and any that
/// the CPU could use but that a better one replaces: SSE2 before SSE4.1, and
/// NEON, with and without dot products, before SVE2.
fn tables() -> Vec<EncDsp> {
    #[allow(unused_mut)]
    let mut tables = vec![PORTABLE, *dsp()];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if features().sse2 {
            tables.push(sse2::TABLE);
        }
        if features().sse41 {
            tables.push(sse41::TABLE);
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if features().dotprod {
            tables.push(neon_dotprod::TABLE);
        }
        if features().dotprod || features().sve2 {
            tables.push(neon::TABLE);
        }
    }
    tables
}

#[test]
fn transforms_match_libwebp() {
    let mut rng = Rng::new(1);
    for round in 0..ROUNDS {
        let (src, reference) = pair(&mut rng, round);
        let mut coeffs = [0i16; 32];
        for c in &mut coeffs {
            // As large as 16-bit arithmetic allows.
            let range = [4096, 64, 8192][round as usize % 3];
            *c = (rng.below(range) as i32 - range as i32 / 2) as i16 / 2;
        }
        let mut dc_in = [0i16; 256];
        for c in &mut dc_in {
            *c = rng.below(4096) as i16 - 2048; // 12b signed
        }
        let y2: [i16; 16] = std::array::from_fn(|_| rng.below(8192) as i16 - 4096);
        for (t, table) in tables().into_iter().enumerate() {
            let mut out = [[0i16; 32]; 2];
            (table.ftransform)(&src, &reference, &mut out[0]);
            oracle::ftransform(&src, &reference, &mut out[1], false);
            assert_eq!(out[0], out[1], "ftransform {t} {round}");
            (table.ftransform2)(&src, &reference, &mut out[0]);
            oracle::ftransform(&src, &reference, &mut out[1], true);
            assert_eq!(out[0], out[1], "ftransform2 {t} {round}");

            for do_two in [false, true] {
                let mut dst = [[7u8; AREA]; 2];
                (table.itransform)(&reference, &coeffs, &mut dst[0], do_two);
                oracle::itransform(&reference, &coeffs, &mut dst[1], do_two);
                assert!(dst[0] == dst[1], "itransform {t} {round} {do_two}");
            }

            let mut wht = [[0i16; 16]; 2];
            (table.ftransform_wht)(&dc_in, &mut wht[0]);
            oracle::ftransform_wht(&dc_in, &mut wht[1]);
            assert_eq!(wht[0], wht[1], "ftransform_wht {t} {round}");
        }
        let mut dcs = [[3i16; 256]; 2];
        DecDsp::get().transform_wht(&y2, &mut dcs[0]);
        oracle::transform_wht(&y2, &mut dcs[1]);
        assert_eq!(dcs[0], dcs[1], "transform_wht {round}");
    }
}

/// What the forward transform adds before each of its divisions: to the first
/// pass' second and fourth sum, and to the second pass' first and third, second
/// and fourth.
const ROUNDING: [i32; 5] = [1812, 937, 7, 12000, 51000];

/// libwebp's `FTransform` of the differences in `diff`, with other constants.
fn forward_transform(diff: &[[i32; 4]; 4], rounding: [i32; 5]) -> [i16; 16] {
    let [first1, first3, dc, second1, second3] = rounding;
    let rows = diff.map(|[d0, d1, d2, d3]| {
        let (a0, a1, a2, a3) = (d0 + d3, d1 + d2, d1 - d2, d0 - d3);
        [
            (a0 + a1) * 8,
            (a2 * 2217 + a3 * 5352 + first1) >> 9,
            (a0 - a1) * 8,
            (a3 * 2217 - a2 * 5352 + first3) >> 9,
        ]
    });
    let mut out = [0; 16];
    for i in 0..4 {
        let [d0, d1, d2, d3] = rows.map(|row| row[i]);
        let (a0, a1, a2, a3) = (d0 + d3, d1 + d2, d1 - d2, d0 - d3);
        out[i] = ((a0 + a1 + dc) >> 4) as i16;
        out[4 + i] = (((a2 * 2217 + a3 * 5352 + second1) >> 16) + i32::from(a3 != 0)) as i16;
        out[8 + i] = ((a0 - a1 + dc) >> 4) as i16;
        out[12 + i] = ((a3 * 2217 - a2 * 5352 + second3) >> 16) as i16;
    }
    out
}

/// Random blocks hardly ever give a sum that a rounding constant which is off
/// by one would bring to another result, so this looks for blocks that do, for
/// each constant and in both directions.
#[test]
fn forward_transforms_round_like_libwebp() {
    let mut rng = Rng::new(10);
    for constant in 0..ROUNDING.len() {
        for change in [-1, 1] {
            let mut changed = ROUNDING;
            changed[constant] += change;
            let mut found = 0;
            for _ in 0..1 << 20 {
                let block: [[[u8; 2]; 4]; 4] = std::array::from_fn(|_| {
                    std::array::from_fn(|_| [rng.next() as u8, (rng.next() >> 9) as u8])
                });
                let diff = block.map(|row| row.map(|[s, r]| i32::from(s) - i32::from(r)));
                let expected = forward_transform(&diff, ROUNDING);
                if forward_transform(&diff, changed) == expected {
                    continue;
                }
                found += 1;

                // The block everywhere, so that every part of a register that
                // holds more than one has it.
                let of = |k: usize| -> [u8; AREA] {
                    std::array::from_fn(|i| block[i / BPS % 4][i % BPS % 4][k])
                };
                let (src, reference) = (of(0), of(1));
                let mut out = [0; 32];
                oracle::ftransform(&src, &reference, &mut out, true);
                assert_eq!(out.as_chunks::<16>().0, [expected; 2]);
                for (t, table) in tables().into_iter().enumerate() {
                    out = [0; 32];
                    (table.ftransform)(&src, &reference, &mut out[..16]);
                    assert_eq!(out[..16], expected, "ftransform {t} {constant} {change}");
                    (table.ftransform2)(&src, &reference, &mut out);
                    let blocks = out.as_chunks::<16>().0;
                    assert_eq!(blocks, [expected; 2], "ftransform2 {t} {constant} {change}");
                    let mut modes = [[0; 16]; NUM_BMODES];
                    (table.transform_modes)(&src, &reference, &mut modes);
                    let all = [expected; NUM_BMODES];
                    assert_eq!(modes, all, "transform_modes {t} {constant} {change}");
                }
                if found == 4 {
                    break;
                }
            }
            assert_eq!(found, 4, "no block tells {constant} from {change} more");
        }
    }
}

#[test]
fn predictions_match_libwebp() {
    let mut rng = Rng::new(2);
    for round in 0..ROUNDS {
        let (a, b) = pair(&mut rng, round);
        let left: &[u8; 32] = a[..32].try_into().unwrap();
        let top: &[u8; 32] = b[..32].try_into().unwrap();
        let edge: &[u8; 16] = a[40..56].try_into().unwrap();
        for (t, table) in tables().into_iter().enumerate() {
            let mut dst = [[0u8; PRED_SIZE_ENC]; 2];
            (table.pred_luma4)(&mut dst[0], edge);
            oracle::pred_luma4(&mut dst[1], edge);
            assert!(dst[0] == dst[1], "pred_luma4 {t} {round}");
            for (left, top) in [
                (None, None),
                (Some(left), None),
                (None, Some(top)),
                (Some(left), Some(top)),
            ] {
                let edges = (left.map(|l| &l[..]), top.map(|t| &t[..]));
                (table.pred_luma16)(&mut dst[0], edges.0, edges.1);
                oracle::pred_luma16(&mut dst[1], left, top);
                assert!(dst[0] == dst[1], "pred_luma16 {t} {round}");
                (table.pred_chroma8)(&mut dst[0], edges.0, edges.1);
                oracle::pred_chroma8(&mut dst[1], left, top);
                assert!(dst[0] == dst[1], "pred_chroma8 {t} {round}");
            }
        }
    }
}

#[test]
fn metrics_match_libwebp() {
    // The weights that the encoder uses, and larger ones.
    let weights: [[u16; 16]; 2] = [
        [38, 32, 20, 9, 32, 28, 17, 7, 20, 17, 10, 4, 9, 7, 4, 2],
        [30, 27, 19, 11, 27, 24, 17, 10, 19, 17, 12, 8, 11, 10, 8, 6],
    ];
    let mut rng = Rng::new(3);
    for round in 0..ROUNDS {
        let (a, b) = pair(&mut rng, round);
        for (t, table) in tables().into_iter().enumerate() {
            for (f, w, h) in [
                (table.sse16x16, 16, 16),
                (table.sse16x8, 16, 8),
                (table.sse8x8, 8, 8),
                (table.sse4x4, 4, 4),
            ] {
                assert_eq!(f(&a, &b), oracle::sse(&a, &b, w, h), "{w}x{h} {t} {round}");
            }
            for w in &weights {
                assert_eq!(
                    (table.tdisto4x4)(&a, &b, w),
                    oracle::tdisto(&a, &b, w, false),
                    "tdisto4x4 {t} {round}"
                );
                assert_eq!(
                    (table.tdisto16x16)(&a, &b, w),
                    oracle::tdisto(&a, &b, w, true),
                    "tdisto16x16 {t} {round}"
                );
            }
            let mut dc = [0; 4];
            (table.mean16x4)(&a, &mut dc);
            assert_eq!(dc, oracle::mean16x4(&a), "mean16x4 {t} {round}");
            for (start, end) in [(0, 16), (16, 24), (3, 9), (5, 5)] {
                let h = (table.collect_histogram)(&a, &b, start, end);
                assert_eq!(
                    (h.max_value, h.last_non_zero),
                    oracle::collect_histogram(&a, &b, start, end),
                    "collect_histogram {t} {round}"
                );
            }
            assert_eq!(
                (table.accumulate_sse)(&a[..round as usize * 7], &b[..round as usize * 7]),
                oracle::accumulate_sse(&a[..round as usize * 7], &b[..round as usize * 7]),
                "accumulate_sse {t} {round}"
            );
            let ssim = (table.ssim_get)(&a, BPS, &b, BPS);
            let expected = oracle::ssim_get(&a, BPS, &b, BPS);
            assert_eq!(ssim.to_bits(), expected.to_bits(), "ssim_get {t} {round}");
        }
        let (w, h) = (1 + round as usize % 11, 1 + round as usize % 7);
        for yo in 0..h {
            for xo in 0..w {
                assert_eq!(
                    ssim::ssim_get_clipped(&a, w, &b, w, xo, yo, w, h).to_bits(),
                    oracle::ssim_get_clipped(&a, &b, xo, yo, w, h).to_bits(),
                    "ssim_get_clipped {w}x{h} at {xo},{yo}"
                );
            }
        }
    }
}

fn matrix(rng: &mut Rng) -> (Vp8Matrix, oracle::Matrix) {
    let mut m = Vp8Matrix::default();
    let (q0, q1) = (4 + rng.below(153), 4 + rng.below(436));
    let bias = [96, 110, 115][rng.below(3) as usize];
    for i in 0..16 {
        let q = if i == 0 { q0 } else { q1 };
        m.q[i] = q as u16;
        m.iq[i] = ((1 << QFIX) / q) as u16;
        m.bias[i] = bias << (QFIX - 8);
        m.zthresh[i] = ((1 << QFIX) - 1 - m.bias[i]) / u32::from(m.iq[i]);
        m.sharpen[i] = ((rng.below(91) * q) >> 11) as u16;
    }
    let o = oracle::Matrix {
        q: m.q,
        iq: m.iq,
        bias: m.bias,
        zthresh: m.zthresh,
        sharpen: m.sharpen,
    };
    (m, o)
}

#[test]
fn quantisation_matches_libwebp() {
    let mut rng = Rng::new(4);
    for round in 0..4 * ROUNDS {
        let (m, o) = matrix(&mut rng);
        let range = [16, 256, 4096, 24000][round as usize % 4];
        let input: [i16; 32] =
            std::array::from_fn(|_| (rng.below(range) as i32 - range as i32 / 2) as i16);
        let first: [i16; 16] = input[..16].try_into().unwrap();
        // The second-order luma block is never sharpened.
        let (mut m_wht, mut o_wht) = (m, o);
        m_wht.sharpen = [0; 16];
        o_wht.sharpen = [0; 16];
        for (t, table) in tables().into_iter().enumerate() {
            let mut a = (input, [0i16; 32]);
            let mut b = (input, [0i16; 32]);
            let counts = (table.quantize2_blocks)(&mut a.0, &mut a.1, &m);
            let nz = u32::from(counts[0] != 0) | u32::from(counts[1] != 0) << 1;
            assert_eq!(nz, oracle::quantize2_blocks(&mut b.0, &mut b.1, &o));
            for (count, levels) in counts.into_iter().zip(b.1.as_chunks::<16>().0) {
                let expected = levels.iter().filter(|&&level| level != 0).count();
                assert_eq!(usize::from(count), expected, "count {t} {round}");
            }
            assert_eq!(a, b, "quantize2_blocks {t} {round}");
            for (f, wht, m, o) in [
                (table.quantize_block, false, &m, &o),
                (table.quantize_block_wht, true, &m_wht, &o_wht),
            ] {
                let mut a = (first, [0i16; 16]);
                let mut b = (first, [0i16; 16]);
                let nz = f(&mut a.0, &mut a.1, m);
                assert_eq!(nz, oracle::quantize_block(&mut b.0, &mut b.1, o, wht));
                assert_eq!(a, b, "quantize_block {t} {round} {wht}");
            }
        }
    }
}

/// libwebp's `TrellisQuantizeBlock`, which it does not export, step by step.
/// The coefficient before the first one becomes zero.
#[allow(
    clippy::needless_range_loop,
    reason = "the index is used for several arrays in step"
)]
fn reference_trellis(
    input: &mut [i16; 16],
    out: &mut [i16; 16],
    params: &Trellis,
    probas: &ProbaArray,
) {
    const WEIGHTS: [i64; 16] = [30, 27, 19, 11, 27, 24, 17, 10, 19, 17, 12, 8, 11, 10, 8, 6];
    const DEAD: i64 = i64::MAX / 4;
    let Trellis {
        first, ctx0, mtx, ..
    } = *params;
    let costs = params.level_costs;
    let lambda = i64::from(params.lambda);
    let band = |n: usize| usize::from(ENC_BANDS[n]);
    let rate = |bit, n: usize, ctx: usize| {
        lambda * i64::from(cost::bit_cost(bit, probas[band(n)][ctx][0]))
    };

    let original = std::mem::take(input);
    *out = [0; 16];
    let thresh = i32::from(mtx.q[1]) * i32::from(mtx.q[1]) / 4;
    let interesting = |n: &usize| i32::from(original[usize::from(ZIGZAG[*n])]).pow(2) > thresh;
    let last = (first..16)
        .rev()
        .find(interesting)
        .map_or(first, |n| (n + 1).min(15));

    let mut best = (rate(false, first, ctx0), None);
    let source = if ctx0 == 0 { rate(true, first, 0) } else { 0 };
    // By position and node: the score, the level and the best previous node.
    let mut nodes = [[(DEAD, 0, 0); 2]; 16];
    let mut previous = [(source, ctx0); 2];
    for n in first..=last {
        let j = usize::from(ZIGZAG[n]);
        let coeff = i64::from(original[j].unsigned_abs()) + i64::from(mtx.sharpen[j]);
        let div = |bias| quantdiv(coeff as u32, mtx.iq[j].into(), bias).min(MAX_LEVEL);
        let (level0, thresh_level) = (div(0), div(1 << (QFIX - 1)));
        for m in 0..2 {
            let level = level0 + m as i32;
            if level > thresh_level {
                continue;
            }
            let error = coeff - i64::from(level) * i64::from(mtx.q[j]);
            let distortion = 256 * WEIGHTS[j] * (error * error - coeff * coeff);
            let level = level as usize;
            let score = |p: usize| {
                let (score, ctx) = previous[p];
                let cost = cost::level_cost(&costs[band(n)][ctx], level);
                score + lambda * i64::from(cost)
            };
            let p = usize::from(score(1) < score(0));
            let score = score(p) + distortion;
            nodes[n][m] = (score, level, p);
            let end = if n < 15 {
                rate(false, n + 1, level.min(2))
            } else {
                0
            };
            if level != 0 && score + end < best.0 {
                best = (score + end, Some((n, m)));
            }
        }
        previous = nodes[n].map(|(score, level, _)| (score, level.min(2)));
    }

    let Some((last, mut m)) = best.1 else {
        return;
    };
    for n in (first..=last).rev() {
        let j = usize::from(ZIGZAG[n]);
        let (_, level, p) = nodes[n][m];
        let level = level as i16;
        out[n] = if original[j] < 0 { -level } else { level };
        input[j] = (i32::from(out[n]) * i32::from(mtx.q[j])) as i16;
        m = p;
    }
}

#[test]
fn trellis_quantisation_matches_the_reference() {
    let mut rng = Rng::new(9);
    let mut coded = 0;
    for round in 0..32 * ROUNDS {
        let (mut m, _) = matrix(&mut rng);
        // Now and then the smallest quantiser and the largest coefficients, whose
        // levels are cut off.
        let largest = round % 16 == 15;
        if largest {
            m.q = [4; 16];
            m.iq = [((1u32 << QFIX) / 4) as u16; 16];
            m.sharpen = [0; 16];
        }
        // From few levels, most of them small, to levels of any size.
        let range = [2, 4, 12, 4 * 2048 / u32::from(m.q[1])][round as usize % 4];
        let range = (u32::from(m.q[1]) * range.max(1)).min(16384);
        let density = 1 + rng.below(8);
        let input: [i16; 16] = std::array::from_fn(|_| {
            let value = rng.below(range) as i32 - range as i32 / 2;
            if largest {
                (8192 - rng.below(16) as i16) * value.signum() as i16
            } else if rng.below(8) < density {
                value as i16
            } else {
                0
            }
        });

        let probas: ProbaArray = std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| 1 + rng.below(255) as u8))
        });
        // Few different costs in some rounds, so that there are equal scores.
        let max_cost = [4, 3000][round as usize / 4 % 2];
        let level_costs: Box<CostArray> = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| rng.below(max_cost) as u16))
        }));
        let q = u32::from(m.q[1]);
        for first in 0..2 {
            let costs = TrellisCosts::new(first, &probas, &level_costs);
            for ctx0 in 0..3 {
                let params = Trellis {
                    first,
                    ctx0,
                    level_costs: &level_costs,
                    costs: &costs,
                    mtx: &m,
                    lambda: 1 + rng.below(q * q) as i32,
                };
                let mut expected = (input, [7; 16]);
                reference_trellis(&mut expected.0, &mut expected.1, &params, &probas);
                let count = expected.1.iter().filter(|&&level| level != 0).count();
                coded += u32::from(count != 0);
                for (t, table) in tables().into_iter().enumerate() {
                    let mut actual = (input, [7; 16]);
                    let nonzero =
                        (table.trellis_quantize_block)(&mut actual.0, &mut actual.1, &params);
                    assert_eq!(actual, expected, "{t} {round} {first} {ctx0}");
                    assert_eq!(nonzero as usize, count, "{t} {round} {first} {ctx0}");
                }
            }
        }
    }
    assert!(coded > 32 * ROUNDS);
}

/// The kernels that try all predictions of a 4x4 block give what libwebp's
/// kernels for one block give for each of them.
#[test]
fn trials_of_4x4_predictions_match_libwebp() {
    const OFFSETS: [usize; NUM_BMODES] = [
        I4DC4, I4TM4, I4VE4, I4HE4, I4RD4, I4VR4, I4LD4, I4VL4, I4HD4, I4HU4,
    ];
    let weights = [38, 32, 20, 9, 32, 28, 17, 7, 20, 17, 10, 4, 9, 7, 4, 2];
    let mut rng = Rng::new(8);
    for round in 0..4 * ROUNDS {
        let (src, preds) = pair(&mut rng, round);
        let (m, o) = matrix(&mut rng);
        let weights = (round % 3 != 0).then_some(&weights);
        for (t, table) in tables().into_iter().enumerate() {
            let mut coeffs = [[7; 16]; NUM_BMODES];
            (table.transform_modes)(&src, &preds, &mut coeffs);
            let transformed = coeffs;
            let mut levels = [[7; 16]; NUM_BMODES];
            let nonzero = (table.quantize_modes)(&mut coeffs, &mut levels, &m);
            let mut scores = I4Scores {
                samples: [[[7; 4]; 4]; NUM_BMODES],
                sse: [7; NUM_BMODES],
                disto: [7; NUM_BMODES],
            };
            (table.score_modes)(&src, &preds, &coeffs, weights, &mut scores);
            let sse = (table.sse_modes)(&src, &preds);

            for (mode, offset) in OFFSETS.into_iter().enumerate() {
                let pred = &preds[offset - I4DC4..];
                let mut expected = ([0; 16], [0; 16]);
                oracle::ftransform(&src, pred, &mut expected.0, false);
                assert_eq!(transformed[mode], expected.0, "{t} {round} {mode}");
                oracle::quantize_block(&mut expected.0, &mut expected.1, &o, false);
                assert_eq!((coeffs[mode], levels[mode]), expected, "{t} {round} {mode}");
                let count = expected.1.iter().filter(|&&level| level != 0).count();
                assert_eq!(usize::from(nonzero[mode]), count, "{t} {round} {mode}");
                let mut dst = [0; AREA];
                oracle::itransform(pred, &expected.0, &mut dst, false);
                for (y, row) in scores.samples[mode].iter().enumerate() {
                    assert_eq!(*row, dst[y * BPS..][..4], "{t} {round} {mode}");
                }
                let error = oracle::sse(&src, &dst, 4, 4);
                assert_eq!(scores.sse[mode], error, "{t} {round} {mode}");
                let disto = weights.map_or(0, |w| oracle::tdisto(&src, &dst, w, false));
                assert_eq!(scores.disto[mode], disto, "{t} {round} {mode}");
                assert_eq!(
                    sse[mode],
                    oracle::sse(&src, pred, 4, 4),
                    "{t} {round} {mode}"
                );
            }
        }
    }
}

/// The bounds of the scores of the modes and the best mode are the same with every
/// table, and those of a plain loop.
#[test]
fn bounds_of_4x4_modes_match_a_plain_loop() {
    let mut rng = Rng::new(9);
    for round in 0..16 * ROUNDS {
        let mut below = |n: u32| rng.below(n);
        // Few different values make modes with the same score.
        let few = round % 4 == 0;
        let limit = |n: u32| if few { 2 } else { n };
        let nonzero: [u8; NUM_BMODES] = std::array::from_fn(|_| below(limit(17)) as u8);
        let levels = std::array::from_fn(|_| {
            let mut levels = [1; 16];
            levels[0] = below(3) as i16 - 1;
            levels
        });
        let scores = I4Scores {
            samples: Default::default(),
            sse: std::array::from_fn(|_| below(limit(16 * 255 * 255 + 1)) as i32),
            disto: std::array::from_fn(|_| below(limit(10_000)) as i32),
        };
        let mode_costs = std::array::from_fn(|_| below(limit(3000)) as u16);
        let min_costs = std::array::from_fn(|_| below(limit((1 << 15) + 1)) as u16);
        let prices = I4Prices {
            mode_costs: &mode_costs,
            min_costs: &min_costs,
            lambda: 1 + below(577) as i32,
            tlambda: 1 + below(490) as i32,
            modes: (below(1 << NUM_BMODES) | 1 << below(NUM_BMODES as u32)),
        };

        let mut expected = I4Bounds::default();
        let mut best = (i64::MAX, 0);
        for mode in 0..NUM_BMODES {
            let (count, dc) = (u32::from(nonzero[mode]), levels[mode][0]);
            let ac = i64::from(count) - i64::from(dc != 0);
            let is_flat = mode > 0 && ac <= i64::from(FLATNESS_LIMIT_I4);
            let penalty = if is_flat { FLATNESS_PENALTY } else { 0 };
            let min_rate = i64::from(min_costs[count as usize]);
            let rate = i64::from(mode_costs[mode]) + penalty + min_rate;
            let spectral = (prices.tlambda * scores.disto[mode] + 128) >> 8;
            let distortion = i64::from(scores.sse[mode] + spectral);
            let least = rate * i64::from(prices.lambda) + RD_DISTO_MULT * distortion;
            expected.penalties[mode] = penalty as i32;
            expected.min_rates[mode] = min_rate as i32;
            expected.spectral[mode] = spectral;
            expected.least[mode] = least as i32;
            let guess = least + i64::from(I4_LEVEL_GUESS * count as i32 * prices.lambda);
            if prices.modes >> mode & 1 != 0 && guess < best.0 {
                best = (guess, mode);
            }
        }
        for (t, table) in tables().into_iter().enumerate() {
            let mut bounds = I4Bounds::default();
            let first = (table.bound_modes)(&nonzero, &levels, &scores, &prices, &mut bounds);
            assert_eq!(bounds, expected, "{t} {round}");
            assert_eq!(first, best.1, "{t} {round}");
        }
    }
}

/// The AVX2 quantiser takes any coefficient, where libwebp's only has to take
/// those that a transform gives.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn avx2_quantises_the_full_range() {
    if !features().avx2 {
        return;
    }
    let mut rng = Rng::new(7);
    for round in 0..16 * ROUNDS {
        let (m, _) = matrix(&mut rng);
        let input: [i16; 16] = std::array::from_fn(|_| match rng.below(8) {
            0 => i16::MIN,
            1 => i16::MAX,
            2 => 0,
            _ => rng.next() as i16,
        });
        let mut a = (input, [0i16; 16]);
        let mut b = (input, [0i16; 16]);
        let nz = (avx2::TABLE.quantize_block)(&mut a.0, &mut a.1, &m);
        assert_eq!(nz, (PORTABLE.quantize_block)(&mut b.0, &mut b.1, &m));
        assert_eq!(a, b, "{round} {input:?}");
    }
}

/// On slices that end where the block does, with the largest sums.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[test]
fn dotprod_kernels_match_plain_code() {
    if !features().dotprod {
        return;
    }
    let (dotprod, plain) = (&neon_dotprod::TABLE, &PORTABLE);
    let mut rng = Rng::new(9);
    let extremes = ([0; AREA], [255; AREA]);
    let pairs = (0..4 * ROUNDS).map(|round| pair(&mut rng, round));
    for (round, (a, b)) in std::iter::once(extremes).chain(pairs).enumerate() {
        for (dotprod, plain, size) in [
            (dotprod.sse16x16, plain.sse16x16, 15 * BPS + 16),
            (dotprod.sse16x8, plain.sse16x8, 7 * BPS + 16),
            (dotprod.sse4x4, plain.sse4x4, 3 * BPS + 4),
        ] {
            for at in [0, 1, 7, AREA - size] {
                let (a, b) = (&a[at..][..size], &b[at..][..size]);
                assert_eq!(dotprod(a, b), plain(a, b), "{size} bytes, {round}");
            }
        }
        for source in [&a, &b] {
            let mut dc = [[7; 4]; 2];
            (dotprod.mean16x4)(&source[..3 * BPS + 16], &mut dc[0]);
            (plain.mean16x4)(&source[..3 * BPS + 16], &mut dc[1]);
            assert_eq!(dc[0], dc[1], "mean16x4 {round}");
        }
    }
}

/// On slices cut to what a kernel may read, with the largest sums and counts,
/// and for every range of blocks.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[test]
fn sve2_kernels_match_plain_code() {
    if !features().sve2 {
        return;
    }
    let mut rng = Rng::new(8);
    let flat = |value: u8| [value; AREA];
    let extremes = [
        (flat(0), flat(255)),
        (flat(255), flat(0)),
        // All coefficients in the first bin.
        (flat(77), flat(77)),
    ];
    let pairs = (0..4 * ROUNDS).map(|round| pair(&mut rng, round));
    for (round, (a, b)) in extremes.into_iter().chain(pairs).enumerate() {
        let same_metric = |sve2: MetricFn, plain: MetricFn, size: usize| {
            for at in [0, 1, 7, AREA - size] {
                let (a, b) = (&a[at..][..size], &b[at..][..size]);
                assert_eq!(sve2(a, b), plain(a, b), "{size} bytes, {round}");
            }
        };
        let (sve2, plain) = (&sve2::TABLE, &PORTABLE);
        same_metric(sve2.sse16x16, plain.sse16x16, 15 * BPS + 16);
        same_metric(sve2.sse16x8, plain.sse16x8, 7 * BPS + 16);
        same_metric(sve2.sse4x4, plain.sse4x4, 3 * BPS + 4);

        let mut dc = [[7; 4]; 2];
        (sve2.mean16x4)(&a[..3 * BPS + 16], &mut dc[0]);
        (plain.mean16x4)(&a[..3 * BPS + 16], &mut dc[1]);
        assert_eq!(dc[0], dc[1], "mean16x4 {round}");

        let (a, b) = (&a[..15 * BPS + 16], &b[..15 * BPS + 16]);
        let step = if round < 16 { 1 } else { 8 };
        for end in (0..=DSP_SCAN.len()).step_by(step) {
            for start in (0..=end).step_by(step) {
                assert_eq!(
                    (sve2.collect_histogram)(a, b, start, end),
                    (plain.collect_histogram)(a, b, start, end),
                    "blocks {start} to {end}, {round}"
                );
            }
        }
    }
}

/// On slices cut to what a kernel may read, where an access past the end panics
/// or is one that AddressSanitizer sees, and with the largest sums and counts.
#[test]
fn kernels_stay_within_the_smallest_slices() {
    /// The bytes from the first to the last of a block.
    const fn span(width: usize, height: usize) -> usize {
        (height - 1) * BPS + width
    }
    // Those of the encoder's luma. The vector kernels need the symmetry, as in
    // libwebp: they transform rows and columns in the other order.
    let weights = [38, 32, 20, 9, 32, 28, 17, 7, 20, 17, 10, 4, 9, 7, 4, 2];
    let mut rng = Rng::new(9);
    let flat = |value: u8| [value; AREA];
    let extremes = [
        (flat(0), flat(255)),
        (flat(255), flat(0)),
        (flat(77), flat(77)),
    ];
    let pairs = (0..2 * ROUNDS).map(|round| pair(&mut rng, round));
    for (round, (a, b)) in extremes.into_iter().chain(pairs).enumerate() {
        let cut = |size: usize| (a[..size].to_vec(), b[..size].to_vec());
        for (t, table) in tables().iter().enumerate() {
            let metrics: [(MetricFn, MetricFn, usize); 4] = [
                (table.sse16x16, PORTABLE.sse16x16, span(16, 16)),
                (table.sse16x8, PORTABLE.sse16x8, span(16, 8)),
                (table.sse8x8, PORTABLE.sse8x8, span(8, 8)),
                (table.sse4x4, PORTABLE.sse4x4, span(4, 4)),
            ];
            for (metric, plain, size) in metrics {
                let (a, b) = cut(size);
                assert_eq!(metric(&a, &b), plain(&a, &b), "{t}: {size} bytes, {round}");
            }
            let distortions: [(WMetricFn, WMetricFn, usize); 2] = [
                (table.tdisto4x4, PORTABLE.tdisto4x4, span(4, 4)),
                (table.tdisto16x16, PORTABLE.tdisto16x16, span(16, 16)),
            ];
            for (metric, plain, size) in distortions {
                let (a, b) = cut(size);
                let expected = plain(&a, &b, &weights);
                assert_eq!(
                    metric(&a, &b, &weights),
                    expected,
                    "{t}: {size} bytes, {round}"
                );
            }

            let (row, _) = cut(span(16, 4));
            let mut dc = [[7; 4]; 2];
            (table.mean16x4)(&row, &mut dc[0]);
            (PORTABLE.mean16x4)(&row, &mut dc[1]);
            assert_eq!(dc[0], dc[1], "{t}: mean16x4 {round}");

            // Forward and back, one block and two.
            for (blocks, do_two) in [(1, false), (2, true)] {
                let (src, reference) = cut(span(4 * blocks, 4));
                let (mut out, mut expected) = (vec![0; 16 * blocks], vec![0; 16 * blocks]);
                if do_two {
                    (table.ftransform2)(&src, &reference, &mut out);
                    (PORTABLE.ftransform2)(&src, &reference, &mut expected);
                } else {
                    (table.ftransform)(&src, &reference, &mut out);
                    (PORTABLE.ftransform)(&src, &reference, &mut expected);
                }
                assert_eq!(out, expected, "{t}: ftransform of {blocks}, {round}");
                let (mut dst, mut expected_dst) = (src.clone(), src);
                (table.itransform)(&reference, &out, &mut dst, do_two);
                (PORTABLE.itransform)(&reference, &out, &mut expected_dst, do_two);
                assert_eq!(dst, expected_dst, "{t}: itransform of {blocks}, {round}");
            }

            let (src, pred) = cut(span(16, 16));
            for (start, end) in [(0, 16), (16, 24), (0, 24), (3, 4), (5, 5)] {
                assert_eq!(
                    (table.collect_histogram)(&src, &pred, start, end),
                    (PORTABLE.collect_histogram)(&src, &pred, start, end),
                    "{t}: blocks {start} to {end}, {round}"
                );
            }
            // The trials of the predictions of a block, up to the last one's end.
            let (src, preds) = (&a[..span(4, 4)], &b[..I4HU4 - I4DC4 + span(4, 4)]);
            let mut coeffs = [[[7; 16]; NUM_BMODES]; 2];
            (table.transform_modes)(src, preds, &mut coeffs[0]);
            (PORTABLE.transform_modes)(src, preds, &mut coeffs[1]);
            assert_eq!(coeffs[0], coeffs[1], "{t}: transform_modes {round}");
            for weights in [None, Some(&weights)] {
                let [scores, expected] = [&table.score_modes, &PORTABLE.score_modes].map(|f| {
                    let mut scores = I4Scores {
                        samples: [[[7; 4]; 4]; NUM_BMODES],
                        sse: [7; NUM_BMODES],
                        disto: [7; NUM_BMODES],
                    };
                    f(src, preds, &coeffs[1], weights, &mut scores);
                    (scores.samples, scores.sse, scores.disto)
                });
                assert_eq!(scores, expected, "{t}: score_modes {round}");
            }
            assert_eq!(
                (table.sse_modes)(src, preds),
                (PORTABLE.sse_modes)(src, preds),
                "{t}: sse_modes {round}"
            );
            let (src, reference) = cut(span(7, 7));
            assert_eq!(
                (table.ssim_get)(&src, BPS, &reference, BPS).to_bits(),
                (PORTABLE.ssim_get)(&src, BPS, &reference, BPS).to_bits(),
                "{t}: ssim_get {round}"
            );
        }
    }
}

#[test]
fn residual_costs_match_libwebp() {
    let mut rng = Rng::new(5);
    let mut prob: ProbaArray = Default::default();
    let mut costs: CostArray = [[[0; MAX_VARIABLE_LEVEL + 1]; NUM_CTX]; NUM_BANDS];
    for v in prob.as_flattened_mut().as_flattened_mut() {
        *v = 1 + rng.below(255) as u8;
    }
    for v in costs.as_flattened_mut().as_flattened_mut() {
        *v = rng.below(4000) as u16;
    }
    // libwebp keeps the fixed costs apart.
    let variable = costs;
    for table in costs.as_flattened_mut() {
        for (cost, fixed) in table[..MAX_VARIABLE_LEVEL]
            .iter_mut()
            .zip(LEVEL_FIXED_COSTS)
        {
            *cost += fixed;
        }
    }
    for round in 0..8 * ROUNDS {
        let range = [3, 9, 200, 4095][round as usize % 4];
        let zeros = rng.below(17);
        let mut coeffs: [i16; 16] = std::array::from_fn(|_| {
            if rng.below(16) < zeros {
                0
            } else {
                rng.below(range) as i16 - range as i16 / 2
            }
        });
        let first = rng.below(2) as usize;
        if first == 1 {
            coeffs[0] = 0;
        }
        let ctx0 = rng.below(3) as usize;
        let expected = oracle::residual_cost(ctx0, first, &coeffs, &prob, &variable);
        for (t, table) in tables().into_iter().enumerate() {
            let last = (table.last_non_zero)(&coeffs);
            let residual = Vp8Residual {
                first,
                last,
                coeffs: &coeffs,
                coeff_type: 0,
                prob: &prob,
                costs: &costs,
            };
            let cost = (table.get_residual_cost)(ctx0, &residual);
            assert_eq!((last, cost), expected, "{t} {round} {coeffs:?}");
        }
    }
}

/// Values worked out by hand and sums that must agree, so that this runs
/// without libwebp.
#[test]
fn the_portable_kernels_agree_with_each_other() {
    let dsp = &PORTABLE;
    let mut rng = Rng::new(7);
    let (a, b) = pair(&mut rng, 0);

    // Transforming two blocks is transforming each.
    let (mut two, mut one) = ([0; 32], [0; 32]);
    (dsp.ftransform2)(&a, &b, &mut two);
    (dsp.ftransform)(&a, &b, &mut one[..16]);
    (dsp.ftransform)(&a[4..], &b[4..], &mut one[16..]);
    assert_eq!(two, one);
    // The inverse transform nearly gives the source back.
    let mut dst = [0; AREA];
    (dsp.itransform)(&b, &two, &mut dst, true);
    for y in 0..4 {
        for x in y * BPS..y * BPS + 8 {
            assert!(dst[x].abs_diff(a[x]) <= 2, "{x}: {} {}", dst[x], a[x]);
        }
    }
    let mut dc = [0; 256];
    dc.iter_mut().step_by(16).for_each(|value| *value = 8);
    let mut wht = [1; 16];
    (dsp.ftransform_wht)(&dc, &mut wht);
    assert_eq!((wht[0], &wht[1..]), (64, &[0; 15][..]));
    let mut back = [0; 256];
    DecDsp::get().transform_wht(&wht, &mut back);
    assert_eq!(back, dc);

    // A larger block's error is the sum of the smaller ones'.
    let blocks = |size: usize, width: usize, height: usize| {
        let rows = (0..height).step_by(size);
        rows.flat_map(move |y| (0..width).step_by(size).map(move |x| y * BPS + x))
    };
    let sum = |metric: MetricFn, size, width, height| -> i32 {
        let offsets = blocks(size, width, height);
        offsets.map(|at| metric(&a[at..], &b[at..])).sum()
    };
    assert_eq!((dsp.sse8x8)(&a, &b), sum(dsp.sse4x4, 4, 8, 8));
    assert_eq!((dsp.sse16x8)(&a, &b), sum(dsp.sse8x8, 8, 16, 8));
    assert_eq!((dsp.sse16x16)(&a, &b), sum(dsp.sse8x8, 8, 16, 16));
    assert_eq!((dsp.sse16x16)(&[3; AREA], &[0; AREA]), 256 * 9);
    assert_eq!((dsp.accumulate_sse)(&[3; 21], &[0; 21]), 21 * 9);
    let weights = [1; 16];
    let spectral = blocks(4, 16, 16).map(|at| (dsp.tdisto4x4)(&a[at..], &b[at..], &weights));
    assert_eq!((dsp.tdisto16x16)(&a, &b, &weights), spectral.sum::<i32>());
    let mut means = [0; 4];
    (dsp.mean16x4)(&[5; AREA], &mut means);
    assert_eq!(means, [80; 4]);
    assert_eq!((dsp.ssim_get)(&a, BPS, &a, BPS), 1.);
    let histogram = (dsp.collect_histogram)(&a, &a, 0, 2);
    assert_eq!((histogram.max_value, histogram.last_non_zero), (32, 0));

    // Every prediction from flat edges is flat.
    let edge = [100; 32];
    let mut pred = [0; PRED_SIZE_ENC];
    (dsp.pred_luma16)(&mut pred, Some(&edge), Some(&edge));
    (dsp.pred_chroma8)(&mut pred, Some(&edge), Some(&edge));
    (dsp.pred_luma4)(&mut pred, &edge[..16]);
    let flat = |at: usize, width: usize, height: usize| {
        let mut rows = pred[at..].chunks(BPS).take(height);
        rows.all(|row| row[..width].iter().all(|&p| p == 100))
    };
    assert!(flat(I16DC16, 32, 32) && flat(C8DC8, 32, 16));
    assert!(flat(I4DC4, 32, 4) && flat(I4HD4, 8, 4));

    // 160 / 16 is 10 without a remainder.
    let matrix = Vp8Matrix {
        q: [16; 16],
        iq: [(1 << QFIX >> 4) as u16; 16],
        bias: [0; 16],
        zthresh: [15; 16],
        sharpen: [0; 16],
    };
    let mut input: [i16; 32] = std::array::from_fn(|i| if i < 16 { 0 } else { -160 });
    let (before, mut levels) = (input, [1; 32]);
    assert_eq!(
        (dsp.quantize2_blocks)(&mut input, &mut levels, &matrix),
        [0, 16]
    );
    assert_eq!(input, before);
    assert_eq!(
        (levels[..16].as_ref(), levels[16..].as_ref()),
        (&[0; 16][..], &[-10; 16][..])
    );

    // Three modes with the same score, of which the first one is not looked at.
    let scores = I4Scores {
        samples: Default::default(),
        sse: [9, 5, 9, 5, 9, 5, 9, 9, 9, 9],
        disto: [0; NUM_BMODES],
    };
    let prices = I4Prices {
        mode_costs: &[10; NUM_BMODES],
        min_costs: &std::array::from_fn(|count| count as u16),
        lambda: 2,
        tlambda: 1,
        modes: 0x3fd,
    };
    let mut bounds = I4Bounds::default();
    let best = (dsp.bound_modes)(
        &[4; NUM_BMODES],
        &[[1; 16]; NUM_BMODES],
        &scores,
        &prices,
        &mut bounds,
    );
    assert_eq!((best, bounds.penalties[..2].as_ref()), (3, &[0, 140][..]));
    assert_eq!(bounds.least[3], (10 + 140 + 4) * 2 + 5 * 256);

    let mut coeffs = [0; 16];
    assert_eq!((dsp.last_non_zero)(&coeffs), -1);
    coeffs[3] = 5;
    assert_eq!((dsp.last_non_zero)(&coeffs), 3);
}

/// The kernels that try all predictions of a block against those for one block,
/// and what the edges of a picture and of a block's costs give. This runs
/// without libwebp.
#[test]
fn the_portable_trials_and_costs_agree_with_single_kernels() {
    const OFFSETS: [usize; NUM_BMODES] = [
        I4DC4, I4TM4, I4VE4, I4HE4, I4RD4, I4VR4, I4LD4, I4VL4, I4HD4, I4HU4,
    ];
    let dsp = &PORTABLE;
    let mut rng = Rng::new(11);
    let (src, preds) = pair(&mut rng, 1);
    let (m, _) = matrix(&mut rng);
    // The buffers end where the last block does.
    let (src, preds) = (&src[..3 * BPS + 4], &preds[..I4HU4 - I4DC4 + 3 * BPS + 4]);
    let weights = [1; 16];
    let mut coeffs = [[7; 16]; NUM_BMODES];
    (dsp.transform_modes)(src, preds, &mut coeffs);
    let transformed = coeffs;
    let mut levels = [[7; 16]; NUM_BMODES];
    let nonzero = (dsp.quantize_modes)(&mut coeffs, &mut levels, &m);
    let mut scores = I4Scores::default();
    (dsp.score_modes)(src, preds, &coeffs, Some(&weights), &mut scores);
    let sse = (dsp.sse_modes)(src, preds);
    for (mode, offset) in OFFSETS.into_iter().enumerate() {
        let pred = &preds[offset - I4DC4..];
        let (mut one, mut level) = ([0; 16], [7; 16]);
        (dsp.ftransform)(src, pred, &mut one);
        assert_eq!(transformed[mode], one, "{mode}");
        let any = (dsp.quantize_block)(&mut one, &mut level, &m);
        assert_eq!((coeffs[mode], levels[mode]), (one, level), "{mode}");
        let count = level.iter().filter(|&&level| level != 0).count();
        assert_eq!((usize::from(nonzero[mode]), count != 0), (count, any));
        let mut dst = [0; 3 * BPS + 4];
        (dsp.itransform)(pred, &one, &mut dst, false);
        for (row, dst) in scores.samples[mode].iter().zip(dst.chunks(BPS)) {
            assert_eq!(*row, dst[..4], "{mode}");
        }
        assert_eq!(scores.sse[mode], (dsp.sse4x4)(src, &dst), "{mode}");
        let disto = (dsp.tdisto4x4)(src, &dst, &weights);
        assert_eq!(scores.disto[mode], disto, "{mode}");
        assert_eq!(sse[mode], (dsp.sse4x4)(src, pred), "{mode}");
    }

    // Probabilities of a half, and levels without a variable cost.
    let probas: ProbaArray = [[[128; NUM_PROBAS]; NUM_CTX]; NUM_BANDS];
    let mut table = [0; MAX_VARIABLE_LEVEL + 1];
    table[..MAX_VARIABLE_LEVEL].copy_from_slice(&LEVEL_FIXED_COSTS[..MAX_VARIABLE_LEVEL]);
    let level_costs: CostArray = [[table; NUM_CTX]; NUM_BANDS];
    let q = i32::from(m.q[1]);
    for first in 0..2 {
        let costs = TrellisCosts::new(first, &probas, &level_costs);
        for ctx0 in 0..3 {
            let input: [i16; 16] =
                std::array::from_fn(|_| (rng.below(8 * q as u32) as i32 - 4 * q) as i16);
            let params = Trellis {
                first,
                ctx0,
                level_costs: &level_costs,
                costs: &costs,
                mtx: &m,
                lambda: q,
            };
            let (mut expected, mut actual) = ((input, [7; 16]), (input, [7; 16]));
            reference_trellis(&mut expected.0, &mut expected.1, &params, &probas);
            let count = (dsp.trellis_quantize_block)(&mut actual.0, &mut actual.1, &params);
            assert_eq!(actual, expected, "{first} {ctx0}");
            let levels = expected.1.iter().filter(|&&level| level != 0);
            assert_eq!(count as usize, levels.count(), "{first} {ctx0}");
        }
    }

    let mut coeffs = [0; 16];
    (coeffs[0], coeffs[2]) = (3, -1);
    let residual = |coeffs, last| Vp8Residual {
        first: 0,
        last,
        coeffs,
        coeff_type: 0,
        prob: &probas,
        costs: &level_costs,
    };
    let fixed = |level: usize| i32::from(LEVEL_FIXED_COSTS[level]);
    let (go_on, stop) = (cost::bit_cost(true, 128), cost::bit_cost(false, 128));
    let levels = fixed(3) + fixed(0) + fixed(1) + stop;
    let cost = |ctx0, last| (dsp.get_residual_cost)(ctx0, &residual(&coeffs, last));
    assert_eq!(cost(0, 2), go_on + levels);
    assert_eq!(cost(1, 2), levels);
    assert_eq!(cost(0, -1), stop);

    // A window in the middle of a picture is a full one. One in the corner is
    // cut, and the same picture is still the same.
    let (a, b) = pair(&mut rng, 1);
    let clipped = |b: &[u8], x, y| ssim::ssim_get_clipped(&a, BPS, b, BPS, x, y, 7, 7);
    assert_eq!(clipped(&b, 3, 3), (dsp.ssim_get)(&a, BPS, &b, BPS));
    assert_eq!((clipped(&a, 0, 0), clipped(&a, 6, 6)), (1., 1.));

    // What is predicted without the row above and the column to the left.
    let mut pred = [0; PRED_SIZE_ENC];
    (dsp.pred_luma16)(&mut pred, None, None);
    (dsp.pred_chroma8)(&mut pred, None, None);
    let first = [
        I16DC16, I16TM16, I16VE16, I16HE16, C8DC8, C8TM8, C8VE8, C8HE8,
    ];
    let first = first.map(|at| pred[at]);
    assert_eq!(first, [128, 129, 127, 129, 128, 129, 127, 129]);
}
