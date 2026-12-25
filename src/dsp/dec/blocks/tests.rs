//! The kernels for whole macroblocks against the portable ones for single
//! blocks, which `../tests.rs` compares with libwebp's.

use super::super::cpu::{self, CpuFeatures};
use super::*;

/// A fixed sequence of numbers, the same in every run.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u32 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        ((u64::from(self.next()) * u64::from(n)) >> 32) as u32
    }

    /// Noise, extremes, or nearly flat pixels.
    fn pixels(&mut self, len: usize) -> Vec<u8> {
        let kind = self.below(3);
        let base = self.below(256) as i32;
        let pixel = |_| match kind {
            0 => self.next() as u8,
            1 => [0, 255][self.below(2) as usize],
            _ => (base + self.below(9) as i32 - 4).clamp(0, 255) as u8,
        };
        (0..len).map(pixel).collect()
    }

    /// Coefficients that are as `residual` says.
    fn coeffs<const N: usize>(&mut self, residual: Residual) -> [i16; N] {
        let kind = self.below(4);
        std::array::from_fn(|i| {
            let c = match kind {
                0 => self.below(4096) as i16 - 2048,
                1 => self.below(64) as i16 - 32,
                2 => [-2048, 2047, 0][self.below(3) as usize],
                _ if self.below(4) == 0 => self.below(1024) as i16 - 512,
                _ => 0,
            };
            match residual {
                Residual::Dc if i % 16 != 0 => 0,
                _ => c,
            }
        })
    }
}

const RESIDUALS: [Residual; 3] = [Residual::Zero, Residual::Dc, Residual::Full];
const ROUNDS: usize = if cfg!(miri) { 4 } else { 400 };

/// The tables this CPU can run that have kernels for whole macroblocks.
fn tables() -> Vec<DecDsp> {
    let all = cpu::features();
    let sse41 = CpuFeatures {
        avx2: false,
        avx512: false,
        ..all
    };
    [sse41, all]
        .map(DecDsp::for_features)
        .into_iter()
        .filter(|dsp| dsp.blocks.is_some())
        .collect()
}

fn portable() -> DecDsp {
    DecDsp::for_features(CpuFeatures::default())
}

#[test]
fn blocks_of_4x4_match_the_portable_kernels() {
    /// All that is read before the first pixel, and to the end of the last.
    const OFF: usize = BPS + 1;
    const LEN: usize = OFF + 15 * BPS + 16;
    let portable = portable();
    for dsp in tables() {
        let mut numbers = Numbers(0x5eed_1001);
        for round in 0..ROUNDS {
            for residual in RESIDUALS {
                let area = numbers.pixels(LEN);
                let y = numbers.coeffs(residual);
                let modes = std::array::from_fn(|_| numbers.below(10) as u8);

                // The single kernels need the pixels above and to the right in
                // the rows between the blocks, and some room after the last.
                let mut theirs = area.clone();
                theirs.resize(LEN + 8, 0);
                for row in [4, 8, 12] {
                    let right = OFF - BPS + 16;
                    theirs.copy_within(right..right + 4, right + row * BPS);
                }
                let (blocks, _) = y.as_chunks::<16>();
                for (i, (block, &mode)) in blocks.iter().zip(&modes).enumerate() {
                    let off = OFF + i / 4 * 4 * BPS + i % 4 * 4;
                    portable.pred_luma4(usize::from(mode), &mut theirs, off);
                    if residual != Residual::Zero {
                        portable.transform_one(block, &mut theirs, off);
                    }
                }

                let mut ours = area.clone();
                let kernels = dsp.luma_blocks(&y, residual).unwrap();
                kernels.predict_and_add(&modes, &mut ours, OFF);
                for row in 0..16 {
                    let at = OFF + row * BPS;
                    assert_eq!(
                        ours[at..at + 16],
                        theirs[at..at + 16],
                        "round {round}, {residual:?}, row {row}, modes {modes:?}"
                    );
                    // Nothing else is written.
                    let before = at - BPS + if row == 0 { 0 } else { 16 };
                    assert_eq!(ours[before..at], area[before..at], "before row {row}");
                }
            }
        }
    }
}

#[test]
fn residuals_match_the_portable_transform() {
    const LUMA: usize = 15 * BPS + 16;
    const CHROMA: usize = 7 * BPS + 24;
    let portable = portable();
    for dsp in tables() {
        let mut numbers = Numbers(0x5eed_1002);
        for round in 0..ROUNDS {
            for residual in [Residual::Dc, Residual::Full] {
                let y = numbers.coeffs(residual);
                let uv = [numbers.coeffs(residual), numbers.coeffs(residual)];
                let mut ours = numbers.pixels(LUMA);
                let mut theirs = ours.clone();
                dsp.luma_blocks(&y, residual).unwrap().add(&mut ours, 0);
                for (i, block) in y.as_chunks::<16>().0.iter().enumerate() {
                    portable.transform_one(block, &mut theirs, i / 4 * 4 * BPS + i % 4 * 4);
                }
                assert_eq!(ours, theirs, "luma, round {round}, {residual:?}");

                let mut ours = numbers.pixels(CHROMA);
                let mut theirs = ours.clone();
                dsp.chroma_blocks(&uv, residual).unwrap().add(&mut ours, 0);
                for (plane, off) in uv.iter().zip([0, 16]) {
                    portable.transform_uv(plane, &mut theirs, off);
                }
                assert_eq!(ours, theirs, "chroma, round {round}, {residual:?}");
            }
        }
    }
}

#[test]
fn large_coefficients_are_left_to_the_single_kernels() {
    for dsp in tables() {
        for (value, taken) in [
            (2047, true),
            (-2048, true),
            (2048, false),
            (-2049, false),
            (i16::MAX, false),
            (i16::MIN, false),
        ] {
            for at in [0, 127] {
                let mut y = [0; 256];
                y[at * 2 + 1] = value;
                let luma = dsp.luma_blocks(&y, Residual::Full);
                assert_eq!(luma.is_some(), taken, "{value} at {at}");
                let mut uv = [[0; 64]; 2];
                uv[at / 64][at % 64] = value;
                let chroma = dsp.chroma_blocks(&uv, Residual::Full);
                assert_eq!(chroma.is_some(), taken, "{value} at {at}");
            }
        }
    }
}
