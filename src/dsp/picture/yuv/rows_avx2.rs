//! Conversion of two rows to luma and gamma-corrected chroma in one pass, for
//! x86 AVX2.
//!
//! Each 128-bit lane holds 16 pixels in a row from loading on, so the unpacks
//! and packs, which work within lanes, need no fixing up until the chroma is
//! stored.
//!
//! The lookups to linear light use shuffles and not gathers. A gather makes
//! one load for each value, as scalar code does, while a lookup of 32 bytes
//! in all sixteen parts of the table takes about 46 cheap instructions.
//!
//! Closures over registers are called directly and not given to `map` of an
//! array: that is compiled without AVX2, so it cannot inline them, and every
//! register then goes through memory.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{
    GammaTables, PixelBytes,
    avx2::{UV_ROUNDER, luma_8, pair},
};
use crate::dsp::picture::{avx2::*, x86::*};

/// Pixels a step converts in each row.
const STEP_PIXELS: usize = 32;

/// The factors of red with green and of green with blue in U and V.
pub(super) const U_FACTORS: [[i16; 2]; 2] = [[-9719, -19081], [0, 28800]];
pub(super) const V_FACTORS: [[i16; 2]; 2] = [[28800, 0], [-24116, -4684]];

/// See `YuvKernels::convert_rows`. Rows of under 32 pixels are left alone.
#[target_feature(enable = "avx2")]
pub(super) fn convert_rows(
    rows: [&[u8]; 2],
    bytes: PixelBytes,
    gamma: &GammaTables,
    y: [&mut [u8]; 2],
    u: &mut [u8],
    v: &mut [u8],
) -> usize {
    match bytes {
        PixelBytes::Rgb => convert::<3, false>(rows, gamma, y, u, v),
        PixelBytes::Bgr => convert::<3, true>(rows, gamma, y, u, v),
        PixelBytes::Rgbx => convert::<4, false>(rows, gamma, y, u, v),
        PixelBytes::Bgrx => convert::<4, true>(rows, gamma, y, u, v),
    }
}

#[target_feature(enable = "avx2")]
fn convert<const STEP: usize, const BGR: bool>(
    [row0, row1]: [&[u8]; 2],
    gamma: &GammaTables,
    [y0, y1]: [&mut [u8]; 2],
    u: &mut [u8],
    v: &mut [u8],
) -> usize {
    let width = y0.len();
    let end = width & !15;
    if end < STEP_PIXELS {
        return 0;
    }
    let tables = Tables::new(gamma);
    let mut i = 0;
    while i < end {
        // The last step may go over pixels that are done already, which gives
        // the same values again. `at` stays even, as the chroma needs.
        let at = i.min(end - STEP_PIXELS);
        let rgb0 = planes::<STEP, BGR>(row0, STEP * at);
        let rgb1 = planes::<STEP, BGR>(row1, STEP * at);
        store_u8x32(y0, at, luma(rgb0));
        store_u8x32(y1, at, luma(rgb1));
        let uv = chroma([
            tables.sum_4(rgb0[0], rgb1[0]),
            tables.sum_4(rgb0[1], rgb1[1]),
            tables.sum_4(rgb0[2], rgb1[2]),
        ]);
        store_u8x16(u, at / 2, _mm256_castsi256_si128(uv));
        store_u8x16(v, at / 2, _mm256_extracti128_si256::<1>(uv));
        i += STEP_PIXELS;
    }
    end
}

/// The R, G and B of the 32 pixels at byte `at`, those of 16 in each lane.
#[inline]
#[target_feature(enable = "avx2")]
fn planes<const STEP: usize, const BGR: bool>(row: &[u8], at: usize) -> [__m256i; 3] {
    // Register `j` has bytes `16 * j..` of the 16 pixels of its lane.
    let part = |j: usize| {
        let lo = load_u8x16(row, at + 16 * j);
        let hi = load_u8x16(row, at + 16 * (j + STEP));
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
    };
    let channels = if STEP == 3 {
        let parts = [part(0), part(1), part(2)];
        [
            gather(&parts, &THREE_BYTE_ORDER[0]),
            gather(&parts, &THREE_BYTE_ORDER[1]),
            gather(&parts, &THREE_BYTE_ORDER[2]),
        ]
    } else {
        let order = _mm256_broadcastsi128_si256(load_u8x16(&FOUR_BYTE_ORDER, 0));
        let a = _mm256_shuffle_epi8(part(0), order);
        let b = _mm256_shuffle_epi8(part(1), order);
        let c = _mm256_shuffle_epi8(part(2), order);
        let d = _mm256_shuffle_epi8(part(3), order);
        let ab = _mm256_unpacklo_epi32(a, b); // c0 of a and b, c1 of a and b
        let cd = _mm256_unpacklo_epi32(c, d);
        [
            _mm256_unpacklo_epi64(ab, cd),
            _mm256_unpackhi_epi64(ab, cd),
            _mm256_unpacklo_epi64(_mm256_unpackhi_epi32(a, b), _mm256_unpackhi_epi32(c, d)),
        ]
    };
    let [c0, c1, c2] = channels;
    if BGR { [c2, c1, c0] } else { [c0, c1, c2] }
}

/// A channel of 16 packed 3-byte pixels in each lane.
#[inline]
#[target_feature(enable = "avx2")]
fn gather(parts: &[__m256i; 3], orders: &[[u8; 16]; 3]) -> __m256i {
    let order = |j: usize| _mm256_broadcastsi128_si256(load_u8x16(&orders[j], 0));
    let a = _mm256_shuffle_epi8(parts[0], order(0));
    let b = _mm256_shuffle_epi8(parts[1], order(1));
    let c = _mm256_shuffle_epi8(parts[2], order(2));
    _mm256_or_si256(_mm256_or_si256(a, b), c)
}

/// An index for which a shuffle gives zero.
const NO: u8 = 0x80;

/// For each channel of 16 packed 3-byte pixels, where its bytes are in each of
/// the three registers. Together they fill every place once.
pub(super) const THREE_BYTE_ORDER: [[[u8; 16]; 3]; 3] = [
    [
        [0, 3, 6, 9, 12, 15, NO, NO, NO, NO, NO, NO, NO, NO, NO, NO],
        [NO, NO, NO, NO, NO, NO, 2, 5, 8, 11, 14, NO, NO, NO, NO, NO],
        [NO, NO, NO, NO, NO, NO, NO, NO, NO, NO, NO, 1, 4, 7, 10, 13],
    ],
    [
        [1, 4, 7, 10, 13, NO, NO, NO, NO, NO, NO, NO, NO, NO, NO, NO],
        [NO, NO, NO, NO, NO, 0, 3, 6, 9, 12, 15, NO, NO, NO, NO, NO],
        [NO, NO, NO, NO, NO, NO, NO, NO, NO, NO, NO, 2, 5, 8, 11, 14],
    ],
    [
        [2, 5, 8, 11, 14, NO, NO, NO, NO, NO, NO, NO, NO, NO, NO, NO],
        [NO, NO, NO, NO, NO, 1, 4, 7, 10, 13, NO, NO, NO, NO, NO, NO],
        [NO, NO, NO, NO, NO, NO, NO, NO, NO, NO, 0, 3, 6, 9, 12, 15],
    ],
];

/// Groups the bytes of four 4-byte pixels by channel.
pub(super) const FOUR_BYTE_ORDER: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// The luma of 32 pixels, in their order.
#[inline]
#[target_feature(enable = "avx2")]
fn luma([r, g, b]: [__m256i; 3]) -> __m256i {
    let zero = _mm256_setzero_si256();
    let rb = [_mm256_unpacklo_epi8(r, b), _mm256_unpackhi_epi8(r, b)];
    let gg = [_mm256_unpacklo_epi8(g, g), _mm256_unpackhi_epi8(g, g)];
    let half = |rb: __m256i, gg: __m256i| {
        let first = luma_8::<false>(
            _mm256_unpacklo_epi8(rb, zero),
            _mm256_unpacklo_epi8(gg, zero),
        );
        let second = luma_8::<false>(
            _mm256_unpackhi_epi8(rb, zero),
            _mm256_unpackhi_epi8(gg, zero),
        );
        _mm256_packs_epi32(first, second)
    };
    _mm256_packus_epi16(half(rb[0], gg[0]), half(rb[1], gg[1]))
}

/// The chroma of 16 samples given as sums of four values, 8 in each lane: U
/// in the low lane of the result and V in the high one.
#[inline]
#[target_feature(enable = "avx2")]
fn chroma([r, g, b]: [__m256i; 3]) -> __m256i {
    let rg = [_mm256_unpacklo_epi16(r, g), _mm256_unpackhi_epi16(r, g)];
    let gb = [_mm256_unpacklo_epi16(g, b), _mm256_unpackhi_epi16(g, b)];
    let rounder = _mm256_set1_epi32(UV_ROUNDER);
    let plane = |[rg_factors, gb_factors]: [[i16; 2]; 2]| {
        let rg_factors = _mm256_set1_epi32(pair(rg_factors));
        let gb_factors = _mm256_set1_epi32(pair(gb_factors));
        let half = |rg: __m256i, gb: __m256i| {
            let sum = _mm256_add_epi32(
                _mm256_madd_epi16(rg, rg_factors),
                _mm256_madd_epi16(gb, gb_factors),
            );
            _mm256_srai_epi32::<18>(_mm256_add_epi32(sum, rounder))
        };
        _mm256_packs_epi32(half(rg[0], gb[0]), half(rg[1], gb[1]))
    };
    let (u, v) = (plane(U_FACTORS), plane(V_FACTORS));
    // Each lane now gets 8 bytes of U and 8 of V.
    _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(u, v))
}

/// The gamma tables, for lookups with shuffles.
struct Tables {
    /// The sixteen parts of `GammaTables::linear_excess`. The first of each
    /// half is as it is, the others XOR the one before.
    excess: [__m256i; 16],
    /// The first half of the start values, and the second half XOR the first.
    start: [__m256i; 2],
    /// The same of the steps.
    step: [__m256i; 2],
}

impl Tables {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(gamma: &GammaTables) -> Self {
        let part = |table: &[u8], k: usize| _mm256_broadcastsi128_si256(load_u8x16(table, 16 * k));
        let chained = |table: &[u8], k: usize| {
            let own = part(table, k);
            if k.is_multiple_of(8) {
                own
            } else {
                _mm256_xor_si256(own, part(table, k - 1))
            }
        };
        let mut excess = [_mm256_setzero_si256(); 16];
        for (k, excess) in excess.iter_mut().enumerate() {
            *excess = chained(&gamma.linear_excess, k);
        }
        let halves = |table: &[u8]| [chained(table, 0), chained(table, 1)];
        Tables {
            excess,
            start: halves(&gamma.gamma_start),
            step: halves(&gamma.gamma_step),
        }
    }

    /// `linear_excess` of 32 bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn excess(&self, v: __m256i) -> __m256i {
        let sixteen = _mm256_set1_epi8(16);
        let mut out = _mm256_setzero_si256();
        // The upper half of the table gets the indices with the top bit
        // flipped, so that each byte is negative for one of the halves.
        let flipped = _mm256_xor_si256(v, _mm256_set1_epi8(i8::MIN));
        for (half, mut index) in [(0, v), (8, flipped)] {
            // A shuffle gives zero for a negative index and otherwise looks at
            // the low four bits only. An index in part `n` of the half is
            // positive for parts 0 to `n`, all with the same low bits, and the
            // XOR of these is the entry of part `n`. The subtraction
            // saturates, so an index stays negative once it is.
            for part in &self.excess[half..half + 8] {
                out = _mm256_xor_si256(out, _mm256_shuffle_epi8(*part, index));
                index = _mm256_subs_epi8(index, sixteen);
            }
        }
        out
    }

    /// The sum of the linear values of each two neighbours.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn linear_pairs(&self, v: __m256i) -> __m256i {
        // The value is 16 * v + 2 * min(v, !v) + excess. The first operand of
        // `maddubs` is the unsigned one. Its sums are at most 8160, 508 and
        // 510, so nothing saturates.
        let inverse = _mm256_xor_si256(v, _mm256_set1_epi8(-1));
        let folded = _mm256_min_epu8(v, inverse);
        let base = _mm256_add_epi16(
            _mm256_maddubs_epi16(v, _mm256_set1_epi8(16)),
            _mm256_maddubs_epi16(folded, _mm256_set1_epi8(2)),
        );
        let excess = _mm256_maddubs_epi16(self.excess(v), _mm256_set1_epi8(1));
        _mm256_add_epi16(base, excess)
    }

    /// `GammaTables::sum_4` of the 16 blocks of 2x2 values in two rows.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn sum_4(&self, row0: __m256i, row1: __m256i) -> __m256i {
        // At most 4 * 4095.
        let linear = _mm256_add_epi16(self.linear_pairs(row0), self.linear_pairs(row1));
        // The index is 0..=31 in the low byte. The high byte has its top bit
        // set, for which a shuffle gives zero, before and after the
        // subtraction.
        let index = _mm256_or_si256(_mm256_srli_epi16::<9>(linear), _mm256_set1_epi16(i16::MIN));
        let second = _mm256_subs_epi8(index, _mm256_set1_epi8(16));
        let look_up = |[first, change]: [__m256i; 2]| {
            _mm256_xor_si256(
                _mm256_shuffle_epi8(first, index),
                _mm256_shuffle_epi8(change, second),
            )
        };
        let (start, step) = (look_up(self.start), look_up(self.step));
        let x = _mm256_and_si256(linear, _mm256_set1_epi16(0x1FF));
        // The product of a step and `x` is far under 65536.
        let scaled = _mm256_add_epi16(_mm256_mullo_epi16(step, x), _mm256_set1_epi16(64));
        _mm256_add_epi16(
            _mm256_slli_epi16::<2>(start),
            _mm256_srli_epi16::<7>(scaled),
        )
    }
}
