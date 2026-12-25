//! Conversion of two rows to luma and gamma-corrected chroma in one pass, for
//! x86 AVX-512 (F and BW).
//!
//! This is the AVX2 kernel at twice the width: 16 pixels in a row to each of
//! the four lanes.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{
    GammaTables, PixelBytes,
    avx2::{UV_ROUNDER, pair},
    avx512::luma_16,
    rows_avx2::{self, FOUR_BYTE_ORDER, THREE_BYTE_ORDER, U_FACTORS, V_FACTORS},
};
use crate::dsp::picture::{avx2::store_u8x32, avx512::store_u8x64, x86::load_u8x16};

/// Pixels a step converts in each row.
const STEP_PIXELS: usize = 64;

/// See `YuvKernels::convert_rows`. Rows of under 64 pixels go to the AVX2
/// kernel.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) fn convert_rows(
    rows: [&[u8]; 2],
    bytes: PixelBytes,
    gamma: &GammaTables,
    y: [&mut [u8]; 2],
    u: &mut [u8],
    v: &mut [u8],
) -> usize {
    if y[0].len() < STEP_PIXELS {
        return rows_avx2::convert_rows(rows, bytes, gamma, y, u, v);
    }
    match bytes {
        PixelBytes::Rgb => convert::<3, false>(rows, gamma, y, u, v),
        PixelBytes::Bgr => convert::<3, true>(rows, gamma, y, u, v),
        PixelBytes::Rgbx => convert::<4, false>(rows, gamma, y, u, v),
        PixelBytes::Bgrx => convert::<4, true>(rows, gamma, y, u, v),
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn convert<const STEP: usize, const BGR: bool>(
    [row0, row1]: [&[u8]; 2],
    gamma: &GammaTables,
    [y0, y1]: [&mut [u8]; 2],
    u: &mut [u8],
    v: &mut [u8],
) -> usize {
    let width = y0.len();
    let end = width & !15;
    let tables = Tables::new(gamma);
    let mut i = 0;
    while i < end {
        // The last step may go over pixels that are done already, which gives
        // the same values again. `at` stays even, as the chroma needs.
        let at = i.min(end - STEP_PIXELS);
        let rgb0 = planes::<STEP, BGR>(row0, STEP * at);
        let rgb1 = planes::<STEP, BGR>(row1, STEP * at);
        store_u8x64(y0, at, luma(rgb0));
        store_u8x64(y1, at, luma(rgb1));
        let sums = each!(c in [0, 1, 2] => tables.sum_4(rgb0[c], rgb1[c]));
        let uv = chroma(sums);
        store_u8x32(u, at / 2, _mm512_castsi512_si256(uv));
        store_u8x32(v, at / 2, _mm512_extracti64x4_epi64::<1>(uv));
        i += STEP_PIXELS;
    }
    end
}

/// The R, G and B of the 64 pixels at byte `at`, those of 16 in each lane.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn planes<const STEP: usize, const BGR: bool>(row: &[u8], at: usize) -> [__m512i; 3] {
    // Register `j` has bytes `16 * j..` of the 16 pixels of its lane.
    let part = |j: usize| {
        let [a, b, c, d] =
            each!(lane in [0, 1, 2, 3] => load_u8x16(row, at + 16 * (j + lane * STEP)));
        let out = _mm512_inserti32x4::<1>(_mm512_castsi128_si512(a), b);
        _mm512_inserti32x4::<3>(_mm512_inserti32x4::<2>(out, c), d)
    };
    let channels = if STEP == 3 {
        let parts = [part(0), part(1), part(2)];
        each!(orders in [THREE_BYTE_ORDER[0], THREE_BYTE_ORDER[1], THREE_BYTE_ORDER[2]] => {
            let [a, b, c] = each!(j in [0, 1, 2] => {
                let order = _mm512_broadcast_i32x4(load_u8x16(&orders[j], 0));
                _mm512_shuffle_epi8(parts[j], order)
            });
            _mm512_or_si512(_mm512_or_si512(a, b), c)
        })
    } else {
        let order = _mm512_broadcast_i32x4(load_u8x16(&FOUR_BYTE_ORDER, 0));
        let [a, b, c, d] = each!(j in [0, 1, 2, 3] => _mm512_shuffle_epi8(part(j), order));
        let ab = _mm512_unpacklo_epi32(a, b); // c0 of a and b, c1 of a and b
        let cd = _mm512_unpacklo_epi32(c, d);
        [
            _mm512_unpacklo_epi64(ab, cd),
            _mm512_unpackhi_epi64(ab, cd),
            _mm512_unpacklo_epi64(_mm512_unpackhi_epi32(a, b), _mm512_unpackhi_epi32(c, d)),
        ]
    };
    let [c0, c1, c2] = channels;
    if BGR { [c2, c1, c0] } else { [c0, c1, c2] }
}

/// The luma of 64 pixels, in their order.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn luma([r, g, b]: [__m512i; 3]) -> __m512i {
    let zero = _mm512_setzero_si512();
    let rb = [_mm512_unpacklo_epi8(r, b), _mm512_unpackhi_epi8(r, b)];
    let gg = [_mm512_unpacklo_epi8(g, g), _mm512_unpackhi_epi8(g, g)];
    let [lo, hi] = each!(j in [0, 1] => {
        let first = luma_16::<false>(
            _mm512_unpacklo_epi8(rb[j], zero),
            _mm512_unpacklo_epi8(gg[j], zero),
        );
        let second = luma_16::<false>(
            _mm512_unpackhi_epi8(rb[j], zero),
            _mm512_unpackhi_epi8(gg[j], zero),
        );
        _mm512_packs_epi32(first, second)
    });
    _mm512_packus_epi16(lo, hi)
}

/// The chroma of 32 samples given as sums of four values, 8 in each lane: U
/// in the low half of the result and V in the high one.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn chroma([r, g, b]: [__m512i; 3]) -> __m512i {
    let rg = [_mm512_unpacklo_epi16(r, g), _mm512_unpackhi_epi16(r, g)];
    let gb = [_mm512_unpacklo_epi16(g, b), _mm512_unpackhi_epi16(g, b)];
    let rounder = _mm512_set1_epi32(UV_ROUNDER);
    let [u, v] = each!([rg_factors, gb_factors] in [U_FACTORS, V_FACTORS] => {
        let [lo, hi] = each!(j in [0, 1] => {
            let sum = _mm512_add_epi32(
                _mm512_madd_epi16(rg[j], _mm512_set1_epi32(pair(rg_factors))),
                _mm512_madd_epi16(gb[j], _mm512_set1_epi32(pair(gb_factors))),
            );
            _mm512_srai_epi32::<18>(_mm512_add_epi32(sum, rounder))
        });
        _mm512_packs_epi32(lo, hi)
    });
    // Each lane now gets 8 bytes of U and 8 of V.
    let order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    _mm512_permutexvar_epi64(order, _mm512_packus_epi16(u, v))
}

/// The gamma tables, for lookups with shuffles.
struct Tables {
    /// The sixteen parts of `GammaTables::linear_excess`. The first of each
    /// half is as it is, the others XOR the one before.
    excess: [__m512i; 16],
    /// The first half of the start values, and the second half XOR the first.
    start: [__m512i; 2],
    /// The same of the steps.
    step: [__m512i; 2],
}

impl Tables {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn new(gamma: &GammaTables) -> Self {
        let part = |table: &[u8], k: usize| _mm512_broadcast_i32x4(load_u8x16(table, 16 * k));
        let chained = |table: &[u8], k: usize| {
            let own = part(table, k);
            if k.is_multiple_of(8) {
                own
            } else {
                _mm512_xor_si512(own, part(table, k - 1))
            }
        };
        let mut excess = [_mm512_setzero_si512(); 16];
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

    /// `linear_excess` of 64 bytes.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn excess(&self, v: __m512i) -> __m512i {
        let sixteen = _mm512_set1_epi8(16);
        let mut out = _mm512_setzero_si512();
        // The upper half of the table gets the indices with the top bit
        // flipped, so that each byte is negative for one of the halves.
        let flipped = _mm512_xor_si512(v, _mm512_set1_epi8(i8::MIN));
        for (half, mut index) in [(0, v), (8, flipped)] {
            // A shuffle gives zero for a negative index and otherwise looks at
            // the low four bits only. An index in part `n` of the half is
            // positive for parts 0 to `n`, all with the same low bits, and the
            // XOR of these is the entry of part `n`. The subtraction
            // saturates, so an index stays negative once it is.
            for part in &self.excess[half..half + 8] {
                out = _mm512_xor_si512(out, _mm512_shuffle_epi8(*part, index));
                index = _mm512_subs_epi8(index, sixteen);
            }
        }
        out
    }

    /// The sum of the linear values of each two neighbours.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn linear_pairs(&self, v: __m512i) -> __m512i {
        // The value is 16 * v + 2 * min(v, !v) + excess. The first operand of
        // `maddubs` is the unsigned one. Its sums are at most 8160, 508 and
        // 510, so nothing saturates.
        let inverse = _mm512_xor_si512(v, _mm512_set1_epi8(-1));
        let folded = _mm512_min_epu8(v, inverse);
        let base = _mm512_add_epi16(
            _mm512_maddubs_epi16(v, _mm512_set1_epi8(16)),
            _mm512_maddubs_epi16(folded, _mm512_set1_epi8(2)),
        );
        let excess = _mm512_maddubs_epi16(self.excess(v), _mm512_set1_epi8(1));
        _mm512_add_epi16(base, excess)
    }

    /// `GammaTables::sum_4` of the 32 blocks of 2x2 values in two rows.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn sum_4(&self, row0: __m512i, row1: __m512i) -> __m512i {
        // At most 4 * 4095.
        let linear = _mm512_add_epi16(self.linear_pairs(row0), self.linear_pairs(row1));
        // The index is 0..=31 in the low byte. The high byte has its top bit
        // set, for which a shuffle gives zero, before and after the
        // subtraction.
        let index = _mm512_or_si512(_mm512_srli_epi16::<9>(linear), _mm512_set1_epi16(i16::MIN));
        let second = _mm512_subs_epi8(index, _mm512_set1_epi8(16));
        let [start, step] = each!([first, change] in [self.start, self.step] => {
            _mm512_xor_si512(
                _mm512_shuffle_epi8(first, index),
                _mm512_shuffle_epi8(change, second),
            )
        });
        let x = _mm512_and_si512(linear, _mm512_set1_epi16(0x1FF));
        // The product of a step and `x` is far under 65536.
        let scaled = _mm512_add_epi16(_mm512_mullo_epi16(step, x), _mm512_set1_epi16(64));
        _mm512_add_epi16(
            _mm512_slli_epi16::<2>(start),
            _mm512_srli_epi16::<7>(scaled),
        )
    }
}
