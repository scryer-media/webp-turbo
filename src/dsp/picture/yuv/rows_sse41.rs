//! Conversion of two rows to luma and gamma-corrected chroma in one pass, for
//! x86 SSE4.1.
//!
//! The lookups to linear light stay scalar: one of 256 entries takes sixteen
//! shuffles, which for 16 values at a time is no better. The way back needs
//! one of 32 entries, and is done with shuffles.

use crate::dsp::sse::*;

use super::{
    GammaTables, PixelBytes,
    rows_sse2::{STEP_PIXELS, block_sums, store_chroma},
    sse2::planes_to_y,
    sse41::rgb24_packed_to_planar,
};
use crate::dsp::picture::x86::*;

/// See `YuvKernels::convert_rows`. Rows of under 32 pixels are left alone.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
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

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn convert<const STEP: usize, const BGR: bool>(
    rows: [&[u8]; 2],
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
    let from_linear = FromLinear::new(gamma);
    let mut i = 0;
    while i < end {
        // The last step may go over pixels that are done already, which gives
        // the same values again. `at` stays even, as the chroma needs.
        let at = i.min(end - STEP_PIXELS);
        for (row, y) in rows.into_iter().zip([&mut *y0, &mut *y1]) {
            let [lo, hi] = planes_to_y::<BGR>(planes::<STEP>(row, STEP * at));
            store_u8x16(y, at, lo);
            store_u8x16(y, at + 16, hi);
        }
        let sums = block_sums::<STEP>(rows, at, |block| gamma.linear_sum_4(block));
        let [c0, c1, c2] = each!(c in [0, 1, 2] => {
            each!(k in [0, 8] => from_linear.convert(load_u16x8(&sums[c], k)))
        });
        store_chroma::<BGR>([c0, c1, c2], u, v, at / 2);
        i += STEP_PIXELS;
    }
    end
}

/// Unpacks the 32 pixels at byte `at` to two registers of each channel in
/// turn, in the order of memory.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn planes<const STEP: usize>(row: &[u8], at: usize) -> [__m128i; 6] {
    if STEP == 3 {
        return rgb24_packed_to_planar(row, at);
    }
    // Groups the bytes of each register by channel, four of each.
    let by_channel = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let [lo, hi] = each!(start in [at, at + 64] => {
        let [a, b, c, d] = each!(offset in [0, 16, 32, 48] => {
            _mm_shuffle_epi8(load_u8x16(row, start + offset), by_channel)
        });
        let ab = _mm_unpacklo_epi32(a, b); // c0 of a and b, c1 of a and b
        let cd = _mm_unpacklo_epi32(c, d);
        [
            _mm_unpacklo_epi64(ab, cd),
            _mm_unpackhi_epi64(ab, cd),
            _mm_unpacklo_epi64(_mm_unpackhi_epi32(a, b), _mm_unpackhi_epi32(c, d)),
        ]
    });
    [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]]
}

/// The tables of `GammaTables::from_linear`, for lookups with a shuffle.
pub(super) struct FromLinear {
    /// The first half of the start values, and the second half XOR the first. In
    /// WebAssembly the second half as it is, as the lookup in the first one gives
    /// 0 for an index from 16 on.
    start: [__m128i; 2],
    /// The same of the steps.
    step: [__m128i; 2],
}

impl FromLinear {
    #[inline]
    #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
    pub(super) fn new(gamma: &GammaTables) -> Self {
        let [start, step] = each!(table in [&gamma.gamma_start, &gamma.gamma_step] => {
            let (first, second) = (load_u8x16(table, 0), load_u8x16(table, 16));
            #[cfg(not(target_arch = "wasm32"))]
            let second = _mm_xor_si128(second, first);
            [first, second]
        });
        FromLinear { start, step }
    }

    /// `GammaTables::from_linear` of 8 sums, each at most 4 * 4095.
    #[inline]
    #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
    pub(super) fn convert(&self, linear: __m128i) -> __m128i {
        // The index is 0..=31 in the low byte. The high byte has its top bit
        // set, for which a shuffle gives zero.
        let index = _mm_or_si128(_mm_srli_epi16::<9>(linear), _mm_set1_epi16(i16::MIN));
        // Negative for an index of the first half, which leaves the first
        // lookup as it is. The subtraction saturates, or else the high byte
        // would turn positive.
        let second = _mm_subs_epi8(index, _mm_set1_epi8(16));
        // For an index from 16 on, the first lookup ignores bit 4 and the
        // second one cancels what it gave, or both give what they should.
        let [start, step] = each!([first, change] in [self.start, self.step] => {
            _mm_xor_si128(
                _mm_shuffle_epi8(first, index),
                _mm_shuffle_epi8(change, second),
            )
        });
        let x = _mm_and_si128(linear, _mm_set1_epi16(0x1FF));
        // The product of a step and `x` is far under 65536.
        let scaled = _mm_add_epi16(_mm_mullo_epi16(step, x), _mm_set1_epi16(64));
        _mm_add_epi16(_mm_slli_epi16::<2>(start), _mm_srli_epi16::<7>(scaled))
    }
}
