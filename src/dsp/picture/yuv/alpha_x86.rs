//! The sums of blocks of pixels weighted by alpha, for x86 SSE2 and SSE4.1.
//!
//! The lookups to linear light stay scalar, as in `convert_rows`. Those of the
//! way back are done with shuffles where there are any.

use crate::dsp::sse::*;

use super::{GammaTables, gamma::ALPHA_FIX, portable, rows_sse41::FromLinear};
use crate::dsp::picture::x86::*;

/// Blocks a step sums up.
const STEP: usize = 8;

/// See `YuvKernels::accumulate_rgba`.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn accumulate_rgba_sse2(
    rows: [&[u8]; 2],
    channels: [usize; 4],
    gamma: &GammaTables,
    sums: &mut [u16],
) {
    let (steps, rest) = sums.as_chunks_mut::<{ 4 * STEP }>();
    let done = steps.len();
    for (i, sums) in steps.iter_mut().enumerate() {
        let (linear, total) = linear_sums(step_rows(rows, i), channels, gamma);
        let mut rgb = linear;
        for channel in &mut rgb {
            let mut values = [0; STEP];
            store_u16x8(&mut values, 0, *channel);
            for v in &mut values {
                *v = gamma.from_linear((*v).into());
            }
            *channel = load_u16x8(&values, 0);
        }
        store_sums(rgb, total, sums);
    }
    let rows = rows.map(|row| &row[8 * STEP * done..]);
    portable::accumulate_rgba(rows, channels, gamma, rest);
}

/// See `YuvKernels::accumulate_rgba`.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
pub(super) fn accumulate_rgba_sse41(
    rows: [&[u8]; 2],
    channels: [usize; 4],
    gamma: &GammaTables,
    sums: &mut [u16],
) {
    let from_linear = FromLinear::new(gamma);
    let (steps, rest) = sums.as_chunks_mut::<{ 4 * STEP }>();
    let done = steps.len();
    for (i, sums) in steps.iter_mut().enumerate() {
        let (linear, total) = linear_sums(step_rows(rows, i), channels, gamma);
        let rgb = each!(channel in [0, 1, 2] => from_linear.convert(linear[channel]));
        store_sums(rgb, total, sums);
    }
    let rows = rows.map(|row| &row[8 * STEP * done..]);
    portable::accumulate_rgba(rows, channels, gamma, rest);
}

/// The pixels of step `i`.
#[inline(always)]
fn step_rows(rows: [&[u8]; 2], i: usize) -> [&[[u8; 4]]; 2] {
    rows.map(|row| row[8 * STEP * i..][..8 * STEP].as_chunks().0)
}

/// Stores the four values of 8 blocks side by side.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn store_sums([r, g, b]: [__m128i; 3], a: __m128i, sums: &mut [u16; 4 * STEP]) {
    let (rg_lo, rg_hi) = (_mm_unpacklo_epi16(r, g), _mm_unpackhi_epi16(r, g));
    let (ba_lo, ba_hi) = (_mm_unpacklo_epi16(b, a), _mm_unpackhi_epi16(b, a));
    store_u16x8(sums, 0, _mm_unpacklo_epi32(rg_lo, ba_lo));
    store_u16x8(sums, 8, _mm_unpackhi_epi32(rg_lo, ba_lo));
    store_u16x8(sums, 16, _mm_unpacklo_epi32(rg_hi, ba_hi));
    store_u16x8(sums, 24, _mm_unpackhi_epi32(rg_hi, ba_hi));
}

/// Four times the average of R, G and B in linear light, and the sum of alpha,
/// for the 8 blocks in 16 pixels of two rows.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn linear_sums(
    rows: [&[[u8; 4]]; 2],
    [r, g, b, a]: [usize; 4],
    gamma: &GammaTables,
) -> ([__m128i; 3], __m128i) {
    let ones = _mm_set1_epi16(1);
    // The sums of neighbours in two rows. The products are at most 255 * 4095.
    let sum = |v: [__m128i; 2], weights: [__m128i; 2]| {
        _mm_add_epi32(
            _mm_madd_epi16(v[0], weights[0]),
            _mm_madd_epi16(v[1], weights[1]),
        )
    };
    // Loops, and not closures used more than once, which stay calls.
    let mut halves = [[_mm_setzero_si128(); 4]; 2];
    for (half, at) in halves.iter_mut().zip([0, 8]) {
        let rows = [&rows[0][at..][..8], &rows[1][at..][..8]];
        let mut alpha = [_mm_setzero_si128(); 2];
        for (alpha, row) in alpha.iter_mut().zip(rows) {
            let mut v = [0i16; 8];
            for (v, pixel) in v.iter_mut().zip(row) {
                *v = pixel[a % 4].into();
            }
            *alpha = load_s16x8(&v, 0);
        }
        let total = sum(alpha, [ones; 2]);
        // This is INV_ALPHA: a quotient that is not whole is further below the
        // next whole number than the rounding to 24 bits can take it.
        let scale = _mm_set1_ps((1 << ALPHA_FIX) as f32);
        let inverse = _mm_cvttps_epi32(_mm_div_ps(scale, _mm_cvtepi32_ps(total)));
        // Without a weight, and also where the division was by zero.
        let plain = _mm_or_si128(
            _mm_cmpeq_epi32(total, _mm_setzero_si128()),
            _mm_cmpeq_epi32(total, _mm_set1_epi32(4 * 0xFF)),
        );
        for (channel, c) in half.iter_mut().zip([r, g, b]) {
            let mut linear = [_mm_setzero_si128(); 2];
            for (linear, row) in linear.iter_mut().zip(rows) {
                let mut v = [0i16; 8];
                for (v, pixel) in v.iter_mut().zip(row) {
                    *v = gamma.gamma_to_linear[usize::from(pixel[c % 4])] as i16;
                }
                *linear = load_s16x8(&v, 0);
            }
            let weighted = sum(linear, alpha);
            // The products fit 32 bits.
            const SHIFT: i32 = ALPHA_FIX as i32 - 2;
            let even = _mm_srli_epi64::<SHIFT>(_mm_mul_epu32(weighted, inverse));
            let odd = _mm_mul_epu32(
                _mm_srli_epi64::<32>(weighted),
                _mm_srli_epi64::<32>(inverse),
            );
            let odd = _mm_slli_epi64::<32>(_mm_srli_epi64::<SHIFT>(odd));
            let weighted = _mm_or_si128(even, odd);
            *channel = _mm_or_si128(
                _mm_and_si128(plain, sum(linear, [ones; 2])),
                _mm_andnot_si128(plain, weighted),
            );
        }
        half[3] = total;
    }
    let [[r0, g0, b0, a0], [r1, g1, b1, a1]] = halves;
    // All values are at most 4 * 4095.
    (
        [
            _mm_packs_epi32(r0, r1),
            _mm_packs_epi32(g0, g1),
            _mm_packs_epi32(b0, b1),
        ],
        _mm_packs_epi32(a0, a1),
    )
}
