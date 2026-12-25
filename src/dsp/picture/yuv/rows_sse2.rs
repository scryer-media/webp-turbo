//! Conversion of two rows to luma and gamma-corrected chroma in one pass, for
//! x86 SSE2.
//!
//! The table lookups stay scalar: SSE2 has no byte shuffle to do them with.

use crate::dsp::sse::*;

use super::{
    GammaTables, PixelBytes,
    sse2::{convert_rgb_to_uv, packed_32b_to_planar, planes_to_y, rgb24_packed_to_planar},
};
use crate::dsp::picture::x86::*;

/// Pixels a step converts in each row.
pub(super) const STEP_PIXELS: usize = 32;

/// See `YuvKernels::convert_rows`. Rows of under 32 pixels are left alone.
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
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

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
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
        let sums = block_sums::<STEP>(rows, at, |block| gamma.sum_4(block));
        let [c0, c1, c2] = each!(c in [0, 1, 2] => each!(k in [0, 8] => load_u16x8(&sums[c], k)));
        store_chroma::<BGR>([c0, c1, c2], u, v, at / 2);
        i += STEP_PIXELS;
    }
    end
}

/// Unpacks the 32 pixels at byte `at` to two registers of each channel in
/// turn, in the order of memory.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn planes<const STEP: usize>(row: &[u8], at: usize) -> [__m128i; 6] {
    if STEP == 3 {
        return rgb24_packed_to_planar(row, at);
    }
    let [lo, hi] = each!(start in [at, at + 64] => {
        packed_32b_to_planar(each!(offset in [0, 16, 32, 48] => load_u8x16(row, start + offset)))
    });
    // The channels come last byte first.
    [lo[3], hi[3], lo[2], hi[2], lo[1], hi[1]]
}

/// Applies `sum` to each channel of the 16 blocks of 2x2 pixels at pixel `at`.
#[inline(always)]
pub(super) fn block_sums<const STEP: usize>(
    rows: [&[u8]; 2],
    at: usize,
    sum: impl Fn([u8; 4]) -> u16,
) -> [[u16; STEP_PIXELS / 2]; 3] {
    let [row0, row1] = rows.map(|row| &row[STEP * at..STEP * (at + STEP_PIXELS)]);
    let mut sums = [[0; STEP_PIXELS / 2]; 3];
    let blocks = row0.chunks_exact(2 * STEP).zip(row1.chunks_exact(2 * STEP));
    for (k, (p0, p1)) in blocks.enumerate() {
        for (c, sums) in sums.iter_mut().enumerate() {
            sums[k] = sum([p0[c], p0[STEP + c], p1[c], p1[STEP + c]]);
        }
    }
    sums
}

/// Converts 16 sums of four values, two registers for each channel, and stores
/// their chroma at `at`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn store_chroma<const BGR: bool>(
    [c0, c1, c2]: [[__m128i; 2]; 3],
    u: &mut [u8],
    v: &mut [u8],
    at: usize,
) {
    let (red, green, blue) = if BGR { (c2, c1, c0) } else { (c0, c1, c2) };
    let (u0, v0) = convert_rgb_to_uv(red[0], green[0], blue[0]);
    let (u1, v1) = convert_rgb_to_uv(red[1], green[1], blue[1]);
    store_u8x16(u, at, _mm_packus_epi16(u0, u1));
    store_u8x16(v, at, _mm_packus_epi16(v0, v1));
}
