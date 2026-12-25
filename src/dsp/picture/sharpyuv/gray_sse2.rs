//! Luma of linear RGB, averages of 2x2 blocks and differences from luma for
//! x86 SSE2, 8 values a step.
//!
//! The values take all 16 bits and `madd` wants signed ones, so 32768 is
//! subtracted from each, which is what flipping the top bit does. The weights
//! of each sum add up to one, so the result is 32768 too low as well, and
//! fits 16 signed bits.

use crate::dsp::sse::*;

use super::portable;
use crate::dsp::picture::x86::*;

/// The factors of red with green and of green with blue, the first one in the
/// low half. That of green, 46871, is over 32767 and split over both.
pub(super) const RED_GREEN: i32 = (23436 << 16) | 13933;
pub(super) const GREEN_BLUE: i32 = (4732 << 16) | 23435;

/// `portable::gray` of 8 pixels.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn gray_8(rgb: [__m128i; 3]) -> __m128i {
    let bias = _mm_set1_epi16(i16::MIN);
    let [r, g, b] = each!(v in [rgb[0], rgb[1], rgb[2]] => _mm_xor_si128(v, bias));
    // The whole sum is within 65536 times -32768..=32767, and adding one half
    // of 65536 keeps it within 32 bits.
    let weigh = |rg, gb| {
        let sum = _mm_add_epi32(
            _mm_madd_epi16(rg, _mm_set1_epi32(RED_GREEN)),
            _mm_madd_epi16(gb, _mm_set1_epi32(GREEN_BLUE)),
        );
        _mm_srai_epi32::<16>(_mm_add_epi32(sum, _mm_set1_epi32(1 << 15)))
    };
    let lo = weigh(_mm_unpacklo_epi16(r, g), _mm_unpacklo_epi16(g, b));
    let hi = weigh(_mm_unpackhi_epi16(r, g), _mm_unpackhi_epi16(g, b));
    _mm_xor_si128(_mm_packs_epi32(lo, hi), bias)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn gray(rgb: &[u16], y: &mut [u16]) {
    let w = y.len();
    let mut i = 0;
    while i + 8 <= w {
        let v = gray_8(each!(channel in [0, w, 2 * w] => load_u16x8(rgb, channel + i)));
        store_u16x8(y, i, v);
        i += 8;
    }
    portable::gray_from(rgb, y, i);
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn subtract_gray(rgb: &[u16], dst: &mut [i16]) {
    let w = dst.len() / 3;
    let mut i = 0;
    while i + 8 <= w {
        let values = each!(channel in [0, w, 2 * w] => load_u16x8(rgb, channel + i));
        let gray = gray_8(values);
        for (c, v) in values.into_iter().enumerate() {
            store_s16x8(dst, c * w + i, _mm_sub_epi16(v, gray));
        }
        i += 8;
    }
    portable::subtract_gray_from(rgb, dst, i);
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn average(rows: [&[u16]; 2], out: &mut [u16]) {
    let len = out.len();
    let bias = _mm_set1_epi16(i16::MIN);
    let one = _mm_set1_epi16(1);
    let mut i = 0;
    while i + 8 <= len {
        let [lo, hi] = each!(at in [2 * i, 2 * i + 8] => {
            let [a, b] = each!(row in [rows[0], rows[1]] => {
                _mm_madd_epi16(_mm_xor_si128(load_u16x8(row, at), bias), one)
            });
            _mm_srai_epi32::<2>(_mm_add_epi32(_mm_add_epi32(a, b), _mm_set1_epi32(2)))
        });
        store_u16x8(out, i, _mm_xor_si128(_mm_packs_epi32(lo, hi), bias));
        i += 8;
    }
    portable::average([&rows[0][2 * i..], &rows[1][2 * i..]], &mut out[i..]);
}
