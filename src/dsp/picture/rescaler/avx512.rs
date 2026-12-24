//! Rescaling for x86 AVX-512 (F and BW).
//!
//! Only the exports, which treat every sample alike: 64 at a time, and the end
//! of a row with masked loads and stores. Their arithmetic is that of the
//! portable kernels, modulo 2^32 where theirs is, so they give the same result
//! for any input. The imports sum up a few neighbouring samples for each one
//! they make, which wider registers do not help, and stay with AVX2.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{ROUNDER, Rescaler, RescalerKernels, avx2, portable};
use crate::dsp::picture::avx512::*;

/// Only for CPUs with AVX-512: `select` hands this out after checking.
pub(super) static KERNELS: RescalerKernels = RescalerKernels {
    import_row_expand: avx2::KERNELS.import_row_expand,
    import_row_shrink: avx2::KERNELS.import_row_shrink,
    // SAFETY: (both) this table is private to `rescaler` and only returned
    // when the CPU has AVX-512 F and BW, the features these functions need.
    export_row_expand: |wrk, dst| unsafe { export_row_expand(wrk, dst) },
    // SAFETY: as above.
    export_row_shrink: |wrk, dst| unsafe { export_row_shrink(wrk, dst) },
};

// Products of 32 bits by 32 take 64-bit lanes, so 16 values are done as the 8
// even ones and the 8 odd ones. The latter are shifted down to be multiplied,
// and a result divided by 2^32 is already in the place of the odd value.

/// The 32-bit lanes with an odd number.
const ODD: __mmask16 = 0xAAAA;

/// `value` in the low half of each 64-bit lane.
#[inline]
#[target_feature(enable = "avx512f")]
fn wide(value: u32) -> __m512i {
    _mm512_set1_epi64(i64::from(value))
}

/// `(v * scale + ROUNDER) >> 32` clipped to 255, for 16 values that are the low
/// halves of the lanes of `even` and `odd`. The high halves do not count.
#[inline]
#[target_feature(enable = "avx512f")]
fn scale_and_clip(even: __m512i, odd: __m512i, scale: __m512i) -> __m512i {
    let rounder = _mm512_set1_epi64(ROUNDER as i64);
    let even = _mm512_add_epi64(_mm512_mul_epu32(even, scale), rounder);
    let odd = _mm512_add_epi64(_mm512_mul_epu32(odd, scale), rounder);
    let v = _mm512_mask_blend_epi32(ODD, _mm512_srli_epi64::<32>(even), odd);
    _mm512_min_epu32(v, _mm512_set1_epi32(255))
}

/// Fills `dst` with what `row(at, n)` gives for the `n` values at `at`, at most
/// 16 and maybe none. The values are at most 255.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn export(dst: &mut [u8], mut row: impl FnMut(usize, usize) -> __m512i) {
    let mut x = 0;
    while x < dst.len() {
        let n = (dst.len() - x).min(64);
        let out = pack_64([0, 1, 2, 3].map(|i| {
            let (at, len) = part(x, n, 16, i);
            row(at, len)
        }));
        store_first_u8(dst, x, n, out);
        x += n;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn export_row_expand(wrk: &mut Rescaler, dst: &mut [u8]) {
    let len = dst.len();
    let (frow, irow) = (&wrk.frow[..len], &wrk.irow[..len]);
    let scale = wide(wrk.fy_scale);
    if wrk.y_accum == 0 {
        export(dst, |at, n| {
            let v = load_first_u32(frow, at, n);
            scale_and_clip(v, _mm512_srli_epi64::<32>(v), scale)
        });
    } else {
        let (a, b) = portable::vertical_weights(wrk);
        let (a, b) = (wide(a), wide(b));
        let rounder = _mm512_set1_epi64(ROUNDER as i64);
        // The weights add up to 2^32, so the sum fits 64 bits.
        let mix = |frow, irow| {
            let sum = _mm512_add_epi64(_mm512_mul_epu32(frow, a), _mm512_mul_epu32(irow, b));
            _mm512_srli_epi64::<32>(_mm512_add_epi64(sum, rounder))
        };
        export(dst, |at, n| {
            let (f, i) = (load_first_u32(frow, at, n), load_first_u32(irow, at, n));
            let even = mix(f, i);
            let odd = mix(_mm512_srli_epi64::<32>(f), _mm512_srli_epi64::<32>(i));
            scale_and_clip(even, odd, scale)
        });
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
fn export_row_shrink(wrk: &mut Rescaler, dst: &mut [u8]) {
    let len = dst.len();
    let yscale = portable::vertical_remainder(wrk);
    let scale = wide(wrk.fxy_scale);
    let (frow, irow) = (&wrk.frow[..len], &mut wrk.irow[..len]);
    if yscale != 0 {
        let yscale = wide(yscale);
        export(dst, |at, n| {
            let f = load_first_u32(frow, at, n);
            // The new fractional start, frow * yscale / 2^32 rounded down.
            let even = _mm512_srli_epi64::<32>(_mm512_mul_epu32(f, yscale));
            let odd = _mm512_mul_epu32(_mm512_srli_epi64::<32>(f), yscale);
            let frac = _mm512_mask_blend_epi32(ODD, even, odd);
            let v = _mm512_sub_epi32(load_first_u32(irow, at, n), frac);
            store_first_u32(irow, at, n, frac);
            scale_and_clip(v, _mm512_srli_epi64::<32>(v), scale)
        });
    } else {
        export(dst, |at, n| {
            let v = load_first_u32(irow, at, n);
            store_first_u32(irow, at, n, _mm512_setzero_si512());
            scale_and_clip(v, _mm512_srli_epi64::<32>(v), scale)
        });
    }
}
