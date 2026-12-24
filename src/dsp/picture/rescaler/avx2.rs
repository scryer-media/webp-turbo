//! Rescaling for x86 AVX2.
//!
//! The arithmetic is that of the portable kernels, modulo 2^32 where theirs
//! is, so it gives the same result for any input.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{RFIX, ROUNDER, Rescaler, RescalerKernels, portable, sse2};
use crate::dsp::picture::{avx2::*, x86::*};

/// Only for CPUs with AVX2: `select` hands this out after checking.
pub(super) static KERNELS: RescalerKernels = RescalerKernels {
    // SAFETY: (all four) this table is private to `rescaler` and only returned
    // when the CPU has AVX2, the one feature these functions need.
    import_row_expand: |wrk, src| unsafe { import_row_expand(wrk, src) },
    // SAFETY: as above.
    import_row_shrink: |wrk, src| unsafe { import_row_shrink(wrk, src) },
    // SAFETY: as above.
    export_row_expand: |wrk, dst| unsafe { export_row_expand(wrk, dst) },
    // SAFETY: as above.
    export_row_shrink: |wrk, dst| unsafe { export_row_shrink(wrk, dst) },
};

//------------------------------------------------------------------------------
// Import

/// The SSE2 kernel compiled for AVX2: it makes one pixel at a time, and which
/// two it is made from depends on the one before.
#[target_feature(enable = "avx2")]
fn import_row_expand(wrk: &mut Rescaler, src: &[u8]) {
    sse2::import_row_expand(wrk, src);
}

/// How many pixels of input each pixel of output takes, and how much of the
/// last one belongs to the next.
struct Steps {
    /// Pixels that every step takes, at least one.
    whole: usize,
    /// What a step adds to `accum` beyond those.
    rest: i32,
    x_sub: i32,
    /// In `-x_sub + 1..=0`.
    accum: i32,
}

impl Steps {
    #[inline(always)]
    fn new(wrk: &Rescaler) -> Steps {
        Steps {
            whole: (wrk.x_add / wrk.x_sub) as usize,
            rest: wrk.x_add % wrk.x_sub,
            x_sub: wrk.x_sub,
            accum: 0,
        }
    }

    /// The number of pixels to take, and the weight of the part of the last
    /// one that is left over.
    ///
    /// The portable kernel adds `x_add` to `accum` and takes a pixel for each
    /// `x_sub` until it is no longer positive. That is `whole` pixels, and one
    /// more if what remains is positive.
    #[inline(always)]
    fn next(&mut self) -> (usize, u32) {
        self.accum += self.rest;
        let mut count = self.whole;
        if self.accum > 0 {
            self.accum -= self.x_sub;
            count += 1;
        }
        (count, self.accum.unsigned_abs())
    }
}

#[target_feature(enable = "avx2")]
fn import_row_shrink(wrk: &mut Rescaler, src: &[u8]) {
    if wrk.num_channels == 4 {
        import_row_shrink_4(wrk, src);
    } else if wrk.num_channels == 1 && wrk.x_add / wrk.x_sub >= 8 {
        import_row_shrink_1(wrk, src, |src, at, count| {
            let samples = &src[at..at + count];
            (sum_bytes(samples), samples[count - 1])
        });
    } else if wrk.num_channels == 1 {
        // A step takes at least one sample, and with a ratio of under 8 no
        // more than eight.
        import_row_shrink_1(wrk, src, |src, at, count| sum_up_to_8(src, at, count));
    } else {
        // Too few samples to add up for a vector.
        portable::import_row_shrink(wrk, src);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn import_row_shrink_4(wrk: &mut Rescaler, src: &[u8]) {
    let mut steps = Steps::new(wrk);
    let x_sub = _mm_set1_epi32(wrk.x_sub);
    let fx_scale = _mm_set1_epi32(wrk.fx_scale as i32);
    let rounder = _mm_set1_epi64x(ROUNDER as i64);
    let mut sum = _mm_setzero_si128();
    let mut at = 0;
    for frow in wrk.frow[..4 * wrk.dst_width].chunks_exact_mut(4) {
        let (count, left_over) = steps.next();
        let (pixels, last) = src[at..at + 4 * count].split_at(4 * (count - 1));
        at += 4 * count;
        let last = i32::from_le_bytes([last[0], last[1], last[2], last[3]]);
        let base = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(last));
        sum = _mm_add_epi32(_mm_add_epi32(sum, base), sum_pixels(pixels));
        // Emit the next horizontal pixel.
        let frac = _mm_mullo_epi32(base, _mm_set1_epi32(left_over as i32));
        let out = _mm_sub_epi32(_mm_mullo_epi32(sum, x_sub), frac);
        store_u32x4(frow, 0, out);
        // The fractional start of the next pixel: frac * fx_scale, rounded and
        // divided by 2^32. The products of lanes 0 and 2 are shifted down,
        // those of 1 and 3 have their result in the right place.
        let even = _mm_mul_epu32(frac, fx_scale);
        let odd = _mm_mul_epu32(_mm_srli_epi64::<32>(frac), fx_scale);
        let even = _mm_srli_epi64::<32>(_mm_add_epi64(even, rounder));
        let odd = _mm_add_epi64(odd, rounder);
        sum = _mm_blend_epi32::<0b1010>(even, odd);
    }
}

/// The sum of each channel of 4-byte pixels.
#[inline]
#[target_feature(enable = "avx2")]
fn sum_pixels(src: &[u8]) -> __m128i {
    /// A row selects as many pixels as its number.
    const FIRST: [[i32; 4]; 4] = [[0, 0, 0, 0], [-1, 0, 0, 0], [-1, -1, 0, 0], [-1, -1, -1, 0]];
    // Puts the four samples of each channel side by side. `maddubs` and `madd`
    // by one then add them up, to 510 and to 1020 at most.
    let order = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let sum_4 = |pixels| {
        let pairs = _mm_maddubs_epi16(_mm_shuffle_epi8(pixels, order), _mm_set1_epi8(1));
        _mm_madd_epi16(pairs, _mm_set1_epi16(1))
    };

    let mut sum = _mm_setzero_si128();
    let mut eights = src.chunks_exact(32);
    if src.len() >= 32 {
        let order = _mm256_broadcastsi128_si256(order);
        let mut sum_8 = _mm256_setzero_si256();
        for pixels in &mut eights {
            let pixels = _mm256_shuffle_epi8(load_u8x32(pixels, 0), order);
            let pairs = _mm256_maddubs_epi16(pixels, _mm256_set1_epi8(1));
            let fours = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
            sum_8 = _mm256_add_epi32(sum_8, fours);
        }
        sum = _mm_add_epi32(
            _mm256_castsi256_si128(sum_8),
            _mm256_extracti128_si256::<1>(sum_8),
        );
    }
    let mut rest = eights.remainder();
    if rest.len() >= 16 {
        sum = _mm_add_epi32(sum, sum_4(load_u8x16(rest, 0)));
        rest = &rest[16..];
    }
    let mask = &FIRST[rest.len() / 4];
    // SAFETY: `mask` is 16 bytes, which the unaligned load reads. It selects
    // the pixels that `rest` has, fewer than four, and those that are not
    // selected are neither read nor able to fault. Neither load needs
    // alignment.
    let last = unsafe {
        let mask = _mm_loadu_si128(mask.as_ptr().cast());
        _mm_maskload_epi32(rest.as_ptr().cast(), mask)
    };
    _mm_add_epi32(sum, sum_4(last))
}

/// `take(src, at, count)` gives the sum of the `count` samples at `at`, and the
/// last of them.
#[inline]
#[target_feature(enable = "avx2")]
fn import_row_shrink_1(
    wrk: &mut Rescaler,
    src: &[u8],
    take: impl Fn(&[u8], usize, usize) -> (u32, u8),
) {
    let mut steps = Steps::new(wrk);
    let x_sub = wrk.x_sub as u32;
    let mut sum = 0_u32;
    let mut at = 0;
    for frow in &mut wrk.frow[..wrk.dst_width] {
        let (count, left_over) = steps.next();
        let (samples, last) = take(src, at, count);
        at += count;
        let base = u32::from(last);
        sum = sum.wrapping_add(samples);
        // Emit the next sample, and keep its fractional rest for the one after.
        let frac = base.wrapping_mul(left_over);
        *frow = sum.wrapping_mul(x_sub).wrapping_sub(frac);
        let scaled = u64::from(frac) * u64::from(wrk.fx_scale);
        sum = ((scaled + ROUNDER) >> RFIX) as u32;
    }
}

/// The sum of the `count` samples at `at`, 1 to 8 of them, and the last one.
///
/// The count changes from step to step in a way that is hard to predict, so
/// there is no branch on it: eight samples are read, if the row has that many
/// left, and those of later steps are masked off.
#[inline]
#[target_feature(enable = "avx2")]
fn sum_up_to_8(src: &[u8], at: usize, count: usize) -> (u32, u8) {
    let Some(eight) = src[at..].first_chunk::<8>() else {
        let samples = &src[at..at + count];
        let sum = samples.iter().map(|&v| u32::from(v)).sum();
        return (sum, samples[count - 1]);
    };
    // The first sample is the lowest byte.
    let samples = u64::from_le_bytes(*eight) & (u64::MAX >> (64 - 8 * count));
    let last = (samples >> (8 * (count - 1))) as u8;
    let sum = _mm_sad_epu8(_mm_set_epi64x(0, samples as i64), _mm_setzero_si128());
    (_mm_cvtsi128_si32(sum) as u32, last)
}

#[inline]
#[target_feature(enable = "avx2")]
fn sum_bytes(src: &[u8]) -> u32 {
    // The sum of differences from zero, 8 bytes to each 64-bit lane.
    let mut blocks = src.chunks_exact(32);
    let mut sum = _mm_setzero_si128();
    if src.len() >= 32 {
        let zero = _mm256_setzero_si256();
        let mut sum_32 = zero;
        for block in &mut blocks {
            sum_32 = _mm256_add_epi64(sum_32, _mm256_sad_epu8(load_u8x32(block, 0), zero));
        }
        sum = _mm_add_epi64(
            _mm256_castsi256_si128(sum_32),
            _mm256_extracti128_si256::<1>(sum_32),
        );
    }
    let mut eights = blocks.remainder().chunks_exact(8);
    for eight in &mut eights {
        let bytes = load_u8x8(eight, 0);
        sum = _mm_add_epi64(sum, _mm_sad_epu8(bytes, _mm_setzero_si128()));
    }
    let sum = _mm_add_epi64(sum, _mm_unpackhi_epi64(sum, sum));
    let rest: u32 = eights.remainder().iter().map(|&v| u32::from(v)).sum();
    // A row has fewer than 2^31 samples, but only the low 32 bits count.
    rest.wrapping_add(_mm_cvtsi128_si32(sum) as u32)
}

//------------------------------------------------------------------------------
// Export
//
// Products of 32 bits by 32 take 64-bit lanes, so 8 values are done as the 4
// even ones and the 4 odd ones. The latter are shifted down to be multiplied,
// and a result divided by 2^32 is already in the place of the odd value.

/// `value` in the low half of each 64-bit lane.
#[inline]
#[target_feature(enable = "avx2")]
fn wide(value: u32) -> __m256i {
    _mm256_set1_epi64x(i64::from(value))
}

/// `(v * scale + ROUNDER) >> 32` clipped to 255, for 8 values that are the low
/// halves of the lanes of `even` and `odd`. The high halves do not count.
#[inline]
#[target_feature(enable = "avx2")]
fn scale_and_clip(even: __m256i, odd: __m256i, scale: __m256i) -> __m256i {
    let rounder = _mm256_set1_epi64x(ROUNDER as i64);
    let even = _mm256_add_epi64(_mm256_mul_epu32(even, scale), rounder);
    let odd = _mm256_add_epi64(_mm256_mul_epu32(odd, scale), rounder);
    let v = _mm256_blend_epi32::<0b1010_1010>(_mm256_srli_epi64::<32>(even), odd);
    _mm256_min_epu32(v, _mm256_set1_epi32(255))
}

/// Stores 8 values, none of them over 255, as bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn store_8(dst: &mut [u8], at: usize, v: __m256i) {
    let words = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    store_u8x8(dst, at, _mm_packus_epi16(words, words));
}

#[target_feature(enable = "avx2")]
fn export_row_expand(wrk: &mut Rescaler, dst: &mut [u8]) {
    let len = dst.len();
    let (frow, irow) = (&wrk.frow[..len], &wrk.irow[..len]);
    let scale = wide(wrk.fy_scale);
    let mut x = 0;
    if wrk.y_accum == 0 {
        let row = |x| {
            let v = load_u32x8(frow, x);
            scale_and_clip(v, _mm256_srli_epi64::<32>(v), scale)
        };
        while x + 32 <= len {
            let out = pack_32([row(x), row(x + 8), row(x + 16), row(x + 24)]);
            store_u8x32(dst, x, out);
            x += 32;
        }
        while x + 8 <= len {
            store_8(dst, x, row(x));
            x += 8;
        }
    } else {
        let (a, b) = portable::vertical_weights(wrk);
        let (a, b) = (wide(a), wide(b));
        let rounder = _mm256_set1_epi64x(ROUNDER as i64);
        // The weights add up to 2^32, so the sum fits 64 bits.
        let mix = |frow, irow| {
            let sum = _mm256_add_epi64(_mm256_mul_epu32(frow, a), _mm256_mul_epu32(irow, b));
            _mm256_srli_epi64::<32>(_mm256_add_epi64(sum, rounder))
        };
        let row = |x| {
            let (f, i) = (load_u32x8(frow, x), load_u32x8(irow, x));
            let even = mix(f, i);
            let odd = mix(_mm256_srli_epi64::<32>(f), _mm256_srli_epi64::<32>(i));
            scale_and_clip(even, odd, scale)
        };
        while x + 32 <= len {
            let out = pack_32([row(x), row(x + 8), row(x + 16), row(x + 24)]);
            store_u8x32(dst, x, out);
            x += 32;
        }
        while x + 8 <= len {
            store_8(dst, x, row(x));
            x += 8;
        }
    }
    portable::export_row_expand_from(wrk, dst, x);
}

#[target_feature(enable = "avx2")]
fn export_row_shrink(wrk: &mut Rescaler, dst: &mut [u8]) {
    let len = dst.len();
    let yscale = portable::vertical_remainder(wrk);
    let scale = wide(wrk.fxy_scale);
    let mut x = 0;
    if yscale != 0 {
        let yscale = wide(yscale);
        let (frow, irow) = (&wrk.frow[..len], &mut wrk.irow[..len]);
        let mut row = |x| {
            let f = load_u32x8(frow, x);
            // The new fractional start, frow * yscale / 2^32 rounded down.
            let even = _mm256_srli_epi64::<32>(_mm256_mul_epu32(f, yscale));
            let odd = _mm256_mul_epu32(_mm256_srli_epi64::<32>(f), yscale);
            let frac = _mm256_blend_epi32::<0b1010_1010>(even, odd);
            let v = _mm256_sub_epi32(load_u32x8(irow, x), frac);
            store_u32x8(irow, x, frac);
            scale_and_clip(v, _mm256_srli_epi64::<32>(v), scale)
        };
        while x + 32 <= len {
            let out = pack_32([row(x), row(x + 8), row(x + 16), row(x + 24)]);
            store_u8x32(dst, x, out);
            x += 32;
        }
        while x + 8 <= len {
            store_8(dst, x, row(x));
            x += 8;
        }
    } else {
        let irow = &mut wrk.irow[..len];
        let mut row = |x| {
            let v = load_u32x8(irow, x);
            store_u32x8(irow, x, _mm256_setzero_si256());
            scale_and_clip(v, _mm256_srli_epi64::<32>(v), scale)
        };
        while x + 32 <= len {
            let out = pack_32([row(x), row(x + 8), row(x + 16), row(x + 24)]);
            store_u8x32(dst, x, out);
            x += 32;
        }
        while x + 8 <= len {
            store_8(dst, x, row(x));
            x += 8;
        }
    }
    portable::export_row_shrink_from(wrk, dst, x);
}
