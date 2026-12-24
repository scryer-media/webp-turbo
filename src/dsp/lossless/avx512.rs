//! The kernels that gain from x86 AVX-512 (F, BW, DQ and VL): those that work
//! on many pixels independently, and the running sum of predictor 1.
//!
//! Each does blocks of sixteen pixels or more, and the end of a row as one more
//! block with masked loads and stores, which do not touch the pixels that are
//! masked off. Predictors 5 to 7 and 10 to 13 need the pixel just written, so
//! they stay with the narrower kernels.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::Multipliers;
use super::portable::ARGB_BLACK;
use super::sse2::cst;

/// A mask of the first `n` pixels of a register, all of them from 16 on.
#[inline(always)]
fn first_pixels(n: usize) -> __mmask16 {
    if n >= 16 { u16::MAX } else { (1 << n) - 1 }
}

/// The pixels that `mask` selects, zero for the others.
///
/// # Safety
///
/// The pixels of `p[..16]` that `mask` selects are readable.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load(p: *const u32, mask: __mmask16) -> __m512i {
    // SAFETY: the caller vouches for the pixels; the others are not read.
    unsafe { _mm512_maskz_loadu_epi32(mask, p.cast()) }
}

/// # Safety
///
/// The pixels of `p[..16]` that `mask` selects are writable.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store(p: *mut u32, mask: __mmask16, v: __m512i) {
    // SAFETY: the caller vouches for the pixels; the others are not written.
    unsafe {
        // Whole registers are the usual case, and an unmasked store is the
        // cheaper one on some CPUs.
        if mask == u16::MAX {
            _mm512_storeu_si512(p.cast(), v);
        } else {
            _mm512_mask_storeu_epi32(p.cast(), mask, v);
        }
    }
}

/// The average of each byte, rounded down.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn average2(a0: __m512i, a1: __m512i) -> __m512i {
    // (a + b) >> 1 = ((a + b + 1) >> 1) - ((a ^ b) & 1)
    let avg1 = _mm512_avg_epu8(a0, a1);
    let one = _mm512_and_si512(_mm512_xor_si512(a0, a1), _mm512_set1_epi8(1));
    _mm512_sub_epi8(avg1, one)
}

/// Defines a `PredictorAdd` whose prediction does not depend on the pixels it
/// writes, from the sixteen predictions for the pixels at `$top`. Only the
/// pixels that `$mask` selects may be loaded.
macro_rules! predictor_from_top {
    ($($(#[$doc:meta])* $name:ident: |$top:ident, $mask:ident| $prediction:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// As for [`super::PredictorAdd`].
        #[target_feature(enable = "avx512f,avx512bw")]
        pub(super) unsafe fn $name(
            input: *const u32,
            upper: *const u32,
            num_pixels: usize,
            out: *mut u32,
        ) {
            let mut i = 0;
            while i < num_pixels {
                let $mask = first_pixels(num_pixels - i);
                // SAFETY: the mask selects pixels `i` to `i + 15` that are
                // below `num_pixels`, so this reads no further than
                // `upper[-1..=num_pixels]` and `input[..num_pixels]`, and
                // writes inside `out[..num_pixels]`.
                unsafe {
                    let src = load(input.add(i), $mask);
                    let $top = upper.add(i);
                    store(out.add(i), $mask, _mm512_add_epi8(src, $prediction));
                }
                i += 16;
            }
        }
    )*};
}

predictor_from_top! {
    /// Predictor2: top.
    predictor_add2: |top, mask| load(top, mask);
    /// Predictor3: top-right.
    predictor_add3: |top, mask| load(top.add(1), mask);
    /// Predictor4: top-left.
    predictor_add4: |top, mask| load(top.sub(1), mask);
    /// Predictor8: average TL T.
    predictor_add8: |top, mask| average2(load(top, mask), load(top.sub(1), mask));
    /// Predictor9: average T TR.
    predictor_add9: |top, mask| average2(load(top, mask), load(top.add(1), mask));
}

/// Predictor0: opaque black.
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn predictor_add0(
    input: *const u32,
    _upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    let black = _mm512_set1_epi32(ARGB_BLACK as i32);
    let mut i = 0;
    while i < num_pixels {
        let mask = first_pixels(num_pixels - i);
        // SAFETY: the mask selects pixels below `num_pixels`, inside
        // `input[..num_pixels]` and `out[..num_pixels]`.
        unsafe {
            let src = load(input.add(i), mask);
            store(out.add(i), mask, _mm512_add_epi8(src, black));
        }
        i += 16;
    }
}

/// Predictor1: left.
///
/// # Safety
///
/// As for [`super::PredictorAdd`].
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn predictor_add1(
    input: *const u32,
    _upper: *const u32,
    num_pixels: usize,
    out: *mut u32,
) {
    // SAFETY: `out[-1]` is readable.
    let mut prev = _mm512_set1_epi32(unsafe { *out.sub(1) } as i32);
    let mut i = 0;
    while i < num_pixels {
        let mask = first_pixels(num_pixels - i);
        // SAFETY: the mask selects pixels below `num_pixels`, inside
        // `input[..num_pixels]` and `out[..num_pixels]`.
        unsafe {
            // Within each lane, d | c | b | a becomes
            // a + b + c + d | a + b + c | a + b | a.
            let src = load(input.add(i), mask);
            let sum = _mm512_add_epi8(src, _mm512_bslli_epi128::<4>(src));
            let sum = _mm512_add_epi8(sum, _mm512_bslli_epi128::<8>(sum));
            // The total of a lane is its last pixel. Add that of the lane
            // before, for the lanes 1 to 3: lane `l` then has the totals of
            // `l - 1` and `l`.
            let total = _mm512_shuffle_epi32::<0xff>(sum);
            let sum = _mm512_add_epi8(
                sum,
                _mm512_maskz_shuffle_i64x2::<0b10_01_00_00>(0b1111_1100, total, total),
            );
            // Then add that of two lanes before, for the lanes 2 and 3.
            let total = _mm512_shuffle_epi32::<0xff>(sum);
            let sum = _mm512_add_epi8(
                sum,
                _mm512_maskz_shuffle_i64x2::<0b01_00_00_00>(0b1111_0000, total, total),
            );
            let res = _mm512_add_epi8(sum, prev);
            store(out.add(i), mask, res);
            // The last output everywhere. After a masked block there is no
            // other to use it.
            prev = _mm512_permutexvar_epi32(_mm512_set1_epi32(15), res);
        }
        i += 16;
    }
}

/// # Safety
///
/// As for [`super::AddGreen`].
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn add_green_to_blue_and_red(src: *const u32, num_pixels: usize, dst: *mut u32) {
    let shuffle = _mm512_broadcast_i32x4(_mm_setr_epi8(
        1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1,
    ));
    let mut i = 0;
    while i < num_pixels {
        let mask = first_pixels(num_pixels - i);
        // SAFETY: the mask selects pixels below `num_pixels`, inside both
        // ranges.
        unsafe {
            let input = load(src.add(i), mask); // argb
            let in_0g0g = _mm512_shuffle_epi8(input, shuffle);
            store(dst.add(i), mask, _mm512_add_epi8(input, in_0g0g));
        }
        i += 16;
    }
}

/// # Safety
///
/// As for [`super::TransformColorInverse`].
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn transform_color_inverse(
    m: Multipliers,
    src: *const u32,
    num_pixels: usize,
    dst: *mut u32,
) {
    /// The bytes of blue and red.
    const RED_AND_BLUE: __mmask64 = 0x5555_5555_5555_5555;
    let mults_rb = _mm512_set1_epi32((cst(m.green_to_red) << 16) | (cst(m.green_to_blue) & 0xffff));
    let mults_b2 = _mm512_set1_epi32(cst(m.red_to_blue));
    // Each component goes to the high byte of a word, with zero below it. The
    // products are signed, as the components are in this transform.
    let green = _mm512_broadcast_i32x4(_mm_setr_epi8(
        -1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13,
    ));
    let red = _mm512_broadcast_i32x4(_mm_setr_epi8(
        -1, 2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1,
    ));
    let mut i = 0;
    while i < num_pixels {
        let mask = first_pixels(num_pixels - i);
        // SAFETY: the mask selects pixels below `num_pixels`, inside both
        // ranges.
        unsafe {
            let argb = load(src.add(i), mask);
            let from_green = _mm512_mulhi_epi16(_mm512_shuffle_epi8(argb, green), mults_rb);
            let sum = _mm512_mask_add_epi8(argb, RED_AND_BLUE, argb, from_green);
            // The new red changes blue. The other words are zero here.
            let from_red = _mm512_mulhi_epi16(_mm512_shuffle_epi8(sum, red), mults_b2);
            let out = _mm512_mask_add_epi8(argb, RED_AND_BLUE, sum, from_red);
            store(dst.add(i), mask, out);
        }
        i += 16;
    }
}

/// # Safety
///
/// As for [`super::Convert`], with three bytes per pixel: red first, or else
/// blue.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn convert_bgra_to_24b<const RGB: bool>(src: *const u32, num_pixels: usize, dst: *mut u8) {
    // Four pixels are the first three dwords of a lane.
    let shuffle = _mm512_broadcast_i32x4(if RGB {
        _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1)
    } else {
        _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1)
    });
    // Dwords 3, 7, 11 and 15 of each register are to be left out. In the
    // orders, those from 16 on are of the second register.
    let order0 = _mm512_setr_epi32(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20);
    let order1 = _mm512_setr_epi32(5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25);
    let order2 = _mm512_setr_epi32(
        10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30,
    );
    let mut i = 0;
    while i + 64 <= num_pixels {
        // SAFETY: a block is pixels `i..i + 64` with `i + 64 <= num_pixels`:
        // four registers of `src` and three of `dst`, inside both ranges.
        unsafe {
            let pack = |at: usize| {
                _mm512_shuffle_epi8(_mm512_loadu_si512(src.add(i + at).cast()), shuffle)
            };
            let (a0, a1, a2, a3) = (pack(0), pack(16), pack(32), pack(48));
            let out = dst.add(3 * i);
            _mm512_storeu_si512(out.cast(), _mm512_permutex2var_epi32(a0, order0, a1));
            _mm512_storeu_si512(
                out.add(64).cast(),
                _mm512_permutex2var_epi32(a1, order1, a2),
            );
            _mm512_storeu_si512(
                out.add(128).cast(),
                _mm512_permutex2var_epi32(a2, order2, a3),
            );
        }
        i += 64;
    }
    while i < num_pixels {
        let count = (num_pixels - i).min(16);
        // SAFETY: the masks select `count` pixels of `src`, below
        // `num_pixels`, and their `3 * count` bytes, at most 48, of `dst`.
        unsafe {
            let a = _mm512_shuffle_epi8(load(src.add(i), first_pixels(count)), shuffle);
            // The first twelve dwords are the ones wanted.
            let packed = _mm512_permutexvar_epi32(order0, a);
            let bytes: __mmask64 = (1 << (3 * count)) - 1;
            _mm512_mask_storeu_epi8(dst.add(3 * i).cast(), bytes, packed);
        }
        i += 16;
    }
}

/// # Safety
///
/// As for [`super::Convert`], with three bytes per pixel.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn convert_bgra_to_rgb(src: *const u32, num_pixels: usize, dst: *mut u8) {
    // SAFETY: the caller's promise is the same.
    unsafe { convert_bgra_to_24b::<true>(src, num_pixels, dst) }
}

/// # Safety
///
/// As for [`super::Convert`], with three bytes per pixel.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn convert_bgra_to_bgr(src: *const u32, num_pixels: usize, dst: *mut u8) {
    // SAFETY: the caller's promise is the same.
    unsafe { convert_bgra_to_24b::<false>(src, num_pixels, dst) }
}

/// # Safety
///
/// As for [`super::Convert`], with four bytes per pixel.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn convert_bgra_to_rgba(src: *const u32, num_pixels: usize, dst: *mut u8) {
    let shuffle = _mm512_broadcast_i32x4(_mm_setr_epi8(
        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
    ));
    let mut i = 0;
    while i < num_pixels {
        let mask = first_pixels(num_pixels - i);
        // SAFETY: the mask selects pixels below `num_pixels`, four bytes each
        // in both ranges. The stores take any alignment.
        unsafe {
            let rgba = _mm512_shuffle_epi8(load(src.add(i), mask), shuffle);
            store(dst.add(4 * i).cast(), mask, rgba);
        }
        i += 16;
    }
}
