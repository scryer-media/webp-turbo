//! The lossy decoder's kernels for x86 AVX2.
//!
//! The transform of two blocks has one in each 128-bit lane, and the 16x16
//! TrueMotion predictor makes two rows at once. The loop filters work on rows
//! of sixteen pixels, one edge after the other as each reads what the one
//! before it wrote, so 256 bits do not help them. They and the small kernels
//! are the SSE2 ones, compiled again so that they get the three-operand
//! instructions and the broadcasts.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{BPS, DecDsp, sse2};

/// Puts every kernel of this file into `dsp`.
pub(super) fn init(dsp: &mut DecDsp) {
    dsp.transform_one = transform_one;
    dsp.transform_two = transform_two;

    dsp.v_filter16 = v_filter16;
    dsp.h_filter16 = h_filter16;
    dsp.v_filter8 = v_filter8;
    dsp.h_filter8 = h_filter8;
    dsp.v_filter16i = v_filter16i;
    dsp.h_filter16i = h_filter16i;
    dsp.v_filter8i = v_filter8i;
    dsp.h_filter8i = h_filter8i;
    dsp.h_filters16 = Some(h_filters16);
    dsp.h_filters8 = Some(h_filters8);
    dsp.simple_v_filter16 = simple_v_filter16;
    dsp.simple_h_filter16 = simple_h_filter16;
    dsp.simple_v_filter16i = simple_v_filter16i;
    dsp.simple_h_filter16i = simple_h_filter16i;

    dsp.pred_luma4[1] = tm4;
    dsp.pred_luma16[1] = tm16;
    dsp.pred_luma16[3] = he16;
    dsp.pred_chroma8[1] = tm8uv;
}

//------------------------------------------------------------------------------
// Transform (Paragraph 14.4)

/// One pass of the transform on a block in each lane, without the transpose.
/// Takes rows 0 and 1 of a block in `v01`, 2 and 3 in `v23`, and gives them in
/// the same order. See `transform_pass` in `sse2.rs` for the constants.
#[inline]
#[target_feature(enable = "avx2")]
fn transform_pass(v01: __m256i, v23: __m256i) -> (__m256i, __m256i) {
    // k1 = 20091 and k2 = -30068, one for each half of a lane.
    let k1k2 = _mm256_broadcastsi128_si256(_mm_setr_epi16(
        20091, 20091, 20091, 20091, -30068, -30068, -30068, -30068,
    ));
    let k2k1 = _mm256_shuffle_epi32::<0x4e>(k1k2);
    let v1 = _mm256_unpackhi_epi64(v01, v01);
    let v3 = _mm256_unpackhi_epi64(v23, v23);
    // a = v0 + v2 and b = v0 - v2 in the low halves, v1 + v3 and v1 - v3 in the
    // high ones.
    let sum = _mm256_add_epi16(v01, v23);
    let difference = _mm256_sub_epi16(v01, v23);
    let ab = _mm256_unpacklo_epi64(sum, difference);
    // d = MUL(v1, k1) + MUL(v3, k2) + v1 + v3 in the low halves,
    // c = MUL(v1, k2) - MUL(v3, k1) + v1 - v3 in the high ones.
    let m1 = _mm256_mulhi_epi16(v1, k1k2);
    let m3 = _mm256_mulhi_epi16(v3, k2k1);
    let plain = _mm256_unpackhi_epi64(sum, difference);
    // Adds in the low halves and subtracts in the high ones.
    let products =
        _mm256_blend_epi32::<0b1100_1100>(_mm256_add_epi16(m1, m3), _mm256_sub_epi16(m1, m3));
    let dc = _mm256_add_epi16(plain, products);
    let first = _mm256_add_epi16(ab, dc); // a + d, b + c
    let last = _mm256_sub_epi16(ab, dc); // a - d, b - c: rows 3 and 2
    (first, _mm256_shuffle_epi32::<0x4e>(last))
}

/// Transposes the block in each lane.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose(v01: __m256i, v23: __m256i) -> (__m256i, __m256i) {
    // 00 01 02 03   10 11 12 13
    // 20 21 22 23   30 31 32 33
    let t0 = _mm256_unpacklo_epi16(v01, v23); // 00 20 01 21   02 22 03 23
    let t1 = _mm256_unpackhi_epi16(v01, v23); // 10 30 11 31   12 32 13 33
    (
        _mm256_unpacklo_epi16(t0, t1), // 00 10 20 30   01 11 21 31
        _mm256_unpackhi_epi16(t0, t1), // 02 12 22 32   03 13 23 33
    )
}

/// Equal to the portable transform for coefficients within
/// [`MAX_COEFF_16`](super::MAX_COEFF_16), as the SSE2 kernel is. [`DecDsp`]
/// gives it no others: the sums wrap at 16 bits here.
#[target_feature(enable = "avx2")]
unsafe fn transform_two(coeffs: &[i16; 32], dst: &mut [u8], off: usize) {
    // SAFETY: the two loads cover the 32 coefficients.
    let (block0, block1) = unsafe {
        let p = coeffs.as_ptr();
        (
            _mm256_loadu_si256(p.cast()),
            _mm256_loadu_si256(p.add(16).cast()),
        )
    };
    // A block fills a register. The first halves go together, and the second.
    let in01 = _mm256_permute2x128_si256::<0x20>(block0, block1);
    let in23 = _mm256_permute2x128_si256::<0x31>(block0, block1);

    let (t01, t23) = transform_pass(in01, in23);
    let (t01, t23) = transpose(t01, t23);
    // 4 is added to row 0 of each block, for rounding.
    let rounding = _mm256_setr_epi64x(0x0004_0004_0004_0004, 0, 0x0004_0004_0004_0004, 0);
    let (t01, t23) = transform_pass(_mm256_add_epi16(t01, rounding), t23);
    let (t01, t23) = transpose(_mm256_srai_epi16::<3>(t01), _mm256_srai_epi16::<3>(t23));

    // SAFETY: `TransformTwoFn` promises four rows of eight bytes at `off`.
    unsafe {
        let dst = dst.as_mut_ptr().add(off);
        let row = |y: usize| _mm_loadl_epi64(dst.add(y * BPS).cast());
        // Two rows of eight pixels as rows 0 and 1 of the first block, then of
        // the second.
        let pixels = |y: usize| _mm256_cvtepu8_epi16(_mm_unpacklo_epi32(row(y), row(y + 1)));
        let out = _mm256_packus_epi16(
            _mm256_add_epi16(pixels(0), t01),
            _mm256_add_epi16(pixels(2), t23),
        );
        // The four rows of the first block, and those of the second.
        let (block0, block1) = (
            _mm256_castsi256_si128(out),
            _mm256_extracti128_si256::<1>(out),
        );
        let rows01 = _mm_unpacklo_epi32(block0, block1);
        let rows23 = _mm_unpackhi_epi32(block0, block1);
        _mm_storel_epi64(dst.cast(), rows01);
        _mm_storel_epi64(dst.add(BPS).cast(), _mm_unpackhi_epi64(rows01, rows01));
        _mm_storel_epi64(dst.add(2 * BPS).cast(), rows23);
        _mm_storel_epi64(dst.add(3 * BPS).cast(), _mm_unpackhi_epi64(rows23, rows23));
    }
}

//------------------------------------------------------------------------------
// Luma 16x16 predictions

#[target_feature(enable = "avx2")]
unsafe fn tm16(buf: &mut [u8], off: usize) {
    // SAFETY: `PredictFn` promises the row above and the byte before it, the
    // byte before each row, and sixteen bytes in each of the sixteen rows.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let top = _mm256_cvtepu8_epi16(_mm_loadu_si128(dst.sub(BPS).cast()));
        let top_left = _mm256_set1_epi16(i16::from(dst.sub(BPS + 1).read()));
        let base = _mm256_sub_epi16(top, top_left);
        for y in (0..16).step_by(2) {
            // From -255 to 510: the pack clips it to a byte.
            let row = |y: usize| {
                let left = i16::from(dst.add(y * BPS).sub(1).read());
                _mm256_add_epi16(base, _mm256_set1_epi16(left))
            };
            // Quarters: row 0, row 1 | row 0, row 1.
            let rows = _mm256_packus_epi16(row(y), row(y + 1));
            let rows = _mm256_permute4x64_epi64::<0b11_01_10_00>(rows);
            _mm_storeu_si128(dst.add(y * BPS).cast(), _mm256_castsi256_si128(rows));
            _mm_storeu_si128(
                dst.add((y + 1) * BPS).cast(),
                _mm256_extracti128_si256::<1>(rows),
            );
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn he16(buf: &mut [u8], off: usize) {
    for y in 0..16 {
        // SAFETY: `PredictFn` promises a byte before each of the sixteen rows
        // and sixteen bytes in them.
        unsafe {
            let dst = buf.as_mut_ptr().add(off + y * BPS);
            let left = _mm_set1_epi8(dst.sub(1).read() as i8);
            _mm_storeu_si128(dst.cast(), left);
        }
    }
}

//------------------------------------------------------------------------------
// The SSE2 kernels, compiled for AVX2

macro_rules! compile_again {
    ($($name:ident($($arg:ident: $ty:ty),*);)*) => {$(
        #[target_feature(enable = "avx2")]
        unsafe fn $name($($arg: $ty),*) {
            // SAFETY: the promise is the same, and AVX2 implies SSE2.
            unsafe { sse2::$name($($arg),*) }
        }
    )*};
}

compile_again! {
    transform_one(coeffs: &[i16; 16], dst: &mut [u8], off: usize);

    simple_v_filter16(buf: &mut [u8], off: usize, stride: usize, thresh: i32);
    simple_h_filter16(buf: &mut [u8], off: usize, stride: usize, thresh: i32);
    simple_v_filter16i(buf: &mut [u8], off: usize, stride: usize, thresh: i32);
    simple_h_filter16i(buf: &mut [u8], off: usize, stride: usize, thresh: i32);

    v_filter16(buf: &mut [u8], off: usize, stride: usize, thresh: i32, ithresh: i32, hev: i32);
    h_filter16(buf: &mut [u8], off: usize, stride: usize, thresh: i32, ithresh: i32, hev: i32);
    v_filter16i(buf: &mut [u8], off: usize, stride: usize, thresh: i32, ithresh: i32, hev: i32);
    h_filter16i(buf: &mut [u8], off: usize, stride: usize, thresh: i32, ithresh: i32, hev: i32);

    v_filter8(
        u: &mut [u8], v: &mut [u8], off: usize, stride: usize, thresh: i32, ithresh: i32, hev: i32
    );
    h_filter8(
        u: &mut [u8], v: &mut [u8], off: usize, stride: usize, thresh: i32, ithresh: i32, hev: i32
    );
    v_filter8i(
        u: &mut [u8], v: &mut [u8], off: usize, stride: usize, thresh: i32, ithresh: i32, hev: i32
    );
    h_filter8i(
        u: &mut [u8], v: &mut [u8], off: usize, stride: usize, thresh: i32, ithresh: i32, hev: i32
    );
    h_filters16(buf: &mut [u8], off: usize, stride: usize, thresh: i32, ithresh: i32, hev: i32);
    h_filters8(
        u: &mut [u8], v: &mut [u8], off: usize, stride: usize, thresh: i32, ithresh: i32, hev: i32
    );

    tm4(buf: &mut [u8], off: usize);
    tm8uv(buf: &mut [u8], off: usize);
}
