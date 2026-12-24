//! The lossy encoder's kernels for x86 AVX2.
//!
//! Those that gain from it work on two 4x4 blocks at once, one in each 128-bit
//! lane, or on rows of sixteen pixels as 16-bit values. The others are the SSE2
//! and SSE4.1 ones, compiled again so that they get the three-operand
//! instructions and the broadcasts. Nothing reads past a block.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::sse2::{
    self, POSITION_BITS, horizontal_add8b, horizontal_add16b, horizontal_add32b, itransform_one,
    load_u16, load4, load7, load8, load16, shuffle, store_two_s32, store8, store16, two_sums,
};
use super::ssim::{DistoStats, ssim_from_stats};
use super::trellis::{MAX_TWICE_LEVEL, TrellisCoeffs, positions, search};
use super::*;

//------------------------------------------------------------------------------
// Loads and stores

#[inline]
#[target_feature(enable = "avx2")]
fn load_s16x16(src: &[i16]) -> __m256i {
    let src = &src[..16];
    // SAFETY: `src` is 16 values, 32 bytes, and the load needs no alignment.
    unsafe { _mm256_loadu_si256(src.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_s16x16(dst: &mut [i16], v: __m256i) {
    let dst = &mut dst[..16];
    // SAFETY: `dst` is 16 writable values, 32 bytes, and the store needs no
    // alignment.
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), v) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_u16x16(src: &[u16; 16]) -> __m256i {
    // SAFETY: `src` is 32 bytes and the load needs no alignment.
    unsafe { _mm256_loadu_si256(src.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_u16x16(dst: &mut [u16; 16], v: __m256i) {
    // SAFETY: `dst` is 32 writable bytes and the store needs no alignment.
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), v) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_u32x8(src: &[u32]) -> __m256i {
    let src = &src[..8];
    // SAFETY: `src` is 8 values, 32 bytes, and the load needs no alignment.
    unsafe { _mm256_loadu_si256(src.as_ptr().cast()) }
}

/// A value for each mode: the first eight, and the other two in the low values of
/// the second vector.
#[inline]
#[target_feature(enable = "avx2")]
fn load_modes(src: &[i32; NUM_BMODES]) -> [__m256i; 2] {
    const { assert!(NUM_BMODES == 10) };
    let (first, last) = src.split_at(8);
    // SAFETY: `first` is 8 values, 32 bytes, and `last` the 2 values, 8 bytes, after
    // them; neither load needs an alignment.
    unsafe {
        [
            _mm256_loadu_si256(first.as_ptr().cast()),
            _mm256_zextsi128_si256(_mm_loadl_epi64(last.as_ptr().cast())),
        ]
    }
}

/// Stores a value for each mode: the first eight, and the lower two of `last`.
#[inline]
#[target_feature(enable = "avx2")]
fn store_modes(dst: &mut [i32; NUM_BMODES], first: __m256i, last: __m128i) {
    const { assert!(NUM_BMODES == 10) };
    let (dst0, dst8) = dst.split_at_mut(8);
    // SAFETY: `dst0` is 8 writable values, 32 bytes, and `dst8` the 2 values, 8 bytes,
    // after them; neither store needs an alignment.
    unsafe {
        _mm256_storeu_si256(dst0.as_mut_ptr().cast(), first);
        _mm_storel_epi64(dst8.as_mut_ptr().cast(), last);
    }
}

/// Sixteen bytes as 16-bit values.
#[inline]
#[target_feature(enable = "avx2")]
fn load16_as_s16(src: &[u8]) -> __m256i {
    _mm256_cvtepu8_epi16(load16(src))
}

/// The two lanes added up.
#[inline]
#[target_feature(enable = "avx2")]
fn add_lanes_epi32(v: __m256i) -> __m128i {
    _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
}

/// The value in both lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn both(v: __m128i) -> __m256i {
    _mm256_broadcastsi128_si256(v)
}

/// Rows `y` and `y + 1` of two blocks side by side, as 16-bit values: the two
/// rows of the first block in the low lane, those of the second in the high one.
#[inline]
#[target_feature(enable = "avx2")]
fn load_rows_of_two(src: &[u8], y: usize) -> __m256i {
    let (row0, row1) = (load8(&src[y * BPS..]), load8(&src[(y + 1) * BPS..]));
    _mm256_cvtepu8_epi16(_mm_unpacklo_epi32(row0, row1))
}

/// Rows `y` and `y + 1` of one block, as `load_rows_of_two` gives them for two
/// that are the same.
#[inline]
#[target_feature(enable = "avx2")]
fn load_rows_twice(src: &[u8], y: usize) -> __m256i {
    let rows = _mm_unpacklo_epi32(load4(&src[y * BPS..]), load4(&src[(y + 1) * BPS..]));
    both(_mm_cvtepu8_epi16(rows))
}

//------------------------------------------------------------------------------
// Transforms

/// Two inverse transforms: that of the SSE2 `itransform_one`, with a block in
/// each lane. See `sse2.rs` for the constants. The sums must fit in 16 bits, as
/// they do for what the encoder makes; the SSE2 version has the same limit.
/// Gives the pixels of the first block in the low lane, and those of the second
/// in the high one.
///
/// Every caller has its own `CALLER`, so that this is inlined: the compiler makes
/// a call of a function of this size when there is more than one use of it.
#[inline]
#[target_feature(enable = "avx2")]
fn itransform_blocks<const CALLER: usize>(reference: &[u8], input: &[i16]) -> __m256i {
    let (reference, input) = (&reference[..3 * BPS + 8], &input[..32]);
    const K1: i16 = sse2::K1;
    const K2: i16 = sse2::K2;
    let k1k2 = both(_mm_set_epi16(K2, K2, K2, K2, K1, K1, K1, K1));
    let k2k1 = both(_mm_set_epi16(K1, K1, K1, K1, K2, K2, K2, K2));
    let zero_four = both(_mm_set_epi16(0, 0, 0, 0, 4, 4, 4, 4));

    // Takes the rows 0 and 1 of a block in `v01`, 2 and 3 in `v23`. Gives them
    // in the same order.
    let pass = |v01: __m256i, v23: __m256i, dc01: __m256i| {
        let v1 = _mm256_unpackhi_epi64(v01, v01);
        let v3 = _mm256_unpackhi_epi64(v23, v23);
        // c = MUL(v1, K2) - MUL(v3, K1) = MUL(v1, k2) - MUL(v3, k1) + v1 - v3
        // d = MUL(v1, K1) + MUL(v3, K2) = MUL(v1, k1) + MUL(v3, k2) + v1 + v3
        // The low halves below are a and b, the high ones v1 + v3 and v1 - v3.
        let a_d3 = _mm256_add_epi16(dc01, v23);
        let b_c3 = _mm256_sub_epi16(dc01, v23);
        let c1d1 = _mm256_mulhi_epi16(v1, k2k1);
        let c2d2 = _mm256_mulhi_epi16(v3, k1k2);
        // c in the low half.
        let c3 = _mm256_unpackhi_epi64(b_c3, b_c3);
        let c = _mm256_add_epi16(c3, _mm256_sub_epi16(c1d1, c2d2));
        // d in the high half.
        let du = _mm256_add_epi16(a_d3, _mm256_add_epi16(c1d1, c2d2));
        let d = _mm256_unpackhi_epi64(du, du);

        let ab = _mm256_unpacklo_epi64(a_d3, b_c3);
        let dc = _mm256_unpacklo_epi64(d, c);
        let tmp01 = _mm256_add_epi16(ab, dc); // a + d, b + c
        let tmp32 = _mm256_sub_epi16(ab, dc); // a - d, b - c
        (
            tmp01,
            _mm256_shuffle_epi32::<{ shuffle(1, 0, 3, 2) }>(tmp32),
        )
    };
    let transpose = |v01: __m256i, v23: __m256i| {
        // a00 a20 a01 a21   a02 a22 a03 a23
        let transpose_0 = _mm256_unpacklo_epi16(v01, v23);
        // a10 a30 a11 a31   a12 a32 a13 a33
        let transpose_1 = _mm256_unpackhi_epi16(v01, v23);
        (
            // a00 a10 a20 a30   a01 a11 a21 a31
            _mm256_unpacklo_epi16(transpose_0, transpose_1),
            // a02 a12 a22 a32   a03 a13 a23 a33
            _mm256_unpackhi_epi16(transpose_0, transpose_1),
        )
    };

    // Each block fills a register. The first halves go together, and the second
    // ones.
    let block0 = load_s16x16(input);
    let block1 = load_s16x16(&input[16..]);
    let in01 = _mm256_permute2x128_si256::<0x20>(block0, block1);
    let in23 = _mm256_permute2x128_si256::<0x31>(block0, block1);

    // Vertical pass and subsequent transpose.
    let (tmp01, tmp23) = pass(in01, in23, in01);
    let (t01, t23) = transpose(tmp01, tmp23);

    // Horizontal pass and subsequent transpose.
    let (tmp01, tmp23) = pass(t01, t23, _mm256_add_epi16(t01, zero_four));
    let (t01, t23) = transpose(_mm256_srai_epi16::<3>(tmp01), _mm256_srai_epi16::<3>(tmp23));

    // Add inverse transform to 'reference'.
    let sum01 = _mm256_add_epi16(load_rows_of_two(reference, 0), t01);
    let sum23 = _mm256_add_epi16(load_rows_of_two(reference, 2), t23);
    _mm256_packus_epi16(sum01, sum23)
}

#[inline]
#[target_feature(enable = "avx2")]
fn itransform_two(reference: &[u8], input: &[i16], dst: &mut [u8]) {
    let dst = &mut dst[..3 * BPS + 8];
    let rows = itransform_blocks::<0>(reference, input);
    let block0 = _mm256_castsi256_si128(rows);
    let block1 = _mm256_extracti128_si256::<1>(rows);
    let rows01 = _mm_unpacklo_epi32(block0, block1);
    let rows23 = _mm_unpackhi_epi32(block0, block1);
    store8(dst, rows01);
    store8(&mut dst[BPS..], _mm_unpackhi_epi64(rows01, rows01));
    store8(&mut dst[2 * BPS..], rows23);
    store8(&mut dst[3 * BPS..], _mm_unpackhi_epi64(rows23, rows23));
}

#[target_feature(enable = "avx2")]
fn itransform(reference: &[u8], input: &[i16], dst: &mut [u8], do_two: bool) {
    if do_two {
        itransform_two(reference, input, dst);
    } else {
        itransform_one(reference, input, dst);
    }
}

/// Two forward transforms: that of SSE2, with a block in each lane. Takes the
/// rows 0 and 1 of the sources, then 2 and 3, as `load_rows_of_two` gives them.
/// Gives the coefficients of the first block, then those of the second. No input
/// overflows.
#[inline]
#[target_feature(enable = "avx2")]
fn transform_two(src: [__m256i; 2], reference: &[u8]) -> (__m256i, __m256i) {
    let reference = &reference[..3 * BPS + 8];
    // Compute the difference.
    // 00 01 02 03   10 11 12 13
    let diff01 = _mm256_sub_epi16(src[0], load_rows_of_two(reference, 0));
    // 20 21 22 23   30 31 32 33
    let diff23 = _mm256_sub_epi16(src[1], load_rows_of_two(reference, 2));

    // First pass
    // Each constant is a pair, for the first and the second value of a sum.
    let pair = |first: i16, second: i16| {
        _mm256_set1_epi32(i32::from(first as u16) | (i32::from(second) << 16))
    };
    // 00 01 10 11 20 21 30 31
    // 03 02 13 12 23 22 33 32
    let s01 = _mm256_castps_si256(_mm256_shuffle_ps::<{ shuffle(2, 0, 2, 0) }>(
        _mm256_castsi256_ps(diff01),
        _mm256_castsi256_ps(diff23),
    ));
    let s23 = _mm256_castps_si256(_mm256_shuffle_ps::<{ shuffle(3, 1, 3, 1) }>(
        _mm256_castsi256_ps(diff01),
        _mm256_castsi256_ps(diff23),
    ));
    let s32 = _mm256_shufflehi_epi16::<{ shuffle(2, 3, 0, 1) }>(_mm256_shufflelo_epi16::<
        { shuffle(2, 3, 0, 1) },
    >(s23));
    // [d0 + d3 | d1 + d2 | ...] = [a0 a1 | a0' a1' | ... ]
    // [d0 - d3 | d1 - d2 | ...] = [a3 a2 | a3' a2' | ... ]
    let a01 = _mm256_add_epi16(s01, s32);
    let a32 = _mm256_sub_epi16(s01, s32);
    let tmp0 = _mm256_madd_epi16(a01, pair(8, 8)); // (a0 + a1) << 3
    let tmp2 = _mm256_madd_epi16(a01, pair(8, -8)); // (a0 - a1) << 3
    let tmp1 = _mm256_madd_epi16(a32, pair(5352, 2217));
    let tmp3 = _mm256_madd_epi16(a32, pair(2217, -5352));
    let tmp1 = _mm256_srai_epi32::<9>(_mm256_add_epi32(tmp1, _mm256_set1_epi32(1812)));
    let tmp3 = _mm256_srai_epi32::<9>(_mm256_add_epi32(tmp3, _mm256_set1_epi32(937)));
    // The columns 0 and 2 of the four rows, and 1 and 3.
    let s02 = _mm256_packs_epi32(tmp0, tmp2);
    let s13 = _mm256_packs_epi32(tmp1, tmp3);
    let s_lo = _mm256_unpacklo_epi16(s02, s13); // columns 0 1, for each row
    let s_hi = _mm256_unpackhi_epi16(s02, s13); // columns 2 3, for each row
    let v01 = _mm256_unpacklo_epi32(s_lo, s_hi); // rows 0 and 1
    let v23 = _mm256_unpackhi_epi32(s_lo, s_hi);
    let v32 = _mm256_shuffle_epi32::<{ shuffle(1, 0, 3, 2) }>(v23); // rows 3 and 2

    // Second pass
    // Same operations are done on the (0,3) and (1,2) pairs.
    // a3 = v0 - v3
    // a2 = v1 - v2
    let a32 = _mm256_sub_epi16(v01, v32);
    let a22 = _mm256_unpackhi_epi64(a32, a32);
    let b23 = _mm256_unpacklo_epi16(a22, a32);
    // f1 = ((a3 * 5352 + a2 * 2217 + 12000) >> 16)
    // f3 = ((a3 * 2217 - a2 * 5352 + 51000) >> 16)
    let c1 = _mm256_madd_epi16(b23, pair(2217, 5352));
    let c3 = _mm256_madd_epi16(b23, pair(-5352, 2217));
    // One too many, for g1 below.
    let d1 = _mm256_add_epi32(c1, _mm256_set1_epi32(12000 + (1 << 16)));
    let d3 = _mm256_add_epi32(c3, _mm256_set1_epi32(51000));
    let e1 = _mm256_srai_epi32::<16>(d1);
    let e3 = _mm256_srai_epi32::<16>(d3);
    let f1 = _mm256_packs_epi32(e1, e1);
    let f3 = _mm256_packs_epi32(e3, e3);
    // g1 = f1 + (a3 != 0);
    // The comparison gives -1 if a3 is zero, which takes off the one above.
    let g1 = _mm256_add_epi16(f1, _mm256_cmpeq_epi16(a32, _mm256_setzero_si256()));

    // a0 = v0 + v3
    // a1 = v1 + v2
    let a01 = _mm256_add_epi16(v01, v32);
    let a01_plus_7 = _mm256_add_epi16(a01, _mm256_set1_epi16(7));
    let a11 = _mm256_unpackhi_epi64(a01, a01);
    // d0 = (a0 + a1 + 7) >> 4;
    // d2 = (a0 - a1 + 7) >> 4;
    let d0 = _mm256_srai_epi16::<4>(_mm256_add_epi16(a01_plus_7, a11));
    let d2 = _mm256_srai_epi16::<4>(_mm256_sub_epi16(a01_plus_7, a11));

    // Half of the coefficients of each block, then the other half.
    let out01 = _mm256_unpacklo_epi64(d0, g1);
    let out23 = _mm256_unpacklo_epi64(d2, f3);
    (
        _mm256_permute2x128_si256::<0x20>(out01, out23),
        _mm256_permute2x128_si256::<0x31>(out01, out23),
    )
}

#[target_feature(enable = "avx2")]
fn ftransform2(src: &[u8], reference: &[u8], out: &mut [i16]) {
    let (src, out) = (&src[..3 * BPS + 8], &mut out[..32]);
    let src = [load_rows_of_two(src, 0), load_rows_of_two(src, 2)];
    let (block0, block1) = transform_two(src, reference);
    store_s16x16(out, block0);
    store_s16x16(&mut out[16..], block1);
}

//------------------------------------------------------------------------------
// Metric

/// The squares of the differences of 16-bit values, in pairs. The values are
/// bytes, so neither the differences nor the sums overflow.
#[inline]
#[target_feature(enable = "avx2")]
fn squares(a: __m256i, b: __m256i) -> __m256i {
    let diff = _mm256_sub_epi16(a, b);
    _mm256_madd_epi16(diff, diff)
}

#[inline]
#[target_feature(enable = "avx2")]
fn sse_16xn(a: &[u8], b: &[u8], height: usize) -> i32 {
    // One check for all the rows.
    let size = (height - 1) * BPS + 16;
    let (a, b) = (&a[..size], &b[..size]);
    let mut sum = _mm256_setzero_si256();
    for y in 0..height {
        let (a, b) = (load16_as_s16(&a[y * BPS..]), load16_as_s16(&b[y * BPS..]));
        sum = _mm256_add_epi32(sum, squares(a, b));
    }
    horizontal_add32b(add_lanes_epi32(sum))
}

#[target_feature(enable = "avx2")]
fn sse16x16(a: &[u8], b: &[u8]) -> i32 {
    sse_16xn(a, b, 16)
}

#[target_feature(enable = "avx2")]
fn sse16x8(a: &[u8], b: &[u8]) -> i32 {
    sse_16xn(a, b, 8)
}

#[target_feature(enable = "avx2")]
fn sse8x8(a: &[u8], b: &[u8]) -> i32 {
    let (a, b) = (&a[..7 * BPS + 8], &b[..7 * BPS + 8]);
    let mut sum = _mm256_setzero_si256();
    for y in [0, 2, 4, 6] {
        sum = _mm256_add_epi32(sum, squares(load_rows_of_two(a, y), load_rows_of_two(b, y)));
    }
    horizontal_add32b(add_lanes_epi32(sum))
}

#[target_feature(enable = "avx2")]
fn sse4x4(a: &[u8], b: &[u8]) -> i32 {
    // The sixteen pixels of a block.
    let block = |src: &[u8]| {
        let src = &src[..3 * BPS + 4];
        let rows01 = _mm_unpacklo_epi32(load4(src), load4(&src[BPS..]));
        let rows23 = _mm_unpacklo_epi32(load4(&src[2 * BPS..]), load4(&src[3 * BPS..]));
        _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(rows01, rows23))
    };
    horizontal_add32b(add_lanes_epi32(squares(block(a), block(b))))
}

#[target_feature(enable = "avx2")]
fn mean16x4(reference: &[u8], dc: &mut [u32; 4]) {
    let reference = &reference[..3 * BPS + 16];
    // `maddubs` takes the pixels as unsigned and the ones as signed. The sum of
    // two pixels is at most 510, and that of four rows of them 2040.
    let ones = _mm_set1_epi8(1);
    let row = |y: usize| _mm_maddubs_epi16(load16(&reference[y * BPS..]), ones);
    let sum = _mm_add_epi16(_mm_add_epi16(row(0), row(1)), _mm_add_epi16(row(2), row(3)));
    let sum = _mm_madd_epi16(sum, _mm_set1_epi16(1));
    // SAFETY: `dc` is four writable values, 16 bytes, and the store needs no
    // alignment.
    unsafe { _mm_storeu_si128(dc.as_mut_ptr().cast(), sum) }
}

//------------------------------------------------------------------------------
// Texture distortion

/// One Hadamard pass over four 4x4 blocks.
#[inline]
#[target_feature(enable = "avx2")]
fn hadamard_pass(tmp: [__m256i; 4]) -> [__m256i; 4] {
    let a0 = _mm256_add_epi16(tmp[0], tmp[2]);
    let a1 = _mm256_add_epi16(tmp[1], tmp[3]);
    let a2 = _mm256_sub_epi16(tmp[1], tmp[3]);
    let a3 = _mm256_sub_epi16(tmp[0], tmp[2]);
    [
        _mm256_add_epi16(a0, a1),
        _mm256_add_epi16(a3, a2),
        _mm256_sub_epi16(a3, a2),
        _mm256_sub_epi16(a0, a1),
    ]
}

/// Transposes the two 4x4 matrices of each lane, each four values of a row.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose_4x4_16b(v: [__m256i; 4]) -> [__m256i; 4] {
    // a00 a10 a01 a11   a02 a12 a03 a13
    // a20 a30 a21 a31   a22 a32 a23 a33
    // b00 b10 b01 b11   b02 b12 b03 b13
    // b20 b30 b21 b31   b22 b32 b23 b33
    let a01 = _mm256_unpacklo_epi16(v[0], v[1]);
    let a23 = _mm256_unpacklo_epi16(v[2], v[3]);
    let b01 = _mm256_unpackhi_epi16(v[0], v[1]);
    let b23 = _mm256_unpackhi_epi16(v[2], v[3]);
    // a00 a10 a20 a30   a01 a11 a21 a31
    // a02 a12 a22 a32   a03 a13 a23 a33
    // b00 b10 b20 b30   b01 b11 b21 b31
    // b02 b12 b22 b32   b03 b13 b23 b33
    let a_lo = _mm256_unpacklo_epi32(a01, a23);
    let a_hi = _mm256_unpackhi_epi32(a01, a23);
    let b_lo = _mm256_unpacklo_epi32(b01, b23);
    let b_hi = _mm256_unpackhi_epi32(b01, b23);
    [
        _mm256_unpacklo_epi64(a_lo, b_lo),
        _mm256_unpackhi_epi64(a_lo, b_lo),
        _mm256_unpacklo_epi64(a_hi, b_hi),
        _mm256_unpackhi_epi64(a_hi, b_hi),
    ]
}

/// The weighted difference of a block of each picture, in four parts, for the
/// two pairs of blocks of the lanes: a lane of `rows` holds four pixels of one
/// picture, then four of the other.
#[inline]
#[target_feature(enable = "avx2")]
fn ttransform(rows: [__m256i; 4], w: __m256i) -> __m256i {
    // The weights are symmetric, so the passes can go in any order.
    let b = hadamard_pass(transpose_4x4_16b(hadamard_pass(rows)));

    // The weights of the rows 0 and 1, and of 2 and 3, in both lanes.
    let w_0 = _mm256_permute2x128_si256::<0x00>(w, w);
    let w_8 = _mm256_permute2x128_si256::<0x11>(w, w);

    // Separate the transforms of the two pictures.
    let a_b0 = _mm256_abs_epi16(_mm256_unpacklo_epi64(b[0], b[1]));
    let a_b2 = _mm256_abs_epi16(_mm256_unpacklo_epi64(b[2], b[3]));
    let b_b0 = _mm256_abs_epi16(_mm256_unpackhi_epi64(b[0], b[1]));
    let b_b2 = _mm256_abs_epi16(_mm256_unpackhi_epi64(b[2], b[3]));
    // The absolute values are at most 16 * 255, so their differences can be
    // taken before the products.
    let diff0 = _mm256_madd_epi16(_mm256_sub_epi16(a_b0, b_b0), w_0);
    let diff2 = _mm256_madd_epi16(_mm256_sub_epi16(a_b2, b_b2), w_8);
    _mm256_add_epi32(diff0, diff2)
}

/// The sum of the distortions of 16 blocks, four at a time. As with the other
/// versions, the weights are below 32768.
#[target_feature(enable = "avx2")]
fn disto16x16(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    let (a, b) = (&a[..15 * BPS + 16], &b[..15 * BPS + 16]);
    let w = load_u16x16(w);
    // The distortions of four blocks each, as two parts to add, one in the same
    // place of the other half of its lane.
    let mut parts = [_mm256_setzero_si256(); 4];
    for (n, part) in parts.iter_mut().enumerate() {
        let mut low = [_mm256_setzero_si256(); 4];
        let mut high = low;
        for i in 0..4 {
            let at = (4 * n + i) * BPS;
            let (a, b) = (load16(&a[at..]), load16(&b[at..]));
            // Blocks 0 and 1, then 2 and 3, each lane with four pixels of `a`
            // and the four of `b`.
            low[i] = _mm256_cvtepu8_epi16(_mm_unpacklo_epi32(a, b));
            high[i] = _mm256_cvtepu8_epi16(_mm_unpackhi_epi32(a, b));
        }
        // Lanes: d0 d0 d2 d2   d1 d1 d3 d3
        *part = _mm256_hadd_epi32(ttransform(low, w), ttransform(high, w));
    }
    // The whole distortions of eight blocks, one in each place.
    let blocks0 = _mm256_hadd_epi32(parts[0], parts[1]);
    let blocks8 = _mm256_hadd_epi32(parts[2], parts[3]);
    let sum = _mm256_add_epi32(
        _mm256_srli_epi32::<5>(_mm256_abs_epi32(blocks0)),
        _mm256_srli_epi32::<5>(_mm256_abs_epi32(blocks8)),
    );
    horizontal_add32b(add_lanes_epi32(sum))
}

//------------------------------------------------------------------------------
// Quantization

/// Puts values in zigzag order.
#[inline]
#[target_feature(enable = "avx2")]
fn zigzag(v: __m256i) -> __m256i {
    // The re-ordering is:
    //    0 1 2 3 4 5 6 7 | 8  9 10 11 12 13 14 15
    // -> 0 1 4[8]5 2 3 6 | 9 12 13 10 [7]11 14 15
    // Only [8] and [7] come from the other lane.
    #[rustfmt::skip]
    let same_lane = _mm256_setr_epi8(
        0, 1, 2, 3, 8, 9, -1, -1, 10, 11, 4, 5, 6, 7, 12, 13,
        2, 3, 8, 9, 10, 11, 4, 5, -1, -1, 6, 7, 12, 13, 14, 15,
    );
    #[rustfmt::skip]
    let other_lane = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, 14, 15, -1, -1, -1, -1, -1, -1,
    );
    let swapped = _mm256_permute2x128_si256::<0x01>(v, v);
    _mm256_or_si256(
        _mm256_shuffle_epi8(v, same_lane),
        _mm256_shuffle_epi8(swapped, other_lane),
    )
}

/// The inverse of `zigzag`.
#[inline]
#[target_feature(enable = "avx2")]
fn unzigzag(v: __m256i) -> __m256i {
    #[rustfmt::skip]
    let same_lane = _mm256_setr_epi8(
        0, 1, 2, 3, 10, 11, 12, 13, 4, 5, 8, 9, 14, 15, -1, -1,
        -1, -1, 0, 1, 6, 7, 10, 11, 2, 3, 4, 5, 12, 13, 14, 15,
    );
    #[rustfmt::skip]
    let other_lane = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8, 9,
        6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let swapped = _mm256_permute2x128_si256::<0x01>(v, v);
    _mm256_or_si256(
        _mm256_shuffle_epi8(v, same_lane),
        _mm256_shuffle_epi8(swapped, other_lane),
    )
}

/// The number of 16-bit values that are not zero.
#[inline]
#[target_feature(enable = "avx2")]
fn count_non_zero(v: __m256i) -> i32 {
    // A pack keeps what is zero and what is not.
    let bytes = _mm_packs_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    horizontal_add8b(_mm_min_epu8(bytes, _mm_set1_epi8(1)))
}

/// Gives the levels, in their natural order.
///
/// Equal to the portable one for every coefficient, given a `zthresh` that
/// follows from `iq` and `bias`, sharpening below 32768 and products that fit in
/// 32 bits with the bias.
#[inline]
#[target_feature(enable = "avx2")]
fn do_quantize_block(
    input: &mut [i16; 16],
    out: &mut [i16; 16],
    sharpen: Option<&[u16; 16]>,
    mtx: &Vp8Matrix,
) -> __m256i {
    let in0 = load_s16x16(input);
    // coeff = abs(in) + sharpen, which is unsigned from here on.
    let mut coeff = _mm256_abs_epi16(in0);
    if let Some(sharpen) = sharpen {
        coeff = _mm256_add_epi16(coeff, load_u16x16(sharpen));
    }

    // out = (coeff * iQ + B) >> QFIX, with 32b precision
    let iq = load_u16x16(&mtx.iq);
    let product_h = _mm256_mulhi_epu16(coeff, iq);
    let product_l = _mm256_mullo_epi16(coeff, iq);
    // Within lanes: values 0 to 3 and 8 to 11, then 4 to 7 and 12 to 15.
    let out_0 = _mm256_unpacklo_epi16(product_l, product_h);
    let out_4 = _mm256_unpackhi_epi16(product_l, product_h);
    // The biases in the same order.
    let bias_0 = load_u32x8(&mtx.bias);
    let bias_8 = load_u32x8(&mtx.bias[8..]);
    let out_0 = _mm256_add_epi32(out_0, _mm256_permute2x128_si256::<0x20>(bias_0, bias_8));
    let out_4 = _mm256_add_epi32(out_4, _mm256_permute2x128_si256::<0x31>(bias_0, bias_8));
    const SHIFT: i32 = QFIX as i32;
    let out_0 = _mm256_srli_epi32::<SHIFT>(out_0);
    let out_4 = _mm256_srli_epi32::<SHIFT>(out_4);
    // At most 32767, so nothing saturates. The pack undoes the unpack.
    let level = _mm256_packs_epi32(out_0, out_4);
    // if (coeff > 2047) coeff = 2047
    let level = _mm256_min_epi16(level, _mm256_set1_epi16(MAX_LEVEL as i16));

    // Put the sign back. The bit keeps `sign` from clearing a level where the
    // input is zero, and leaves the signs as they are.
    let level = _mm256_sign_epi16(level, _mm256_or_si256(in0, _mm256_set1_epi16(1)));
    // in = out * Q
    store_s16x16(input, _mm256_mullo_epi16(level, load_u16x16(&mtx.q)));

    // zigzag the output before storing it.
    store_s16x16(out, zigzag(level));
    level
}

#[inline]
#[target_feature(enable = "avx2")]
fn any_non_zero(v: __m256i) -> bool {
    _mm256_testz_si256(v, v) == 0
}

#[target_feature(enable = "avx2")]
fn quantize_block(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    any_non_zero(do_quantize_block(input, out, Some(&mtx.sharpen), mtx))
}

#[target_feature(enable = "avx2")]
fn quantize_block_wht(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    any_non_zero(do_quantize_block(input, out, None, mtx))
}

#[target_feature(enable = "avx2")]
fn quantize2_blocks(input: &mut [i16; 32], out: &mut [i16; 32], mtx: &Vp8Matrix) -> [u8; 2] {
    let mut counts = [0; 2];
    let blocks = input
        .as_chunks_mut()
        .0
        .iter_mut()
        .zip(out.as_chunks_mut().0);
    for (count, (input, out)) in counts.iter_mut().zip(blocks) {
        let levels = do_quantize_block(input, out, Some(&mtx.sharpen), mtx);
        *count = count_non_zero(levels) as u8;
    }
    counts
}

//------------------------------------------------------------------------------
// SSIM / PSNR

#[target_feature(enable = "avx2")]
fn accumulate_sse(src1: &[u8], src2: &[u8]) -> u32 {
    let (chunks1, rest1) = src1.as_chunks::<16>();
    let (chunks2, rest2) = src2.as_chunks::<16>();
    let mut sum = _mm256_setzero_si256();
    for (a, b) in chunks1.iter().zip(chunks2) {
        sum = _mm256_add_epi32(sum, squares(load16_as_s16(a), load16_as_s16(b)));
    }
    let sum = horizontal_add32b(add_lanes_epi32(sum)) as u32;
    sum.wrapping_add(ssim::accumulate_sse(rest1, rest2))
}

/// The weights of two rows of the window in each entry, the last one alone.
const SSIM_WEIGHTS: [[u16; 16]; 4] = {
    const HAT: [u16; 8] = [1, 2, 3, 4, 3, 2, 1, 0];
    let mut weights = [[0; 16]; 4];
    let mut i = 0;
    while i < 4 * 16 {
        // The eighth row and the eighth column have no weight.
        weights[i / 16][i % 16] = HAT[i / 8] * HAT[i % 8];
        i += 1;
    }
    weights
};

#[target_feature(enable = "avx2")]
fn ssim_get(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> f64 {
    let zero = _mm256_setzero_si256();
    // Unsigned 16b sums. They cannot overflow even when added together: the
    // weights add up to 256, and the pixels are at most 255.
    let mut xm = zero;
    let mut ym = zero;
    // 32b sums
    let mut xxm = zero;
    let mut yym = zero;
    let mut xym = zero;
    for (n, weights) in SSIM_WEIGHTS.iter().enumerate() {
        let rows = |src: &[u8], stride: usize| {
            let row0 = load7(&src[2 * n * stride..]);
            let row1 = if n < 3 {
                load7(&src[(2 * n + 1) * stride..])
            } else {
                _mm_setzero_si128() // There are seven rows.
            };
            _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(row0, row1))
        };
        let (a, b) = (rows(src1, stride1), rows(src2, stride2));
        let w = load_u16x16(weights);
        let wa = _mm256_mullo_epi16(a, w); // at most 16 * 255
        let wb = _mm256_mullo_epi16(b, w);
        xm = _mm256_add_epi16(xm, wa);
        ym = _mm256_add_epi16(ym, wb);
        xxm = _mm256_add_epi32(xxm, _mm256_madd_epi16(a, wa));
        xym = _mm256_add_epi32(xym, _mm256_madd_epi16(a, wb));
        yym = _mm256_add_epi32(yym, _mm256_madd_epi16(b, wb));
    }
    let add16 = |v: __m256i| {
        horizontal_add16b(_mm_add_epi16(
            _mm256_castsi256_si128(v),
            _mm256_extracti128_si256::<1>(v),
        ))
    };
    let add32 = |v: __m256i| horizontal_add32b(add_lanes_epi32(v)) as u32;
    ssim_from_stats(&DistoStats {
        w: 0, // not used for a full window
        xm: add16(xm),
        ym: add16(ym),
        xxm: add32(xxm),
        xym: add32(xym),
        yym: add32(yym),
    })
}

//------------------------------------------------------------------------------
// The SSE2 and SSE4.1 kernels, compiled for AVX2

macro_rules! compile_again {
    ($name:ident = $module:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?) => {
        #[target_feature(enable = "avx2")]
        fn $name($($arg: $ty),*) $(-> $ret)? {
            super::$module::$name($($arg),*)
        }
    };
}

compile_again!(ftransform = sse2(s: &[u8], r: &[u8], o: &mut [i16]));
compile_again!(ftransform_wht = sse2(i: &[i16; 256], o: &mut [i16; 16]));
compile_again!(intra4_preds = sse41(d: &mut [u8], e: &[u8]));
compile_again!(intra16_preds = sse2(d: &mut [u8], l: Option<&[u8]>, t: Option<&[u8]>));
compile_again!(intra_chroma_preds = sse2(d: &mut [u8], l: Option<&[u8]>, t: Option<&[u8]>));
compile_again!(disto4x4 = sse41(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32);
compile_again!(get_residual_cost = sse2(c: usize, r: &Vp8Residual) -> i32);
compile_again!(last_non_zero = sse2(c: &[i16; 16]) -> i32);

//------------------------------------------------------------------------------
// All predictions of a 4x4 block

/// The source next to itself, as two predictions are next to each other: rows 0
/// and 1 in both lanes, then rows 2 and 3.
#[inline]
#[target_feature(enable = "avx2")]
fn load4x4_twice(src: &[u8]) -> [__m256i; 2] {
    let src = &src[..3 * BPS + 4];
    [load_rows_twice(src, 0), load_rows_twice(src, 2)]
}

#[target_feature(enable = "avx2")]
fn transform_modes(src: &[u8], preds: &[u8], out: &mut I4Coeffs) {
    let src = load4x4_twice(src);
    for (out, pair) in out.as_chunks_mut::<2>().0.iter_mut().zip(I4_PAIRS) {
        let (block0, block1) = transform_two(src, &preds[pair..]);
        store_s16x16(&mut out[0], block0);
        store_s16x16(&mut out[1], block1);
    }
}

/// The sum of the four 32-bit values of each lane.
#[inline]
#[target_feature(enable = "avx2")]
fn lane_sums(v: __m256i) -> __m128i {
    two_sums(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
}

/// The weighted sums of the absolute values of the transforms of two blocks, one
/// in each lane, in the lower two values. Takes the rows 0 and 1, then 2 and 3,
/// and the weights of the rows 0 and 1, then of 3 and 2, for both.
#[inline]
#[target_feature(enable = "avx2")]
fn weighted_sums(rows01: __m256i, rows23: __m256i, w: [__m256i; 2]) -> __m128i {
    // One pass over [v0 v1] and [v2 v3]. Gives the rows 0 and 1, then 3 and 2.
    let pass = |v01: __m256i, v23: __m256i| {
        let a01 = _mm256_add_epi16(v01, v23);
        let a32 = _mm256_sub_epi16(v01, v23);
        let a03 = _mm256_unpacklo_epi64(a01, a32);
        let a12 = _mm256_unpackhi_epi64(a01, a32);
        // [a0 + a1 | a3 + a2], [a0 - a1 | a3 - a2]
        (_mm256_add_epi16(a03, a12), _mm256_sub_epi16(a03, a12))
    };
    // The weights are symmetric, so the passes can go in any order.
    let (b01, b32) = pass(rows01, rows23);
    let b23 = _mm256_shuffle_epi32::<{ shuffle(1, 0, 3, 2) }>(b32);
    let transpose_0 = _mm256_unpacklo_epi16(b01, b23);
    let transpose_1 = _mm256_unpackhi_epi16(b01, b23);
    let (b01, b32) = pass(
        _mm256_unpacklo_epi16(transpose_0, transpose_1),
        _mm256_unpackhi_epi16(transpose_0, transpose_1),
    );
    lane_sums(_mm256_add_epi32(
        _mm256_madd_epi16(_mm256_abs_epi16(b01), w[0]),
        _mm256_madd_epi16(_mm256_abs_epi16(b32), w[1]),
    ))
}

/// As with the other versions, the weights are below 32768.
#[target_feature(enable = "avx2")]
fn score_modes(
    src: &[u8],
    preds: &[u8],
    coeffs: &I4Coeffs,
    weights: Option<&[u16; 16]>,
    out: &mut I4Scores,
) {
    let zero = _mm256_setzero_si256();
    let [src01, src23] = load4x4_twice(src);
    let texture = weights.map(|w| {
        let w = load_u16x16(w);
        let w = [
            _mm256_permute4x64_epi64::<{ shuffle(1, 0, 1, 0) }>(w),
            _mm256_permute4x64_epi64::<{ shuffle(2, 3, 2, 3) }>(w),
        ];
        (w, weighted_sums(src01, src23, w))
    });
    let samples = out.samples.as_chunks_mut::<2>().0.iter_mut();
    let sse = out.sse.as_chunks_mut::<2>().0.iter_mut();
    let disto = out.disto.as_chunks_mut::<2>().0.iter_mut();
    let pairs = coeffs.as_chunks::<2>().0.iter().zip(I4_PAIRS);
    for (((coeffs, pair), samples), (sse, disto)) in pairs.zip(samples).zip(sse.zip(disto)) {
        let blocks = itransform_blocks::<1>(&preds[pair..], coeffs.as_flattened());
        store16(
            samples[0].as_flattened_mut(),
            _mm256_castsi256_si128(blocks),
        );
        store16(
            samples[1].as_flattened_mut(),
            _mm256_extracti128_si256::<1>(blocks),
        );

        let rows01 = _mm256_unpacklo_epi8(blocks, zero);
        let rows23 = _mm256_unpackhi_epi8(blocks, zero);
        let sums = _mm256_add_epi32(squares(src01, rows01), squares(src23, rows23));
        store_two_s32(sse, lane_sums(sums));
        *disto = [0; 2];
        if let Some((w, source)) = texture {
            let diff = _mm_sub_epi32(weighted_sums(rows01, rows23, w), source);
            store_two_s32(disto, _mm_srli_epi32::<5>(_mm_abs_epi32(diff)));
        }
    }
}

/// The first eight modes in one vector, and the other two in the low values of
/// another one.
#[target_feature(enable = "avx2")]
fn bound_modes(
    nonzero: &[u8; NUM_BMODES],
    levels: &I4Coeffs,
    scores: &I4Scores,
    prices: &I4Prices,
    out: &mut I4Bounds,
) -> usize {
    let zero = _mm_setzero_si128();
    // Values in groups of four, so that none waits for the seven before it.
    let eight = |of: &dyn Fn(usize) -> i16| {
        let low = _mm_set_epi16(0, 0, 0, 0, of(3), of(2), of(1), of(0));
        let high = _mm_set_epi16(0, 0, 0, 0, of(7), of(6), of(5), of(4));
        _mm_unpacklo_epi64(low, high)
    };
    let two = |of: &dyn Fn(usize) -> i16| _mm_set_epi16(0, 0, 0, 0, 0, 0, of(9), of(8));
    let rate = |mode: usize| match prices.min_costs.get(usize::from(nonzero[mode])) {
        Some(&cost) => cost as i16,
        None => 0,
    };
    let dc = |mode: usize| levels[mode][0];
    let rates = [eight(&rate), two(&rate)];
    let dcs = [eight(&dc), two(&dc)];
    let last_two = i32::from(u16::from_le_bytes([nonzero[8], nonzero[9]]));
    let counts = [load8(nonzero), _mm_cvtsi32_si128(last_two)];
    let costs = prices.mode_costs;
    let last_two = i32::from(costs[8]) | i32::from(costs[9]) << 16;
    let costs = [load_u16(costs), _mm_cvtsi32_si128(last_two)];
    let (sse, disto) = (load_modes(&scores.sse), load_modes(&scores.disto));

    let lambda = _mm256_set1_epi32(prices.lambda);
    let tlambda = _mm256_set1_epi32(prices.tlambda);
    let modes = _mm256_set1_epi32(prices.modes as i32);
    let highest = _mm256_set1_epi32(i32::MAX);
    // Gives the least rate, the penalty, the spectral distortion, the least score
    // and the guess.
    let bound = |group: usize, penalties: __m256i, bits: __m256i| {
        let count = _mm256_cvtepu8_epi32(counts[group]);
        let min_rate = _mm256_cvtepu16_epi32(rates[group]);
        // The number of levels without the DC is one less if that is not zero.
        let no_dc = _mm256_cvtepi16_epi32(_mm_cmpeq_epi16(dcs[group], zero));
        let limit = _mm256_set1_epi32(FLATNESS_LIMIT_I4 as i32 + 2);
        let is_flat = _mm256_cmpgt_epi32(limit, _mm256_sub_epi32(count, no_dc));
        let penalty = _mm256_and_si256(is_flat, penalties);
        let rate = _mm256_add_epi32(_mm256_cvtepu16_epi32(costs[group]), min_rate);
        let rate = _mm256_add_epi32(rate, penalty);
        // Both are below 2^15: see `I4Scores` and `I4Prices`.
        let spectral = _mm256_madd_epi16(tlambda, disto[group]);
        let spectral = _mm256_add_epi32(spectral, _mm256_set1_epi32(128));
        let spectral = _mm256_srai_epi32::<8>(spectral);
        const { assert!(RD_DISTO_MULT == 256 && I4_LEVEL_GUESS == 256) };
        let distortion = _mm256_slli_epi32::<8>(_mm256_add_epi32(sse[group], spectral));
        let least = _mm256_add_epi32(_mm256_mullo_epi32(rate, lambda), distortion);
        let more = _mm256_madd_epi16(_mm256_slli_epi32::<8>(count), lambda);
        let is_in = _mm256_cmpeq_epi32(_mm256_and_si256(modes, bits), bits);
        let guess = _mm256_blendv_epi8(highest, _mm256_add_epi32(least, more), is_in);
        ([min_rate, penalty, spectral, least], guess)
    };
    const P: i32 = FLATNESS_PENALTY as i32;
    let (first, guess0) = bound(
        0,
        _mm256_setr_epi32(0, P, P, P, P, P, P, P),
        _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128),
    );
    // No mode has the highest bit.
    const NONE: i32 = i32::MIN;
    let (last, guess8) = bound(
        1,
        _mm256_set1_epi32(P),
        _mm256_setr_epi32(256, 512, NONE, NONE, NONE, NONE, NONE, NONE),
    );
    let all = [
        &mut out.min_rates,
        &mut out.penalties,
        &mut out.spectral,
        &mut out.least,
    ];
    for ((out, first), last) in all.into_iter().zip(first).zip(last) {
        store_modes(out, first, _mm256_castsi256_si128(last));
    }

    // The first one of the lowest.
    let lowest = _mm256_min_epi32(guess0, guess8);
    let lowest = _mm_min_epi32(
        _mm256_castsi256_si128(lowest),
        _mm256_extracti128_si256::<1>(lowest),
    );
    let lowest = _mm_min_epi32(lowest, _mm_shuffle_epi32::<{ shuffle(1, 0, 3, 2) }>(lowest));
    let lowest = _mm_min_epi32(lowest, _mm_shuffle_epi32::<{ shuffle(2, 3, 0, 1) }>(lowest));
    let lowest = _mm256_broadcastd_epi32(lowest);
    let equal = |guess: __m256i| {
        let equal = _mm256_cmpeq_epi32(guess, lowest);
        _mm256_movemask_ps(_mm256_castsi256_ps(equal)) as u32
    };
    let equal = equal(guess0) | equal(guess8) << 8;
    (equal.trailing_zeros() as usize).min(NUM_BMODES - 1)
}

#[target_feature(enable = "avx2")]
fn sse_modes(src: &[u8], preds: &[u8]) -> [i32; NUM_BMODES] {
    let [src01, src23] = load4x4_twice(src);
    let mut sse = [0; NUM_BMODES];
    for (sse, pair) in sse.as_chunks_mut::<2>().0.iter_mut().zip(I4_PAIRS) {
        let preds = &preds[pair..][..3 * BPS + 8];
        let sums = _mm256_add_epi32(
            squares(src01, load_rows_of_two(preds, 0)),
            squares(src23, load_rows_of_two(preds, 2)),
        );
        store_two_s32(sse, lane_sums(sums));
    }
    sse
}

//------------------------------------------------------------------------------
// Trellis quantisation

/// The same as the portable version.
#[target_feature(enable = "avx2")]
fn trellis_quantize_block(input: &mut [i16; 16], out: &mut [i16; 16], params: &Trellis) -> u32 {
    let mtx = params.mtx;
    let zero = _mm256_setzero_si256();
    let in0 = zigzag(load_s16x16(input));
    let v = _mm256_abs_epi16(in0);
    let coeff = _mm256_add_epi16(v, zigzag(load_u16x16(&mtx.sharpen)));
    // The product of 16 bits each, less its lower half. All steps but the first
    // are the same, so their order does not matter.
    const { assert!(QFIX == 17) };
    let level = _mm256_mulhi_epu16(coeff, load_u16x16(&mtx.iq));
    let level = _mm256_min_epu16(level, _mm256_set1_epi16(MAX_TWICE_LEVEL as i16));
    let mut block = TrellisCoeffs {
        coeffs: [0; 16],
        levels: [0; 16],
    };
    store_u16x16(&mut block.coeffs, coeff);
    store_u16x16(&mut block.levels, level);

    // The positions that are not zero, from the masks of those that are.
    let not_zero = |v: __m256i| {
        let zeros = _mm256_cmpeq_epi16(v, zero);
        let (low, high) = (
            _mm256_castsi256_si128(zeros),
            _mm256_extracti128_si256::<1>(zeros),
        );
        _mm_movemask_epi8(_mm_packs_epi16(low, high)) as u32 ^ 0xffff
    };
    // Not zero where the coefficient is above the threshold.
    let above = _mm256_subs_epu16(v, _mm256_set1_epi16((mtx.q[1] / 2) as i16));
    let positions = positions(params.first, not_zero(level), not_zero(above));

    let path = search(params, &block, positions);
    if path == 0 {
        *input = [0; 16];
        *out = [0; 16];
        return 0; // skip!
    }

    // The positions of the path.
    let coded = (path >> 16) & (0xffff << params.first);
    let bits = load_u16x16(&POSITION_BITS);
    // -1 in the positions of a set.
    let mask = |positions: u32| {
        _mm256_cmpeq_epi16(
            _mm256_and_si256(_mm256_set1_epi16(positions as i16), bits),
            bits,
        )
    };
    let level = _mm256_sub_epi16(_mm256_srli_epi16::<1>(level), mask(path)); // + 1 if set
    let level = _mm256_and_si256(level, mask(coded));
    let sign = _mm256_srai_epi16::<15>(in0);
    let level = _mm256_sub_epi16(_mm256_xor_si256(level, sign), sign);
    store_s16x16(out, level);
    store_s16x16(
        input,
        _mm256_mullo_epi16(unzigzag(level), load_u16x16(&mtx.q)),
    );
    count_non_zero(level) as u32
}

//------------------------------------------------------------------------------

/// The kernels. They need AVX2, and with it SSE4.1 and SSE2.
pub(super) const TABLE: EncDsp = EncDsp {
    itransform: kernel!(itransform(r: &[u8], i: &[i16], d: &mut [u8], two: bool)),
    ftransform: kernel!(ftransform(s: &[u8], r: &[u8], o: &mut [i16])),
    ftransform2: kernel!(ftransform2(s: &[u8], r: &[u8], o: &mut [i16])),
    ftransform_wht: kernel!(ftransform_wht(i: &[i16; 256], o: &mut [i16; 16])),
    pred_luma4: kernel!(intra4_preds(d: &mut [u8], e: &[u8])),
    pred_luma16: kernel!(intra16_preds(d: &mut [u8], l: Option<&[u8]>, t: Option<&[u8]>)),
    pred_chroma8: kernel!(intra_chroma_preds(d: &mut [u8], l: Option<&[u8]>, t: Option<&[u8]>)),
    sse16x16: kernel!(sse16x16(a: &[u8], b: &[u8]) -> i32),
    sse16x8: kernel!(sse16x8(a: &[u8], b: &[u8]) -> i32),
    sse8x8: kernel!(sse8x8(a: &[u8], b: &[u8]) -> i32),
    sse4x4: kernel!(sse4x4(a: &[u8], b: &[u8]) -> i32),
    tdisto4x4: kernel!(disto4x4(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32),
    tdisto16x16: kernel!(disto16x16(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32),
    mean16x4: kernel!(mean16x4(r: &[u8], d: &mut [u32; 4])),
    quantize_block: kernel!(quantize_block(i: &mut [i16; 16], o: &mut [i16; 16], m: &Vp8Matrix) -> bool),
    quantize2_blocks: kernel!(quantize2_blocks(i: &mut [i16; 32], o: &mut [i16; 32], m: &Vp8Matrix) -> [u8; 2]),
    quantize_block_wht: kernel!(quantize_block_wht(i: &mut [i16; 16], o: &mut [i16; 16], m: &Vp8Matrix) -> bool),
    trellis_quantize_block: kernel!(trellis_quantize_block(i: &mut [i16; 16], o: &mut [i16; 16], t: &Trellis) -> u32),
    transform_modes: kernel!(transform_modes(s: &[u8], p: &[u8], o: &mut I4Coeffs)),
    // Level with 256 bits on wide cores and well ahead on narrow ones.
    quantize_modes: super::sse41::TABLE.quantize_modes,
    score_modes: kernel!(score_modes(s: &[u8], p: &[u8], c: &I4Coeffs, w: Option<&[u16; 16]>, o: &mut I4Scores)),
    bound_modes: kernel!(bound_modes(n: &[u8; NUM_BMODES], l: &I4Coeffs, s: &I4Scores, p: &I4Prices, o: &mut I4Bounds) -> usize),
    sse_modes: kernel!(sse_modes(s: &[u8], p: &[u8]) -> [i32; NUM_BMODES]),
    // Likewise.
    collect_histogram: super::sse41::TABLE.collect_histogram,
    get_residual_cost: kernel!(get_residual_cost(c: usize, r: &Vp8Residual) -> i32),
    last_non_zero: kernel!(last_non_zero(c: &[i16; 16]) -> i32),
    ssim_get: kernel!(ssim_get(a: &[u8], s: usize, b: &[u8], t: usize) -> f64),
    accumulate_sse: kernel!(accumulate_sse(a: &[u8], b: &[u8]) -> u32),
};
