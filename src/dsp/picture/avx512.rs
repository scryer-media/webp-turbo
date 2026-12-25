//! What the AVX-512 kernels share: 512-bit loads and stores, and packing. A load or
//! a store takes a slice and an offset and checks the range before touching
//! memory. The `first` forms touch only the first `n` elements, for the end
//! of a row.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// A mask of the first `n` elements, all 64 of them from there on.
#[inline(always)]
pub(super) fn first(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1 << n) - 1 }
}

/// Where part `i` of a step starts and how many elements it has, if a part
/// has `size` and `left` remain from `at` on. A part past the end has none.
#[inline(always)]
pub(super) fn part(at: usize, left: usize, size: usize, i: usize) -> (usize, usize) {
    let start = (size * i).min(left);
    (at + start, (left - start).min(size))
}

macro_rules! access {
    ($load:ident, $store:ident, $elem:ty, $lanes:expr) => {
        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(super) fn $load(src: &[$elem], at: usize) -> __m512i {
            let src: &[$elem] = &src[at..at + $lanes];
            // SAFETY: `src` was just sliced to the 64 bytes the intrinsic
            // reads, and the unaligned form needs no alignment.
            unsafe { _mm512_loadu_si512(src.as_ptr().cast::<__m512i>()) }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(super) fn $store(dst: &mut [$elem], at: usize, value: __m512i) {
            let dst: &mut [$elem] = &mut dst[at..at + $lanes];
            // SAFETY: `dst` was just sliced to the 64 bytes the intrinsic
            // writes, and the unaligned form needs no alignment.
            unsafe { _mm512_storeu_si512(dst.as_mut_ptr().cast::<__m512i>(), value) }
        }
    };
}

access!(load_u8x64, store_u8x64, u8, 64);
access!(load_u16x32, store_u16x32, u16, 32);
access!(load_u32x16, store_u32x16, u32, 16);

/// Loads `n` bytes, at most 64. The other bytes are zero.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) fn load_first_u8(src: &[u8], at: usize, n: usize) -> __m512i {
    let src = &src[at..at + n.min(64)];
    // SAFETY: the mask has as many bits as `src` has elements, and elements
    // that are masked off are neither read nor able to fault.
    unsafe { _mm512_maskz_loadu_epi8(first(n), src.as_ptr().cast()) }
}

/// Loads `n` values, at most 32. The others are zero.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) fn load_first_u16(src: &[u16], at: usize, n: usize) -> __m512i {
    let src = &src[at..at + n.min(32)];
    // SAFETY: as in `load_first_u8`; the cast drops the bits past lane 31.
    unsafe { _mm512_maskz_loadu_epi16(first(n) as __mmask32, src.as_ptr().cast()) }
}

/// Loads `n` values, at most 16. The others are zero.
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn load_first_u32(src: &[u32], at: usize, n: usize) -> __m512i {
    let src = &src[at..at + n.min(16)];
    // SAFETY: as in `load_first_u8`; the cast drops the bits past lane 15.
    unsafe { _mm512_maskz_loadu_epi32(first(n) as __mmask16, src.as_ptr().cast()) }
}

/// Stores the first `n` bytes, at most 64.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) fn store_first_u8(dst: &mut [u8], at: usize, n: usize, value: __m512i) {
    store_masked_u8(dst, at, n, u64::MAX, value);
}

/// Stores those of the first `n` bytes, at most 64, that `mask` selects.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) fn store_masked_u8(
    dst: &mut [u8],
    at: usize,
    n: usize,
    mask: __mmask64,
    value: __m512i,
) {
    let dst = &mut dst[at..at + n.min(64)];
    // SAFETY: the mask selects no byte past the end of `dst`, and bytes that
    // are masked off are neither written nor able to fault.
    unsafe { _mm512_mask_storeu_epi8(dst.as_mut_ptr().cast(), first(n) & mask, value) }
}

/// Stores the first `n` values, at most 16.
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn store_first_u32(dst: &mut [u32], at: usize, n: usize, value: __m512i) {
    let dst = &mut dst[at..at + n.min(16)];
    // SAFETY: as in `store_masked_u8`; the cast drops the bits past lane 15.
    unsafe { _mm512_mask_storeu_epi32(dst.as_mut_ptr().cast(), first(n) as __mmask16, value) }
}

/// Packs 64 values of 32 bits, none of them over 0xff, to bytes.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) fn pack_64([a, b, c, d]: [__m512i; 4]) -> __m512i {
    let ab = _mm512_packs_epi32(a, b);
    let cd = _mm512_packs_epi32(c, d);
    // Packing works within each lane, which leaves in lane `i` the quarters
    // `i` of a, b, c and d, 4 bytes each.
    let abcd = _mm512_packus_epi16(ab, cd);
    let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    _mm512_permutexvar_epi32(order, abcd)
}

/// Loads `n` values, at most 32. The others are zero.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) fn load_first_s16(src: &[i16], at: usize, n: usize) -> __m512i {
    let src = &src[at..at + n.min(32)];
    // SAFETY: as in `load_first_u16`.
    unsafe { _mm512_maskz_loadu_epi16(first(n) as __mmask32, src.as_ptr()) }
}

/// Stores the first `n` values, at most 32.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) fn store_first_u16(dst: &mut [u16], at: usize, n: usize, value: __m512i) {
    let dst = &mut dst[at..at + n.min(32)];
    // SAFETY: as in `store_masked_u8`; the cast drops the bits past lane 31.
    unsafe { _mm512_mask_storeu_epi16(dst.as_mut_ptr().cast(), first(n) as __mmask32, value) }
}

/// Stores the first `n` values, at most 32.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) fn store_first_s16(dst: &mut [i16], at: usize, n: usize, value: __m512i) {
    let dst = &mut dst[at..at + n.min(32)];
    // SAFETY: as in `store_first_u16`.
    unsafe { _mm512_mask_storeu_epi16(dst.as_mut_ptr(), first(n) as __mmask32, value) }
}
