//! The SSE instructions that the kernels use, made of those of WebAssembly's
//! `simd128`.
//!
//! Both have vectors of 128 bits, and most instructions of the one are an
//! instruction of the other. So the SSE2 and SSE4.1 kernels are also those for
//! WebAssembly, but for those that take the most time, which files named `wasm.rs`
//! have in a form of their own.
//! Each function here has the name and the result of the one in
//! `std::arch::x86_64`, for all arguments but those that its documentation
//! names.
//!
//! These functions need no `target_feature`: this module exists only when the
//! whole crate is compiled for `simd128`.

use std::arch::wasm32::*;

/// 128 bits of integers.
#[allow(non_camel_case_types)]
pub(crate) type __m128i = v128;

/// 128 bits of floating-point numbers.
#[allow(non_camel_case_types)]
pub(crate) type __m128 = v128;

//------------------------------------------------------------------------------
// Memory

/// # Safety
///
/// 16 bytes are readable at `p`.
#[inline(always)]
pub(crate) unsafe fn _mm_loadu_si128(p: *const __m128i) -> __m128i {
    // SAFETY: the caller vouches for the bytes; the load takes any alignment.
    unsafe { v128_load(p) }
}

/// # Safety
///
/// 16 bytes are writable at `p`.
#[inline(always)]
pub(crate) unsafe fn _mm_storeu_si128(p: *mut __m128i, v: __m128i) {
    // SAFETY: the caller vouches for the bytes; the store takes any alignment.
    unsafe { v128_store(p, v) }
}

/// # Safety
///
/// 8 bytes are readable at `p`.
#[inline(always)]
pub(crate) unsafe fn _mm_loadl_epi64(p: *const __m128i) -> __m128i {
    // SAFETY: the caller vouches for the bytes; the load takes any alignment.
    unsafe { v128_load64_zero(p.cast()) }
}

/// # Safety
///
/// 8 bytes are writable at `p`.
#[inline(always)]
pub(crate) unsafe fn _mm_storel_epi64(p: *mut __m128i, v: __m128i) {
    // SAFETY: the caller vouches for the bytes; the store takes any alignment.
    unsafe { v128_store64_lane::<0>(v, p.cast()) }
}

//------------------------------------------------------------------------------
// One instruction for one

/// Names for functions of two vectors, or of one.
macro_rules! same {
    ($($name:ident($($arg:ident),+) = $function:ident;)*) => {$(
        #[inline(always)]
        pub(crate) fn $name($($arg: __m128i),+) -> __m128i {
            $function($($arg),+)
        }
    )*};
}

same! {
    _mm_and_si128(a, b) = v128_and;
    _mm_or_si128(a, b) = v128_or;
    _mm_xor_si128(a, b) = v128_xor;

    _mm_add_epi8(a, b) = i8x16_add;
    _mm_add_epi16(a, b) = i16x8_add;
    _mm_add_epi32(a, b) = i32x4_add;
    _mm_add_epi64(a, b) = i64x2_add;
    _mm_adds_epi8(a, b) = i8x16_add_sat;
    _mm_adds_epi16(a, b) = i16x8_add_sat;
    _mm_adds_epu8(a, b) = u8x16_add_sat;
    _mm_adds_epu16(a, b) = u16x8_add_sat;
    _mm_sub_epi8(a, b) = i8x16_sub;
    _mm_sub_epi16(a, b) = i16x8_sub;
    _mm_sub_epi32(a, b) = i32x4_sub;
    _mm_sub_epi64(a, b) = i64x2_sub;
    _mm_subs_epi8(a, b) = i8x16_sub_sat;
    _mm_subs_epi16(a, b) = i16x8_sub_sat;
    _mm_subs_epu8(a, b) = u8x16_sub_sat;
    _mm_subs_epu16(a, b) = u16x8_sub_sat;
    _mm_avg_epu8(a, b) = u8x16_avgr;
    _mm_abs_epi16(a) = i16x8_abs;

    _mm_mullo_epi16(a, b) = i16x8_mul;
    _mm_mullo_epi32(a, b) = i32x4_mul;
    _mm_madd_epi16(a, b) = i32x4_dot_i16x8;

    _mm_min_epu8(a, b) = u8x16_min;
    _mm_max_epu8(a, b) = u8x16_max;
    _mm_min_epi16(a, b) = i16x8_min;
    _mm_max_epi16(a, b) = i16x8_max;
    _mm_cmpeq_epi8(a, b) = i8x16_eq;
    _mm_cmpeq_epi16(a, b) = i16x8_eq;
    _mm_cmpeq_epi32(a, b) = i32x4_eq;
    _mm_cmpgt_epi16(a, b) = i16x8_gt;
    _mm_cmpgt_epi32(a, b) = i32x4_gt;

    _mm_packs_epi16(a, b) = i8x16_narrow_i16x8;
    _mm_packus_epi16(a, b) = u8x16_narrow_i16x8;
    _mm_packs_epi32(a, b) = i16x8_narrow_i32x4;
    _mm_cvtepu8_epi16(a) = u16x8_extend_low_u8x16;

    _mm_div_ps(a, b) = f32x4_div;
    _mm_cvtepi32_ps(a) = f32x4_convert_i32x4;
}

/// Not the same as in SSE for what is not in the range of an `i32`.
#[inline(always)]
pub(crate) fn _mm_cvttps_epi32(a: __m128) -> __m128i {
    i32x4_trunc_sat_f32x4(a)
}

/// Only for indices below 16 and from 128 on: the others make zeros here, and not
/// in SSSE3.
#[inline(always)]
pub(crate) fn _mm_shuffle_epi8(a: __m128i, index: __m128i) -> __m128i {
    u8x16_swizzle(a, index)
}

/// As in SSE, `!a & b`.
#[inline(always)]
pub(crate) fn _mm_andnot_si128(a: __m128i, b: __m128i) -> __m128i {
    v128_andnot(b, a)
}

#[inline(always)]
pub(crate) fn _mm_movemask_epi8(a: __m128i) -> i32 {
    i8x16_bitmask(a).into()
}

#[inline(always)]
pub(crate) fn _mm_castsi128_ps(a: __m128i) -> __m128 {
    a
}

#[inline(always)]
pub(crate) fn _mm_castps_si128(a: __m128) -> __m128i {
    a
}

//------------------------------------------------------------------------------
// Constants and single lanes

#[inline(always)]
pub(crate) fn _mm_setzero_si128() -> __m128i {
    i64x2_splat(0)
}

#[inline(always)]
pub(crate) fn _mm_set1_epi8(a: i8) -> __m128i {
    i8x16_splat(a)
}

#[inline(always)]
pub(crate) fn _mm_set1_epi16(a: i16) -> __m128i {
    i16x8_splat(a)
}

#[inline(always)]
pub(crate) fn _mm_set1_epi32(a: i32) -> __m128i {
    i32x4_splat(a)
}

#[inline(always)]
pub(crate) fn _mm_set1_ps(a: f32) -> __m128 {
    f32x4_splat(a)
}

/// Functions that take each lane, named from the first and from the last.
macro_rules! set {
    ($($forward:ident? $backward:ident = $function:ident: $lane:ty,
        [$($arg:ident)+], [$($reversed:ident)+];)*) => {$(
        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        pub(crate) fn $forward($($arg: $lane),+) -> __m128i {
            $function($($arg),+)
        }

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        pub(crate) fn $backward($($reversed: $lane),+) -> __m128i {
            $function($($arg),+)
        }
    )*};
}

set! {
    _mm_setr_epi8? _mm_set_epi8 = i8x16: i8,
        [a b c d e f g h i j k l m n o p], [p o n m l k j i h g f e d c b a];
    _mm_setr_epi32? _mm_set_epi32 = i32x4: i32, [a b c d], [d c b a];
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn _mm_set_epi16(
    h: i16,
    g: i16,
    f: i16,
    e: i16,
    d: i16,
    c: i16,
    b: i16,
    a: i16,
) -> __m128i {
    i16x8(a, b, c, d, e, f, g, h)
}

#[inline(always)]
pub(crate) fn _mm_cvtsi32_si128(a: i32) -> __m128i {
    i32x4(a, 0, 0, 0)
}

#[inline(always)]
pub(crate) fn _mm_cvtsi128_si32(a: __m128i) -> i32 {
    i32x4_extract_lane::<0>(a)
}

/// The lower half, with zeros for the upper one.
#[inline(always)]
pub(crate) fn _mm_move_epi64(a: __m128i) -> __m128i {
    i64x2_shuffle::<0, 2>(a, i64x2_splat(0))
}

#[inline(always)]
pub(crate) fn _mm_extract_epi8<const LANE: i32>(a: __m128i) -> i32 {
    u8s(a)[LANE as usize].into()
}

#[inline(always)]
pub(crate) fn _mm_extract_epi16<const LANE: i32>(a: __m128i) -> i32 {
    u16s(a)[LANE as usize].into()
}

#[inline(always)]
pub(crate) fn _mm_insert_epi16<const LANE: i32>(a: __m128i, value: i32) -> __m128i {
    let mut lanes = u16s(a);
    lanes[LANE as usize] = value as u16;
    from_u16s(lanes)
}

//------------------------------------------------------------------------------
// Shifts by less than the bits of a lane

macro_rules! shifts {
    ($($name:ident = $function:ident, $bits:expr;)*) => {$(
        #[inline(always)]
        pub(crate) fn $name<const BY: i32>(a: __m128i) -> __m128i {
            const { assert!(BY >= 0 && BY < $bits) };
            $function(a, BY as u32)
        }
    )*};
}

shifts! {
    _mm_slli_epi16 = i16x8_shl, 16;
    _mm_slli_epi32 = i32x4_shl, 32;
    _mm_slli_epi64 = i64x2_shl, 64;
    _mm_srli_epi16 = u16x8_shr, 16;
    _mm_srli_epi32 = u32x4_shr, 32;
    _mm_srli_epi64 = u64x2_shr, 64;
    _mm_srai_epi16 = i16x8_shr, 16;
    _mm_srai_epi32 = i32x4_shr, 32;
}

//------------------------------------------------------------------------------
// Moving lanes

macro_rules! unpack {
    ($($name:ident = $function:ident::<$($lane:literal),+>;)*) => {$(
        #[inline(always)]
        pub(crate) fn $name(a: __m128i, b: __m128i) -> __m128i {
            $function::<$($lane),+>(a, b)
        }
    )*};
}

unpack! {
    _mm_unpacklo_epi8 =
        i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>;
    _mm_unpackhi_epi8 =
        i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>;
    _mm_unpacklo_epi16 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>;
    _mm_unpackhi_epi16 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>;
    _mm_unpacklo_epi32 = i32x4_shuffle::<0, 4, 1, 5>;
    _mm_unpackhi_epi32 = i32x4_shuffle::<2, 6, 3, 7>;
    _mm_unpacklo_epi64 = i64x2_shuffle::<0, 2>;
    _mm_unpackhi_epi64 = i64x2_shuffle::<1, 3>;
}

// The shuffles of `std::arch::wasm32` take each lane as a constant, which a
// constant of the caller cannot be split into. Moving the lanes of an array
// compiles to the same instruction.

#[inline(always)]
fn u8s(a: v128) -> [u8; 16] {
    // SAFETY: both types are 16 bytes, and any bytes are valid for both.
    unsafe { std::mem::transmute(a) }
}

#[inline(always)]
fn from_u8s(a: [u8; 16]) -> v128 {
    // SAFETY: as in `u8s`.
    unsafe { std::mem::transmute(a) }
}

#[inline(always)]
fn u16s(a: v128) -> [u16; 8] {
    // SAFETY: as in `u8s`.
    unsafe { std::mem::transmute(a) }
}

#[inline(always)]
fn from_u16s(a: [u16; 8]) -> v128 {
    // SAFETY: as in `u8s`.
    unsafe { std::mem::transmute(a) }
}

#[inline(always)]
fn u32s(a: v128) -> [u32; 4] {
    // SAFETY: as in `u8s`.
    unsafe { std::mem::transmute(a) }
}

/// The position that the two bits of `picks` for `lane` name.
#[inline(always)]
const fn pick(picks: i32, lane: u32) -> usize {
    (picks >> (2 * lane) & 3) as usize
}

#[inline(always)]
pub(crate) fn _mm_shuffle_epi32<const PICKS: i32>(a: __m128i) -> __m128i {
    _mm_shuffle_ps::<PICKS>(a, a)
}

#[inline(always)]
pub(crate) fn _mm_shuffle_ps<const PICKS: i32>(a: __m128, b: __m128) -> __m128 {
    let (a, b) = (u32s(a), u32s(b));
    u32x4(
        a[pick(PICKS, 0)],
        a[pick(PICKS, 1)],
        b[pick(PICKS, 2)],
        b[pick(PICKS, 3)],
    )
}

#[inline(always)]
pub(crate) fn _mm_shufflelo_epi16<const PICKS: i32>(a: __m128i) -> __m128i {
    let a = u16s(a);
    u16x8(
        a[pick(PICKS, 0)],
        a[pick(PICKS, 1)],
        a[pick(PICKS, 2)],
        a[pick(PICKS, 3)],
        a[4],
        a[5],
        a[6],
        a[7],
    )
}

#[inline(always)]
pub(crate) fn _mm_shufflehi_epi16<const PICKS: i32>(a: __m128i) -> __m128i {
    let a = u16s(a);
    u16x8(
        a[0],
        a[1],
        a[2],
        a[3],
        a[4 + pick(PICKS, 0)],
        a[4 + pick(PICKS, 1)],
        a[4 + pick(PICKS, 2)],
        a[4 + pick(PICKS, 3)],
    )
}

/// Bytes `BY..BY + 16` of `b` followed by `a`.
#[inline(always)]
pub(crate) fn _mm_alignr_epi8<const BY: i32>(a: __m128i, b: __m128i) -> __m128i {
    const { assert!(BY >= 0 && BY <= 16) };
    let (a, b) = (u8s(a), u8s(b));
    from_u8s(std::array::from_fn(|i| {
        let from = i + BY as usize;
        if from < 16 { b[from] } else { a[from % 16] }
    }))
}

#[inline(always)]
pub(crate) fn _mm_srli_si128<const BY: i32>(a: __m128i) -> __m128i {
    _mm_alignr_epi8::<BY>(i64x2_splat(0), a)
}

#[inline(always)]
pub(crate) fn _mm_slli_si128<const BY: i32>(a: __m128i) -> __m128i {
    const { assert!(BY >= 0 && BY <= 16) };
    let a = u8s(a);
    from_u8s(std::array::from_fn(|i| {
        let by = BY as usize;
        if i < by { 0 } else { a[i - by] }
    }))
}

/// Lanes of `b` where a bit of `PICKS` is set, and of `a` elsewhere.
#[inline(always)]
pub(crate) fn _mm_blend_epi16<const PICKS: i32>(a: __m128i, b: __m128i) -> __m128i {
    let (a, b) = (u16s(a), u16s(b));
    from_u16s(std::array::from_fn(|i| {
        if PICKS >> i & 1 == 1 { b[i] } else { a[i] }
    }))
}

/// Bytes of `b` where the highest bit of the one in `mask` is set, and of `a`
/// elsewhere.
#[inline(always)]
pub(crate) fn _mm_blendv_epi8(a: __m128i, b: __m128i, mask: __m128i) -> __m128i {
    v128_bitselect(b, a, i8x16_shr(mask, 7))
}

//------------------------------------------------------------------------------
// Without an instruction of their own

/// The upper halves of the products.
#[inline(always)]
pub(crate) fn _mm_mulhi_epi16(a: __m128i, b: __m128i) -> __m128i {
    let (low, high) = (i32x4_extmul_low_i16x8(a, b), i32x4_extmul_high_i16x8(a, b));
    i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(low, high)
}

#[inline(always)]
pub(crate) fn _mm_mulhi_epu16(a: __m128i, b: __m128i) -> __m128i {
    let (low, high) = (u32x4_extmul_low_u16x8(a, b), u32x4_extmul_high_u16x8(a, b));
    i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(low, high)
}

/// The products of lanes 0 and 2, in 64 bits.
#[inline(always)]
pub(crate) fn _mm_mul_epu32(a: __m128i, b: __m128i) -> __m128i {
    let even = |v| i32x4_shuffle::<0, 2, 0, 2>(v, v);
    u64x2_extmul_low_u32x4(even(a), even(b))
}

/// The sums of the absolute differences of the bytes of each half.
#[inline(always)]
pub(crate) fn _mm_sad_epu8(a: __m128i, b: __m128i) -> __m128i {
    let sums = pixel_distances(a, b);
    v128_and(
        i64x2_add(sums, u64x2_shr(sums, 32)),
        i64x2_splat(0xffff_ffff),
    )
}

#[inline(always)]
pub(crate) fn _mm_hadd_epi32(a: __m128i, b: __m128i) -> __m128i {
    i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(a, b),
        i32x4_shuffle::<1, 3, 5, 7>(a, b),
    )
}

/// `a`, negated where `b` is negative and 0 where `b` is.
#[inline(always)]
pub(crate) fn _mm_sign_epi16(a: __m128i, b: __m128i) -> __m128i {
    let negative = i16x8_shr(b, 15);
    let a = i16x8_sub(v128_xor(a, negative), negative);
    v128_andnot(a, i16x8_eq(b, i16x8_splat(0)))
}

//------------------------------------------------------------------------------
// What SSE has no instruction for
//
// Kernels use these in place of several of the functions above.

/// The sums of the absolute differences of every four bytes.
#[inline(always)]
pub(crate) fn pixel_distances(a: __m128i, b: __m128i) -> __m128i {
    let differences = v128_or(u8x16_sub_sat(a, b), u8x16_sub_sat(b, a));
    u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(differences))
}

/// The products of the lower and of the upper four lanes.
#[inline(always)]
pub(crate) fn products_epu16(a: __m128i, b: __m128i) -> [__m128i; 2] {
    [u32x4_extmul_low_u16x8(a, b), u32x4_extmul_high_u16x8(a, b)]
}

/// The highest bits of the lanes.
#[inline(always)]
pub(crate) fn movemask_epi16(a: __m128i) -> u64 {
    i16x8_bitmask(a).into()
}
