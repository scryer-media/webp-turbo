//! Loads and stores the x86 kernels share. Each takes a slice and an offset
//! and checks the range before touching memory.

use crate::dsp::sse::*;

macro_rules! access {
    ($load:ident, $store:ident, $elem:ty, $lanes:expr, $loader:ident, $storer:ident) => {
        #[inline]
        #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
        pub(super) fn $load(src: &[$elem], at: usize) -> __m128i {
            let src: &[$elem] = &src[at..at + $lanes];
            // SAFETY: `src` was just sliced to the number of bytes the
            // intrinsic reads, and the unaligned form needs no alignment.
            unsafe { $loader(src.as_ptr().cast::<__m128i>()) }
        }

        #[inline]
        #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
        pub(super) fn $store(dst: &mut [$elem], at: usize, value: __m128i) {
            let dst: &mut [$elem] = &mut dst[at..at + $lanes];
            // SAFETY: `dst` was just sliced to the number of bytes the
            // intrinsic writes, and the unaligned form needs no alignment.
            unsafe { $storer(dst.as_mut_ptr().cast::<__m128i>(), value) }
        }
    };
}

access!(
    load_u8x8,
    store_u8x8,
    u8,
    8,
    _mm_loadl_epi64,
    _mm_storel_epi64
);
access!(
    load_u8x16,
    store_u8x16,
    u8,
    16,
    _mm_loadu_si128,
    _mm_storeu_si128
);
access!(
    load_u16x8,
    store_u16x8,
    u16,
    8,
    _mm_loadu_si128,
    _mm_storeu_si128
);
access!(
    load_s16x4,
    store_s16x4,
    i16,
    4,
    _mm_loadl_epi64,
    _mm_storel_epi64
);
access!(
    load_s16x8,
    store_s16x8,
    i16,
    8,
    _mm_loadu_si128,
    _mm_storeu_si128
);
access!(
    load_u32x2,
    store_u32x2,
    u32,
    2,
    _mm_loadl_epi64,
    _mm_storel_epi64
);
access!(
    load_u32x4,
    store_u32x4,
    u32,
    4,
    _mm_loadu_si128,
    _mm_storeu_si128
);
