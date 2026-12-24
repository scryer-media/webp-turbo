//! 256-bit loads and stores the AVX2 kernels share. Each takes a slice and an
//! offset and checks the range before touching memory.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

macro_rules! access {
    ($load:ident, $store:ident, $elem:ty, $lanes:expr) => {
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn $load(src: &[$elem], at: usize) -> __m256i {
            let src: &[$elem] = &src[at..at + $lanes];
            // SAFETY: `src` was just sliced to the 32 bytes the intrinsic
            // reads, and the unaligned form needs no alignment.
            unsafe { _mm256_loadu_si256(src.as_ptr().cast::<__m256i>()) }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn $store(dst: &mut [$elem], at: usize, value: __m256i) {
            let dst: &mut [$elem] = &mut dst[at..at + $lanes];
            // SAFETY: `dst` was just sliced to the 32 bytes the intrinsic
            // writes, and the unaligned form needs no alignment.
            unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast::<__m256i>(), value) }
        }
    };
}

access!(load_u8x32, store_u8x32, u8, 32);
access!(load_u16x16, store_u16x16, u16, 16);
access!(load_s16x16, store_s16x16, i16, 16);
access!(load_u32x8, store_u32x8, u32, 8);
