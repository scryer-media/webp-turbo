//! Loads and stores the NEON kernels share. Each takes a slice and an offset
//! and checks the range before touching memory.

use std::arch::aarch64::*;

macro_rules! load {
    ($name:ident, $elem:ty, $lanes:expr, $out:ty, $intrinsic:ident, $ptr:ty) => {
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) fn $name(src: &[$elem], at: usize) -> $out {
            let src: &[$elem] = &src[at..at + $lanes];
            // SAFETY: `src` was just sliced to the number of elements the
            // intrinsic reads, which needs no alignment beyond the element's.
            unsafe { $intrinsic(src.as_ptr().cast::<$ptr>()) }
        }
    };
}

macro_rules! store {
    ($name:ident, $elem:ty, $lanes:expr, $value:ty, $intrinsic:ident, $ptr:ty) => {
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) fn $name(dst: &mut [$elem], at: usize, value: $value) {
            let dst: &mut [$elem] = &mut dst[at..at + $lanes];
            // SAFETY: `dst` was just sliced to the number of elements the
            // intrinsic writes, which needs no alignment beyond the element's.
            unsafe { $intrinsic(dst.as_mut_ptr().cast::<$ptr>(), value) }
        }
    };
}

load!(load_u8x8, u8, 8, uint8x8_t, vld1_u8, u8);
load!(load_u8x16, u8, 16, uint8x16_t, vld1q_u8, u8);
load!(load_u8x8x3, u8, 24, uint8x8x3_t, vld3_u8, u8);
load!(load_u8x8x4, u8, 32, uint8x8x4_t, vld4_u8, u8);
load!(load_u8x16x3, u8, 48, uint8x16x3_t, vld3q_u8, u8);
load!(load_u8x16x4, u8, 64, uint8x16x4_t, vld4q_u8, u8);
load!(load_argb_x8, u32, 8, uint8x8x4_t, vld4_u8, u8);
load!(load_argb_x16, u32, 16, uint8x16x4_t, vld4q_u8, u8);
load!(load_u16x8, u16, 8, uint16x8_t, vld1q_u16, u16);
load!(load_u16x8x4, u16, 32, uint16x8x4_t, vld4q_u16, u16);
load!(load_u16x8_as_s16, u16, 8, int16x8_t, vld1q_s16, i16);
load!(load_s16x4, i16, 4, int16x4_t, vld1_s16, i16);
load!(load_s16x8, i16, 8, int16x8_t, vld1q_s16, i16);
load!(load_u32x4, u32, 4, uint32x4_t, vld1q_u32, u32);

store!(store_u8x8, u8, 8, uint8x8_t, vst1_u8, u8);
store!(store_u8x16, u8, 16, uint8x16_t, vst1q_u8, u8);
store!(store_u8x8x4, u8, 32, uint8x8x4_t, vst4_u8, u8);
store!(store_argb_x8, u32, 8, uint8x8x4_t, vst4_u8, u8);
store!(store_argb_x16, u32, 16, uint8x16x4_t, vst4q_u8, u8);
store!(store_u16x8, u16, 8, uint16x8_t, vst1q_u16, u16);
store!(store_u16x8x4, u16, 32, uint16x8x4_t, vst4q_u16, u16);
store!(store_s16x8, i16, 8, int16x8_t, vst1q_s16, i16);
store!(store_u32x4, u32, 4, uint32x4_t, vst1q_u32, u32);
