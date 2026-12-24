//! The lossy decoder's kernels for x86 AVX2.
//!
//! They are the SSE2 ones, compiled again so that they get the three-operand
//! instructions and the broadcasts. The loop filters work on rows of sixteen
//! pixels, one edge after the other as each reads what the one before it wrote,
//! so 256 bits do not help them. Two kernels were slower with 256 bits, on wide
//! cores and on narrow ones: the transform of two blocks with one in each
//! 128-bit lane, and the 16x16 TrueMotion predictor with two rows at once. What
//! is saved in arithmetic is less than it costs to bring the lanes together and
//! apart. The predictors are not here at all: on wide cores the broadcast of a
//! byte or a word costs more than the shuffles it replaces.

use super::{DecDsp, sse2};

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
    transform_two(coeffs: &[i16; 32], dst: &mut [u8], off: usize);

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
}
