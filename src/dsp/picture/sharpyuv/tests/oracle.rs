//! Stands in for libwebp in the tests on WebAssembly, where the C library cannot
//! be built: the same functions, from the portable kernels. Other targets compare
//! those with libwebp.

use super::portable::KERNELS;

pub(super) fn sharp_yuv_update_y(
    reference: &[u16],
    src: &[u16],
    dst: &[u16],
    bit_depth: u32,
) -> (Vec<u16>, u64) {
    let mut out = dst.to_vec();
    let diff = (KERNELS.update_y)(reference, src, &mut out, bit_depth);
    (out, diff)
}

pub(super) fn sharp_yuv_update_rgb(reference: &[i16], src: &[i16], dst: &[i16]) -> Vec<i16> {
    let mut out = dst.to_vec();
    (KERNELS.update_rgb)(reference, src, &mut out);
    out
}

pub(super) fn sharp_yuv_filter_row(
    a: &[i16],
    b: &[i16],
    best_y: &[u16],
    bit_depth: u32,
) -> Vec<u16> {
    let mut out = vec![0; best_y.len()];
    (KERNELS.filter_row)(a, b, best_y, &mut out, bit_depth);
    out
}
