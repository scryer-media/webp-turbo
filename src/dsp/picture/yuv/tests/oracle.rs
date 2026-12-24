//! Stands in for libwebp in the tests on WebAssembly, where the C library cannot
//! be built: the same functions, from the portable kernels. Other targets compare
//! those with libwebp.

use super::portable::KERNELS;

pub(super) fn rgb24_to_y(rgb: &[u8], width: usize) -> Vec<u8> {
    let mut y = vec![0; width];
    (KERNELS.rgb24_to_y)(rgb, &mut y);
    y
}

pub(super) fn bgr24_to_y(bgr: &[u8], width: usize) -> Vec<u8> {
    let mut y = vec![0; width];
    (KERNELS.bgr24_to_y)(bgr, &mut y);
    y
}

pub(super) fn argb_to_y(argb: &[u32]) -> Vec<u8> {
    let mut y = vec![0; argb.len()];
    (KERNELS.argb_to_y)(argb, &mut y);
    y
}

pub(super) fn argb_to_uv(argb: &[u32], u: &mut [u8], v: &mut [u8], do_store: bool) {
    (KERNELS.argb_to_uv)(argb, u, v, do_store);
}

pub(super) fn rgba32_to_uv(rgba: &[u16], width: usize) -> (Vec<u8>, Vec<u8>) {
    let (mut u, mut v) = (vec![0; width], vec![0; width]);
    (KERNELS.rgba32_to_uv)(rgba, &mut u, &mut v);
    (u, v)
}
