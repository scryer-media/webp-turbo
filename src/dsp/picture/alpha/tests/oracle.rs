//! Stands in for libwebp in the tests on WebAssembly, where the C library cannot
//! be built: the same functions, from the portable kernels. Other targets compare
//! those with libwebp.

use super::portable::KERNELS;

pub(super) fn mult_argb_row(argb: &[u32], inverse: bool) -> Vec<u32> {
    let mut out = argb.to_vec();
    (KERNELS.mult_argb_row)(&mut out, inverse);
    out
}

pub(super) fn mult_row(row: &[u8], alpha: &[u8], inverse: bool) -> Vec<u8> {
    let mut out = row.to_vec();
    (KERNELS.mult_row)(&mut out, alpha, inverse);
    out
}

pub(super) fn apply_alpha_multiply(
    rgba: &[u8],
    alpha_first: bool,
    width: usize,
    height: usize,
    stride: usize,
) -> Vec<u8> {
    let mut out = rgba.to_vec();
    (KERNELS.apply_alpha_multiply)(&mut out, alpha_first, width, height, stride);
    out
}

pub(super) fn apply_alpha_multiply_4444(
    rgba4444: &[u8],
    width: usize,
    height: usize,
    stride: usize,
) -> Vec<u8> {
    let mut out = rgba4444.to_vec();
    (KERNELS.apply_alpha_multiply_4444)(&mut out, width, height, stride);
    out
}

pub(super) fn dispatch_alpha(
    alpha: &[u8],
    width: usize,
    height: usize,
    dst: &[u8],
) -> (Vec<u8>, bool) {
    let mut out = dst.to_vec();
    let mask = (KERNELS.dispatch_alpha)(alpha, width, width, height, &mut out, 4 * width);
    (out, mask)
}

pub(super) fn dispatch_alpha_to_green(alpha: &[u8], width: usize, height: usize) -> Vec<u32> {
    let mut out = vec![0; width * height];
    (KERNELS.dispatch_alpha_to_green)(alpha, width, width, height, &mut out, width);
    out
}

pub(super) fn extract_green(argb: &[u32]) -> Vec<u8> {
    argb.iter().map(|p| (p >> 8) as u8).collect()
}

pub(super) fn alpha_replace(argb: &[u32], color: u32) -> Vec<u32> {
    let mut out = argb.to_vec();
    (KERNELS.alpha_replace)(&mut out, color);
    out
}
