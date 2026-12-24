//! Stands in for libwebp in the tests on WebAssembly, where the C library cannot
//! be built: the same functions, from the portable kernels. Other targets compare
//! those with libwebp.

use super::portable::KERNELS;

pub(super) fn rescale(
    src: &[u8],
    src_size: (usize, usize),
    dst_size: (usize, usize),
    num_channels: usize,
) -> Vec<u8> {
    super::rescale(&KERNELS, src, src_size, dst_size, num_channels)
}
