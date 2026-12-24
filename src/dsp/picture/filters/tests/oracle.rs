//! Stands in for libwebp in the tests on WebAssembly, where the C library cannot
//! be built: the same functions, from the portable kernels. Other targets compare
//! those with libwebp.

use super::{FilterType, portable::KERNELS};

pub(super) fn filter(
    filter: usize,
    data: &[u8],
    width: usize,
    height: usize,
    stride: usize,
) -> Vec<u8> {
    let mut out = vec![0; stride * height];
    KERNELS.filter(
        FilterType::ALL[filter],
        data,
        width,
        height,
        stride,
        &mut out,
    );
    out
}

pub(super) fn unfilter(filter: usize, prev: Option<&[u8]>, row: &[u8]) -> Vec<u8> {
    let mut out = row.to_vec();
    KERNELS.unfilter(FilterType::ALL[filter], prev, &mut out);
    out
}
