//! Stands in for libwebp in the tests on WebAssembly, where the C library cannot
//! be built: the same functions, from the portable kernels. Other targets compare
//! those with libwebp.

use super::*;

#[derive(Clone, Copy)]
pub(super) enum Layout {
    Rgb,
    Rgba,
    Bgr,
    Bgra,
    Argb,
}

impl Layout {
    fn format(self) -> PixelFormat {
        match self {
            Layout::Rgb => PixelFormat::Rgb,
            Layout::Rgba => PixelFormat::Rgba,
            Layout::Bgr => PixelFormat::Bgr,
            Layout::Bgra => PixelFormat::Bgra,
            Layout::Argb => PixelFormat::Argb,
        }
    }
}

pub(super) fn upsample_line_pair(
    layout: Layout,
    top_y: &[u8],
    bottom_y: Option<&[u8]>,
    top_u: &[u8],
    top_v: &[u8],
    cur_u: &[u8],
    cur_v: &[u8],
) -> (Vec<u8>, Vec<u8>) {
    let (format, len) = (layout.format(), top_y.len());
    let (mut top, mut bottom) = (vec![0; len * format.bytes()], vec![0; len * format.bytes()]);
    YuvDsp::for_features(CpuFeatures::default()).upsample_line_pair(
        format,
        RowPair {
            y: top_y,
            dst: &mut top,
        },
        bottom_y.map(|y| RowPair {
            y,
            dst: &mut bottom,
        }),
        ChromaRows {
            top_u,
            top_v,
            cur_u,
            cur_v,
        },
        len,
    );
    (top, bottom)
}

pub(super) fn sample_row(layout: Layout, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
    let format = layout.format();
    let mut dst = vec![0; y.len() * format.bytes()];
    let dsp = YuvDsp::for_features(CpuFeatures::default());
    dsp.sample_row(format, y, u, v, &mut dst, y.len());
    dst
}
