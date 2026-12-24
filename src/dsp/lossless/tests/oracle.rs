//! Stands in for libwebp in the tests on WebAssembly, where the C library cannot
//! be built: the same functions, from the portable kernels. Other targets compare
//! those with libwebp.

use super::super::Transform as OurTransform;
use super::*;

/// As libwebp's `VP8LTransform`.
pub(super) struct Transform<'a> {
    pub(super) kind: u32,
    pub(super) bits: u32,
    pub(super) xsize: usize,
    pub(super) ysize: usize,
    pub(super) data: &'a [u32],
}

pub(super) fn predictor_add(mode: usize, input: &[u32], upper: &[u32], left: u32) -> Vec<u32> {
    let n = input.len();
    assert_eq!(upper.len(), n + 2);
    let mut out = vec![left; n + 1];
    // SAFETY: `upper` has a pixel on each side of the `n`, `out` has one before
    // them, and nothing overlaps.
    unsafe {
        (Kernels::PORTABLE.predictors_add[mode])(
            input.as_ptr(),
            upper.as_ptr().add(1),
            n,
            out.as_mut_ptr().add(1),
        );
    }
    out.split_off(1)
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Mode {
    Rgb,
    Rgba,
    Bgr,
    Bgra,
    Argb,
    RgbaPremultiplied,
    BgraPremultiplied,
    ArgbPremultiplied,
}

pub(super) fn convert_from_bgra(src: &[u32], mode: Mode) -> Vec<u8> {
    let premultiplied = matches!(
        mode,
        Mode::RgbaPremultiplied | Mode::BgraPremultiplied | Mode::ArgbPremultiplied
    );
    let convert = |pixel: &u32| {
        let [mut b, mut g, mut r, a] = pixel.to_le_bytes();
        if premultiplied {
            [b, g, r] = [b, g, r].map(|v| ((u32::from(v) * u32::from(a) * 32897) >> 23) as u8);
        }
        match mode {
            Mode::Rgb => vec![r, g, b],
            Mode::Bgr => vec![b, g, r],
            Mode::Rgba | Mode::RgbaPremultiplied => vec![r, g, b, a],
            Mode::Bgra | Mode::BgraPremultiplied => vec![b, g, r, a],
            Mode::Argb | Mode::ArgbPremultiplied => vec![a, r, g, b],
        }
    };
    src.iter().flat_map(convert).collect()
}

pub(super) fn inverse_transform(
    transform: &Transform,
    row_start: usize,
    row_end: usize,
    input: &[u32],
    in_place: bool,
    buffer: &mut [u32],
) {
    let kinds = [
        TransformType::Predictor,
        TransformType::CrossColor,
        TransformType::SubtractGreen,
        TransformType::ColorIndexing,
    ];
    let ours = OurTransform {
        kind: kinds[transform.kind as usize],
        bits: transform.bits,
        xsize: transform.xsize,
        ysize: transform.ysize,
        data: transform.data.to_vec(),
    };
    let width = transform.xsize;
    let source = if in_place {
        buffer[width..][..input.len()].copy_from_slice(input);
        Source::InPlace
    } else {
        Source::Rows(input)
    };
    super::super::inverse_transform(
        &Kernels::PORTABLE,
        &ours,
        row_start,
        row_end,
        source,
        buffer,
        width,
    );
}

pub(super) fn color_index_inverse_transform_alpha(
    bits: u32,
    xsize: usize,
    ysize: usize,
    color_map: &[u32],
    src: &[u8],
) -> Vec<u8> {
    let packed = sub_sample_size(xsize, bits);
    let depth = 8 >> bits;
    let sample = |y: usize, x: usize| {
        let byte = u32::from(src[y * packed + (x >> bits)]);
        let index = byte >> ((x % (1 << bits)) * depth) & ((1 << depth) - 1);
        (color_map[index as usize] >> 8) as u8
    };
    (0..ysize)
        .flat_map(|y| (0..xsize).map(move |x| sample(y, x)))
        .collect()
}
