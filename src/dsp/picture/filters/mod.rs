//! The prediction filters of the alpha plane, applied before coding it and
//! undone after decoding it.

use std::sync::OnceLock;

use crate::dsp::cpu::{self, CpuFeatures};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
mod portable;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse2;

pub(crate) use portable::gradient_predictor;

/// How each sample is predicted from its neighbours. The values are the ones
/// stored in the header of the alpha chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FilterType {
    /// Not predicted.
    None = 0,
    /// From the sample to the left.
    Horizontal = 1,
    /// From the sample above.
    Vertical = 2,
    /// From left + above - above left, clipped.
    Gradient = 3,
}

impl FilterType {
    /// Every filter, in the order of the stored values.
    pub(crate) const ALL: [FilterType; 4] = [
        FilterType::None,
        FilterType::Horizontal,
        FilterType::Vertical,
        FilterType::Gradient,
    ];
}

/// Writes the prediction errors of the `width` by `height` plane `data` to
/// `out`. Both have the same stride.
type FilterFn = fn(data: &[u8], width: usize, height: usize, stride: usize, out: &mut [u8]);

/// Turns the prediction errors in `row` back into samples. `prev` is the row
/// above, already restored, or `None` for the first one.
type UnfilterFn = fn(prev: Option<&[u8]>, row: &mut [u8]);

/// The filter kernels for one instruction set.
pub(crate) struct FilterKernels {
    horizontal: FilterFn,
    vertical: FilterFn,
    gradient: FilterFn,
    horizontal_unfilter: UnfilterFn,
    vertical_unfilter: UnfilterFn,
    gradient_unfilter: UnfilterFn,
}

impl FilterKernels {
    /// Applies `filter` to a plane. [`FilterType::None`] copies it.
    pub(crate) fn filter(
        &self,
        filter: FilterType,
        data: &[u8],
        width: usize,
        height: usize,
        stride: usize,
        out: &mut [u8],
    ) {
        if width == 0 || height == 0 {
            return;
        }
        match filter {
            FilterType::None => {
                let rows = data.chunks(stride).zip(out.chunks_mut(stride));
                for (data, out) in rows.take(height) {
                    out[..width].copy_from_slice(&data[..width]);
                }
            }
            FilterType::Horizontal => (self.horizontal)(data, width, height, stride, out),
            FilterType::Vertical => (self.vertical)(data, width, height, stride, out),
            FilterType::Gradient => (self.gradient)(data, width, height, stride, out),
        }
    }

    /// Undoes `filter` on one row in place, given the restored row above.
    pub(crate) fn unfilter(&self, filter: FilterType, prev: Option<&[u8]>, row: &mut [u8]) {
        if row.is_empty() {
            return;
        }
        match filter {
            FilterType::None => {}
            FilterType::Horizontal => (self.horizontal_unfilter)(prev, row),
            FilterType::Vertical => (self.vertical_unfilter)(prev, row),
            FilterType::Gradient => (self.gradient_unfilter)(prev, row),
        }
    }
}

/// The kernels for the running CPU.
pub(crate) fn kernels() -> &'static FilterKernels {
    static KERNELS: OnceLock<&'static FilterKernels> = OnceLock::new();
    KERNELS.get_or_init(|| select(cpu::features()))
}

fn select(features: CpuFeatures) -> &'static FilterKernels {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if features.neon {
        return &neon::KERNELS;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if features.avx512 {
        return &avx512::KERNELS;
    } else if features.avx2 {
        return &avx2::KERNELS;
    } else if features.sse2 {
        return &sse2::KERNELS;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if features.simd128 {
        return &sse2::KERNELS;
    }
    let _ = features;
    &portable::KERNELS
}

#[cfg(test)]
mod tests {
    #[cfg(not(target_family = "wasm"))]
    use libwebp_oracle::picture as oracle;
    #[cfg(target_family = "wasm")]
    mod oracle;

    use super::*;
    use crate::dsp::picture::test_util::{Random, WIDTHS};

    /// Every table the CPU can run, the portable one included.
    fn tables() -> [&'static FilterKernels; 4] {
        let features = cpu::features();
        [
            &portable::KERNELS,
            select(CpuFeatures {
                avx2: false,
                avx512: false,
                ..features
            }),
            select(CpuFeatures {
                avx512: false,
                ..features
            }),
            select(features),
        ]
    }

    #[test]
    fn filters_match_libwebp_and_can_be_undone() {
        let mut random = Random::new(1);
        for &width in WIDTHS {
            for (height, padding) in [(1, 0), (2, 3), (5, 0), (9, 1)] {
                let stride = width + padding;
                let data = random.bytes(stride * height);
                for filter in FilterType::ALL {
                    if filter == FilterType::None {
                        continue;
                    }
                    let expected = oracle::filter(filter as usize, &data, width, height, stride);
                    for table in tables() {
                        let mut out = vec![0; stride * height];
                        table.filter(filter, &data, width, height, stride, &mut out);
                        assert_eq!(out, expected, "{filter:?} {width}x{height}+{padding}");

                        for y in 0..height {
                            let (above, below) = out.split_at_mut(y * stride);
                            let prev = (y > 0).then(|| &above[(y - 1) * stride..][..width]);
                            let row = &mut below[..width];
                            let expected = oracle::unfilter(filter as usize, prev, row);
                            table.unfilter(filter, prev, row);
                            assert_eq!(row, expected, "{filter:?} {width}x{height} row {y}");
                            assert_eq!(*row, data[y * stride..][..width]);
                        }
                    }
                }
            }
        }
    }
    /// Rows with few errors, small and large, below rows of all kinds: some
    /// predictions are clipped and some long stretches have none that is.
    #[test]
    fn gradients_with_little_clipping_are_undone_like_libwebp_does() {
        let mut random = Random::new(2);
        for round in 0..100 {
            for &width in WIDTHS {
                let noise = random.bytes(3 * width);
                let (value, noise) = noise.split_at(width);
                let (kind, error) = noise.split_at(width);
                let base = [0, 255, value[0]][round % 3];
                let step = [0, 1, 2, 255][round % 4];
                let prev: Vec<u8> = (0..width)
                    .map(|x| base.wrapping_add((x as u8).wrapping_mul(step)))
                    .zip(value)
                    .zip(kind)
                    .map(|((ramp, &value), &kind)| if kind < 4 { value } else { ramp })
                    .collect();
                let row: Vec<u8> = error
                    .iter()
                    .zip(kind)
                    .map(|(&error, &kind)| match kind {
                        250.. => error,
                        220..250 => (error % 3).wrapping_sub(1),
                        _ => 0,
                    })
                    .collect();
                let filter = FilterType::Gradient;
                let expected = oracle::unfilter(filter as usize, Some(&prev), &row);
                for table in tables() {
                    let mut row = row.clone();
                    table.unfilter(filter, Some(&prev), &mut row);
                    assert_eq!(row, expected, "width {width}, round {round}");
                }
            }
        }
    }

    /// Values worked out by hand, so that this runs without libwebp.
    #[test]
    fn the_portable_filters_can_be_undone() {
        let table = &portable::KERNELS;
        let (width, height, stride) = (5, 3, 6);
        let data: Vec<u8> = (0..18).map(|i: u8| i.wrapping_mul(i * 13)).collect();
        for filter in FilterType::ALL {
            let mut out = vec![0; stride * height];
            table.filter(filter, &data, width, height, stride, &mut out);
            for y in 0..height {
                let (above, below) = out.split_at_mut(y * stride);
                let prev = (y > 0).then(|| &above[(y - 1) * stride..][..width]);
                table.unfilter(filter, prev, &mut below[..width]);
                assert_eq!(below[..width], data[y * stride..][..width], "{filter:?}");
            }
        }

        let data = [10, 12, 15, 20, 25, 31];
        for (filter, expected) in [
            (FilterType::Horizontal, [10, 2, 3, 10, 5, 6]),
            (FilterType::Vertical, [10, 2, 3, 10, 13, 16]),
            (FilterType::Gradient, [10, 2, 3, 10, 3, 3]),
        ] {
            let mut out = [0; 6];
            table.filter(filter, &data, 3, 2, 3, &mut out);
            assert_eq!(out, expected, "{filter:?}");
        }
    }
}
