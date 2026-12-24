// Ported from libwebp 1.6.0 (4fa2191): src/utils/filters_utils.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust.

//! A quick guess at the filter that will compress a plane best.

use crate::dsp::picture::filters::{FilterType, gradient_predictor};

/// Number of classes of prediction error.
const SMAX: usize = 16;

/// `WebPEstimateBestFilter`, for a plane with no padding between its rows.
pub(super) fn estimate_best_filter(data: &[u8], width: usize, height: usize) -> FilterType {
    let class = |a: u8, b: u8| usize::from(a.abs_diff(b) >> 4);
    // Which classes of error each filter leaves.
    let mut bins = [[false; SMAX]; 4];

    // Every other pixel is enough.
    for j in (2..height.saturating_sub(1)).step_by(2) {
        let above = &data[(j - 1) * width..][..width];
        let row = &data[j * width..][..width];
        let mut mean = row[0];
        let end = width.saturating_sub(1);
        let mut i = 2;
        while i < end {
            // Alpha is mostly flat. Where eight columns of both rows are the
            // mean, every filter leaves nothing and the mean stays.
            if i + 7 <= end {
                let flat = [mean; 8];
                if row[i - 1..i + 7] == flat && above[i - 1..i + 7] == flat {
                    for bins in &mut bins {
                        bins[0] = true;
                    }
                    i += 8;
                    continue;
                }
            }
            let v = row[i];
            let gradient = gradient_predictor(row[i - 1], above[i], above[i - 1]);
            bins[FilterType::None as usize][class(v, mean)] = true;
            bins[FilterType::Horizontal as usize][class(v, row[i - 1])] = true;
            bins[FilterType::Vertical as usize][class(v, above[i])] = true;
            bins[FilterType::Gradient as usize][class(v, gradient)] = true;
            mean = ((3 * u32::from(mean) + u32::from(v) + 2) >> 2) as u8;
            i += 2;
        }
    }

    let score = |filter: FilterType| -> usize {
        let bins = bins[filter as usize].iter().enumerate();
        bins.filter(|&(_, &used)| used).map(|(i, _)| i).sum()
    };
    let mut best = FilterType::None;
    for filter in FilterType::ALL {
        if score(filter) < score(best) {
            best = filter;
        }
    }
    best
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::picture as oracle;

    use super::*;
    use crate::dsp::picture::test_util::Random;

    #[test]
    fn the_estimate_matches_libwebp() {
        let mut random = Random::new(14);
        for (width, height) in [(1, 1), (3, 3), (4, 4), (17, 9), (40, 31)] {
            for (dx, dy, noise) in [
                (0, 0, 255),
                (0, 0, 1),
                (3, 0, 9),
                (0, 5, 9),
                (4, 6, 40),
                (9, 1, 1),
            ] {
                let data: Vec<u8> = (0..width * height)
                    .map(|i| {
                        let slope = (i % width * dx + i / width * dy) as u32;
                        (slope + random.below(noise)) as u8
                    })
                    .collect();
                // The same with a flat area.
                let mut partly_flat = data.clone();
                for row in partly_flat.chunks_mut(width) {
                    row[width / 3..].fill(200);
                }
                for data in [data, partly_flat] {
                    assert_eq!(
                        estimate_best_filter(&data, width, height) as i32,
                        oracle::estimate_best_filter(&data, width, height),
                        "{width}x{height}, {dx}, {dy}, {noise}"
                    );
                }
            }
        }
    }
}
