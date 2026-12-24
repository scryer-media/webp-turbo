// Ported from libwebp 1.6.0 (4fa2191): src/utils/quant_levels_utils.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; flat parts are done 16 at a time.

//! Reducing the number of levels of a plane.

use crate::contraction::mul_add_f64;

const NUM_SYMBOLS: usize = 256;

/// Most convergence steps.
const MAX_ITER: usize = 6;
/// Mean squared error at which to stop.
const ERROR_THRESHOLD: f64 = 1e-4;

/// `QuantizeLevels`: replaces the values with `num_levels` of them, from 2 to
/// 256, found by k-means. The smallest and the largest value are kept. Returns
/// the sum of the squared errors.
pub(super) fn quantize_levels(data: &mut [u8], num_levels: usize) -> u64 {
    debug_assert!((2..=NUM_SYMBOLS).contains(&num_levels));
    let freq = histogram(data);
    let num_levels_in = freq.iter().filter(|&&freq| freq > 0).count();
    if num_levels_in <= num_levels {
        return 0; // Nothing to do.
    }
    // There are at least three values, so these are not the same.
    let min_s = freq.iter().position(|&freq| freq > 0).unwrap_or(0);
    let max_s = freq.iter().rposition(|&freq| freq > 0).unwrap_or(0);
    let err_threshold = ERROR_THRESHOLD * data.len() as f64;

    // Start with uniformly spread centroids.
    let mut inv_q_level = [0.0_f64; NUM_SYMBOLS];
    for (i, level) in inv_q_level[..num_levels].iter_mut().enumerate() {
        *level = min_s as f64 + (max_s - min_s) as f64 * i as f64 / (num_levels - 1) as f64;
    }
    let mut q_level = [0_usize; NUM_SYMBOLS];

    let mut last_err = 1.0e38;
    let mut err = 0.;
    for _ in 0..MAX_ITER {
        let mut q_sum = [0.0_f64; NUM_SYMBOLS];
        let mut q_count = [0.0_f64; NUM_SYMBOLS];

        // Assign classes to representatives.
        let mut slot = 0;
        for s in min_s..=max_s {
            // Keep track of the nearest one.
            while slot < num_levels - 1
                && (2 * s) as f64 > inv_q_level[slot] + inv_q_level[slot + 1]
            {
                slot += 1;
            }
            if freq[s] > 0 {
                q_sum[slot] += (s as u64 * freq[s]) as f64;
                q_count[slot] += freq[s] as f64;
            }
            q_level[s] = slot;
        }

        // Assign new representatives to classes. The first and the last stay.
        for slot in 1..num_levels - 1 {
            if q_count[slot] > 0. {
                inv_q_level[slot] = q_sum[slot] / q_count[slot];
            }
        }

        // Stop as soon as the error is no longer improving.
        err = 0.;
        for s in min_s..=max_s {
            let error = s as f64 - inv_q_level[q_level[s]];
            err = mul_add_f64(freq[s] as f64 * error, error, err);
        }
        if last_err - err < err_threshold {
            break;
        }
        last_err = err;
    }

    let mut map = [0_u8; NUM_SYMBOLS];
    for s in min_s..=max_s {
        map[s] = (inv_q_level[q_level[s]] + 0.5) as u8;
    }
    let (chunks, rest) = data.as_chunks_mut::<16>();
    for chunk in chunks {
        if *chunk == [chunk[0]; 16] {
            *chunk = [map[usize::from(chunk[0])]; 16];
        } else {
            *chunk = chunk.map(|v| map[usize::from(v)]);
        }
    }
    for v in rest {
        *v = map[usize::from(*v)];
    }
    err as u64
}

/// How often each value occurs. Alpha is mostly flat, and counting the same value
/// over and over is slow.
pub(super) fn histogram(data: &[u8]) -> [u64; NUM_SYMBOLS] {
    let mut freq = [0; NUM_SYMBOLS];
    let (chunks, rest) = data.as_chunks::<16>();
    for chunk in chunks {
        if *chunk == [chunk[0]; 16] {
            freq[usize::from(chunk[0])] += 16;
        } else {
            for &v in chunk {
                freq[usize::from(v)] += 1;
            }
        }
    }
    for &v in rest {
        freq[usize::from(v)] += 1;
    }
    freq
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::picture as oracle;

    use super::*;
    use crate::dsp::picture::test_util::Random;

    #[test]
    fn levels_match_libwebp() {
        let mut random = Random::new(15);
        for len in [1, 7, 300, 5000] {
            for bound in [2, 40, 256] {
                let mut data: Vec<u8> = (0..len)
                    .map(|_| {
                        // Low values are more common than high ones.
                        let v = random.below(bound) * random.below(bound) / bound;
                        v as u8
                    })
                    .collect();
                // The second half has flat parts.
                for part in data[len / 2..].chunks_mut(50) {
                    part.fill(part[0]);
                }
                for num_levels in [2, 3, 9, 16, 24, 200, 256] {
                    let (expected, sse) = oracle::quantize_levels(&data, num_levels);
                    let mut ours = data.clone();
                    let our_sse = quantize_levels(&mut ours, num_levels);
                    assert!(ours == expected, "{len}, {bound}, {num_levels}");
                    assert_eq!(our_sse, sse, "{len}, {bound}, {num_levels}");
                }
            }
        }
    }
}
