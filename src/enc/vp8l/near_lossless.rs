// Ported from libwebp 1.6.0 (4fa2191): src/enc/near_lossless_enc.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; every pass works in place on
// a copy of the picture.

//! Near-lossless image preprocessing adjusts pixel values to help
//! compressibility with a guarantee of maximum deviation between original and
//! resulting pixel values.

use super::try_vec;
use crate::{dsp::lossless_enc::near_lossless_bits, enc::EncodeError};

const MIN_DIM_FOR_NEAR_LOSSLESS: usize = 64;

/// Quantizes the value up or down to a multiple of `1 << bits` (or to 255),
/// choosing the closer one, resolving ties using bankers' rounding.
fn find_closest_discretized(a: u32, bits: u32) -> u32 {
    let mask = (1 << bits) - 1;
    let biased = a + (mask >> 1) + ((a >> bits) & 1);
    if biased > 0xFF { 0xFF } else { biased & !mask }
}

/// Applies [`find_closest_discretized`] to all channels of a pixel.
fn closest_discretized_argb(a: u32, bits: u32) -> u32 {
    (find_closest_discretized(a >> 24, bits) << 24)
        | (find_closest_discretized((a >> 16) & 0xFF, bits) << 16)
        | (find_closest_discretized((a >> 8) & 0xFF, bits) << 8)
        | find_closest_discretized(a & 0xFF, bits)
}

/// Checks if the distance between corresponding channel values of pixels `a`
/// and `b` is within the given limit.
fn is_near(a: u32, b: u32, limit: u8) -> bool {
    let (a, b) = (a.to_le_bytes(), b.to_le_bytes());
    a.iter().zip(&b).all(|(a, b)| a.abs_diff(*b) < limit)
}

/// Adjusts the pixel values of an image with a given maximum error.
fn near_lossless(xsize: usize, ysize: usize, argb: &mut [u32], limit_bits: u32, copy: &mut [u32]) {
    let limit = 1u8 << limit_bits;
    let (mut prev_row, rest) = copy.split_at_mut(xsize);
    let (mut curr_row, mut next_row) = rest.split_at_mut(xsize);
    prev_row.copy_from_slice(&argb[..xsize]);
    curr_row.copy_from_slice(&argb[xsize..2 * xsize]);

    for y in 1..ysize - 1 {
        next_row.copy_from_slice(&argb[(y + 1) * xsize..][..xsize]);
        let dst = &mut argb[y * xsize..][..xsize];
        for x in 1..xsize.saturating_sub(1) {
            // Check that all pixels in the 4-connected neighborhood are
            // smooth.
            let pixel = curr_row[x];
            let smooth = is_near(pixel, curr_row[x - 1], limit)
                && is_near(pixel, curr_row[x + 1], limit)
                && is_near(pixel, prev_row[x], limit)
                && is_near(pixel, next_row[x], limit);
            if !smooth {
                dst[x] = closest_discretized_argb(pixel, limit_bits);
            }
        }
        // Three-way swap.
        (prev_row, curr_row, next_row) = (curr_row, next_row, prev_row);
    }
}

/// `VP8ApplyNearLossless`: preprocesses a copy of a picture. The quality is
/// below 100.
pub(super) fn apply_near_lossless(
    xsize: usize,
    ysize: usize,
    quality: u8,
    argb: &mut [u32],
) -> Result<(), EncodeError> {
    // For small icon images, don't attempt to apply near-lossless compression.
    if (xsize < MIN_DIM_FOR_NEAR_LOSSLESS && ysize < MIN_DIM_FOR_NEAR_LOSSLESS) || ysize < 3 {
        return Ok(());
    }
    let mut copy = try_vec(xsize * 3, 0)?;
    for limit_bits in (1..=near_lossless_bits(quality)).rev() {
        near_lossless(xsize, ysize, argb, limit_bits, &mut copy);
    }
    Ok(())
}
