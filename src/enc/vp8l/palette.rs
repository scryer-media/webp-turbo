// Ported from libwebp 1.6.0 (4fa2191): src/utils/palette.c
//
// Copyright 2023 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; a palette is
// a `Vec`; the palette of an alpha plane comes from the levels that it has.

//! Collects the colours of an image and puts them in an order that
//! compresses well.

use super::{LEVEL_COLORS, Source, color_cache::hash_pix, pixels::Pixel, try_vec};
use crate::{dsp::lossless_enc::sub_pixels, enc::EncodeError};

/// The largest number of colours a palette holds.
pub(super) const MAX_PALETTE_SIZE: usize = 256;

/// The different ways a palette can be sorted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PaletteSorting {
    /// By value, zero last.
    SortedDefault,
    /// Sorts by minimizing L1 deltas between consecutive colors, giving more
    /// weight to RGB colors.
    MinimizeDelta,
    /// Implements the modified Zeng method from "A Survey on Palette
    /// Reordering Methods for Improving the Compression of Color-Indexed
    /// Images" by Armando J. Pinho and Antonio J. R. Neves.
    ModifiedZeng,
}

// -----------------------------------------------------------------------------
// Palette reordering for smaller sum of deltas (and for smaller storage).

fn palette_component_distance(v: u32) -> u32 {
    if v <= 128 { v } else { 256 - v }
}

/// Computes a value that is related to the entropy created by the palette
/// entry diff.
fn palette_color_distance(col1: u32, col2: u32) -> u32 {
    let diff = sub_pixels(col1, col2);
    const MORE_WEIGHT_FOR_RGB_THAN_FOR_ALPHA: u32 = 9;
    let mut score = palette_component_distance(diff & 0xFF);
    score += palette_component_distance((diff >> 8) & 0xFF);
    score += palette_component_distance((diff >> 16) & 0xFF);
    score *= MORE_WEIGHT_FOR_RGB_THAN_FOR_ALPHA;
    score + palette_component_distance(diff >> 24)
}

/// The position of a colour that is in a sorted palette.
pub(super) fn search_color(sorted: &[u32], color: u32) -> usize {
    let found = sorted.binary_search(&color);
    debug_assert!(found.is_ok());
    found.unwrap_or(0)
}

/// Sorts a palette, and maps the position of a colour in the sorted one to
/// that in the original.
pub(super) fn prepare_map_to_palette(palette: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut sorted = palette.to_vec();
    sorted.sort_unstable();
    let mut idx_map = vec![0; palette.len()];
    for (i, &color) in palette.iter().enumerate() {
        idx_map[search_color(&sorted, color)] = i as u32;
    }
    (sorted, idx_map)
}

//------------------------------------------------------------------------------

const COLOR_HASH_SIZE: usize = MAX_PALETTE_SIZE * 4;
const COLOR_HASH_RIGHT_SHIFT: u32 = 22; // 32 - log2(COLOR_HASH_SIZE).

/// The colours of a picture in increasing order, or `None` if there are more
/// than a palette can hold.
pub(super) fn get_color_palette(pic: Source<'_>) -> Option<Vec<u32>> {
    let mut num_colors = 0;
    let mut colors = [None::<u32>; COLOR_HASH_SIZE];
    let mut last_pix = !pic.first_pixel(); // so we're sure that last_pix != argb[0]

    for row in pic.rows() {
        for pix in row {
            if pix == last_pix {
                continue;
            }
            last_pix = pix;
            let mut key = hash_pix(last_pix, COLOR_HASH_RIGHT_SHIFT);
            loop {
                match colors[key] {
                    None => {
                        colors[key] = Some(last_pix);
                        num_colors += 1;
                        if num_colors > MAX_PALETTE_SIZE {
                            return None;
                        }
                        break;
                    }
                    // The color is already there.
                    Some(color) if color == last_pix => break,
                    // Some other color sits here, so do linear conflict
                    // resolution.
                    Some(_) => key = (key + 1) & (COLOR_HASH_SIZE - 1),
                }
            }
        }
    }

    let mut palette: Vec<u32> = colors.into_iter().flatten().collect();
    palette.sort_unstable();
    Some(palette)
}

/// The same for the levels of an alpha plane, which are at most 256.
pub(super) fn get_level_palette(levels: &[u8]) -> Vec<u32> {
    let mut used = [false; 256];
    for &level in levels {
        used[usize::from(level)] = true;
    }
    let colors = LEVEL_COLORS.iter().zip(used);
    let palette = colors.filter_map(|(&color, used)| used.then_some(color));
    palette.collect()
}

// -----------------------------------------------------------------------------

/// The palette has been sorted by alpha. This function checks if the other
/// components of the palette have a monotonic development with regards to
/// position in the palette. If all have monotonic development, there is no
/// benefit to re-organize them greedily. A monotonic development would be
/// spotted in green-only situations (like lossy alpha) or gray-scale images.
fn palette_has_non_monotonous_deltas(palette: &[u32]) -> bool {
    let mut predict = 0;
    let mut sign_found = 0u32;
    for &color in palette {
        let diff = sub_pixels(color, predict);
        for (component, shift) in [(diff >> 16, 0), (diff >> 8, 3), (diff, 6)] {
            let component = component & 0xFF;
            if component != 0 {
                sign_found |= if component < 0x80 { 1 } else { 2 } << shift;
            }
        }
        predict = color;
    }
    sign_found & (sign_found << 1) != 0 // two consequent signs.
}

fn palette_sort_minimize_deltas(palette_sorted: &[u32]) -> Vec<u32> {
    let mut palette = palette_sorted.to_vec();
    if !palette_has_non_monotonous_deltas(palette_sorted) {
        return palette;
    }
    // Find greedily always the closest color of the predicted color to
    // minimize deltas in the palette. This reduces storage needs since the
    // palette is stored with delta encoding.
    let mut num_colors = palette.len();
    if num_colors > 17 && palette[0] == 0 {
        num_colors -= 1;
        palette.swap(num_colors, 0);
    }
    let mut predict = 0;
    for i in 0..num_colors {
        let mut best_ix = i;
        let mut best_score = u32::MAX;
        for (k, &color) in palette.iter().enumerate().take(num_colors).skip(i) {
            let cur_score = palette_color_distance(color, predict);
            if best_score > cur_score {
                best_score = cur_score;
                best_ix = k;
            }
        }
        palette.swap(best_ix, i);
        predict = palette[i];
    }
    palette
}

// -----------------------------------------------------------------------------
// Modified Zeng method from "A Survey on Palette Reordering Methods for
// Improving the Compression of Color-Indexed Images" by Armando J. Pinho and
// Antonio J. R. Neves.

/// Finds the biggest cooccurrence in the matrix.
fn co_occurrence_find_max(cooccurrence: &[u32], num_colors: usize) -> (usize, usize) {
    // Find the index that is most frequently located adjacent to other
    // (different) indexes.
    let mut c1 = 0;
    let mut best_sum = 0u32;
    for (i, row) in cooccurrence.chunks_exact(num_colors).enumerate() {
        let sum = row.iter().fold(0u32, |sum, &count| sum.wrapping_add(count));
        if sum > best_sum {
            best_sum = sum;
            c1 = i;
        }
    }
    // Find the index that is most frequently found adjacent to c1.
    let mut c2 = 0;
    let mut best_cooccurrence = 0;
    let row = &cooccurrence[c1 * num_colors..][..num_colors];
    for (i, &count) in row.iter().enumerate() {
        if count > best_cooccurrence {
            best_cooccurrence = count;
            c2 = i;
        }
    }
    debug_assert_ne!(c1, c2);
    (c1, c2)
}

/// Builds the cooccurrence matrix.
fn co_occurrence_build<P: Pixel>(
    pic: Source<'_, P>,
    palette: &[u32],
) -> Result<Vec<u32>, EncodeError> {
    let num_colors = palette.len();
    let mut cooccurrence = try_vec(num_colors * num_colors, 0u32)?;
    let mut prev_pix = !pic.first_pixel();
    let mut prev_idx = 0;
    let mut line_top = try_vec(pic.width, 0usize)?;
    let mut line_current = try_vec(pic.width, 0usize)?;
    let (palette_sorted, idx_map) = prepare_map_to_palette(palette);
    for (y, src) in pic.rows().enumerate() {
        for (x, pix) in src.enumerate() {
            if pix != prev_pix {
                prev_idx = idx_map[search_color(&palette_sorted, pix)] as usize;
                prev_pix = pix;
            }
            line_current[x] = prev_idx;
            // 4-connectivity is what works best as mentioned in "On the
            // relation between Memon's and the modified Zeng's palette
            // reordering methods".
            if x > 0 && prev_idx != line_current[x - 1] {
                let left_idx = line_current[x - 1];
                cooccurrence[prev_idx * num_colors + left_idx] += 1;
                cooccurrence[left_idx * num_colors + prev_idx] += 1;
            }
            if y > 0 && prev_idx != line_top[x] {
                let top_idx = line_top[x];
                cooccurrence[prev_idx * num_colors + top_idx] += 1;
                cooccurrence[top_idx * num_colors + prev_idx] += 1;
            }
        }
        std::mem::swap(&mut line_top, &mut line_current);
    }
    Ok(cooccurrence)
}

fn palette_sort_modified_zeng<P: Pixel>(
    pic: Source<'_, P>,
    palette_in: &[u32],
) -> Result<Vec<u32>, EncodeError> {
    let num_colors = palette_in.len();
    if num_colors <= 1 {
        // libwebp leaves the palette of the previous attempt, which holds the
        // same colour.
        return Ok(palette_in.to_vec());
    }
    // Build the co-occurrence matrix.
    let cooccurrence = co_occurrence_build(pic, palette_in)?;

    // Initialize the mapping list with the two best indices.
    let mut remapping = [0usize; MAX_PALETTE_SIZE];
    (remapping[0], remapping[1]) = co_occurrence_find_max(&cooccurrence, num_colors);

    // We need to append and prepend to the list of remapping. To this end, we
    // actually define the next start/end of the list as indices in a vector
    // (with a wrap around when the end is reached).
    let mut first = 0;
    let mut last = 1;
    // Initialize the sums with the first two remappings and find the best one.
    // The first of equal sums is the best.
    let mut sums: Vec<(usize, u32)> = Vec::with_capacity(num_colors);
    let mut best = 0;
    for i in 0..num_colors {
        if i == remapping[0] || i == remapping[1] {
            continue;
        }
        let row = &cooccurrence[i * num_colors..][..num_colors];
        let sum = row[remapping[0]].wrapping_add(row[remapping[1]]);
        sums.push((i, sum));
        if sum > sums[best].1 {
            best = sums.len() - 1;
        }
    }

    while !sums.is_empty() {
        let best_index = sums[best].0;
        let row = &cooccurrence[best_index * num_colors..][..num_colors];
        // Compute delta to know if we need to prepend or append the best
        // index.
        let mut delta = 0i32;
        let n = (num_colors - sums.len()) as i32;
        let mut j = 0;
        while (first + j) % num_colors != last + 1 {
            let l_j = remapping[(first + j) % num_colors];
            let weight = n - 1 - 2 * j as i32;
            delta = delta.wrapping_add(weight.wrapping_mul(row[l_j] as i32));
            j += 1;
        }
        if delta > 0 {
            first = if first == 0 {
                num_colors - 1
            } else {
                first - 1
            };
            remapping[first] = best_index;
        } else {
            last += 1;
            remapping[last] = best_index;
        }
        // Remove the best sum from sums.
        sums.swap_remove(best);
        // Update all the sums and find the best one.
        best = 0;
        for i in 0..sums.len() {
            sums[i].1 = sums[i].1.wrapping_add(row[sums[i].0]);
            if sums[i].1 > sums[best].1 {
                best = i;
            }
        }
    }
    debug_assert_eq!((last + 1) % num_colors, first);

    // Re-map the palette.
    Ok((0..num_colors)
        .map(|i| palette_in[remapping[(first + i) % num_colors]])
        .collect())
}

// -----------------------------------------------------------------------------

/// Sorts a palette. `palette_sorted` is what [`get_color_palette`] returned.
pub(super) fn palette_sort<P: Pixel>(
    method: PaletteSorting,
    pic: Source<'_, P>,
    palette_sorted: &[u32],
) -> Result<Vec<u32>, EncodeError> {
    match method {
        PaletteSorting::SortedDefault => {
            let mut palette = palette_sorted.to_vec();
            if palette_sorted[0] == 0 && palette_sorted.len() > 17 {
                palette.rotate_left(1);
            }
            Ok(palette)
        }
        PaletteSorting::MinimizeDelta => Ok(palette_sort_minimize_deltas(palette_sorted)),
        PaletteSorting::ModifiedZeng => palette_sort_modified_zeng(pic, palette_sorted),
    }
}

#[cfg(test)]
mod tests {
    use super::{super::pixels::Pixels, *};

    fn source(width: usize, argb: &[u32]) -> Source<'_> {
        Source {
            width,
            height: argb.len() / width,
            pixels: Pixels::argb(argb),
            stride: width,
            clear_transparent: false,
        }
    }

    #[test]
    fn palettes_are_collected_up_to_256_colours() {
        let argb: Vec<u32> = (0..512).map(|i| 0xFF00_0000 | ((511 - i) / 2)).collect();
        let palette = get_color_palette(source(16, &argb)).unwrap();
        assert_eq!(
            palette,
            (0..256).map(|i| 0xFF00_0000 | i).collect::<Vec<_>>()
        );
        let argb: Vec<u32> = (0..257).collect();
        assert_eq!(get_color_palette(source(257, &argb)), None);
    }

    #[test]
    fn every_order_keeps_the_same_colours() {
        let argb: Vec<u32> = (0..900u32)
            .map(|i| (i * i % 23).wrapping_mul(0x0913_2745))
            .collect();
        let pic = source(30, &argb);
        let sorted = get_color_palette(pic).unwrap();
        for method in [
            PaletteSorting::SortedDefault,
            PaletteSorting::MinimizeDelta,
            PaletteSorting::ModifiedZeng,
        ] {
            let mut palette = palette_sort(method, pic, &sorted).unwrap();
            palette.sort_unstable();
            assert_eq!(palette, sorted);
        }
    }
}
