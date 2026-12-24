// Ported from libwebp 1.6.0 (4fa2191): src/enc/picture_tools_enc.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust.

//! Changing what lies under transparent pixels, and removing transparency.

use crate::{
    dsp::picture::{
        alpha,
        yuv::{YUV_HALF, rgb_to_u, rgb_to_v, rgb_to_y},
    },
    enc::Picture,
};

/// Side of the blocks that are cleaned up together, and of their chroma.
const SIZE: usize = 8;
const SIZE_2: usize = SIZE / 2;

/// The rows of a block, each cut to its columns.
fn block<T>(
    plane: &[T],
    stride: usize,
    (x, y): (usize, usize),
    (width, height): (usize, usize),
) -> impl Iterator<Item = &[T]> {
    let rows = plane[y * stride..].chunks(stride).take(height);
    rows.map(move |row| &row[x..x + width])
}

fn block_mut<T>(
    plane: &mut [T],
    stride: usize,
    (x, y): (usize, usize),
    (width, height): (usize, usize),
) -> impl Iterator<Item = &mut [T]> {
    let rows = plane[y * stride..].chunks_mut(stride).take(height);
    rows.map(move |row| &mut row[x..x + width])
}

/// `Flatten` and `FlattenARGB`.
fn flatten<T: Copy>(
    plane: &mut [T],
    value: T,
    stride: usize,
    position: (usize, usize),
    size: usize,
) {
    for row in block_mut(plane, stride, position, (size, size)) {
        row.fill(value);
    }
}

fn blend(v0: i32, v1: i32, alpha: i32) -> i32 {
    ((v0 * (255 - alpha) + v1 * alpha) * 0x101 + 256) >> 16
}

/// [`blend`] for an alpha that is the sum of four.
fn blend_10_bit(v0: u8, v1: u8, alpha: u32) -> u8 {
    let sum = u32::from(v0) * (1020 - alpha) + u32::from(v1) * alpha;
    ((sum * 0x101 + 1024) >> 18) as u8
}

/// The work of [`Picture::replace_transparent_pixels`], on the rows of a
/// picture or of a part of one.
pub(crate) fn replace_transparent_pixels<'a>(
    rows: impl Iterator<Item = &'a mut [u32]>,
    color: u32,
) {
    let alpha_replace = alpha::kernels().alpha_replace;
    for row in rows {
        alpha_replace(row, color & 0x00FF_FFFF);
    }
}

impl Picture<'_> {
    /// Gives transparent pixels the average luma of the others in the block.
    /// Returns whether the whole block is transparent.
    fn smoothen_block(&mut self, position: (usize, usize), size: (usize, usize)) -> bool {
        // Most blocks are all opaque or all transparent.
        if size == (SIZE, SIZE) {
            let (mut any, mut all) = (0, u64::MAX);
            for row in block(&self.a, self.a_stride, position, size) {
                let row = row.try_into().map_or(1, u64::from_ne_bytes);
                any |= row;
                all &= row;
            }
            if any == 0 || all == u64::MAX {
                return any == 0;
            }
        }
        let mut sum = 0;
        let mut count = 0;
        let alpha = block(&self.a, self.a_stride, position, size);
        let luma = block(&self.y, self.y_stride, position, size);
        for (alpha, luma) in alpha.zip(luma) {
            for (&alpha, &luma) in alpha.iter().zip(luma) {
                if alpha != 0 {
                    count += 1;
                    sum += u32::from(luma);
                }
            }
        }
        if count > 0 && count < (size.0 * size.1) as u32 {
            let average = (sum / count) as u8;
            let alpha = block(&self.a, self.a_stride, position, size);
            let luma = block_mut(self.y.to_mut(), self.y_stride, position, size);
            for (alpha, luma) in alpha.zip(luma) {
                for (&alpha, luma) in alpha.iter().zip(luma) {
                    if alpha == 0 {
                        *luma = average;
                    }
                }
            }
        }
        count == 0
    }

    /// `WebPReplaceTransparentPixels`: gives fully transparent pixels of an
    /// ARGB picture this colour, still transparent.
    pub(crate) fn replace_transparent_pixels(&mut self, color: u32) {
        if self.use_argb {
            let rows = self.argb.chunks_mut(self.argb_stride).take(self.height);
            replace_transparent_pixels(rows.map(|row| &mut row[..self.width]), color);
        }
    }

    /// `WebPCleanupTransparentArea`: makes fully transparent blocks flat, so
    /// that they compress better. What is left over to the right and at the
    /// bottom is only smoothed, and only in a YUV picture.
    pub(crate) fn cleanup_transparent_area(&mut self) {
        if self.use_argb {
            self.cleanup_argb();
        } else if self.has_alpha_plane() {
            self.cleanup_yuva();
        }
    }

    fn cleanup_argb(&mut self) {
        let stride = self.argb_stride;
        for y in 0..self.height / SIZE {
            // The colour of the current run of transparent blocks.
            let mut value = None;
            for x in 0..self.width / SIZE {
                let position = (x * SIZE, y * SIZE);
                let transparent = block(&self.argb, stride, position, (SIZE, SIZE))
                    .all(|row| row.iter().all(|argb| argb >> 24 == 0));
                if transparent {
                    let first = self.argb[position.1 * stride + position.0];
                    let value = *value.get_or_insert(first);
                    flatten(&mut self.argb, value, stride, position, SIZE);
                } else {
                    value = None;
                }
            }
        }
    }

    fn cleanup_yuva(&mut self) {
        let (width, height) = (self.width, self.height);
        let (y_stride, uv_stride) = (self.y_stride, self.uv_stride);
        for y in (0..height).step_by(SIZE) {
            let block_height = SIZE.min(height - y);
            let mut values = None;
            for x in (0..width).step_by(SIZE) {
                let block_width = SIZE.min(width - x);
                let transparent = self.smoothen_block((x, y), (block_width, block_height));
                if (block_width, block_height) != (SIZE, SIZE) {
                    continue;
                }
                if transparent {
                    let (uv_x, uv_y) = (x / 2, y / 2);
                    let uv = uv_y * uv_stride + uv_x;
                    let first = (self.y[y * y_stride + x], self.u[uv], self.v[uv]);
                    let (luma, u, v) = *values.get_or_insert(first);
                    flatten(self.y.to_mut(), luma, y_stride, (x, y), SIZE);
                    flatten(self.u.to_mut(), u, uv_stride, (uv_x, uv_y), SIZE_2);
                    flatten(self.v.to_mut(), v, uv_stride, (uv_x, uv_y), SIZE_2);
                } else {
                    values = None;
                }
            }
        }
    }

    /// `WebPBlendAlpha`: blends the picture over a `0xRRGGBB` background,
    /// which leaves every pixel opaque.
    pub(crate) fn blend_alpha(&mut self, background_rgb: u32) {
        let [_, red, green, blue] = background_rgb.to_be_bytes().map(i32::from);
        if self.use_argb {
            let background = 0xFF00_0000 | background_rgb;
            for row in self.argb.chunks_mut(self.argb_stride).take(self.height) {
                for argb in &mut row[..self.width] {
                    let [alpha, r, g, b] = argb.to_be_bytes().map(i32::from);
                    *argb = match alpha {
                        0xFF => continue,
                        0 => background,
                        _ => u32::from_be_bytes([
                            0xFF,
                            blend(red, r, alpha) as u8,
                            blend(green, g, alpha) as u8,
                            blend(blue, b, alpha) as u8,
                        ]),
                    };
                }
            }
        } else if self.has_alpha_plane() {
            self.blend_yuva(red, green, blue);
        }
    }

    fn blend_yuva(&mut self, red: i32, green: i32, blue: i32) {
        let (width, height) = (self.width, self.height);
        let y0 = rgb_to_y(red, green, blue, YUV_HALF);
        // These take the sum of four pixels.
        let u0 = rgb_to_u(4 * red, 4 * green, 4 * blue, 4 * YUV_HALF);
        let v0 = rgb_to_v(4 * red, 4 * green, 4 * blue, 4 * YUV_HALF);

        for y in 0..height {
            let alpha = &self.a[y * self.a_stride..][..width];
            let luma = &mut self.y.to_mut()[y * self.y_stride..][..width];
            for (luma, &alpha) in luma.iter_mut().zip(alpha) {
                if alpha < 0xFF {
                    *luma = blend(y0.into(), (*luma).into(), alpha.into()) as u8;
                }
            }
            // Chroma is blended with the first of the two rows it covers.
            if y % 2 == 0 {
                let next = if y + 1 == height { y } else { y + 1 };
                let next_alpha = &self.a[next * self.a_stride..][..width];
                let uv = y / 2 * self.uv_stride;
                let u = &mut self.u.to_mut()[uv..];
                let v = &mut self.v.to_mut()[uv..];
                let blocks = alpha.chunks(2).zip(next_alpha.chunks(2));
                for ((blocks, u), v) in blocks.zip(u).zip(v) {
                    let sum = |alpha: &[u8]| -> u32 {
                        // The last column of an odd width counts twice.
                        u32::from(alpha[0]) + u32::from(alpha[alpha.len() - 1])
                    };
                    let alpha = sum(blocks.0) + sum(blocks.1);
                    *u = blend_10_bit(u0, *u, alpha);
                    *v = blend_10_bit(v0, *v, alpha);
                }
            }
            self.a.to_mut()[y * self.a_stride..][..width].fill(0xFF);
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::picture::{self as oracle, Pixels};

    use super::*;
    use crate::{
        dsp::picture::test_util::Random,
        enc::picture::test_util::{SIZES, argb, pixels, yuva},
    };

    /// Runs an operation on ARGB and YUV pictures of every size and compares
    /// the results.
    fn check(ours: impl Fn(&mut Picture), theirs: impl Fn(&Pixels) -> Pixels) {
        let mut random = Random::new(7);
        for &(width, height) in SIZES {
            for mut picture in [
                argb(&mut random, width, height),
                yuva(&mut random, width, height, true),
                yuva(&mut random, width, height, false),
            ] {
                let expected = theirs(&pixels(&picture));
                ours(&mut picture);
                assert!(
                    pixels(&picture) == expected,
                    "{width}x{height}, ARGB {}, alpha {}",
                    picture.use_argb,
                    picture.has_alpha_plane()
                );
            }
        }
    }

    #[test]
    fn cleanup_matches_libwebp() {
        check(
            |picture| picture.cleanup_transparent_area(),
            oracle::cleanup_transparent_area,
        );
    }

    #[test]
    fn replacing_matches_libwebp() {
        for color in [0, 0x1234_5678] {
            check(
                |picture| picture.replace_transparent_pixels(color),
                |pixels| oracle::replace_transparent_pixels(pixels, color),
            );
        }
    }

    #[test]
    fn blending_matches_libwebp() {
        for background in [0, 0xFF_FFFF, 0x20_C0_77] {
            check(
                |picture| picture.blend_alpha(background),
                |pixels| oracle::blend_alpha(pixels, background),
            );
        }
    }
}
