// Ported from libwebp 1.6.0 (4fa2191): src/dsp/lossless.c and
// src/dsp/lossless_common.h.
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the function pointers are one
// table chosen once per process; the row-range entry points check their
// buffers' lengths and take an index into one buffer instead of pointers;
// neighbouring tiles with the same predictor are one call; predictors that wait
// for the pixel to the left are done in several rows at once;
// unpacking colour indices is a function for each number of pixels per byte, and
// reads indices that are not packed two at a time; those of alpha are looked up
// a byte at a time; palettes are looked up in the layout of the output, which is
// premultiplied for a whole run of pixels at once.

//! Decoder kernels for lossless images: the inverse predictor, colour and
//! colour-indexing transforms, and the conversions out of packed pixels.
//!
//! A pixel is a `u32`, `0xAARRGGBB`.

use std::sync::OnceLock;

use super::cpu::{self, CpuFeatures};
use super::dec::yuv::{PixelFormat, PixelLayout};
use super::picture::alpha;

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
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse41;
#[cfg(test)]
mod tests;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

/// What the predictors are made of, which the encoder shares.
pub(super) use portable::{
    average2, average3, average4, clamped_add_subtract_full, clamped_add_subtract_half, select,
};

/// Adds a prediction to each residual in `input` to give `out`.
///
/// # Safety
///
/// `input[..num_pixels]`, `upper[-1..=num_pixels]` and `out[-1]` are readable
/// and `out[..num_pixels]` is writable. `input` may be the same range as
/// `out`; `upper` ends before `out[num_pixels]`. The CPU has the instructions
/// the kernel was written for.
pub(crate) type PredictorAdd =
    unsafe fn(input: *const u32, upper: *const u32, num_pixels: usize, out: *mut u32);

/// A [`PredictorAdd`] for a block of rows `stride` apart, for predictors that do
/// not use the top-right pixel. The first row goes in front, and each row
/// follows the one above it a pixel behind, so that the pixels of a diagonal,
/// none of which needs another, are calculated together.
///
/// # Safety
///
/// Each of the block's rows is as [`PredictorAdd`] has it, with the end of the
/// row above it as `upper`, `num_pixels` is at most `stride` and at least
/// [`PredictorBlock::min_width`], and `input` is the same range as `out` or does
/// not overlap any of its rows. The CPU has the instructions the kernel was
/// written for.
type PredictorAddRows =
    unsafe fn(input: *const u32, out: *mut u32, stride: usize, num_pixels: usize);

/// Kernels for blocks of a certain size.
#[derive(Clone, Copy)]
struct PredictorBlock {
    /// The number of rows.
    rows: usize,
    /// By predictor mode. Those without are as fast row by row.
    add: [Option<PredictorAddRows>; 16],
}

impl PredictorBlock {
    /// The narrowest block worth the triangles at its ends.
    const fn min_width(&self) -> usize {
        4 * self.rows
    }
}

/// Predictors 3, 5, 9 and 10, which use the top-right pixel.
const USE_TOP_RIGHT: u32 = (1 << 3) | (1 << 5) | (1 << 9) | (1 << 10);

/// # Safety
///
/// `src[..num_pixels]` is readable and `dst[..num_pixels]` writable; they may
/// be the same range. The CPU has the instructions the kernel was written for.
type AddGreen = unsafe fn(src: *const u32, num_pixels: usize, dst: *mut u32);

/// # Safety
///
/// As for [`AddGreen`].
type TransformColorInverse =
    unsafe fn(m: Multipliers, src: *const u32, num_pixels: usize, dst: *mut u32);

/// # Safety
///
/// `src[..num_pixels]` is readable and `dst` writable for the bytes that many
/// pixels take; they do not overlap. The CPU has the instructions the kernel
/// was written for.
type Convert = unsafe fn(src: *const u32, num_pixels: usize, dst: *mut u8);

/// Writes the colour of each byte, in three or four bytes.
///
/// # Safety
///
/// `src[..num_pixels]` is readable and `dst` writable for the bytes that many
/// pixels take; they do not overlap. The CPU has the instructions the kernel
/// was written for.
type LookUp = unsafe fn(colors: &Colors, src: *const u8, num_pixels: usize, dst: *mut u8);

/// The most colours that the x86 kernels look up in tables of 16.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const MAX_COLORS_X86: usize = 64;

/// A colour for each byte.
pub(crate) struct Colors {
    /// The first byte of the pixel in the lowest one, and so on. The last is 0
    /// if the pixels have three.
    colors: [u32; 256],
    /// The same by byte.
    channels: [[u8; 256]; 4],
    /// All from here on are 0.
    len: usize,
}

/// The kernels in use.
#[derive(Clone, Copy)]
pub(crate) struct Kernels {
    /// By predictor mode. Modes 14 and 15 do not exist and act as mode 0.
    predictors_add: [PredictorAdd; 16],
    /// From the most rows to the fewest.
    predictor_blocks: &'static [PredictorBlock],
    add_green_to_blue_and_red: AddGreen,
    transform_color_inverse: TransformColorInverse,
    convert_bgra_to_rgb: Convert,
    convert_bgra_to_bgr: Convert,
    convert_bgra_to_rgba: Convert,
    look_up_rgb: LookUp,
    look_up_rgba: LookUp,
}

impl Kernels {
    const PORTABLE: Kernels = Kernels {
        predictors_add: [
            portable::predictor_add0,
            portable::predictor_add1,
            portable::predictor_add2,
            portable::predictor_add3,
            portable::predictor_add4,
            portable::predictor_add5,
            portable::predictor_add6,
            portable::predictor_add7,
            portable::predictor_add8,
            portable::predictor_add9,
            portable::predictor_add10,
            portable::predictor_add11,
            portable::predictor_add12,
            portable::predictor_add13,
            portable::predictor_add0,
            portable::predictor_add0,
        ],
        predictor_blocks: &[],
        add_green_to_blue_and_red: portable::add_green_to_blue_and_red,
        transform_color_inverse: portable::transform_color_inverse,
        convert_bgra_to_rgb: portable::convert_bgra_to_rgb,
        convert_bgra_to_bgr: portable::convert_bgra_to_bgr,
        convert_bgra_to_rgba: portable::convert_bgra_to_rgba,
        look_up_rgb: portable::look_up_rgb,
        look_up_rgba: portable::look_up_rgba,
    };

    /// The fastest kernels for a CPU: `VP8LDspInit`.
    #[allow(unused_variables)]
    fn select(features: CpuFeatures) -> Kernels {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if features.avx512 {
                return Kernels::AVX512;
            }
            if features.avx2 {
                return Kernels::AVX2;
            }
            if features.sse41 {
                return Kernels::SSE41;
            }
            if features.sse2 {
                return Kernels::SSE2;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if features.neon {
            return Kernels::NEON;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if features.simd128 {
            return Kernels::WASM;
        }
        Kernels::PORTABLE
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    const NEON: Kernels = Kernels {
        predictors_add: [
            neon::predictor_add0,
            neon::predictor_add1,
            neon::predictor_add2,
            neon::predictor_add3,
            neon::predictor_add4,
            neon::predictor_add5,
            neon::predictor_add6,
            neon::predictor_add7,
            neon::predictor_add8,
            neon::predictor_add9,
            neon::predictor_add10,
            neon::predictor_add11,
            neon::predictor_add12,
            neon::predictor_add13,
            neon::predictor_add0,
            neon::predictor_add0,
        ],
        predictor_blocks: neon::PREDICTOR_BLOCKS,
        add_green_to_blue_and_red: neon::add_green_to_blue_and_red,
        transform_color_inverse: neon::transform_color_inverse,
        convert_bgra_to_rgb: neon::convert_bgra_to_rgb,
        convert_bgra_to_bgr: neon::convert_bgra_to_bgr,
        convert_bgra_to_rgba: neon::convert_bgra_to_rgba,
        look_up_rgb: neon::look_up_rgb,
        look_up_rgba: neon::look_up_rgba,
    };

    #[cfg(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    const SSE2: Kernels = Kernels {
        predictors_add: [
            sse2::predictor_add0,
            sse2::predictor_add1,
            sse2::predictor_add2,
            sse2::predictor_add3,
            sse2::predictor_add4,
            sse2::predictor_add5,
            sse2::predictor_add6,
            sse2::predictor_add7,
            sse2::predictor_add8,
            sse2::predictor_add9,
            sse2::predictor_add10,
            sse2::predictor_add11,
            sse2::predictor_add12,
            sse2::predictor_add13,
            sse2::predictor_add0,
            sse2::predictor_add0,
        ],
        predictor_blocks: sse2::PREDICTOR_BLOCKS,
        add_green_to_blue_and_red: sse2::add_green_to_blue_and_red,
        transform_color_inverse: sse2::transform_color_inverse,
        convert_bgra_to_rgb: sse2::convert_bgra_to_rgb,
        convert_bgra_to_bgr: sse2::convert_bgra_to_bgr,
        convert_bgra_to_rgba: sse2::convert_bgra_to_rgba,
        look_up_rgb: portable::look_up_rgb,
        look_up_rgba: portable::look_up_rgba,
    };

    #[cfg(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    const SSE41: Kernels = Kernels {
        transform_color_inverse: sse41::transform_color_inverse,
        convert_bgra_to_rgb: sse41::convert_bgra_to_rgb,
        convert_bgra_to_bgr: sse41::convert_bgra_to_bgr,
        look_up_rgb: sse41::look_up_rgb,
        look_up_rgba: sse41::look_up_rgba,
        ..Kernels::SSE2
    };

    /// The palettes, the green and the predictors for one row are those for x86.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    const WASM: Kernels = Kernels {
        predictor_blocks: wasm::PREDICTOR_BLOCKS,
        transform_color_inverse: wasm::transform_color_inverse,
        convert_bgra_to_rgb: wasm::convert_bgra_to_rgb,
        convert_bgra_to_bgr: wasm::convert_bgra_to_bgr,
        convert_bgra_to_rgba: wasm::convert_bgra_to_rgba,
        ..Kernels::SSE41
    };

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    const AVX2: Kernels = Kernels {
        predictors_add: [
            avx2::predictor_add0,
            avx2::predictor_add1,
            avx2::predictor_add2,
            avx2::predictor_add3,
            avx2::predictor_add4,
            sse2::predictor_add5,
            sse2::predictor_add6,
            sse2::predictor_add7,
            avx2::predictor_add8,
            avx2::predictor_add9,
            sse2::predictor_add10,
            sse2::predictor_add11,
            sse2::predictor_add12,
            sse2::predictor_add13,
            avx2::predictor_add0,
            avx2::predictor_add0,
        ],
        predictor_blocks: avx2::PREDICTOR_BLOCKS,
        add_green_to_blue_and_red: avx2::add_green_to_blue_and_red,
        transform_color_inverse: avx2::transform_color_inverse,
        convert_bgra_to_rgb: sse41::convert_bgra_to_rgb,
        convert_bgra_to_bgr: sse41::convert_bgra_to_bgr,
        convert_bgra_to_rgba: avx2::convert_bgra_to_rgba,
        look_up_rgb: avx2::look_up_rgb,
        look_up_rgba: avx2::look_up_rgba,
    };

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    const AVX512: Kernels = Kernels {
        predictors_add: [
            avx512::predictor_add0,
            avx512::predictor_add1,
            avx512::predictor_add2,
            avx512::predictor_add3,
            avx512::predictor_add4,
            sse2::predictor_add5,
            sse2::predictor_add6,
            sse2::predictor_add7,
            avx512::predictor_add8,
            avx512::predictor_add9,
            sse2::predictor_add10,
            sse2::predictor_add11,
            sse2::predictor_add12,
            sse2::predictor_add13,
            avx512::predictor_add0,
            avx512::predictor_add0,
        ],
        predictor_blocks: avx2::PREDICTOR_BLOCKS,
        add_green_to_blue_and_red: avx512::add_green_to_blue_and_red,
        transform_color_inverse: avx512::transform_color_inverse,
        convert_bgra_to_rgb: avx512::convert_bgra_to_rgb,
        convert_bgra_to_bgr: avx512::convert_bgra_to_bgr,
        convert_bgra_to_rgba: avx512::convert_bgra_to_rgba,
        look_up_rgb: avx2::look_up_rgb,
        look_up_rgba: avx2::look_up_rgba,
    };
}

/// The kernels for the running CPU.
pub(crate) fn kernels() -> &'static Kernels {
    static KERNELS: OnceLock<Kernels> = OnceLock::new();
    KERNELS.get_or_init(|| Kernels::select(cpu::features()))
}

/// The number of tiles of `1 << sampling_bits` pixels that cover `size`.
#[inline]
pub(crate) fn sub_sample_size(size: usize, sampling_bits: u32) -> usize {
    (size + (1 << sampling_bits) - 1) >> sampling_bits
}

/// The colour transform's coefficients for one tile.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Multipliers {
    green_to_red: i8,
    green_to_blue: i8,
    red_to_blue: i8,
}

impl Multipliers {
    #[inline]
    fn from_color_code(color_code: u32) -> Multipliers {
        Multipliers {
            green_to_red: color_code as i8,
            green_to_blue: (color_code >> 8) as i8,
            red_to_blue: (color_code >> 16) as i8,
        }
    }
}

/// Which transform an image was encoded with. The values are the format's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransformType {
    Predictor = 0,
    CrossColor = 1,
    SubtractGreen = 2,
    ColorIndexing = 3,
}

/// A transform to undo, with the size of the image it gives.
#[derive(Clone, Debug)]
pub(crate) struct Transform {
    pub(crate) kind: TransformType,
    /// Log2 of the tile size, or for colour indexing of the pixels per byte.
    pub(crate) bits: u32,
    pub(crate) xsize: usize,
    pub(crate) ysize: usize,
    /// One entry per tile, or the colour map. Empty for subtract-green.
    pub(crate) data: Vec<u32>,
}

/// Where [`inverse_transform`] reads its pixels.
#[derive(Clone, Copy)]
pub(crate) enum Source<'a> {
    /// A separate buffer that starts at the first row wanted.
    Rows(&'a [u32]),
    /// The range the output goes to.
    InPlace,
}

/// `PredictorInverseTransform_C`.
///
/// # Safety
///
/// For `n = (y_end - y_start) * xsize`: `input[..n]` is readable,
/// `out[..n]` is writable, `out[-xsize..0]` is readable, `input` is `out` or
/// does not overlap `out[-xsize..n]`, and `xsize > 0`.
unsafe fn predictor_inverse_transform(
    kernels: &Kernels,
    transform: &Transform,
    y_start: usize,
    y_end: usize,
    mut input: *const u32,
    mut out: *mut u32,
) {
    let width = transform.xsize;
    let tile_width = 1usize << transform.bits;
    let tiles_per_row = sub_sample_size(width, transform.bits);
    let mut y = y_start;
    while y < y_end {
        if y > 0 {
            // As many rows as one of the blocks has, if the tiles are the same
            // and none uses the pixels that a block does not have yet.
            let tile_row_end = ((y >> transform.bits) + 1) << transform.bits;
            let rows_left = tile_row_end.min(y_end) - y;
            let modes = &transform.data[(y >> transform.bits) * tiles_per_row..][..tiles_per_row];
            if let Some(block) = kernels
                .predictor_blocks
                .iter()
                .find(|block| block.rows <= rows_left)
                && modes
                    .iter()
                    .all(|mode| USE_TOP_RIGHT >> ((mode >> 8) & 0xf) & 1 == 0)
            {
                // SAFETY: there are `block.rows` rows from `y` on, before
                // `y_end`, and what the caller vouches for holds for all.
                unsafe {
                    predictor_inverse_block(kernels, transform, block, modes, input, out);
                    input = input.add(block.rows * width);
                    out = out.add(block.rows * width);
                }
                y += block.rows;
                continue;
            }
        }
        // SAFETY: `input` and `out` are at the start of a row inside the
        // ranges the caller vouches for, and each kernel is given pixels
        // `x..x_end` of that row, `x_end <= width`. The row above is the
        // previous output row, or for the first the `width` pixels before
        // `out`. A predictor other than L and T is only used from column 1 and
        // row 1 on, so its `upper[-1]` is in the row above, `upper[n]` is at
        // most the first pixel of this row, and `out[-1]` is in this row.
        unsafe {
            if y == 0 {
                // The first row follows the L (mode 1) predictor.
                portable::predictor_add0(input, out, 1, out);
                (kernels.predictors_add[1])(input.add(1), out, width - 1, out.add(1));
            } else {
                // The first pixel follows the T (mode 2) predictor.
                portable::predictor_add2(input, out.sub(width), 1, out);
                let modes = &transform.data[(y >> transform.bits) * tiles_per_row..];
                let mut x = 1;
                let mut tiles_end = 0;
                // Neighbouring tiles of the same mode are done as one.
                for tiles in modes[..tiles_per_row].chunk_by(|a, b| (a ^ b) & 0xf00 == 0) {
                    tiles_end += tiles.len() * tile_width;
                    let x_end = tiles_end.min(width);
                    if x >= x_end {
                        // Only with one-pixel-wide images or tiles.
                        continue;
                    }
                    let add = kernels.predictors_add[(tiles[0] >> 8) as usize & 0xf];
                    add(input.add(x), out.add(x).sub(width), x_end - x, out.add(x));
                    x = x_end;
                }
            }
            input = input.add(width);
            out = out.add(width);
        }
        y += 1;
    }
}

/// The part of [`predictor_inverse_transform`] for the rows of a block. None is
/// the first of the image, all are in the tiles that `modes` is for, and none
/// of those uses the top-right pixel.
///
/// # Safety
///
/// As for [`predictor_inverse_transform`], with `n = block.rows * xsize`.
unsafe fn predictor_inverse_block(
    kernels: &Kernels,
    transform: &Transform,
    block: &PredictorBlock,
    modes: &[u32],
    input: *const u32,
    out: *mut u32,
) {
    let width = transform.xsize;
    // SAFETY: each kernel is given pixels `x..x_end` of rows inside the ranges
    // the caller vouches for, `x_end <= width`. A row's first pixel is done
    // before the others, and pixels `x..` after those to their left. So the
    // pixels above, up to `x_end`, and the one to the left are done, and those
    // above and `x_end` right are in the buffer.
    unsafe {
        for row in 0..block.rows {
            // The first pixel follows the T (mode 2) predictor.
            let out = out.add(row * width);
            portable::predictor_add2(input.add(row * width), out.sub(width), 1, out);
        }
        let mut x = 1;
        let mut tiles_end = 0;
        for tiles in modes.chunk_by(|a, b| (a ^ b) & 0xf00 == 0) {
            tiles_end += tiles.len() << transform.bits;
            let x_end = tiles_end.min(width);
            if x >= x_end {
                continue;
            }
            let mode = (tiles[0] >> 8) as usize & 0xf;
            let (input, out, n) = (input.add(x), out.add(x), x_end - x);
            match block.add[mode] {
                Some(add) if n >= block.min_width() => add(input, out, width, n),
                _ => {
                    for row in 0..block.rows {
                        let out = out.add(row * width);
                        let add = kernels.predictors_add[mode];
                        add(input.add(row * width), out.sub(width), n, out);
                    }
                }
            }
            x = x_end;
        }
    }
}

/// `ColorSpaceInverseTransform_C`.
///
/// # Safety
///
/// For `n = (y_end - y_start) * xsize`: `src[..n]` is readable, `dst[..n]`
/// writable, and they are the same range or do not overlap.
unsafe fn color_space_inverse_transform(
    kernels: &Kernels,
    transform: &Transform,
    y_start: usize,
    y_end: usize,
    mut src: *const u32,
    mut dst: *mut u32,
) {
    let width = transform.xsize;
    let tile_width = 1usize << transform.bits;
    let tiles_per_row = sub_sample_size(width, transform.bits);
    for y in y_start..y_end {
        let codes = &transform.data[(y >> transform.bits) * tiles_per_row..];
        let mut left = width;
        for &code in &codes[..tiles_per_row] {
            let n = tile_width.min(left);
            // SAFETY: the tiles of a row add up to `width` pixels, so `src`
            // and `dst` stay inside the ranges the caller vouches for.
            unsafe {
                (kernels.transform_color_inverse)(Multipliers::from_color_code(code), src, n, dst);
                src = src.add(n);
                dst = dst.add(n);
            }
            left -= n;
        }
    }
}

/// `ColorIndexInverseTransform_C`, for `1 << BITS` pixels per byte.
///
/// # Safety
///
/// `BITS` is `transform.bits`. For `rows = y_end - y_start`:
/// `src[..rows * sub_sample_size(xsize, BITS)]` is readable and
/// `dst[..rows * xsize]` writable. They do not overlap, or they end at the same
/// pixel. `transform.data` has `1 << (8 >> BITS)` entries or more.
unsafe fn color_index_inverse_transform<const BITS: u32>(
    transform: &Transform,
    y_start: usize,
    y_end: usize,
    mut src: *const u32,
    mut dst: *mut u32,
) {
    let bits_per_pixel = 8 >> BITS;
    let pixels_per_byte = 1usize << BITS;
    let bit_mask = (1u32 << bits_per_pixel) - 1;
    let color_map = &transform.data[..=bit_mask as usize];
    // SAFETY: an index is at most `bit_mask`.
    let color = |index: u32| unsafe { *color_map.get_unchecked((index & bit_mask) as usize) };
    let (whole, rest) = (
        transform.xsize / pixels_per_byte,
        transform.xsize % pixels_per_byte,
    );
    for _ in y_start..y_end {
        // SAFETY: a row reads one packed pixel per `pixels_per_byte` pixels
        // written, the last of which may be fewer, which is what the caller
        // vouches for. A packed pixel is read before any of its pixels is
        // written, and with both ranges ending together the writes never pass
        // the next one to read. For `BITS == 0` they are the same range or do
        // not overlap, and four pixels are read before they are written.
        unsafe {
            let mut whole = whole;
            if BITS == 0 && cfg!(target_endian = "little") {
                // Two pixels to a load and to a store.
                while whole >= 4 {
                    let [a, b] = src.cast::<[u64; 2]>().read_unaligned();
                    let pair = |indexes: u64| {
                        let first = color((indexes >> 8) as u32);
                        let second = color((indexes >> 40) as u32);
                        u64::from(first) | (u64::from(second) << 32)
                    };
                    dst.cast::<[u64; 2]>().write_unaligned([pair(a), pair(b)]);
                    src = src.add(4);
                    dst = dst.add(4);
                    whole -= 4;
                }
            }
            for _ in 0..whole {
                let packed_pixels = *src >> 8;
                src = src.add(1);
                for x in 0..pixels_per_byte {
                    *dst.add(x) = color(packed_pixels >> (x as u32 * bits_per_pixel));
                }
                dst = dst.add(pixels_per_byte);
            }
            if rest > 0 {
                let packed_pixels = *src >> 8;
                src = src.add(1);
                for x in 0..rest {
                    *dst.add(x) = color(packed_pixels >> (x as u32 * bits_per_pixel));
                }
                dst = dst.add(rest);
            }
        }
    }
}

/// Undoes `transform` for rows `row_start..row_end`: `VP8LInverseTransform`.
///
/// The output goes to `buffer[out_start..]`. The `xsize` pixels before
/// `out_start` hold the last output row of the previous call; the predictor
/// transform reads them, and leaves its own last row there for the next call.
///
/// # Panics
///
/// If the rows are not in the image or a buffer is too short for them.
pub(crate) fn inverse_transform(
    kernels: &Kernels,
    transform: &Transform,
    row_start: usize,
    row_end: usize,
    source: Source<'_>,
    buffer: &mut [u32],
    out_start: usize,
) {
    let width = transform.xsize;
    let bits = transform.bits;
    assert!(row_start < row_end && row_end <= transform.ysize);
    assert!(width > 0 && width <= out_start);
    let rows = row_end - row_start;
    let num_out = rows * width;
    assert!(buffer.len() >= out_start && buffer.len() - out_start >= num_out);
    let num_in = match transform.kind {
        TransformType::ColorIndexing => {
            assert!(bits <= 3 && transform.data.len() >= 1 << (8 >> bits));
            rows * sub_sample_size(width, bits)
        }
        TransformType::Predictor | TransformType::CrossColor => {
            let tiles = sub_sample_size(width, bits) * sub_sample_size(row_end, bits);
            assert!(transform.data.len() >= tiles);
            num_out
        }
        TransformType::SubtractGreen => num_out,
    };

    // SAFETY: `out_start` is within the buffer.
    let out = unsafe { buffer.as_mut_ptr().add(out_start) };
    let (input, in_place) = match source {
        Source::Rows(rows) => {
            assert!(rows.len() >= num_in);
            (rows.as_ptr(), false)
        }
        Source::InPlace => (out.cast_const(), true),
    };

    // SAFETY: the assertions above make `out[-width..num_out]` part of
    // `buffer` and `input[..num_in]` readable. `input` is either a shared
    // slice, which cannot overlap `buffer`, or `out` itself. `num_in` is at
    // most `num_out`, so in place the packed pixels are moved to a range that
    // ends where the output ends. The kernels were chosen for this CPU.
    unsafe {
        match transform.kind {
            TransformType::SubtractGreen => {
                (kernels.add_green_to_blue_and_red)(input, num_out, out);
            }
            TransformType::Predictor => {
                predictor_inverse_transform(kernels, transform, row_start, row_end, input, out);
                if row_end != transform.ysize {
                    // The last row is the top row of the next call.
                    out.sub(width)
                        .copy_from_nonoverlapping(out.add(num_out - width), width);
                }
            }
            TransformType::CrossColor => {
                color_space_inverse_transform(kernels, transform, row_start, row_end, input, out);
            }
            TransformType::ColorIndexing => {
                let input = if in_place && bits > 0 {
                    // Move the packed pixels to the end of the unpacked region
                    // so that unpacking can go forwards.
                    let packed = out.add(num_out - num_in);
                    packed.copy_from(out, num_in);
                    packed.cast_const()
                } else {
                    input
                };
                let undo = match bits {
                    0 => color_index_inverse_transform::<0>,
                    1 => color_index_inverse_transform::<1>,
                    2 => color_index_inverse_transform::<2>,
                    _ => color_index_inverse_transform::<3>,
                };
                undo(transform, row_start, row_end, input, out);
            }
        }
    }
}

/// Undoes a colour-indexing transform on pixels held as one byte each,
/// keeping the green byte of the colours:
/// `VP8LColorIndexInverseTransformAlpha`.
pub(crate) struct AlphaUnpacker {
    width: usize,
    bits: u32,
    /// The alpha values that each byte stands for, from the low byte on.
    unpacked: [u64; 256],
}

impl AlphaUnpacker {
    /// # Panics
    ///
    /// If the transform is not colour indexing.
    pub(crate) fn new(transform: &Transform) -> Self {
        assert!(transform.kind == TransformType::ColorIndexing);
        assert!(transform.bits <= 3 && transform.xsize > 0);
        let bits_per_pixel = 8 >> transform.bits;
        let bit_mask = (1usize << bits_per_pixel) - 1;
        let unpacked = std::array::from_fn(|packed| {
            (0..8 / bits_per_pixel).fold(0, |alphas, x| {
                let index = (packed >> (x * bits_per_pixel)) & bit_mask;
                let argb = transform.data.get(index).copied().unwrap_or_default();
                alphas | (u64::from((argb >> 8) as u8) << (8 * x))
            })
        });
        Self {
            width: transform.xsize,
            bits: transform.bits,
            unpacked,
        }
    }

    /// Unpacks `rows` rows, which `src` and `dst` start with.
    ///
    /// # Panics
    ///
    /// If a buffer is too short.
    pub(crate) fn unpack(&self, rows: usize, src: &[u8], dst: &mut [u8]) {
        let src = &src[..rows * sub_sample_size(self.width, self.bits)];
        let dst = &mut dst[..rows * self.width];
        match self.bits {
            0 => self.unpack_rows::<1>(src, dst),
            1 => self.unpack_rows::<2>(src, dst),
            2 => self.unpack_rows::<4>(src, dst),
            _ => self.unpack_rows::<8>(src, dst),
        }
    }

    /// With `N` pixels to a byte.
    #[inline]
    fn unpack_rows<const N: usize>(&self, src: &[u8], dst: &mut [u8]) {
        let alphas_of = |packed: u8| self.unpacked[usize::from(packed)].to_le_bytes();
        let rows = src.chunks_exact(self.width.div_ceil(N));
        for (src, dst) in rows.zip(dst.chunks_exact_mut(self.width)) {
            let (whole, rest) = dst.as_chunks_mut::<N>();
            for (alphas, &packed) in whole.iter_mut().zip(src) {
                alphas.copy_from_slice(&alphas_of(packed)[..N]);
            }
            if let Some(&last) = src.last() {
                rest.copy_from_slice(&alphas_of(last)[..rest.len()]);
            }
        }
    }
}

/// Undoes a colour-indexing transform and the order of the bytes in one step,
/// for pixels of `BYTES` bytes, 3 or 4, in the output.
pub(crate) struct Palette<const BYTES: usize> {
    width: usize,
    bits: u32,
    /// The pixels that each byte stands for, from the low bits on.
    unpacked: [[u8; 32]; 256],
    /// The first of them.
    colors: Colors,
    /// Whether all of them are opaque.
    opaque: [bool; 256],
}

impl<const BYTES: usize> Palette<BYTES> {
    /// Nothing if there are other transforms. The pixels of `layout` have
    /// `BYTES` bytes.
    pub(crate) fn new(transforms: &[Transform], layout: PixelLayout) -> Option<Self> {
        let [transform] = transforms else {
            return None;
        };
        if transform.kind != TransformType::ColorIndexing {
            return None;
        }
        assert!(transform.bits <= 3 && transform.xsize > 0);
        assert!((BYTES == 3 || BYTES == 4) && BYTES == layout.bytes());
        // At most 256, and one for each index of the bits a pixel has.
        let mut pixels = vec![0; BYTES * transform.data.len()];
        convert_bgra(kernels(), layout, &transform.data, &mut pixels);
        let (pixels, _) = pixels.as_chunks::<BYTES>();
        let bits_per_pixel = 8 >> transform.bits;
        let bit_mask = (1usize << bits_per_pixel) - 1;
        let mut palette = Self {
            width: transform.xsize,
            bits: transform.bits,
            unpacked: [[0; 32]; 256],
            colors: Colors::new(|_| [0; 4]),
            opaque: [true; 256],
        };
        for (packed, unpacked) in palette.unpacked.iter_mut().enumerate() {
            for (x, pixel) in unpacked
                .chunks_exact_mut(BYTES)
                .take(1 << transform.bits)
                .enumerate()
            {
                let index = (packed >> (x * bits_per_pixel)) & bit_mask;
                let argb = transform.data.get(index).copied().unwrap_or_default();
                pixel.copy_from_slice(pixels.get(index).unwrap_or(&[0; BYTES]));
                palette.opaque[packed] &= argb >> 24 == 0xff;
            }
        }
        if transform.bits == 0 {
            palette.colors = Colors::new(|index| {
                let mut color = [0; 4];
                color[..BYTES].copy_from_slice(&palette.unpacked[index][..BYTES]);
                color
            });
        }
        Some(palette)
    }

    /// Whether the pixels that `packed` stands for are all opaque. In a row
    /// whose last byte is not full, the rest counts too.
    pub(crate) fn is_opaque(&self, packed: &[u8]) -> bool {
        let is_opaque = |&packed: &u8| self.opaque[usize::from(packed)];
        packed
            .iter()
            .map(is_opaque)
            .fold(true, |all, one| all & one)
    }

    /// Unpacks rows, as many as `src` has.
    ///
    /// # Panics
    ///
    /// If `dst` is too short.
    pub(crate) fn unpack(&self, src: &[u8], dst: &mut [u8]) {
        let packed_width = sub_sample_size(self.width, self.bits);
        let dst = &mut dst[..src.len() / packed_width * self.width * BYTES];
        match (self.bits, BYTES) {
            (0, _) => self.colors.look_up::<BYTES>(kernels(), src, dst),
            (1, 3) => self.unpack_rows::<6>(src, dst),
            (1, _) => self.unpack_rows::<8>(src, dst),
            (2, 3) => self.unpack_rows::<12>(src, dst),
            (2, _) => self.unpack_rows::<16>(src, dst),
            (_, 3) => self.unpack_rows::<24>(src, dst),
            _ => self.unpack_rows::<32>(src, dst),
        }
    }

    /// With `N` bytes of output to a byte.
    #[inline]
    fn unpack_rows<const N: usize>(&self, src: &[u8], dst: &mut [u8]) {
        let rows = src.chunks_exact(sub_sample_size(self.width, self.bits));
        for (src, dst) in rows.zip(dst.chunks_exact_mut(self.width * BYTES)) {
            let (whole, rest) = dst.as_chunks_mut::<N>();
            for (pixels, &packed) in whole.iter_mut().zip(src) {
                pixels.copy_from_slice(&self.unpacked[usize::from(packed)][..N]);
            }
            if let Some(&last) = src.last() {
                rest.copy_from_slice(&self.unpacked[usize::from(last)][..rest.len()]);
            }
        }
    }
}

impl Colors {
    /// `color` gives the bytes of a pixel for an index, with 0 for a fourth that
    /// it does not have.
    fn new(color: impl Fn(usize) -> [u8; 4]) -> Self {
        let mut colors = Self {
            colors: [0; 256],
            channels: [[0; 256]; 4],
            len: 0,
        };
        for index in 0..256 {
            let color = color(index);
            colors.colors[index] = u32::from_le_bytes(color);
            for (channel, value) in colors.channels.iter_mut().zip(color) {
                channel[index] = value;
            }
            if colors.colors[index] != 0 {
                colors.len = index + 1;
            }
        }
        colors
    }

    /// To pixels of `BYTES` bytes, 3 or 4.
    fn look_up<const BYTES: usize>(&self, kernels: &Kernels, src: &[u8], dst: &mut [u8]) {
        assert!(BYTES == 3 || BYTES == 4);
        let look_up = if BYTES == 3 {
            kernels.look_up_rgb
        } else {
            kernels.look_up_rgba
        };
        let dst = &mut dst[..BYTES * src.len()];
        // SAFETY: `dst` has the bytes for each pixel, the slices cannot overlap,
        // and the kernel was chosen for this CPU.
        unsafe { look_up(self, src.as_ptr(), src.len(), dst.as_mut_ptr()) }
    }
}

/// `VP8LConvertFromBGRA`: writes pixels in a certain layout. They have the
/// transformed values, whatever the image's header says of its alpha.
pub(crate) fn convert_bgra(kernels: &Kernels, layout: PixelLayout, src: &[u32], dst: &mut [u8]) {
    let dst = &mut dst[..layout.bytes() * src.len()];
    let convert = match layout.format {
        PixelFormat::Rgb => kernels.convert_bgra_to_rgb,
        PixelFormat::Bgr => kernels.convert_bgra_to_bgr,
        PixelFormat::Rgba => kernels.convert_bgra_to_rgba,
        // The compiler makes these as wide as the registers it can use.
        PixelFormat::Bgra => {
            for (bytes, &argb) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                *bytes = argb.to_le_bytes();
            }
            return premultiply(layout, dst);
        }
        PixelFormat::Argb => {
            for (bytes, &argb) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                *bytes = argb.to_be_bytes();
            }
            return premultiply(layout, dst);
        }
    };
    // SAFETY: `dst` has the bytes for each pixel, the slices cannot overlap,
    // and the kernel was chosen for this CPU.
    unsafe { convert(src.as_ptr(), src.len(), dst.as_mut_ptr()) }
    premultiply(layout, dst);
}

/// Multiplies the colours of pixels by their alpha, if they are to be.
fn premultiply(layout: PixelLayout, pixels: &mut [u8]) {
    if layout.premultiplied && !pixels.is_empty() {
        let len = pixels.len();
        (alpha::kernels().apply_alpha_multiply)(pixels, layout.alpha_first(), len / 4, 1, len);
    }
}

/// [`convert_bgra`] for as many pixels as `dst` has, whose bytes in memory
/// become the ones of the layout. That has four of them.
pub(crate) fn convert_bgra_pixels(
    kernels: &Kernels,
    layout: PixelLayout,
    src: &[u32],
    dst: &mut [u32],
) {
    let src = &src[..dst.len()];
    // SAFETY: any four bytes are a `u32`, and the other way around, and bytes
    // need no alignment.
    let (_, dst, _) = unsafe { dst.align_to_mut::<u8>() };
    convert_bgra(kernels, layout, src, dst);
}

/// The same memory as pixels, if it is aligned for that and there is nothing
/// left over.
pub(crate) fn as_pixels(bytes: &mut [u8]) -> Option<&mut [u32]> {
    // SAFETY: any four bytes are a `u32`, and the other way around.
    match unsafe { bytes.align_to_mut::<u32>() } {
        ([], pixels, []) => Some(pixels),
        _ => None,
    }
}
