// Ported from libwebp 1.6.0 (4fa2191): src/enc/vp8l_enc.c
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; there are no progress reports
// and no statistics; a palette is applied through a lookup of the sorted colours
// when no perfect hash is found first; the pixels between two copies are written
// in pieces of a tile, two at a time if only their green differs; the indices of
// a palette take a byte for each pixel, with a table of their colours, and so do
// the levels of an alpha plane, which are only copied where a transform changes
// them.

//! Chooses the transforms of a lossless image and codes it.

use std::borrow::Cow;

use super::{
    super::{
        Config, EncodeError, Picture,
        encode::{in_parallel, uses_threads},
    },
    LEVEL_COLORS, Source,
    backward_refs::{
        BackwardRefs, HashChain, LZ77_BOX, LZ77_RLE, LZ77_STANDARD, MAX_COLOR_CACHE_BITS, Piece,
        PixOrCopy, get_backward_references,
    },
    bit_writer::BitWriter,
    green_colors,
    histogram::{
        CODE_LENGTH_CODES, Histogram, NUM_LENGTH_CODES, NUM_LITERAL_CODES, bits_entropy,
        get_histo_image_symbols,
    },
    huffman_encode::{
        HuffmanScratch, HuffmanTreeCode, HuffmanTreeToken, create_compressed_huffman_tree,
        create_huffman_tree,
    },
    near_lossless::apply_near_lossless,
    palette::{
        MAX_PALETTE_SIZE, PaletteSorting, get_color_palette, get_level_palette, palette_sort,
        prepare_map_to_palette, search_color,
    },
    pixels::{ColorTable, Pixel, Pixels},
    predictor::{
        MAX_TRANSFORM_BITS, MIN_TRANSFORM_BITS, color_space_transform, optimize_sampling,
        residual_bytes, residual_image,
    },
    try_vec,
};
use crate::dsp::lossless_enc::{
    LOG_2_PRECISION_BITS, bits_log2_floor, dsp, fast_log2, prefix_encode, sub_pixels,
    sub_sample_size,
};

/// Maximum number of histogram images (sub-blocks).
const MAX_HUFF_IMAGE_SIZE: usize = 2600;
const MIN_HUFFMAN_BITS: u32 = 2;
const NUM_HUFFMAN_BITS: u32 = 3;
const MAX_HUFFMAN_BITS: u32 = MIN_HUFFMAN_BITS + (1 << NUM_HUFFMAN_BITS) - 1;
const NUM_TRANSFORM_BITS: u32 = 3;
/// Empirical value for which it becomes too computationally expensive to
/// compute the best predictor image.
const MAX_PREDICTOR_IMAGE_SIZE: usize = 1 << 14;

const TRANSFORM_PRESENT: u32 = 1;
const PREDICTOR_TRANSFORM: u32 = 0;
const CROSS_COLOR_TRANSFORM: u32 = 1;
const SUBTRACT_GREEN_TRANSFORM: u32 = 2;
const COLOR_INDEXING_TRANSFORM: u32 = 3;

// -----------------------------------------------------------------------------
// Palette

/// These modes are evaluated and their respective entropy is computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntropyIx {
    Direct,
    Spatial,
    SubGreen,
    SpatialSubGreen,
    Palette,
    PaletteAndSpatial,
}

impl EntropyIx {
    fn uses_palette(self) -> bool {
        matches!(self, EntropyIx::Palette | EntropyIx::PaletteAndSpatial)
    }
}

/// In the order in which they are tried.
const ENTROPY_MODES: [EntropyIx; 6] = [
    EntropyIx::Direct,
    EntropyIx::Spatial,
    EntropyIx::SubGreen,
    EntropyIx::SpatialSubGreen,
    EntropyIx::Palette,
    EntropyIx::PaletteAndSpatial,
];

// The histograms of `analyze_entropy`.
const HISTO_ALPHA: usize = 0;
const HISTO_ALPHA_PRED: usize = 1;
const HISTO_GREEN: usize = 2;
const HISTO_GREEN_PRED: usize = 3;
const HISTO_RED: usize = 4;
const HISTO_RED_PRED: usize = 5;
const HISTO_BLUE: usize = 6;
const HISTO_BLUE_PRED: usize = 7;
const HISTO_RED_SUB_GREEN: usize = 8;
const HISTO_RED_PRED_SUB_GREEN: usize = 9;
const HISTO_BLUE_SUB_GREEN: usize = 10;
const HISTO_BLUE_PRED_SUB_GREEN: usize = 11;
const HISTO_PALETTE: usize = 12;
const HISTO_TOTAL: usize = 13;

type Histograms = [[u32; 256]; HISTO_TOTAL];

fn add_single_sub_green(p: u32, histo: &mut Histograms, r: usize, b: usize) {
    let green = p >> 8; // The upper bits are masked away later.
    histo[r][((p >> 16).wrapping_sub(green) & 0xFF) as usize] += 1;
    histo[b][(p.wrapping_sub(green) & 0xFF) as usize] += 1;
}

fn add_single(p: u32, histo: &mut Histograms, a: usize, r: usize, g: usize, b: usize) {
    histo[a][(p >> 24) as usize] += 1;
    histo[r][((p >> 16) & 0xFF) as usize] += 1;
    histo[g][((p >> 8) & 0xFF) as usize] += 1;
    histo[b][(p & 0xFF) as usize] += 1;
}

fn hash_pix(pix: u32) -> usize {
    let hash = (u64::from(pix) + u64::from(pix >> 19)) * 0x39C5_FBA7;
    (hash as u32 >> 24) as usize
}

/// The transforms that seem best, and whether they leave nothing in red and
/// blue.
fn analyze_entropy<P: Pixel>(
    pic: Source<'_, P>,
    palette_size: Option<usize>,
    transform_bits: u32,
) -> (EntropyIx, bool) {
    if palette_size.is_some_and(|size| size <= 16) {
        // In the case of small palettes, we pack 2, 4 or 8 pixels together. In
        // practice, small palettes are better than any other transform.
        return (EntropyIx::Palette, true);
    }

    let mut histo: Histograms = [[0; 256]; HISTO_TOTAL];
    let mut pix_prev = pic.first_pixel(); // Skip the first pixel.
    // The first row has no row above, and is compared with itself.
    let rows_above = pic.rows().take(1).chain(pic.rows());
    for (y, (curr_row, prev_row)) in pic.rows().zip(rows_above).enumerate() {
        for (pix, above) in curr_row.zip(prev_row) {
            let left = std::mem::replace(&mut pix_prev, pix);
            if pix == left || (y > 0 && pix == above) {
                continue;
            }
            let pix_diff = sub_pixels(pix, left);
            add_single(
                pix,
                &mut histo,
                HISTO_ALPHA,
                HISTO_RED,
                HISTO_GREEN,
                HISTO_BLUE,
            );
            add_single(
                pix_diff,
                &mut histo,
                HISTO_ALPHA_PRED,
                HISTO_RED_PRED,
                HISTO_GREEN_PRED,
                HISTO_BLUE_PRED,
            );
            add_single_sub_green(pix, &mut histo, HISTO_RED_SUB_GREEN, HISTO_BLUE_SUB_GREEN);
            add_single_sub_green(
                pix_diff,
                &mut histo,
                HISTO_RED_PRED_SUB_GREEN,
                HISTO_BLUE_PRED_SUB_GREEN,
            );
            // Approximate the palette by the entropy of the multiplicative
            // hash.
            histo[HISTO_PALETTE][hash_pix(pix)] += 1;
        }
    }

    // Let's add one zero to the predicted histograms. The zeros are removed
    // too efficiently by the pix_diff == 0 comparison, at least one of the
    // zeros is likely to exist.
    for ix in [
        HISTO_RED_PRED_SUB_GREEN,
        HISTO_BLUE_PRED_SUB_GREEN,
        HISTO_RED_PRED,
        HISTO_GREEN_PRED,
        HISTO_BLUE_PRED,
        HISTO_ALPHA_PRED,
    ] {
        histo[ix][0] += 1;
    }

    let entropy_comp = histo.each_ref().map(|histo| bits_entropy(histo));
    let sum = |indices: [usize; 4]| indices.iter().map(|&ix| entropy_comp[ix]).sum::<u64>();
    let mut entropy = [
        sum([HISTO_ALPHA, HISTO_RED, HISTO_GREEN, HISTO_BLUE]),
        sum([
            HISTO_ALPHA_PRED,
            HISTO_RED_PRED,
            HISTO_GREEN_PRED,
            HISTO_BLUE_PRED,
        ]),
        sum([
            HISTO_ALPHA,
            HISTO_RED_SUB_GREEN,
            HISTO_GREEN,
            HISTO_BLUE_SUB_GREEN,
        ]),
        sum([
            HISTO_ALPHA_PRED,
            HISTO_RED_PRED_SUB_GREEN,
            HISTO_GREEN_PRED,
            HISTO_BLUE_PRED_SUB_GREEN,
        ]),
        entropy_comp[HISTO_PALETTE],
    ];

    // When including transforms, there is an overhead in bits from storing
    // them. This overhead is small but matters for small images.
    // For spatial, there are 14 transformations.
    let tiles = sub_sample_size(pic.width, transform_bits) as u64
        * sub_sample_size(pic.height, transform_bits) as u64;
    entropy[EntropyIx::Spatial as usize] += tiles * u64::from(fast_log2(14));
    // For color transforms: 24 as only 3 channels are considered in a
    // ColorTransformElement.
    entropy[EntropyIx::SpatialSubGreen as usize] += tiles * u64::from(fast_log2(24));
    // For palettes, add the cost of storing the palette.
    // We empirically estimate the cost of a compressed entry as 8 bits.
    // The palette is differential-coded when compressed hence a much lower
    // cost than 32 bits.
    entropy[EntropyIx::Palette as usize] +=
        (palette_size.unwrap_or(0) as u64 * 8) << LOG_2_PRECISION_BITS;

    let last_mode_to_analyze = if palette_size.is_some() {
        EntropyIx::Palette
    } else {
        EntropyIx::SpatialSubGreen
    } as usize;
    let mut min_entropy_ix = EntropyIx::Direct;
    for k in &ENTROPY_MODES[1..=last_mode_to_analyze] {
        if entropy[min_entropy_ix as usize] > entropy[*k as usize] {
            min_entropy_ix = *k;
        }
    }

    // Let's check if the histogram of the chosen entropy mode has non-zero red
    // and blue values. If all are zero, we can later skip the cross color
    // optimization.
    let (red, blue) = match min_entropy_ix {
        EntropyIx::Spatial => (HISTO_RED_PRED, HISTO_BLUE_PRED),
        EntropyIx::SubGreen => (HISTO_RED_SUB_GREEN, HISTO_BLUE_SUB_GREEN),
        EntropyIx::SpatialSubGreen => (HISTO_RED_PRED_SUB_GREEN, HISTO_BLUE_PRED_SUB_GREEN),
        EntropyIx::Direct | EntropyIx::Palette | EntropyIx::PaletteAndSpatial => {
            (HISTO_RED, HISTO_BLUE)
        }
    };
    let always_zero = (1..256).all(|i| histo[red][i] | histo[blue][i] == 0);
    (min_entropy_ix, always_zero)
}

/// Clamp histogram and transform bits.
fn clamp_bits(
    width: usize,
    height: usize,
    bits: u32,
    min_bits: u32,
    max_bits: u32,
    image_size_max: usize,
) -> u32 {
    let size = |bits| sub_sample_size(width, bits) * sub_sample_size(height, bits);
    let mut bits = bits.clamp(min_bits, max_bits);
    let mut image_size = size(bits);
    while bits < max_bits && image_size > image_size_max {
        bits += 1;
        image_size = size(bits);
    }
    // In case the bits reduce the image too much, choose the smallest value
    // setting the histogram image size to 1.
    while bits > min_bits && image_size == 1 {
        image_size = size(bits - 1);
        if image_size != 1 {
            break;
        }
        bits -= 1;
    }
    bits
}

fn get_histo_bits(method: u32, use_palette: bool, width: usize, height: usize) -> u32 {
    // Make tile size a function of encoding method (Range: 0 to 6).
    let histo_bits = if use_palette { 9 } else { 7 } - method;
    clamp_bits(
        width,
        height,
        histo_bits,
        MIN_HUFFMAN_BITS,
        MAX_HUFFMAN_BITS,
        MAX_HUFF_IMAGE_SIZE,
    )
}

fn get_transform_bits(method: u32, histo_bits: u32) -> u32 {
    let max_transform_bits = match method {
        0..4 => 6,
        4 => 5,
        _ => 4,
    };
    histo_bits.min(max_transform_bits)
}

/// One way to look for backward references.
#[derive(Clone, Copy, Debug)]
struct CrunchSubConfig {
    lz77: u32,
    do_no_cache: bool,
}

/// Set of parameters to be used in each iteration of the cruncher.
#[derive(Clone, Copy, Debug)]
struct CrunchConfig {
    entropy_idx: EntropyIx,
    /// Read only by the modes that use a palette.
    palette_sorting_type: PaletteSorting,
}

/// What the analysis of an image found.
struct Analysis {
    /// The colours in increasing order. Empty if there are too many.
    palette_sorted: Vec<u32>,
    histo_bits: u32,
    transform_bits: u32,
    crunch_configs: Vec<CrunchConfig>,
    /// The ways to code the image after each configuration.
    sub_configs: Vec<CrunchSubConfig>,
    red_and_blue_always_zero: bool,
}

/// `palette` has the colours of the image, if they fit in one.
fn encoder_analyze<P: Pixel>(
    config: &Config,
    pic: Source<'_, P>,
    palette: Option<Vec<u32>>,
) -> Analysis {
    let method = u32::from(config.method);
    let low_effort = method == 0;

    // Check whether a palette is possible.
    let palette_size = palette.as_ref().map(Vec::len);
    let use_palette = palette.is_some();

    // Empirical bit sizes.
    let histo_bits = get_histo_bits(method, use_palette, pic.width, pic.height);
    let transform_bits = get_transform_bits(method, histo_bits);

    // If set, analyze with no-cache as well as with the computed cache value.
    let mut do_no_cache = false;
    let mut n_lz77s = 1;
    let mut red_and_blue_always_zero = false;
    let mut crunch_configs = Vec::new();
    let mut add = |entropy_idx, palette_sorting_type| {
        crunch_configs.push(CrunchConfig {
            entropy_idx,
            palette_sorting_type,
        });
    };
    if low_effort {
        // analyze_entropy is somewhat slow.
        let entropy_idx = if use_palette {
            EntropyIx::Palette
        } else {
            EntropyIx::SpatialSubGreen
        };
        add(entropy_idx, PaletteSorting::SortedDefault);
    } else {
        // Try out multiple LZ77 on images with few colors.
        if palette_size.is_some_and(|size| size <= 16) {
            n_lz77s = 2;
        }
        let min_entropy_ix;
        (min_entropy_ix, red_and_blue_always_zero) =
            analyze_entropy(pic, palette_size, transform_bits);
        if method == 6 && config.quality == 100.0 {
            do_no_cache = true;
            // Go brute force on all transforms.
            for entropy_idx in ENTROPY_MODES {
                match entropy_idx {
                    // We can only apply these if we can indeed use a palette.
                    EntropyIx::Palette | EntropyIx::PaletteAndSpatial => {
                        if use_palette {
                            add(entropy_idx, PaletteSorting::MinimizeDelta);
                            add(entropy_idx, PaletteSorting::ModifiedZeng);
                        }
                    }
                    _ => add(entropy_idx, PaletteSorting::SortedDefault),
                }
            }
        } else {
            // Only choose the guessed best transform.
            add(min_entropy_ix, PaletteSorting::MinimizeDelta);
            if config.quality >= 75.0 && method == 5 {
                // Test with and without color cache.
                do_no_cache = true;
                // If we have a palette, also check in combination with
                // spatial.
                if min_entropy_ix == EntropyIx::Palette {
                    add(EntropyIx::PaletteAndSpatial, PaletteSorting::MinimizeDelta);
                }
            }
        }
    }
    // The different LZ77s.
    let sub_configs = [LZ77_STANDARD | LZ77_RLE, LZ77_BOX][..n_lz77s]
        .iter()
        .map(|&lz77| CrunchSubConfig { lz77, do_no_cache })
        .collect();
    Analysis {
        palette_sorted: palette.unwrap_or_default(),
        histo_bits,
        transform_bits,
        crunch_configs,
        sub_configs,
        red_and_blue_always_zero,
    }
}

// -----------------------------------------------------------------------------
// Huffman codes

/// The codes of the five populations of a histogram.
type HuffmanCodes = [HuffmanTreeCode; 5];

/// The populations of a histogram are changed to fit their codes.
fn get_huff_bit_lengths_and_codes(
    histo: &mut Histogram<'_>,
    scratch: &mut HuffmanScratch,
) -> HuffmanCodes {
    std::array::from_fn(|k| create_huffman_tree(histo.population_mut(k), 15, scratch))
}

fn store_huffman_tree_of_huffman_tree_to_bit_mask(bw: &mut BitWriter, code_length_bitdepth: &[u8]) {
    // RFC 1951 will calm you down if you are worried about this funny
    // sequence. This sequence is tuned from that, but more weighted for lower
    // symbol count, and more spiking histograms.
    const STORAGE_ORDER: [usize; CODE_LENGTH_CODES] = [
        17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ];
    // Throw away trailing zeros:
    let codes_to_store = STORAGE_ORDER
        .iter()
        .rposition(|&ix| code_length_bitdepth[ix] != 0)
        .map_or(4, |last| (last + 1).max(4));
    bw.put_bits(codes_to_store as u32 - 4, 4);
    for &ix in &STORAGE_ORDER[..codes_to_store] {
        bw.put_bits(u32::from(code_length_bitdepth[ix]), 3);
    }
}

fn clear_huffman_tree_if_only_one_symbol(code: &mut HuffmanTreeCode) {
    if code
        .code_lengths
        .iter()
        .filter(|&&len| len != 0)
        .nth(1)
        .is_none()
    {
        code.code_lengths.fill(0);
        code.codes.fill(0);
    }
}

/// Holds the buffers used to store Huffman codes.
#[derive(Default)]
struct CodeScratch {
    huffman: HuffmanScratch,
    tokens: Vec<HuffmanTreeToken>,
}

fn store_full_huffman_code(bw: &mut BitWriter, scratch: &mut CodeScratch, tree: &HuffmanTreeCode) {
    let tokens = &mut scratch.tokens;
    bw.put_bits(0, 1);
    create_compressed_huffman_tree(tree, tokens);
    let mut histogram = [0; CODE_LENGTH_CODES];
    for token in &*tokens {
        histogram[usize::from(token.code)] += 1;
    }
    let mut huffman_code = create_huffman_tree(&mut histogram, 7, &mut scratch.huffman);
    store_huffman_tree_of_huffman_tree_to_bit_mask(bw, &huffman_code.code_lengths);
    clear_huffman_tree_if_only_one_symbol(&mut huffman_code);

    let num_tokens = tokens.len();
    let mut trailing_zero_bits = 0;
    let mut trimmed_length = num_tokens;
    for token in tokens.iter().rev() {
        let extra_bits = match token.code {
            0 => 0,
            17 => 3,
            18 => 7,
            _ => break,
        };
        trimmed_length -= 1; // discount trailing zeros
        trailing_zero_bits +=
            u32::from(huffman_code.code_lengths[usize::from(token.code)]) + extra_bits;
    }
    let write_trimmed_length = trimmed_length > 1 && trailing_zero_bits > 12;
    let length = if write_trimmed_length {
        trimmed_length
    } else {
        num_tokens
    };
    bw.put_bits(u32::from(write_trimmed_length), 1);
    if write_trimmed_length {
        if trimmed_length == 2 {
            bw.put_bits(0, 3 + 2); // nbitpairs=1, trimmed_length=2
        } else {
            let value = trimmed_length as u32 - 2;
            let nbits = bits_log2_floor(value);
            let nbitpairs = nbits / 2 + 1;
            bw.put_bits(nbitpairs - 1, 3);
            bw.put_bits(value, nbitpairs * 2);
        }
    }
    for token in &tokens[..length] {
        write_huffman_code(bw, &huffman_code, usize::from(token.code));
        let extra_bits = u32::from(token.extra_bits);
        match token.code {
            16 => bw.put_bits(extra_bits, 2),
            17 => bw.put_bits(extra_bits, 3),
            18 => bw.put_bits(extra_bits, 7),
            _ => {}
        }
    }
}

fn store_huffman_code(bw: &mut BitWriter, scratch: &mut CodeScratch, code: &HuffmanTreeCode) {
    const MAX_SYMBOL: usize = 1 << 8;

    // Check whether it's a small tree.
    let mut symbols = [0; 2];
    let mut count = 0;
    let used = code.code_lengths.iter().enumerate();
    for (i, _) in used.filter(|&(_, &len)| len != 0).take(3) {
        if count < 2 {
            symbols[count] = i;
        }
        count += 1;
    }

    if count == 0 {
        // emit minimal tree for empty cases
        // bits: small tree marker: 1, count-1: 0, large 8-bit code: 0, code: 0
        bw.put_bits(0x01, 4);
    } else if count <= 2 && symbols[0] < MAX_SYMBOL && symbols[1] < MAX_SYMBOL {
        bw.put_bits(1, 1); // Small tree marker to encode 1 or 2 symbols.
        bw.put_bits(count as u32 - 1, 1);
        if symbols[0] <= 1 {
            bw.put_bits(0, 1); // Code bit for small (1 bit) symbol value.
            bw.put_bits(symbols[0] as u32, 1);
        } else {
            bw.put_bits(1, 1);
            bw.put_bits(symbols[0] as u32, 8);
        }
        if count == 2 {
            bw.put_bits(symbols[1] as u32, 8);
        }
    } else {
        store_full_huffman_code(bw, scratch, code);
    }
}

#[inline]
fn write_huffman_code(bw: &mut BitWriter, code: &HuffmanTreeCode, code_index: usize) {
    bw.put_bits(
        u32::from(code.codes[code_index]),
        u32::from(code.code_lengths[code_index]),
    );
}

#[inline]
fn write_huffman_code_with_extra_bits(
    bw: &mut BitWriter,
    code: &HuffmanTreeCode,
    code_index: usize,
    bits: u32,
    n_bits: u32,
) {
    let depth = u32::from(code.code_lengths[code_index]);
    let symbol = u32::from(code.codes[code_index]);
    bw.put_bits((bits << depth) | symbol, depth + n_bits);
}

/// The code of a component and its length.
#[inline]
fn code_of(code: &HuffmanTreeCode, component: u8) -> (u32, u32) {
    let index = usize::from(component);
    (
        u32::from(code.codes[index]),
        u32::from(code.code_lengths[index]),
    )
}

/// Writes two codes of up to 15 bits at once.
#[inline]
fn write_two_codes(bw: &mut BitWriter, first: (u32, u32), second: (u32, u32)) {
    bw.put_bits(first.0 | second.0 << first.1, first.1 + second.1);
}

#[inline]
fn write_literal(bw: &mut BitWriter, codes: &HuffmanCodes, pixel: u32) {
    let [blue, green, red, alpha] = pixel.to_le_bytes();
    write_two_codes(bw, code_of(&codes[0], green), code_of(&codes[1], red));
    write_two_codes(bw, code_of(&codes[2], blue), code_of(&codes[3], alpha));
}

/// Writes pixels as literals. With a palette only their green takes bits.
#[inline]
fn write_literals<P: Pixel>(
    bw: &mut BitWriter,
    codes: &HuffmanCodes,
    argb: Pixels<'_, P>,
    pixels: &[P],
) {
    let first = argb.color(pixels[0]);
    let different = pixels
        .iter()
        .fold(0, |bits, &pixel| bits | argb.color(pixel) ^ first);
    let [blue, _, red, alpha] = first.to_le_bytes();
    let others = [(1, red), (2, blue), (3, alpha)];
    if different & 0xFFFF_00FF == 0
        && others
            .iter()
            .all(|&(i, value)| code_of(&codes[i], value).1 == 0)
    {
        let green = |pixel: P| code_of(&codes[0], (argb.color(pixel) >> 8) as u8);
        let mut pairs = pixels.chunks_exact(2);
        for pair in &mut pairs {
            write_two_codes(bw, green(pair[0]), green(pair[1]));
        }
        for &pixel in pairs.remainder() {
            write_two_codes(bw, green(pixel), (0, 0));
        }
    } else {
        for &pixel in pixels {
            write_literal(bw, codes, argb.color(pixel));
        }
    }
}

/// Writes the symbols of an image. The index of the codes of each tile is in
/// bits 8 to 23 of `histogram_symbols`.
fn store_image_to_bit_mask<P: Pixel>(
    bw: &mut BitWriter,
    width: usize,
    histo_bits: u32,
    argb: Pixels<'_, P>,
    refs: &BackwardRefs,
    histogram_symbols: &[u32],
    huffman_codes: &[HuffmanCodes],
) -> Result<(), EncodeError> {
    refs.for_each_piece(argb, width, histo_bits, |tile, piece| {
        let codes = &huffman_codes[((histogram_symbols[tile] >> 8) & 0xFFFF) as usize];
        match piece {
            Piece::Singles { pixels, .. } if refs.has_no_cache() => {
                write_literals(bw, codes, argb, pixels);
            }
            Piece::Singles { pos, pixels } => {
                for (i, &pixel) in (pos..).zip(pixels) {
                    let pixel = argb.color(pixel);
                    match refs.single(i, pixel) {
                        PixOrCopy::CacheIdx(code) => {
                            let literal_ix =
                                NUM_LITERAL_CODES + NUM_LENGTH_CODES + usize::from(code);
                            write_huffman_code(bw, &codes[0], literal_ix);
                        }
                        _ => write_literal(bw, codes, pixel),
                    }
                }
            }
            Piece::Copy { distance, len } => {
                let (code, n_bits, bits) = prefix_encode(len);
                write_huffman_code_with_extra_bits(
                    bw,
                    &codes[0],
                    NUM_LITERAL_CODES + code as usize,
                    bits,
                    n_bits,
                );

                // Don't write the distance with the extra bits code since the
                // distance can be up to 18 bits of extra bits, and the prefix
                // 15 bits, totaling to 33, and put_bits only supports up to 32
                // bits.
                let (code, n_bits, bits) = prefix_encode(distance);
                write_huffman_code(bw, &codes[4], code as usize);
                bw.put_bits(bits, n_bits);
            }
        }
    });
    if bw.error() {
        return Err(EncodeError::OutOfMemory);
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Entropy-coded images

/// Special case of [`Encoder::encode_image_internal`] for no cache and no
/// Huffman image, for the images of the transforms and of the Huffman codes.
#[expect(clippy::too_many_arguments, reason = "the settings of the original")]
fn encode_image_no_huffman(
    bw: &mut BitWriter,
    argb: &[u32],
    hash_chain: &mut HashChain,
    refs_array: &mut [BackwardRefs],
    scratch: &mut CodeScratch,
    width: usize,
    height: usize,
    quality: i32,
    low_effort: bool,
) -> Result<(), EncodeError> {
    let argb = Pixels::argb(argb);
    // Calculate backward references from ARGB image.
    hash_chain.fill(quality, argb, width, height, low_effort)?;
    let cache_bits = get_backward_references(
        width,
        height,
        argb,
        quality,
        false,
        LZ77_STANDARD | LZ77_RLE,
        0,
        false,
        hash_chain,
        refs_array,
    )?;
    let refs = &refs_array[0];

    // Build histogram image and symbols from backward references.
    let mut histogram = Histogram::create(argb, refs, cache_bits, |distance| distance)?;

    // Create Huffman bit lengths and codes for the histogram.
    let mut codes = get_huff_bit_lengths_and_codes(&mut histogram, &mut scratch.huffman);

    // No color cache, no Huffman image.
    bw.put_bits(0, 1);

    // Store Huffman codes.
    for code in &mut codes {
        store_huffman_code(bw, scratch, code);
        clear_huffman_tree_if_only_one_symbol(code);
    }

    // Store actual literals. Only one tree, one symbol.
    store_image_to_bit_mask(bw, width, 0, argb, refs, &[0], &[codes])
}

/// The image to code.
enum Input<'a> {
    /// The pixels of a picture.
    Picture(Source<'a>),
    /// A picture whose pixels are only needed once, and may be transformed in
    /// place. They are gone afterwards.
    Owned(Vec<u32>),
    /// The levels of an alpha plane. If they are owned, that is the same.
    Levels(Cow<'a, [u8]>),
}

/// What is kept between the configurations.
struct Encoder<'a> {
    config: &'a Config,
    input: Input<'a>,
    width: usize,
    height: usize,
    analysis: &'a Analysis,
    /// The image, transformed so far. Its rows are `current_width` long.
    argb: Vec<u32>,
    /// The same instead of `argb` for an image that has a byte for each pixel.
    bytes: Option<(Cow<'a, [u8]>, ColorTable)>,
    current_width: usize,
    hash_chain: HashChain,
    /// The best references, those with no cache, and temporaries.
    refs: [BackwardRefs; 4],
    scratch: CodeScratch,
}

impl<'a> Encoder<'a> {
    fn quality(&self) -> i32 {
        self.config.quality as i32
    }

    fn low_effort(&self) -> bool {
        self.config.method == 0
    }

    /// Codes the image itself, with the best of the ways to do it. A
    /// `cache_bits` that is not zero has been set during the palette analysis.
    /// What was found in the pixels is gone after the last configuration, as
    /// soon as there are symbols.
    fn encode_image_internal(
        &mut self,
        bw: &mut BitWriter,
        cache_bits: u32,
        is_last_config: bool,
    ) -> Result<(), EncodeError> {
        if let Some((bytes, colors)) = self.bytes.take() {
            let pixels = Pixels::bytes(&bytes, &colors);
            return self.encode_pixels(bw, pixels, cache_bits, is_last_config);
        }
        let argb = std::mem::take(&mut self.argb);
        self.encode_pixels(bw, Pixels::argb(&argb), cache_bits, is_last_config)?;
        // The memory is used again.
        self.argb = argb;
        Ok(())
    }

    fn encode_pixels<P: Pixel>(
        &mut self,
        bw: &mut BitWriter,
        pixels: Pixels<'_, P>,
        cache_bits: u32,
        is_last_config: bool,
    ) -> Result<(), EncodeError> {
        let (width, height) = (self.current_width, self.height);
        let (quality, low_effort) = (self.quality(), self.low_effort());
        let histogram_bits_in = self.analysis.histo_bits;
        let sub_configs = &self.analysis.sub_configs;
        let histogram_image_xysize =
            sub_sample_size(width, histogram_bits_in) * sub_sample_size(height, histogram_bits_in);
        let mut histogram_argb = try_vec(histogram_image_xysize, 0)?;
        // histogram image hash chain
        let mut hash_chain_histogram = HashChain::new(histogram_image_xysize)?;

        self.hash_chain
            .fill(quality, pixels, width, height, low_effort)?;

        let cache_bits_init = if cache_bits == 0 {
            MAX_COLOR_CACHE_BITS
        } else {
            cache_bits
        };
        // If several iterations will happen, clone into bw_best.
        let bw_init = bw.mark();
        let mut bw_best = if sub_configs.len() > 1 || sub_configs[0].do_no_cache {
            bw.clone()
        } else {
            BitWriter::new()
        };
        let mut bw_size_best = usize::MAX;

        for (idx, sub_config) in sub_configs.iter().enumerate() {
            let cache_bits_best = get_backward_references(
                width,
                height,
                pixels,
                quality,
                low_effort,
                sub_config.lz77,
                cache_bits_init,
                sub_config.do_no_cache,
                &self.hash_chain,
                &mut self.refs,
            )?;
            if is_last_config && idx + 1 == sub_configs.len() {
                self.hash_chain = HashChain::new(0)?;
                let unused = if sub_config.do_no_cache { 2 } else { 1 };
                self.refs[unused..].fill_with(|| BackwardRefs::new(histogram_image_xysize));
            }

            // Speed-up: no need to study the no-cache case if it was already
            // studied.
            let attempts = 1 + usize::from(sub_config.do_no_cache && cache_bits_best != 0);
            for i_cache in 0..attempts {
                let cache_bits_tmp = if i_cache == 0 { cache_bits_best } else { 0 };
                // Reset the bit writer for this iteration.
                bw.reset(bw_init);

                // Build histogram image and symbols from backward references.
                let mut histogram_image = get_histo_image_symbols(
                    width,
                    height,
                    pixels,
                    &self.refs[i_cache],
                    quality,
                    low_effort,
                    histogram_bits_in,
                    cache_bits_tmp,
                    &mut histogram_argb,
                )?;
                // Create Huffman bit lengths and codes for each histogram
                // image.
                let mut huffman_codes: Vec<HuffmanCodes> = histogram_image
                    .iter_mut()
                    .map(|histo| get_huff_bit_lengths_and_codes(histo, &mut self.scratch.huffman))
                    .collect();
                // Free combined histograms.
                drop(histogram_image);

                // Color Cache parameters.
                if cache_bits_tmp > 0 {
                    bw.put_bits(1, 1);
                    bw.put_bits(cache_bits_tmp, 4);
                } else {
                    bw.put_bits(0, 1);
                }

                // Huffman image + meta huffman.
                let mut histogram_image_size = 0;
                for symbol in &mut histogram_argb {
                    histogram_image_size = histogram_image_size.max(*symbol as usize + 1);
                    *symbol <<= 8;
                }
                let write_histogram_image = histogram_image_size > 1;
                bw.put_bits(u32::from(write_histogram_image), 1);
                let mut histogram_bits = histogram_bits_in;
                if write_histogram_image {
                    histogram_bits = optimize_sampling(
                        &mut histogram_argb,
                        width,
                        height,
                        histogram_bits_in,
                        MAX_HUFFMAN_BITS,
                    );
                    bw.put_bits(histogram_bits - MIN_HUFFMAN_BITS, NUM_HUFFMAN_BITS);
                    encode_image_no_huffman(
                        bw,
                        &histogram_argb,
                        &mut hash_chain_histogram,
                        &mut self.refs[2..],
                        &mut self.scratch,
                        sub_sample_size(width, histogram_bits),
                        sub_sample_size(height, histogram_bits),
                        quality,
                        low_effort,
                    )?;
                }

                // Store Huffman codes.
                for code in huffman_codes[..histogram_image_size].as_flattened_mut() {
                    store_huffman_code(bw, &mut self.scratch, code);
                    clear_huffman_tree_if_only_one_symbol(code);
                }
                // Store actual literals.
                store_image_to_bit_mask(
                    bw,
                    width,
                    histogram_bits,
                    pixels,
                    &self.refs[i_cache],
                    &histogram_argb,
                    &huffman_codes,
                )?;
                // Keep track of the smallest image so far.
                if bw.num_bytes() < bw_size_best {
                    bw_size_best = bw.num_bytes();
                    std::mem::swap(bw, &mut bw_best);
                }
            }
        }
        std::mem::swap(bw, &mut bw_best);
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Transforms

    /// The transformed image as colours, for what needs those.
    fn argb(&mut self) -> Result<&mut [u32], EncodeError> {
        if let Some((bytes, colors)) = self.bytes.take() {
            let mut argb = Vec::new();
            argb.try_reserve_exact(bytes.len())
                .map_err(|_| EncodeError::OutOfMemory)?;
            argb.extend(bytes.iter().map(|&byte| byte.color(&colors)));
            self.argb = argb;
        }
        Ok(&mut self.argb)
    }

    fn apply_subtract_green(&mut self, bw: &mut BitWriter) {
        bw.put_bits(TRANSFORM_PRESENT, 1);
        bw.put_bits(SUBTRACT_GREEN_TRANSFORM, 2);
        let argb = match &mut self.bytes {
            // The green stays, so different colours do.
            Some((_, colors)) => colors,
            None => &mut self.argb[..],
        };
        (dsp().subtract_green)(argb);
    }

    /// Writes the image of a transform.
    fn encode_transform_data(
        &mut self,
        bw: &mut BitWriter,
        transform: u32,
        (transform_data, best_bits): (Vec<u32>, u32),
    ) -> Result<(), EncodeError> {
        bw.put_bits(TRANSFORM_PRESENT, 1);
        bw.put_bits(transform, 2);
        bw.put_bits(best_bits - MIN_TRANSFORM_BITS, NUM_TRANSFORM_BITS);
        let (quality, low_effort) = (self.quality(), self.low_effort());
        encode_image_no_huffman(
            bw,
            &transform_data,
            &mut self.hash_chain,
            &mut self.refs,
            &mut self.scratch,
            sub_sample_size(self.current_width, best_bits),
            sub_sample_size(self.height, best_bits),
            quality,
            low_effort,
        )
    }

    fn apply_predict_filter(
        &mut self,
        bw: &mut BitWriter,
        use_palette: bool,
        used_subtract_green: bool,
    ) -> Result<(), EncodeError> {
        let (width, height) = (self.current_width, self.height);
        let near_lossless_strength = if use_palette {
            100
        } else {
            self.config.near_lossless
        };
        let clamp = |bits| {
            clamp_bits(
                width,
                height,
                bits,
                MIN_TRANSFORM_BITS,
                MAX_TRANSFORM_BITS,
                MAX_PREDICTOR_IMAGE_SIZE,
            )
        };
        let max_bits = clamp(self.analysis.transform_bits);
        let method = u32::from(self.config.method);
        let min_bits = clamp(max_bits.saturating_sub(2 * method.saturating_sub(4)));

        let (low_effort, exact) = (self.low_effort(), self.config.exact);
        if !low_effort
            && !used_subtract_green
            && near_lossless_strength == 100
            && let Some((bytes, colors)) = &mut self.bytes
        {
            // Its colours only differ in the green channel.
            let bytes = try_to_mut(bytes)?;
            let (transform, argb) =
                residual_bytes(width, height, min_bits, max_bits, bytes, colors)?;
            if let Some(argb) = argb {
                self.bytes = None;
                self.argb = argb;
            }
            return self.encode_transform_data(bw, PREDICTOR_TRANSFORM, transform);
        }
        let transform = residual_image(
            width,
            height,
            min_bits,
            max_bits,
            low_effort,
            self.argb()?,
            near_lossless_strength,
            exact,
            used_subtract_green,
        )?;
        self.encode_transform_data(bw, PREDICTOR_TRANSFORM, transform)
    }

    fn apply_cross_color_filter(&mut self, bw: &mut BitWriter) -> Result<(), EncodeError> {
        let quality = self.quality();
        let (width, height) = (self.current_width, self.height);
        let bits = self.analysis.transform_bits;
        let transform = color_space_transform(width, height, bits, quality, self.argb()?)?;
        self.encode_transform_data(bw, CROSS_COLOR_TRANSFORM, transform)
    }

    /// Makes the image buffer hold a copy of the picture.
    fn make_input_image_copy(&mut self) -> Result<(), EncodeError> {
        self.bytes = None;
        match &mut self.input {
            Input::Picture(pic) => {
                self.argb.clear();
                self.argb
                    .try_reserve_exact(pic.width * pic.height)
                    .map_err(|_| EncodeError::OutOfMemory)?;
                for row in pic.rows() {
                    self.argb.extend(row);
                }
            }
            Input::Owned(argb) => self.argb = std::mem::take(argb),
            Input::Levels(levels) => {
                self.argb = Vec::new();
                self.bytes = Some((take_levels(levels), LEVEL_COLORS));
            }
        }
        self.current_width = self.width;
        Ok(())
    }

    /// Makes the image the packed palette indices of the picture.
    fn map_image_from_palette(&mut self, palette: &[u32]) -> Result<(), EncodeError> {
        // Replace each input pixel by corresponding palette index.
        // This is done line by line.
        let xbits = match palette.len() {
            0..=2 => 3,
            3..=4 => 2,
            5..=16 => 1,
            _ => 0,
        };
        let width = self.width;
        self.current_width = sub_sample_size(width, xbits);
        let size = self.current_width * self.height;
        self.argb = Vec::new();
        self.bytes = None;
        if let Input::Levels(levels) = &mut self.input
            && xbits == 0
        {
            // Each level can stand for its index.
            let mut colors = [0; 256];
            for (index, &color) in (0..).zip(palette) {
                colors[((color >> 8) & 0xFF) as usize] = 0xFF00_0000 | index << 8;
            }
            self.bytes = Some((take_levels(levels), colors));
            return Ok(());
        }
        let mut indices = try_vec(size, 0)?;
        let dst = indices.chunks_exact_mut(self.current_width);
        match &mut self.input {
            Input::Picture(pic) => apply_palette(*pic, dst, palette, xbits)?,
            // There is none for a palette.
            Input::Owned(_) => return Err(EncodeError::InvalidConfiguration),
            Input::Levels(levels) => {
                let levels = take_levels(levels);
                let pic = Source::levels(&levels, width, self.height);
                apply_palette(pic, dst, palette, xbits)?;
            }
        }
        self.bytes = Some((indices.into(), green_colors(0xFF00_0000)));
        Ok(())
    }

    /// Saves the palette to the bitstream.
    fn encode_palette(&mut self, bw: &mut BitWriter, palette: &[u32]) -> Result<(), EncodeError> {
        // If the last element is 0, do not store it and count on automatic
        // palette 0-filling. This can only happen if there is no pixel
        // packing, hence if there are strictly more than 16 colors (after 0 is
        // removed).
        let palette = match palette {
            [stored @ .., 0] if palette.len() > 17 => stored,
            _ => palette,
        };
        debug_assert!((1..=MAX_PALETTE_SIZE).contains(&palette.len()));
        bw.put_bits(TRANSFORM_PRESENT, 1);
        bw.put_bits(COLOR_INDEXING_TRANSFORM, 2);
        bw.put_bits(palette.len() as u32 - 1, 8);
        let mut deltas = palette.to_vec();
        for (delta, pair) in deltas[1..].iter_mut().zip(palette.windows(2)) {
            *delta = sub_pixels(pair[1], pair[0]);
        }
        let low_effort = self.low_effort();
        encode_image_no_huffman(
            bw,
            &deltas,
            &mut self.hash_chain,
            &mut self.refs,
            &mut self.scratch,
            deltas.len(),
            1,
            20,
            low_effort,
        )
    }

    // -------------------------------------------------------------------------

    /// Writes the image with the transforms of one configuration.
    fn encode_config(
        &mut self,
        bw: &mut BitWriter,
        crunch_config: &CrunchConfig,
        is_last: bool,
    ) -> Result<(), EncodeError> {
        let entropy_idx = crunch_config.entropy_idx;
        let use_palette = entropy_idx.uses_palette();
        let use_subtract_green = matches!(
            entropy_idx,
            EntropyIx::SubGreen | EntropyIx::SpatialSubGreen
        );
        let use_predict = matches!(
            entropy_idx,
            EntropyIx::Spatial | EntropyIx::SpatialSubGreen | EntropyIx::PaletteAndSpatial
        );
        // When using a palette, R/B==0, hence no need to test for cross-color.
        let use_cross_color = !self.low_effort()
            && !use_palette
            && !self.analysis.red_and_blue_always_zero
            && use_predict;
        let mut cache_bits = 0;

        if use_palette {
            // Encode palette
            let method = crunch_config.palette_sorting_type;
            let sorted = &self.analysis.palette_sorted;
            let palette = match &self.input {
                Input::Picture(pic) => palette_sort(method, *pic, sorted)?,
                Input::Owned(_) => return Err(EncodeError::InvalidConfiguration),
                Input::Levels(levels) => {
                    let pic = Source::levels(levels, self.width, self.height);
                    palette_sort(method, pic, sorted)?
                }
            };
            self.encode_palette(bw, &palette)?;
            self.map_image_from_palette(&palette)?;
            // If using a color cache, do not have it bigger than the number of
            // colors.
            if palette.len() < (1 << MAX_COLOR_CACHE_BITS) {
                cache_bits = bits_log2_floor(palette.len() as u32) + 1;
            }
        } else {
            // In case image is not packed.
            self.make_input_image_copy()?;
            // Apply near-lossless preprocessing.
            if self.config.near_lossless < 100 && !use_predict {
                let (width, height) = (self.current_width, self.height);
                let near_lossless = self.config.near_lossless;
                apply_near_lossless(width, height, near_lossless, self.argb()?)?;
            }
        }

        // Apply transforms and write transform data.
        if use_subtract_green {
            self.apply_subtract_green(bw);
        }
        if use_predict {
            self.apply_predict_filter(bw, use_palette, use_subtract_green)?;
        }
        if use_cross_color {
            self.apply_cross_color_filter(bw)?;
        }
        bw.put_bits(1 - TRANSFORM_PRESENT, 1); // No more transforms.

        // Encode and write the transformed image.
        self.encode_image_internal(bw, cache_bits, is_last)
    }
}

/// The levels, which are no longer in their place afterwards if they are owned.
/// Then they are only needed once.
fn take_levels<'a>(levels: &mut Cow<'a, [u8]>) -> Cow<'a, [u8]> {
    match levels {
        Cow::Borrowed(levels) => Cow::Borrowed(levels),
        Cow::Owned(levels) => Cow::Owned(std::mem::take(levels)),
    }
}

/// [`Cow::to_mut`], which may fail.
fn try_to_mut<'a>(bytes: &'a mut Cow<'_, [u8]>) -> Result<&'a mut [u8], EncodeError> {
    if let Cow::Borrowed(borrowed) = *bytes {
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(borrowed.len())
            .map_err(|_| EncodeError::OutOfMemory)?;
        owned.extend_from_slice(borrowed);
        *bytes = Cow::Owned(owned);
    }
    Ok(bytes.to_mut())
}

/// Remap argb values of the picture to packed palettes entries in the rows
/// `dst`. All values have a corresponding entry in the palette.
fn apply_palette<'a, P: Pixel>(
    pic: Source<'_, P>,
    dst: impl Iterator<Item = &'a mut [u8]>,
    palette: &[u32],
    xbits: u32,
) -> Result<(), EncodeError> {
    const PALETTE_INV_SIZE_BITS: u32 = 11;
    const PALETTE_INV_SIZE: usize = 1 << PALETTE_INV_SIZE_BITS;
    const NO_COLOR: u16 = 0xFFFF;
    const HASH_FUNCTIONS: [fn(u32) -> usize; 3] = [
        // Focus on the green color.
        |color| ((color >> 8) & 0xFF) as usize,
        // Forget about alpha.
        |color| {
            let hash = (color & 0x00FF_FFFF).wrapping_mul(4_222_244_071);
            (hash >> (32 - PALETTE_INV_SIZE_BITS)) as usize
        },
        // Forget about alpha.
        |color| {
            let hash = (color & 0x00FF_FFFF).wrapping_mul((1 << 31) - 1);
            (hash >> (32 - PALETTE_INV_SIZE_BITS)) as usize
        },
    ];

    // Try to find a perfect hash function able to go from a color to an index
    // within 1 << PALETTE_INV_SIZE_BITS in order to build a hash map to go
    // from color to index in palette.
    let mut buffer = [NO_COLOR; PALETTE_INV_SIZE];
    let hash_function = HASH_FUNCTIONS.into_iter().find(|hash| {
        buffer.fill(NO_COLOR);
        palette.iter().enumerate().all(|(i, &color)| {
            let slot = &mut buffer[hash(color)];
            let free = *slot == NO_COLOR;
            *slot = i as u16;
            free
        })
    });
    if let Some(hash) = hash_function {
        apply_palette_for(pic, dst, palette[0], xbits, |pix| buffer[hash(pix)] as u8)
    } else {
        let (sorted, idx_map) = prepare_map_to_palette(palette);
        apply_palette_for(pic, dst, palette[0], xbits, |pix| {
            idx_map[search_color(&sorted, pix)] as u8
        })
    }
}

fn apply_palette_for<'a, P: Pixel>(
    pic: Source<'_, P>,
    dst: impl Iterator<Item = &'a mut [u8]>,
    first_color: u32,
    xbits: u32,
    color_index: impl Fn(u32) -> u8,
) -> Result<(), EncodeError> {
    let bundle_color_map = dsp().bundle_color_map;
    let mut tmp_row = try_vec(pic.width, 0u8)?;
    let mut packed_row = try_vec(sub_sample_size(pic.width, xbits), 0u32)?;
    // Use 1 pixel cache for ARGB pixels.
    let mut prev_pix = first_color;
    let mut prev_idx = 0;
    for (src, dst) in pic.rows().zip(dst) {
        let indices = if xbits == 0 { &mut *dst } else { &mut tmp_row };
        for (idx, pix) in indices.iter_mut().zip(src) {
            if pix != prev_pix {
                prev_idx = color_index(pix);
                prev_pix = pix;
            }
            *idx = prev_idx;
        }
        if xbits > 0 {
            bundle_color_map(&tmp_row, xbits, &mut packed_row);
            for (dst, &packed) in dst.iter_mut().zip(&packed_row) {
                *dst = (packed >> 8) as u8;
            }
        }
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Main call

/// `EncodeStreamHook`: writes the smallest result of some configurations.
///
/// The input is owned only if there is one configuration, and a picture only
/// if that has no palette.
fn encode_configs(
    config: &Config,
    input: Input<'_>,
    (width, height): (usize, usize),
    analysis: &Analysis,
    crunch_configs: &[CrunchConfig],
    bw: &mut BitWriter,
) -> Result<(), EncodeError> {
    let mut enc = Encoder {
        config,
        input,
        width,
        height,
        analysis,
        argb: Vec::new(),
        bytes: None,
        current_width: 0,
        hash_chain: HashChain::new(width * height)?,
        refs: std::array::from_fn(|_| BackwardRefs::new(width * height)),
        scratch: CodeScratch::default(),
    };
    let bw_init = bw.mark();
    let mut bw_best = if crunch_configs.len() > 1 {
        bw.clone()
    } else {
        BitWriter::new()
    };
    let mut best_size = usize::MAX;
    for (idx, crunch_config) in crunch_configs.iter().enumerate() {
        if idx > 0 {
            bw.reset(bw_init);
        }
        enc.encode_config(bw, crunch_config, idx + 1 == crunch_configs.len())?;
        // If we are better than what we already have.
        if bw.num_bytes() < best_size {
            best_size = bw.num_bytes();
            std::mem::swap(bw, &mut bw_best);
        }
    }
    std::mem::swap(bw, &mut bw_best);
    if bw.error() {
        return Err(EncodeError::OutOfMemory);
    }
    Ok(())
}

/// Writes the smallest result of all configurations, on two threads if there
/// may be. `input` returns the image for each.
fn encode_all<'a>(
    config: &Config,
    input: impl Fn() -> Input<'a> + Sync,
    size: (usize, usize),
    analysis: &Analysis,
    bw: &mut BitWriter,
) -> Result<(), EncodeError> {
    let configs = &analysis.crunch_configs[..];
    if !uses_threads(config) || configs.len() < 2 {
        return encode_configs(config, input(), size, analysis, configs, bw);
    }
    // The second thread takes the later half of the configurations, without
    // the one in the middle.
    let (main, side) = configs.split_at(configs.len().div_ceil(2));
    let mut bw_side = bw.clone();
    let (bw_side, ()) = in_parallel(
        || encode_configs(config, input(), size, analysis, side, &mut bw_side).map(|()| bw_side),
        || encode_configs(config, input(), size, analysis, main, bw),
    )?;
    // Of results of the same size the first is kept, as on one thread.
    if bw_side.num_bytes() < bw.num_bytes() {
        *bw = bw_side;
    }
    Ok(())
}

/// `VP8LEncodeStream`: appends the transforms and the entropy-coded image.
/// The picture has been checked. If `clear_transparent`, its fully transparent
/// pixels are taken to be zero.
pub(super) fn encode_stream(
    config: &Config,
    picture: Cow<'_, Picture<'_>>,
    clear_transparent: bool,
    bw: &mut BitWriter,
) -> Result<(), EncodeError> {
    let pic = Source::new(&picture, clear_transparent);
    let size = (pic.width, pic.height);
    // Analyze image (entropy, num_palettes etc)
    let analysis = encoder_analyze(config, pic, get_color_palette(pic));
    let configs = &analysis.crunch_configs[..];
    if let [only] = configs
        && !only.entropy_idx.uses_palette()
        && pic.stride == pic.width
        && let Cow::Owned(picture) = picture
    {
        // The image is only needed once, so there is no need for a copy.
        let mut argb = picture.argb;
        argb.truncate(size.0 * size.1);
        if clear_transparent {
            for pixel in &mut argb {
                *pixel = if *pixel >> 24 == 0 { 0 } else { *pixel };
            }
        }
        return encode_configs(config, Input::Owned(argb), size, &analysis, configs, bw);
    }
    encode_all(config, || Input::Picture(pic), size, &analysis, bw)
}

/// The same for the levels of an alpha plane, which have been checked.
pub(super) fn encode_levels(
    config: &Config,
    levels: Cow<'_, [u8]>,
    width: usize,
    height: usize,
    bw: &mut BitWriter,
) -> Result<(), EncodeError> {
    let size = (width, height);
    let palette = Some(get_level_palette(&levels));
    let analysis = encoder_analyze(config, Source::levels(&levels, width, height), palette);
    let configs = &analysis.crunch_configs[..];
    if configs.len() == 1 {
        return encode_configs(config, Input::Levels(levels), size, &analysis, configs, bw);
    }
    let input = || Input::Levels(Cow::Borrowed(&levels));
    encode_all(config, input, size, &analysis, bw)
}
