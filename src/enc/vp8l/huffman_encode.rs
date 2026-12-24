// Ported from libwebp 1.6.0 (4fa2191): src/utils/huffman_encode_utils.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the trees being built are kept
// in vectors; a code is only computed up to the last symbol that is used, and
// not at all if there is one symbol.

//! Builds Huffman codes, and codes their lengths.

const MAX_ALLOWED_CODE_LENGTH: usize = 15;

/// A symbol of the coded lengths of a Huffman code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HuffmanTreeToken {
    /// A length (0..=15) or an escape code (16, 17, 18).
    pub(super) code: u8,
    /// The extra bits of an escape code.
    pub(super) extra_bits: u8,
}

/// The length and the bits of the code of each symbol.
#[derive(Clone, Debug, Default)]
pub(super) struct HuffmanTreeCode {
    pub(super) code_lengths: Vec<u8>,
    pub(super) codes: Vec<u16>,
}

/// A node of a Huffman tree.
#[derive(Clone, Copy, Debug)]
struct HuffmanTree {
    total_count: u32,
    /// The symbol of a leaf.
    value: usize,
    /// The positions in the pool of the children of an inner node.
    children: Option<(usize, usize)>,
}

/// Buffers used to build codes, kept from one to the next.
#[derive(Default)]
pub(super) struct HuffmanScratch {
    good_for_rle: Vec<bool>,
    tree: Vec<HuffmanTree>,
    pool: Vec<HuffmanTree>,
}

// -----------------------------------------------------------------------------
// Util function to optimize the symbol map for RLE coding

/// Heuristics for selecting the stride ranges to collapse.
fn values_should_be_collapsed_to_stride_average(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32).unsigned_abs() < 4
}

/// Changes the population counts in a way that the consequent Huffman tree
/// compression, especially its RLE part, gives smaller output.
fn optimize_huffman_for_rle(good_for_rle: &mut [bool], counts: &mut [u32]) {
    // 1) Let's make the Huffman code more compatible with rle encoding.
    let Some(last) = counts.iter().rposition(|&count| count != 0) else {
        return; // All zeros.
    };
    // Now counts[0..length] does not have trailing zeros.
    let length = last + 1;
    // 2) Let's mark all population counts that already can be encoded with an
    // rle code.
    {
        // Let's not spoil any of the existing good rle codes.
        // Mark any seq of 0's that is longer as 5 as a good_for_rle.
        // Mark any seq of non-0's that is longer as 7 as a good_for_rle.
        let mut symbol = counts[0];
        let mut stride = 0;
        for i in 0..=length {
            if i == length || counts[i] != symbol {
                if (symbol == 0 && stride >= 5) || (symbol != 0 && stride >= 7) {
                    good_for_rle[i - stride..i].fill(true);
                }
                stride = 1;
                if i != length {
                    symbol = counts[i];
                }
            } else {
                stride += 1;
            }
        }
    }
    // 3) Let's replace those population counts that lead to more rle codes.
    let mut stride = 0;
    let mut limit = counts[0];
    let mut sum = 0u32;
    for i in 0..=length {
        if i == length
            || good_for_rle[i]
            || (i != 0 && good_for_rle[i - 1])
            || !values_should_be_collapsed_to_stride_average(counts[i], limit)
        {
            if stride >= 4 || (stride >= 3 && sum == 0) {
                // The stride must end, collapse what we have, if we have
                // enough (4). Don't upgrade an all zeros stride to ones.
                let count = if sum == 0 {
                    0
                } else {
                    (sum.wrapping_add(stride / 2) / stride).max(1)
                };
                // We don't want to change value at counts[i], that is already
                // belonging to the next stride.
                counts[i - stride as usize..i].fill(count);
            }
            stride = 0;
            sum = 0;
            limit = if i + 3 < length {
                // All interesting strides have a count of at least 4, at least
                // when non-zeros.
                counts[i..i + 4]
                    .iter()
                    .fold(2u32, |sum, &count| sum.wrapping_add(count))
                    / 4
            } else if i < length {
                counts[i]
            } else {
                0
            };
        }
        stride += 1;
        if i != length {
            sum = sum.wrapping_add(counts[i]);
            if stride >= 4 {
                limit = sum.wrapping_add(stride / 2) / stride;
            }
        }
    }
}

fn set_bit_depths(tree: &HuffmanTree, pool: &[HuffmanTree], bit_depths: &mut [u8], level: u8) {
    if let Some((left, right)) = tree.children {
        set_bit_depths(&pool[left], pool, bit_depths, level + 1);
        set_bit_depths(&pool[right], pool, bit_depths, level + 1);
    } else {
        bit_depths[tree.value] = level;
    }
}

/// Creates an optimal Huffman tree, of a depth of `tree_depth_limit` or less.
///
/// The catch here is that the tree cannot be arbitrarily deep. `count_min` is
/// the value that is to be faked as the minimum value, and it is raised until
/// the tree matches the maximum length requirement.
fn generate_optimal_tree(
    histogram: &[u32],
    tree: &mut Vec<HuffmanTree>,
    pool: &mut Vec<HuffmanTree>,
    tree_depth_limit: u8,
    bit_depths: &mut [u8],
) {
    if histogram.iter().all(|&count| count == 0) {
        return; // pretty optimal already!
    }

    // For block sizes with less than 64k symbols we never need to do a second
    // iteration of this loop.
    let mut count_min = 1u32;
    loop {
        // We need to pack the Huffman tree in tree_depth_limit bits. So, we
        // try by faking histogram entries to be at least 'count_min'.
        tree.clear();
        pool.clear();
        for (value, &count) in histogram.iter().enumerate() {
            if count != 0 {
                tree.push(HuffmanTree {
                    total_count: count.max(count_min),
                    value,
                    children: None,
                });
            }
        }

        // The largest counts first, and then the smallest symbols.
        tree.sort_unstable_by(|a, b| {
            b.total_count
                .cmp(&a.total_count)
                .then(a.value.cmp(&b.value))
        });

        if tree.len() > 1 {
            // Finish when we have only one root.
            while let [.., before_last, last] = tree[..] {
                pool.push(last);
                pool.push(before_last);
                let count = last.total_count.wrapping_add(before_last.total_count);
                tree.truncate(tree.len() - 2);
                // The insertion point: before the first count that is not
                // larger.
                let k = tree.partition_point(|node| node.total_count > count);
                tree.insert(
                    k,
                    HuffmanTree {
                        total_count: count,
                        value: 0,
                        children: Some((pool.len() - 1, pool.len() - 2)),
                    },
                );
            }
            set_bit_depths(&tree[0], pool, bit_depths, 0);
        } else {
            // Trivial case: only one element.
            bit_depths[tree[0].value] = 1;
        }

        // Test if this Huffman tree satisfies our 'tree_depth_limit' criteria.
        if bit_depths.iter().all(|&depth| depth <= tree_depth_limit) {
            break;
        }
        count_min *= 2;
    }
}

// -----------------------------------------------------------------------------
// Coding of the Huffman tree values

fn code_repeated_values(
    mut repetitions: usize,
    tokens: &mut Vec<HuffmanTreeToken>,
    value: u8,
    prev_value: u8,
) {
    let literal = HuffmanTreeToken {
        code: value,
        extra_bits: 0,
    };
    let repeat = |extra_bits| HuffmanTreeToken {
        code: 16,
        extra_bits,
    };
    if value != prev_value {
        tokens.push(literal);
        repetitions -= 1;
    }
    while repetitions >= 1 {
        if repetitions < 3 {
            tokens.extend((0..repetitions).map(|_| literal));
            break;
        } else if repetitions < 7 {
            tokens.push(repeat(repetitions as u8 - 3));
            break;
        }
        tokens.push(repeat(3));
        repetitions -= 6;
    }
}

fn code_repeated_zeros(mut repetitions: usize, tokens: &mut Vec<HuffmanTreeToken>) {
    let token = |code, extra_bits| HuffmanTreeToken { code, extra_bits };
    while repetitions >= 1 {
        if repetitions < 3 {
            tokens.extend((0..repetitions).map(|_| token(0, 0)));
            break;
        } else if repetitions < 11 {
            tokens.push(token(17, repetitions as u8 - 3));
            break;
        } else if repetitions < 139 {
            tokens.push(token(18, (repetitions - 11) as u8));
            break;
        }
        tokens.push(token(18, 0x7F)); // 138 repeated 0s
        repetitions -= 138;
    }
}

/// Turns the lengths of a Huffman code into tokens.
pub(super) fn create_compressed_huffman_tree(
    tree: &HuffmanTreeCode,
    tokens: &mut Vec<HuffmanTreeToken>,
) {
    tokens.clear();
    let mut prev_value = 8; // 8 is the initial value for rle.
    for run in tree.code_lengths.chunk_by(|a, b| a == b) {
        let value = run[0];
        if value == 0 {
            code_repeated_zeros(run.len(), tokens);
        } else {
            code_repeated_values(run.len(), tokens, value, prev_value);
            prev_value = value;
        }
    }
}

// -----------------------------------------------------------------------------

/// Gets the actual bit values for a tree of bit depths.
fn convert_bit_depths_to_symbols(code_lengths: &[u8], codes: &mut [u16]) {
    // 0 bit-depth means that the symbol does not exist.
    let mut depth_count = [0u32; MAX_ALLOWED_CODE_LENGTH + 1];
    for &code_length in code_lengths {
        depth_count[usize::from(code_length)] += 1;
    }
    depth_count[0] = 0; // ignore unused symbol
    let mut next_code = [0u32; MAX_ALLOWED_CODE_LENGTH + 1];
    let mut code = 0;
    for i in 1..=MAX_ALLOWED_CODE_LENGTH {
        code = (code + depth_count[i - 1]) << 1;
        next_code[i] = code;
    }
    for (code, &code_length) in codes.iter_mut().zip(code_lengths) {
        if code_length == 0 {
            *code = 0;
            continue;
        }
        let next = &mut next_code[usize::from(code_length)];
        // The codes are written with their first bit lowest.
        *code = (*next as u16).reverse_bits() >> (16 - code_length);
        *next += 1;
    }
}

// -----------------------------------------------------------------------------
// Main entry point

/// Creates the code of a histogram, which it changes.
pub(super) fn create_huffman_tree(
    histogram: &mut [u32],
    tree_depth_limit: u8,
    scratch: &mut HuffmanScratch,
) -> HuffmanTreeCode {
    let mut code = HuffmanTreeCode {
        code_lengths: vec![0; histogram.len()],
        codes: vec![0; histogram.len()],
    };
    // What follows the last symbol that is used stays as it is.
    let Some(last) = histogram.iter().rposition(|&count| count != 0) else {
        return code;
    };
    let histogram = &mut histogram[..=last];
    // Many histograms have one symbol. The bits of its code are zero.
    if is_single_symbol(histogram) {
        code.code_lengths[last] = 1;
    } else {
        code_symbols(histogram, tree_depth_limit, scratch, &mut code);
    }
    code
}

/// Whether only the last count is not zero, and too large for
/// [`optimize_huffman_for_rle`] to take it and the zeros before it for a run.
fn is_single_symbol(histogram: &[u32]) -> bool {
    let Some((&last, others)) = histogram.split_last() else {
        return false;
    };
    (8..1 << 31).contains(&last) && others.iter().all(|&count| count == 0)
}

/// Fills in the code of a histogram whose last count is not zero.
fn code_symbols(
    histogram: &mut [u32],
    tree_depth_limit: u8,
    scratch: &mut HuffmanScratch,
    code: &mut HuffmanTreeCode,
) {
    let code_lengths = &mut code.code_lengths[..histogram.len()];
    let good_for_rle = &mut scratch.good_for_rle;
    good_for_rle.clear();
    good_for_rle.resize(histogram.len(), false);
    optimize_huffman_for_rle(good_for_rle, histogram);
    generate_optimal_tree(
        histogram,
        &mut scratch.tree,
        &mut scratch.pool,
        tree_depth_limit,
        code_lengths,
    );
    // Create the actual bit codes for the bit lengths.
    convert_bit_depths_to_symbols(code_lengths, &mut code.codes);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code_lengths(histogram: &[u32], limit: u8) -> HuffmanTreeCode {
        let mut histogram = histogram.to_vec();
        create_huffman_tree(&mut histogram, limit, &mut HuffmanScratch::default())
    }

    #[test]
    fn codes_are_complete_and_within_the_limit() {
        // Counts that grow this fast make a tree as deep as it has leaves.
        let mut histogram = vec![0u32; 40];
        for (i, count) in histogram.iter_mut().enumerate().take(30) {
            *count = 1 << i;
        }
        for limit in [7, 15] {
            let code = code_lengths(&histogram, limit);
            assert!(code.code_lengths.iter().all(|&len| len <= limit));
            let kraft: u32 = code
                .code_lengths
                .iter()
                .filter(|&&len| len != 0)
                .map(|&len| 1 << (15 - len))
                .sum();
            assert_eq!(kraft, 1 << 15);
        }
    }

    #[test]
    fn empty_and_single_symbol_histograms_have_trivial_codes() {
        assert_eq!(code_lengths(&[0; 19], 7).code_lengths, [0; 19]);
        let code = code_lengths(&[0, 0, 9], 15);
        assert_eq!(code.code_lengths, [0, 0, 1]);
        assert_eq!(code.codes, [0, 0, 0]);
    }

    #[test]
    fn a_single_symbol_has_the_code_that_the_tree_gives() {
        let mut number = 0;
        for last in 0..300 {
            for count in (1..40).chain([1000, u32::MAX / 2]) {
                let mut histogram = vec![0; last + 1];
                histogram[last] = count;
                if !is_single_symbol(&histogram) {
                    continue;
                }
                number += 1;
                let code = code_lengths(&histogram, 15);
                let mut expected = HuffmanTreeCode {
                    code_lengths: vec![0; last + 1],
                    codes: vec![0; last + 1],
                };
                let scratch = &mut HuffmanScratch::default();
                code_symbols(&mut histogram, 15, scratch, &mut expected);
                assert_eq!(code.code_lengths, expected.code_lengths);
                assert_eq!(code.codes, expected.codes);
            }
        }
        assert!(number > 300);
    }

    #[test]
    fn runs_of_lengths_become_repeat_codes() {
        let mut lengths = vec![0; 150];
        lengths.extend([8; 5]);
        lengths.extend([3; 9]);
        lengths.extend([0; 4]);
        let tree = HuffmanTreeCode {
            codes: vec![0; lengths.len()],
            code_lengths: lengths,
        };
        let mut tokens = Vec::new();
        create_compressed_huffman_tree(&tree, &mut tokens);
        let tokens: Vec<_> = tokens.iter().map(|t| (t.code, t.extra_bits)).collect();
        assert_eq!(
            tokens,
            [
                (18, 127),
                (18, 1),
                (16, 2),
                (3, 0),
                (16, 3),
                (3, 0),
                (3, 0),
                (17, 1)
            ]
        );
    }
}
