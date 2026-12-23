// Ported from libwebp 1.6.0 (4fa2191): src/utils/huffman_utils.c,
// src/utils/huffman_utils.h, and from src/dec/vp8l_dec.c ReadSymbol,
// ReadPackedSymbols, AccumulateHCode and BuildPackedTable.
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; all tables are in one vector
// that grows as codes are read, instead of a chain of segments sized from the
// number of groups the header asks for, and a table is known by its index.

//! Huffman codes, decoded through two-level lookup tables.

use super::bit_reader::BitReader;

/// Longest code the format allows.
pub(super) const MAX_ALLOWED_CODE_LENGTH: usize = 15;
/// Log2 of the size of a first-level table.
pub(super) const HUFFMAN_TABLE_BITS: u32 = 8;
const HUFFMAN_TABLE_MASK: u32 = (1 << HUFFMAN_TABLE_BITS) - 1;
/// Log2 of the size of the table for the code-length code. No such code is
/// longer, so there is no second level.
pub(super) const LENGTHS_TABLE_BITS: u32 = 7;

/// Log2 of the size of a [`HTreeGroup::packed_table`].
pub(super) const HUFFMAN_PACKED_BITS: u32 = 6;
const HUFFMAN_PACKED_TABLE_SIZE: usize = 1 << HUFFMAN_PACKED_BITS;
/// Added to the bits of a packed entry that is not a literal.
const BITS_SPECIAL_MARKER: u32 = 0x100;

pub(super) const NUM_LITERAL_CODES: usize = 256;

pub(super) const GREEN: usize = 0;
pub(super) const RED: usize = 1;
pub(super) const BLUE: usize = 2;
pub(super) const ALPHA: usize = 3;
pub(super) const DIST: usize = 4;
pub(super) const HUFFMAN_CODES_PER_META_CODE: usize = 5;

/// An entry of a lookup table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct HuffmanCode {
    /// Number of bits used for this symbol. In a first-level table, more than
    /// the table's bits means the entry leads to a second-level table.
    pub(super) bits: u8,
    /// The symbol, or the second-level table's distance from this entry.
    pub(super) value: u16,
}

/// Lookup tables, one after the other.
#[derive(Clone, Debug, Default)]
pub(super) struct HuffmanTables(Vec<HuffmanCode>);

impl HuffmanTables {
    pub(super) const fn new() -> Self {
        Self(Vec::new())
    }

    /// An entry. The tables are complete, so an index made from a table's
    /// start and the bits it is for is always inside.
    #[inline(always)]
    pub(super) fn get(&self, index: usize) -> HuffmanCode {
        self.0.get(index).copied().unwrap_or_default()
    }

    /// Decodes the next symbol with the table that starts at `table`.
    ///
    /// [`BitReader::fill_bit_window`] has to be called before every second
    /// call at least.
    #[inline(always)]
    pub(super) fn read_symbol(&self, table: u32, br: &mut BitReader<'_>) -> usize {
        let mut index = table as usize + (br.prefetch_bits() & HUFFMAN_TABLE_MASK) as usize;
        let mut code = self.get(index);
        if u32::from(code.bits) > HUFFMAN_TABLE_BITS {
            br.skip_bits(HUFFMAN_TABLE_BITS);
            let mask = (1u32 << (u32::from(code.bits) - HUFFMAN_TABLE_BITS)) - 1;
            index += usize::from(code.value) + (br.prefetch_bits() & mask) as usize;
            code = self.get(index);
        }
        br.skip_bits(u32::from(code.bits));
        usize::from(code.value)
    }

    /// Adds the table for a code: `VP8LBuildHuffmanTable`. Gives the index of
    /// its first entry, or nothing if the lengths are not those of a complete
    /// code.
    pub(super) fn build(&mut self, root_bits: u32, code_lengths: &[u8]) -> Option<u32> {
        let total_size = huffman_table_size(root_bits, code_lengths)?;
        let start = self.0.len();
        let index = u32::try_from(start).ok()?;
        self.0.resize(start + total_size, HuffmanCode::default());
        let root_table = &mut self.0[start..];
        // Zeroing the longer array is only worth it for a colour cache.
        if code_lengths.len() <= SORTED_SIZE_CUTOFF {
            let mut sorted = [0; SORTED_SIZE_CUTOFF];
            fill_huffman_table(root_table, root_bits, code_lengths, &mut sorted);
        } else {
            let mut sorted = vec![0; code_lengths.len()];
            fill_huffman_table(root_table, root_bits, code_lengths, &mut sorted);
        }
        Some(index)
    }
}

/// The next code of `len` bits after `key`, both bit-reversed: `GetNextKey`.
#[inline]
fn get_next_key(key: usize, len: usize) -> usize {
    let mut step = 1 << (len - 1);
    while key & step != 0 {
        step >>= 1;
    }
    if step != 0 {
        (key & (step - 1)) + step
    } else {
        key
    }
}

/// The bits of the next second-level table, whose first code has length
/// `len`. `count` has the number of codes left of each length.
#[inline]
fn next_table_bit_size(
    count: &[i32; MAX_ALLOWED_CODE_LENGTH + 1],
    mut len: usize,
    root_bits: usize,
) -> usize {
    let mut left = 1 << (len - root_bits);
    while len < MAX_ALLOWED_CODE_LENGTH {
        left -= count[len];
        if left <= 0 {
            break;
        }
        len += 1;
        left <<= 1;
    }
    len - root_bits
}

/// The number of codes of each length, or nothing if one is too long.
fn count_lengths(code_lengths: &[u8]) -> Option<[i32; MAX_ALLOWED_CODE_LENGTH + 1]> {
    let mut count = [0; MAX_ALLOWED_CODE_LENGTH + 1];
    for &len in code_lengths {
        *count.get_mut(usize::from(len))? += 1;
    }
    Some(count)
}

/// Checks a code and gives the size of its table: `BuildHuffmanTable` without
/// a table to fill.
///
/// Refuses a code with no symbols, with more codes than fit or, unless it has
/// a single symbol, with fewer than fit. Filling relies on this.
pub(super) fn huffman_table_size(root_bits: u32, code_lengths: &[u8]) -> Option<usize> {
    let root_bits = root_bits as usize;
    let mut count = count_lengths(code_lengths)?;
    let num_codes: i32 = count[1..].iter().sum();
    if num_codes == 0 {
        return None;
    }
    for (len, &count) in count
        .iter()
        .enumerate()
        .take(MAX_ALLOWED_CODE_LENGTH)
        .skip(1)
    {
        if count > 1 << len {
            return None;
        }
    }

    let mut total_size = 1 << root_bits;
    if num_codes == 1 {
        return Some(total_size);
    }

    let mask = total_size - 1;
    let mut low = usize::MAX;
    let mut key = 0;
    let mut num_nodes = 1;
    let mut num_open = 1;
    for len in 1..=MAX_ALLOWED_CODE_LENGTH {
        num_open <<= 1;
        num_nodes += num_open;
        num_open -= count[len];
        if num_open < 0 {
            return None;
        }
        while count[len] > 0 {
            if len > root_bits && key & mask != low {
                total_size += 1 << next_table_bit_size(&count, len, root_bits);
                low = key & mask;
            }
            key = get_next_key(key, len);
            count[len] -= 1;
        }
    }

    // Check that the tree is full.
    (num_nodes == 2 * num_codes - 1).then_some(total_size)
}

/// Fills the table for a code that [`huffman_table_size`] accepted.
/// `root_table` has the size it gave, and `sorted` room for every symbol.
fn fill_huffman_table(
    root_table: &mut [HuffmanCode],
    root_bits: u32,
    code_lengths: &[u8],
    sorted: &mut [u16],
) {
    let root_bits = root_bits as usize;
    let root_size = 1 << root_bits;
    let Some(mut count) = count_lengths(code_lengths) else {
        return;
    };

    // Sort the symbols by length, and by symbol within each length.
    let mut offset = [0usize; MAX_ALLOWED_CODE_LENGTH + 2];
    for len in 1..=MAX_ALLOWED_CODE_LENGTH {
        offset[len + 1] = offset[len] + count[len] as usize;
    }
    let num_codes = offset[MAX_ALLOWED_CODE_LENGTH + 1];
    for (symbol, &len) in code_lengths.iter().enumerate() {
        if len > 0 {
            let at = &mut offset[usize::from(len)];
            sorted[*at] = symbol as u16;
            *at += 1;
        }
    }

    // A code with only one symbol takes no bits.
    if num_codes == 1 {
        root_table[..root_size].fill(HuffmanCode {
            bits: 0,
            value: sorted[0],
        });
        return;
    }

    let mut symbols = sorted[..num_codes].iter().copied();
    let mask = root_size - 1;
    let mut low = usize::MAX;
    let mut key = 0;

    // Fill in the root table.
    for len in 1..=root_bits {
        for value in symbols.by_ref().take(count[len] as usize) {
            let code = HuffmanCode {
                bits: len as u8,
                value,
            };
            replicate_value(&mut root_table[key..root_size], 1 << len, code);
            key = get_next_key(key, len);
        }
    }

    // Fill in the second-level tables and lead to them from the root table.
    let mut table = 0;
    let mut table_size = root_size;
    for len in root_bits + 1..=MAX_ALLOWED_CODE_LENGTH {
        while count[len] > 0 {
            if key & mask != low {
                table += table_size;
                let table_bits = next_table_bit_size(&count, len, root_bits);
                table_size = 1 << table_bits;
                low = key & mask;
                root_table[low] = HuffmanCode {
                    bits: (table_bits + root_bits) as u8,
                    value: (table - low) as u16,
                };
            }
            let code = HuffmanCode {
                bits: (len - root_bits) as u8,
                value: symbols.next().unwrap_or_default(),
            };
            let second = &mut root_table[table..table + table_size];
            replicate_value(
                &mut second[key >> root_bits..],
                1 << (len - root_bits),
                code,
            );
            key = get_next_key(key, len);
            count[len] -= 1;
        }
    }
}

/// Stores `code` in every `step`th entry from the first: `ReplicateValue`.
#[inline]
fn replicate_value(table: &mut [HuffmanCode], step: usize, code: HuffmanCode) {
    for entry in table.iter_mut().step_by(step) {
        *entry = code;
    }
}

/// The longest alphabet whose symbols are sorted on the stack.
const SORTED_SIZE_CUTOFF: usize = 512;

/// An entry of a packed table: a whole literal pixel, or another green symbol.
#[derive(Clone, Copy, Debug, Default)]
struct HuffmanCode32 {
    /// Number of bits used, plus [`BITS_SPECIAL_MARKER`] if not a literal.
    bits: u32,
    /// The pixel if literal, otherwise the symbol.
    value: u32,
}

/// What [`HTreeGroup::read_packed_symbols`] read.
pub(super) enum PackedSymbol {
    /// A whole pixel.
    Literal(u32),
    /// A green symbol that is not a literal.
    NonLiteral(usize),
}

/// The five codes used together in a part of the image.
#[derive(Clone, Debug)]
pub(super) struct HTreeGroup {
    /// Where each code's table starts.
    pub(super) htrees: [u32; HUFFMAN_CODES_PER_META_CODE],
    /// Whether red, blue and alpha have a single value each.
    pub(super) is_trivial_literal: bool,
    /// Whether every pixel is the same, with no bits read.
    pub(super) is_trivial_code: bool,
    /// Whether a literal pixel is at most [`HUFFMAN_PACKED_BITS`] long, so
    /// that `packed_table` gives it in one step.
    pub(super) use_packed_table: bool,
    /// With `is_trivial_literal`, the pixel without its green; with
    /// `is_trivial_code`, the pixel.
    pub(super) literal_arb: u32,
    packed_table: [HuffmanCode32; HUFFMAN_PACKED_TABLE_SIZE],
}

impl HTreeGroup {
    pub(super) const EMPTY: HTreeGroup = HTreeGroup {
        htrees: [0; HUFFMAN_CODES_PER_META_CODE],
        is_trivial_literal: false,
        is_trivial_code: false,
        use_packed_table: false,
        literal_arb: 0,
        packed_table: [HuffmanCode32 { bits: 0, value: 0 }; HUFFMAN_PACKED_TABLE_SIZE],
    };

    /// Reads a pixel or another green symbol: `ReadPackedSymbols`.
    #[inline(always)]
    pub(super) fn read_packed_symbols(&self, br: &mut BitReader<'_>) -> PackedSymbol {
        let code = self.packed_table[br.prefetch_bits() as usize & (HUFFMAN_PACKED_TABLE_SIZE - 1)];
        if code.bits < BITS_SPECIAL_MARKER {
            br.skip_bits(code.bits);
            PackedSymbol::Literal(code.value)
        } else {
            br.skip_bits(code.bits - BITS_SPECIAL_MARKER);
            PackedSymbol::NonLiteral(code.value as usize)
        }
    }

    /// `BuildPackedTable`. Every literal's codes add up to fewer than
    /// [`HUFFMAN_PACKED_BITS`] bits.
    pub(super) fn build_packed_table(&mut self, tables: &HuffmanTables) {
        for (code, huff) in self.packed_table.iter_mut().enumerate() {
            let hcode = tables.get(self.htrees[GREEN] as usize + code);
            if usize::from(hcode.value) >= NUM_LITERAL_CODES {
                huff.bits = u32::from(hcode.bits) + BITS_SPECIAL_MARKER;
                huff.value = u32::from(hcode.value);
                continue;
            }
            *huff = HuffmanCode32::default();
            let mut bits = code;
            for (tree, shift) in [(GREEN, 8), (RED, 16), (BLUE, 0), (ALPHA, 24)] {
                let hcode = tables.get(self.htrees[tree] as usize + bits);
                huff.bits += u32::from(hcode.bits);
                huff.value |= u32::from(hcode.value) << shift;
                bits >>= hcode.bits & 31;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use libwebp_oracle::lossless_dec as oracle;

    use super::*;

    fn xorshift(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    fn check(root_bits: u32, code_lengths: &[u8]) -> bool {
        let mut tables = HuffmanTables::new();
        let actual = tables
            .build(root_bits, code_lengths)
            .map(|start| tables.0[start as usize..].to_vec());
        let expected = oracle::build_huffman_table(root_bits, code_lengths);
        assert_eq!(
            actual.map(|table| table.iter().map(|c| (c.bits, c.value)).collect::<Vec<_>>()),
            expected,
            "{root_bits} bits, lengths {code_lengths:?}"
        );
        expected.is_some()
    }

    /// Lengths of a complete code of `symbols` codes, by splitting leaves.
    fn complete_lengths(symbols: usize, alphabet: usize, max: u8, rng: &mut u32) -> Vec<u8> {
        let mut leaves = vec![0u8];
        while leaves.len() < symbols {
            let at = xorshift(rng) as usize % leaves.len();
            if leaves[at] < max {
                leaves[at] += 1;
                leaves.push(leaves[at]);
            }
        }
        leaves.resize(alphabet, 0);
        for i in (1..alphabet).rev() {
            leaves.swap(i, xorshift(rng) as usize % (i + 1));
        }
        leaves
    }

    #[test]
    fn complete_codes_give_libwebps_tables() {
        let mut rng = 0x1234_5678;
        for alphabet in [19, 40, 256, 280, 280 + 2048] {
            for symbols in [2, 3, 17, 19, 40, 200, 280, 2000] {
                if symbols <= alphabet {
                    let lengths = complete_lengths(symbols, alphabet, 15, &mut rng);
                    assert!(check(HUFFMAN_TABLE_BITS, &lengths));
                }
            }
        }
        for symbols in 2..=19 {
            let lengths = complete_lengths(symbols, 19, 7, &mut rng);
            assert!(check(LENGTHS_TABLE_BITS, &lengths));
        }
    }

    #[test]
    fn other_codes_are_refused_when_libwebp_refuses_them() {
        let mut rng = 0x9e37_79b9;
        // Nothing, one symbol of any length, and too long a code.
        assert!(!check(HUFFMAN_TABLE_BITS, &[0; 40]));
        for len in 1..=16 {
            let mut lengths = [0; 40];
            lengths[7] = len;
            assert_eq!(check(HUFFMAN_TABLE_BITS, &lengths), len <= 15);
        }
        // A complete code with one length changed is over- or under-full.
        for _ in 0..200 {
            let mut lengths = complete_lengths(30, 40, 15, &mut rng);
            let at = xorshift(&mut rng) as usize % 40;
            lengths[at] = (xorshift(&mut rng) % 17) as u8;
            check(HUFFMAN_TABLE_BITS, &lengths);
        }
        // Any lengths at all.
        for _ in 0..200 {
            let n = 1 + xorshift(&mut rng) as usize % 40;
            let max = 1 + xorshift(&mut rng) % 15;
            let lengths: Vec<u8> = (0..n)
                .map(|_| (xorshift(&mut rng) % (max + 1)) as u8)
                .collect();
            check(HUFFMAN_TABLE_BITS, &lengths);
        }
    }
}
