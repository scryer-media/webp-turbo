// Ported from libwebp 1.6.0 (4fa2191): src/utils/huffman_utils.c,
// src/utils/huffman_utils.h, and from src/dec/vp8l_dec.c ReadSymbol,
// ReadPackedSymbols, AccumulateHCode and BuildPackedTable.
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the segments that tables
// are in hold only first levels, and each has room for as many codes as were read
// before it, up to those still to come, instead of the largest size that all
// groups can have; the second-level tables of a code are in a block of their own
// of the size they take; a table is known by its segment and where its first level
// is in that; what is allocated is counted; a
// code is checked from the number of codes of each length, and its table filled
// in one pass that doubles the part done with each length; reading with a
// `Lookahead` and `PixelTable` are new.

//! Huffman codes, decoded through two-level lookup tables.

use super::bit_reader::{BitReader, Lookahead};
use crate::decode::memory::Budget;
use crate::error::{DecodeError, LosslessError};

/// Longest code the format allows.
pub(super) const MAX_ALLOWED_CODE_LENGTH: usize = 15;
/// Log2 of the size of a first-level table.
pub(super) const HUFFMAN_TABLE_BITS: u32 = 8;
const HUFFMAN_TABLE_MASK: u32 = (1 << HUFFMAN_TABLE_BITS) - 1;
const ROOT_BITS: usize = HUFFMAN_TABLE_BITS as usize;
const ROOT_SIZE: usize = 1 << ROOT_BITS;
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

/// An entry of a lookup table: the number of bits in the low byte, and the
/// value in the high half.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct HuffmanCode(u32);

impl HuffmanCode {
    #[inline(always)]
    const fn new(bits: u32, value: u16) -> Self {
        Self(bits | ((value as u32) << 16))
    }

    /// Number of bits used for this symbol. In a first-level table, more than
    /// the table's bits means the entry leads to a second-level table.
    #[inline(always)]
    pub(super) const fn bits(self) -> u32 {
        self.0 & 0xff
    }

    /// The symbol, or where the second-level table starts among those of its code.
    #[inline(always)]
    pub(super) const fn value(self) -> usize {
        (self.0 >> 16) as usize
    }
}

/// How many codes there are of each length.
type LengthCounts = [u32; MAX_ALLOWED_CODE_LENGTH + 1];

/// The codes of one alphabet, as read. Kept from one code to the next for its
/// buffers.
#[derive(Debug)]
pub(super) struct CodeReader {
    /// The length for each symbol.
    lengths: Vec<u8>,
    /// Room for every symbol.
    symbols: Vec<u16>,
    code: SortedCode,
}

/// A complete code, or one with a single symbol.
#[derive(Debug)]
struct SortedCode {
    /// The first is always zero.
    count: LengthCounts,
    num_codes: usize,
    /// The first `num_codes` are the symbols by length, and by symbol within
    /// each length.
    sorted: Vec<u16>,
}

impl CodeReader {
    /// For alphabets of up to `max_symbols`.
    pub(super) fn new(max_symbols: usize, memory: &mut Budget) -> Result<Self, DecodeError> {
        Ok(Self {
            lengths: memory.zeros(max_symbols)?,
            symbols: memory.zeros(max_symbols)?,
            code: SortedCode {
                count: [0; MAX_ALLOWED_CODE_LENGTH + 1],
                num_codes: 0,
                sorted: memory.zeros(max_symbols.max(2))?,
            },
        })
    }

    /// Frees it.
    pub(super) fn free(self, memory: &mut Budget) {
        memory.give_back::<u8>(self.lengths.len());
        memory.give_back::<u16>(self.symbols.len() + self.code.sorted.len());
    }

    /// The size of the largest alphabet.
    pub(super) fn max_symbols(&self) -> usize {
        self.lengths.len()
    }

    /// The highest symbol with a code.
    pub(super) fn last_symbol(&self) -> usize {
        let symbols = &self.code.sorted[..self.code.num_codes];
        symbols.iter().max().map_or(0, |&symbol| symbol.into())
    }

    /// The longest code's length.
    pub(super) fn max_length(&self) -> u32 {
        let longest = self.code.count.iter().rposition(|&count| count > 0);
        longest.unwrap_or_default() as u32
    }

    /// Sets a code of up to two different symbols, both of length 1. Nothing
    /// if there are none.
    pub(super) fn set_symbols(&mut self, first: Option<u16>, second: Option<u16>) -> Option<()> {
        let (a, b) = match (first, second) {
            (Some(a), Some(b)) => (a.min(b), a.max(b)),
            (a, b) => {
                let only = a.or(b)?;
                (only, only)
            }
        };
        self.code.num_codes = if a == b { 1 } else { 2 };
        self.code.count = [0; MAX_ALLOWED_CODE_LENGTH + 1];
        self.code.count[1] = self.code.num_codes as u32;
        self.code.sorted[..2].copy_from_slice(&[a, b]);
        Some(())
    }

    /// Sets a code of `alphabet_size` symbols, whose lengths `read` stores in
    /// a slice of zeros. Nothing if they are not those of a complete code.
    pub(super) fn set_lengths<E>(
        &mut self,
        alphabet_size: usize,
        read: impl FnOnce(&mut [u8]) -> Result<(), E>,
    ) -> Result<Option<()>, E> {
        let lengths = &mut self.lengths[..alphabet_size];
        lengths.fill(0);
        read(lengths)?;
        Ok(self.code.sort(lengths, &mut self.symbols))
    }
}

impl SortedCode {
    /// Checks and sorts a code: the first half of `BuildHuffmanTable`.
    ///
    /// Refuses a code with no symbols, with more codes than fit or, unless it
    /// has a single symbol, with fewer than fit. Filling relies on this.
    fn sort(&mut self, lengths: &[u8], symbols: &mut [u16]) -> Option<()> {
        // Few symbols are used in most codes: collect them in the first pass,
        // which leaves out groups of zeros.
        let mut count: LengthCounts = [0; MAX_ALLOWED_CODE_LENGTH + 1];
        let mut num_codes = 0;
        for (group, eight) in lengths.chunks(8).enumerate() {
            if eight.try_into().is_ok_and(|b| u64::from_ne_bytes(b) == 0) {
                continue;
            }
            for (i, &len) in eight.iter().enumerate() {
                *count.get_mut(usize::from(len))? += 1;
                // At most the number of symbols passed.
                symbols[num_codes] = (8 * group + i) as u16;
                num_codes += usize::from(len != 0);
            }
        }
        count[0] = 0;
        check_code(&count, num_codes)?;

        let mut offset = [0usize; MAX_ALLOWED_CODE_LENGTH + 2];
        for len in 1..=MAX_ALLOWED_CODE_LENGTH {
            offset[len + 1] = offset[len] + count[len] as usize;
        }
        for &symbol in &symbols[..num_codes] {
            let at = &mut offset[usize::from(lengths[usize::from(symbol)] & 15)];
            self.sorted[*at] = symbol;
            *at += 1;
        }
        self.count = count;
        self.num_codes = num_codes;
        Some(())
    }
}

/// Nothing if there are no codes, or if there are several and they do not fill
/// the space of codes exactly.
fn check_code(count: &LengthCounts, num_codes: usize) -> Option<()> {
    if num_codes <= 1 {
        return (num_codes == 1).then_some(());
    }
    // The nodes of the tree without a code or children yet, at each depth.
    let mut num_open = 1u32;
    for &count in &count[1..] {
        num_open = (2 * num_open).checked_sub(count)?;
    }
    (num_open == 0).then_some(())
}

/// The first level of a table.
pub(super) type RootTable = [HuffmanCode; 1 << HUFFMAN_TABLE_BITS];

/// The entry for the next bits.
#[inline(always)]
pub(super) fn root_entry(root: &RootTable, br: &Lookahead<'_>) -> HuffmanCode {
    root[usize::from(br.bits() as u8)]
}

/// Lookup tables, in segments that have room for more codes each time. A segment
/// is allocated when the first of its codes is there, and never grows. So no table
/// is moved, and a file that says it has many groups gets memory for at most twice
/// as many as it had valid codes for, or for the first segment.
///
/// A table is known by a number: its segment in the high bits, and where its
/// first level starts in that in the low [`OFFSET_BITS`]. The number of an entry
/// of the first level is that and up to 255 more.
#[derive(Clone, Debug, Default)]
pub(super) struct HuffmanTables {
    segments: [Segment; NUM_SEGMENTS],
    /// How many of them are allocated.
    num_segments: usize,
    /// How many codes there are to be.
    num_expected: usize,
}

#[derive(Clone, Debug, Default)]
struct Segment {
    /// The first-level tables, one after the other.
    roots: Vec<HuffmanCode>,
    /// For each code, its second-level tables one after the other. Empty if it
    /// has none. The entries are kept as the numbers they are, so that what the
    /// compiler makes for this vector is not named after the decoder: a program
    /// that only encodes may share it.
    rest: Vec<Box<[u32]>>,
}

const OFFSET_BITS: u32 = 28;
const OFFSET_MASK: usize = (1 << OFFSET_BITS) - 1;
/// As many as the bits above the offset can tell apart, so that none of their
/// values is outside. The most groups there can be, 65536, take 14.
const NUM_SEGMENTS: usize = 1 << (u32::BITS - OFFSET_BITS);
/// The codes of the first segment, if there are to be as many: those of 8 groups,
/// in about 40 KiB. That is little for any image, and enough for the segments to
/// hold all the groups there can be.
const FIRST_SEGMENT_CODES: usize = 8 * HUFFMAN_CODES_PER_META_CODE;

/// The number of the table that starts at `offset` in a segment.
fn table_number(segment: usize, offset: usize) -> Result<u32, LosslessError> {
    if segment >= NUM_SEGMENTS || offset > OFFSET_MASK {
        return Err(LosslessError::HuffmanCode);
    }
    Ok(((segment as u32) << OFFSET_BITS) | offset as u32)
}

/// How many codes the next segment is for, after `num_codes` of `num_expected`: as
/// many again, but no more than there are to be.
fn next_segment_codes(num_codes: usize, num_expected: usize) -> usize {
    let left = num_expected.saturating_sub(num_codes);
    // A group at least, if more are read than were expected.
    let codes = num_codes.max(FIRST_SEGMENT_CODES).min(left);
    codes.max(HUFFMAN_CODES_PER_META_CODE)
}

impl HuffmanTables {
    pub(super) const fn new() -> Self {
        Self {
            segments: [const {
                Segment {
                    roots: Vec::new(),
                    rest: Vec::new(),
                }
            }; NUM_SEGMENTS],
            num_segments: 0,
            num_expected: 0,
        }
    }

    /// Notes how many groups there are to be. Nothing is allocated for them yet.
    pub(super) fn expect_groups(&mut self, num_groups: usize) {
        self.num_expected = num_groups.saturating_mul(HUFFMAN_CODES_PER_META_CODE);
    }

    /// The segment for the next code, which has room for it.
    fn next_segment(&mut self, memory: &mut Budget) -> Result<usize, DecodeError> {
        if let Some(last) = self.num_segments.checked_sub(1) {
            let Segment { roots, rest } = &self.segments[last];
            if roots.capacity() - roots.len() >= ROOT_SIZE && rest.capacity() > rest.len() {
                return Ok(last);
            }
        }
        let next = self.num_segments;
        let num_codes = self.segments.iter().map(|s| s.rest.len()).sum();
        let codes = next_segment_codes(num_codes, self.num_expected);
        let size = codes.saturating_mul(ROOT_SIZE);
        // That of the last has to fit.
        table_number(next, size - ROOT_SIZE)?;
        let segment = &mut self.segments[next];
        memory.reserve_with_room(&mut segment.roots, size, size)?;
        memory.reserve_with_room(&mut segment.rest, codes, codes)?;
        self.num_segments += 1;
        Ok(next)
    }

    /// The segment of the table or entry with this number.
    #[inline(always)]
    fn segment(&self, number: usize) -> &Segment {
        &self.segments[(number >> OFFSET_BITS) % NUM_SEGMENTS]
    }

    /// An entry of the first level. The tables are complete, so a number made
    /// from a table's and the bits it is for always has one.
    #[inline(always)]
    pub(super) fn get(&self, index: usize) -> HuffmanCode {
        let roots = &self.segment(index).roots;
        roots.get(index & OFFSET_MASK).copied().unwrap_or_default()
    }

    /// The second-level tables of `table`.
    #[inline(always)]
    fn second_level(&self, table: u32) -> Option<&[u32]> {
        let code = (table as usize & OFFSET_MASK) >> HUFFMAN_TABLE_BITS;
        self.segment(table as usize).rest.get(code).map(|b| &**b)
    }

    /// An entry of the second level of `table`, which is always there as well.
    #[inline(always)]
    fn second(&self, table: u32, index: usize) -> HuffmanCode {
        let entry = self.second_level(table).and_then(|t| t.get(index));
        HuffmanCode(entry.copied().unwrap_or_default())
    }

    /// Decodes the next symbol with `table`.
    ///
    /// [`BitReader::fill_bit_window`] has to be called before every second
    /// call at least.
    #[inline(always)]
    pub(super) fn read_symbol(&self, table: u32, br: &mut BitReader<'_>) -> usize {
        let index = table as usize + (br.prefetch_bits() & HUFFMAN_TABLE_MASK) as usize;
        let mut code = self.get(index);
        if code.bits() > HUFFMAN_TABLE_BITS {
            br.skip_bits(HUFFMAN_TABLE_BITS);
            let mask = (1u32 << ((code.bits() - HUFFMAN_TABLE_BITS) & 31)) - 1;
            code = self.second(table, code.value() + (br.prefetch_bits() & mask) as usize);
        }
        br.skip_bits(code.bits());
        code.value()
    }

    /// The first level of `table`.
    #[inline(always)]
    pub(super) fn root(&self, table: u32) -> Option<&RootTable> {
        let roots = &self.segment(table as usize).roots;
        roots.get(table as usize & OFFSET_MASK..)?.first_chunk()
    }

    /// The rest of [`Self::read_symbol`] for `table`, from the first-level entry
    /// for the next bits.
    #[inline(always)]
    pub(super) fn finish_symbol(
        &self,
        table: u32,
        mut code: HuffmanCode,
        br: &mut Lookahead<'_>,
    ) -> usize {
        if code.bits() > HUFFMAN_TABLE_BITS {
            br.skip_bits(HUFFMAN_TABLE_BITS);
            let mask = (1u32 << ((code.bits() - HUFFMAN_TABLE_BITS) & 31)) - 1;
            code = self.second(table, code.value() + (br.bits() as u32 & mask) as usize);
        }
        br.skip_bits(code.bits());
        code.value()
    }

    /// Adds the table for a code, with [`HUFFMAN_TABLE_BITS`] bits in the
    /// first level: `VP8LBuildHuffmanTable`. Gives its number.
    pub(super) fn build(
        &mut self,
        code: &CodeReader,
        memory: &mut Budget,
    ) -> Result<u32, DecodeError> {
        let segment = self.next_segment(memory)?;
        let Segment { roots, rest } = &mut self.segments[segment];
        let start = roots.len();
        let number = table_number(segment, start)?;
        roots.resize(start + ROOT_SIZE, HuffmanCode::default());
        let SortedCode {
            count,
            num_codes,
            sorted,
        } = &code.code;
        let sorted = &sorted[..*num_codes];
        let (mut key, done) = fill_root_table(&mut roots[start..], ROOT_BITS, count, sorted);
        if done == sorted.len() {
            rest.push(Box::default());
            return Ok(number);
        }

        // Fill in the second-level tables and lead to them from the root table.
        let size = second_level_size(*count);
        let mut second = memory.zeros::<u32>(size)?.into_boxed_slice();
        let mut count = *count;
        let mut symbols = sorted[done..].iter().copied();
        let mut low = usize::MAX;
        // The current second-level table, and the end of it.
        let (mut table, mut end) = (0, 0);
        for len in ROOT_BITS + 1..=MAX_ALLOWED_CODE_LENGTH {
            while count[len] > 0 {
                if key % ROOT_SIZE != low {
                    low = key % ROOT_SIZE;
                    table = end;
                    let table_bits = next_table_bit_size(&count, len, ROOT_BITS);
                    end += 1 << table_bits;
                    let at = u16::try_from(table).map_err(|_| LosslessError::HuffmanCode)?;
                    roots[start + low] = HuffmanCode::new((table_bits + ROOT_BITS) as u32, at);
                }
                let bits = len - ROOT_BITS;
                let code = HuffmanCode::new(bits as u32, symbols.next().unwrap_or_default());
                // `ReplicateValue`.
                let entries = second.get_mut(table + (key >> ROOT_BITS)..end);
                let entries = entries.ok_or(LosslessError::HuffmanCode)?;
                for entry in entries.iter_mut().step_by(1 << bits) {
                    *entry = code.0;
                }
                key = get_next_key(key, len);
                count[len] -= 1;
            }
        }
        debug_assert_eq!(end, second.len());
        rest.push(second);
        Ok(number)
    }
}

/// How many entries the second-level tables of a code have, from how many codes
/// there are of each length. The code is complete, so the codes that follow the
/// first of a second-level table fill it exactly, in order.
fn second_level_size(mut count: LengthCounts) -> usize {
    let mut size = 0;
    let mut len = ROOT_BITS + 1;
    while len <= MAX_ALLOWED_CODE_LENGTH {
        if count[len] == 0 {
            len += 1;
            continue;
        }
        let table_bits = next_table_bit_size(&count, len, ROOT_BITS);
        size += 1 << table_bits;
        // Take the codes that the table holds.
        let mut left = 1usize << table_bits;
        let mut of_len = len;
        while left > 0 && of_len <= ROOT_BITS + table_bits {
            let each = 1 << (ROOT_BITS + table_bits - of_len);
            let num = (left / each).min(count[of_len] as usize);
            count[of_len] -= num as u32;
            left -= num * each;
            if count[of_len] > 0 {
                break;
            }
            of_len += 1;
        }
    }
    size
}

/// The table for the code-length code. No such code is longer than
/// [`LENGTHS_TABLE_BITS`], so there is no second level.
pub(super) struct LengthsTable([HuffmanCode; 1 << LENGTHS_TABLE_BITS]);

impl LengthsTable {
    /// Nothing if the lengths, at most 7, are not those of a complete code.
    pub(super) fn new<const N: usize>(lengths: &[u8; N]) -> Option<Self> {
        let mut count: LengthCounts = [0; MAX_ALLOWED_CODE_LENGTH + 1];
        for &len in lengths {
            *count[..=LENGTHS_TABLE_BITS as usize].get_mut(usize::from(len))? += 1;
        }
        let num_codes = N - count[0] as usize;
        count[0] = 0;
        check_code(&count, num_codes)?;

        let mut offset = [0; MAX_ALLOWED_CODE_LENGTH + 2];
        for len in 1..=MAX_ALLOWED_CODE_LENGTH {
            offset[len + 1] = offset[len] + count[len] as usize;
        }
        let mut sorted = [0; N];
        for (symbol, &len) in lengths.iter().enumerate() {
            if len != 0 {
                let at = &mut offset[usize::from(len)];
                sorted[*at] = symbol as u16;
                *at += 1;
            }
        }
        let mut table = [HuffmanCode::default(); 1 << LENGTHS_TABLE_BITS];
        let sorted = &sorted[..num_codes];
        fill_root_table(&mut table, LENGTHS_TABLE_BITS as usize, &count, sorted);
        Some(Self(table))
    }

    /// The entry for the next bits, `bits`.
    #[inline(always)]
    pub(super) fn get(&self, bits: u32) -> HuffmanCode {
        self.0[bits as usize % self.0.len()]
    }
}

/// Fills a table of `1 << root_bits` entries with the codes that are no longer
/// than `root_bits`. Gives the next code, bit-reversed, and how many symbols
/// were used.
#[inline]
fn fill_root_table(
    table: &mut [HuffmanCode],
    root_bits: usize,
    count: &LengthCounts,
    sorted: &[u16],
) -> (usize, usize) {
    // A code with only one symbol takes no bits.
    if let [symbol] = *sorted {
        table[..1 << root_bits].fill(HuffmanCode::new(0, symbol));
        return (0, 1);
    }
    let mut key = 0;
    let mut done = 0;
    for len in 1..=root_bits {
        // So far `table` is for one bit less. Entries without a code yet are
        // copied as well and overwritten later.
        let half = 1 << (len - 1);
        if done > 0 {
            table.copy_within(..half, half);
        }
        let symbols = &sorted[done..][..count[len] as usize];
        for &symbol in symbols {
            table[key] = HuffmanCode::new(len as u32, symbol);
            key = get_next_key(key, len);
        }
        done += symbols.len();
    }
    (key, done)
}

/// The next code of `len` bits after `key`, both bit-reversed: `GetNextKey`.
#[inline(always)]
fn get_next_key(key: usize, len: usize) -> usize {
    // The highest bit not set becomes set, and those above it clear.
    let clear = !(key as u32) & ((1 << len) - 1);
    if clear == 0 {
        return key;
    }
    let step = 1 << (31 - clear.leading_zeros());
    (key & (step - 1)) + step
}

/// The bits of the next second-level table, whose first code has length
/// `len`. `count` has the number of codes left of each length.
#[inline]
fn next_table_bit_size(count: &LengthCounts, mut len: usize, root_bits: usize) -> usize {
    let mut left = 1i32 << (len - root_bits);
    while len < MAX_ALLOWED_CODE_LENGTH {
        left -= count[len] as i32;
        if left <= 0 {
            break;
        }
        len += 1;
        left <<= 1;
    }
    len - root_bits
}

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

/// Log2 of the size of a [`PixelTable`]. A [`Lookahead`] has this many bits left
/// after a pixel.
const PIXEL_TABLE_BITS: u32 = 12;
const PIXEL_TABLE_SIZE: usize = 1 << PIXEL_TABLE_BITS;
/// The same for a table of green only, whose codes are shorter.
const GREEN_TABLE_BITS: u32 = 11;
const GREEN_TABLE_SIZE: usize = 1 << GREEN_TABLE_BITS;
/// How many of 16 literals have to be whole pixels for a table with blue. A
/// wrong guess that a pixel is in it costs more than a second lookup.
const MIN_WHOLE: usize = 12;

/// The start of a pixel by the next bits: its green and red, and its blue too
/// if that is worth it.
#[derive(Clone, Debug)]
pub(super) struct PixelTable {
    entries: [PixelEntry; PIXEL_TABLE_SIZE],
    has_blue: bool,
}

/// The number of bits it takes in the low six bits, and what it is in the next
/// two. The rest is the color of a pixel, or a green symbol that is not a
/// literal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PixelEntry(u32);

impl PixelEntry {
    /// Green and red. Entries with neither bit have blue as well.
    const PAIR: u32 = 1 << 6;
    const NON_LITERAL: u32 = 1 << 7;
    /// The bits are too few.
    const UNKNOWN: Self = Self(Self::PAIR | Self::NON_LITERAL);

    #[inline(always)]
    pub(super) fn bits(self) -> u32 {
        self.0 & 63
    }

    #[inline(always)]
    pub(super) fn has_blue(self) -> bool {
        self.0 & (Self::PAIR | Self::NON_LITERAL) == 0
    }

    /// Whether there is a color.
    #[inline(always)]
    pub(super) fn is_literal(self) -> bool {
        self.0 & Self::NON_LITERAL == 0
    }

    /// The pixel without its alpha, and with no blue unless that is known.
    #[inline(always)]
    pub(super) fn pixel(self) -> u32 {
        self.0 >> 8
    }

    /// The green symbol of an entry that [is not a literal](Self::is_literal),
    /// if known.
    #[inline(always)]
    pub(super) fn non_literal(self) -> Option<usize> {
        (self != Self::UNKNOWN).then_some((self.0 >> 8) as usize)
    }
}

impl PixelTable {
    /// A table from those of `green`, `red` and `blue`, if it has an answer for most
    /// bits. It can have blue only if `opaque`: alpha takes no bits.
    fn new(
        tables: &HuffmanTables,
        [green, red, blue]: [u32; 3],
        opaque: bool,
    ) -> Option<Box<Self>> {
        // The symbol the low bits of `bits` start with.
        let symbol = |table: u32, bits: usize| {
            let root = table as usize + (bits & HUFFMAN_TABLE_MASK as usize);
            let code = tables.get(root);
            if code.bits() <= HUFFMAN_TABLE_BITS {
                return (code.bits(), code.value() as u32);
            }
            let mask = (1 << ((code.bits() - HUFFMAN_TABLE_BITS) & 31)) - 1;
            let rest = (bits >> HUFFMAN_TABLE_BITS) & mask;
            let code = tables.second(table, code.value() + rest);
            (code.bits() + HUFFMAN_TABLE_BITS, code.value() as u32)
        };
        let mut table = Box::new(Self {
            entries: [PixelEntry::UNKNOWN; PIXEL_TABLE_SIZE],
            has_blue: false,
        });
        // Those past the table's size are not looked at with green only.
        let only_green = [red, blue]
            .iter()
            .all(|&t| tables.get(t as usize).bits() == 0)
            && opaque;
        let table_bits = if only_green {
            GREEN_TABLE_BITS
        } else {
            PIXEL_TABLE_BITS
        };
        let mut num_known = 0;
        let mut num_literals = 0;
        let mut num_whole = 0;
        for (bits, entry) in table.entries.iter_mut().enumerate() {
            let (green_bits, green) = symbol(green, bits);
            if green_bits > table_bits {
                continue;
            }
            if green >= NUM_LITERAL_CODES as u32 {
                *entry = PixelEntry((green << 8) | PixelEntry::NON_LITERAL | green_bits);
                num_known += 1;
                continue;
            }
            let (red_bits, red) = symbol(red, bits >> green_bits);
            let pair_bits = green_bits + red_bits;
            if pair_bits > PIXEL_TABLE_BITS {
                continue;
            }
            *entry = PixelEntry((red << 24) | (green << 16) | PixelEntry::PAIR | pair_bits);
            num_known += 1;
            num_literals += 1;
            let (blue_bits, _) = symbol(blue, bits >> pair_bits);
            num_whole += usize::from(pair_bits + blue_bits <= PIXEL_TABLE_BITS);
        }
        if num_known < PIXEL_TABLE_SIZE * 3 / 4 {
            return None;
        }
        if opaque && !only_green && num_whole * 16 >= num_literals * MIN_WHOLE {
            table.has_blue = true;
            for (bits, entry) in table.entries.iter_mut().enumerate() {
                if entry.is_literal() {
                    let (blue_bits, blue) = symbol(blue, bits >> entry.bits());
                    if entry.bits() + blue_bits <= PIXEL_TABLE_BITS {
                        *entry = PixelEntry((entry.0 - PixelEntry::PAIR + blue_bits) | (blue << 8));
                    }
                }
            }
        }
        Some(table)
    }

    /// Whether most entries have blue. Otherwise none has.
    pub(super) fn has_blue(&self) -> bool {
        self.has_blue
    }

    /// The entry for the next bits, `bits`, where only green takes any. It is one
    /// of the first few, so that more of them stay in the cache.
    #[inline(always)]
    pub(super) fn get_green(&self, bits: u64) -> PixelEntry {
        self.entries[bits as usize % GREEN_TABLE_SIZE]
    }

    /// The entry for the next bits, `bits`.
    #[inline(always)]
    pub(super) fn get(&self, bits: u64) -> PixelEntry {
        self.entries[bits as usize % PIXEL_TABLE_SIZE]
    }
}

/// The five codes used together in a part of the image.
#[derive(Clone, Debug)]
pub(super) struct HTreeGroup {
    /// The number of each code's table.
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
    /// Several channels together, where that is worth its size.
    pub(super) pixel_table: Option<Box<PixelTable>>,
    packed_table: [HuffmanCode32; HUFFMAN_PACKED_TABLE_SIZE],
}

impl HTreeGroup {
    pub(super) const EMPTY: HTreeGroup = HTreeGroup {
        htrees: [0; HUFFMAN_CODES_PER_META_CODE],
        is_trivial_literal: false,
        is_trivial_code: false,
        use_packed_table: false,
        literal_arb: 0,
        pixel_table: None,
        packed_table: [HuffmanCode32 { bits: 0, value: 0 }; HUFFMAN_PACKED_TABLE_SIZE],
    };

    /// Reads a pixel or another green symbol: `ReadPackedSymbols`.
    #[inline(always)]
    pub(super) fn read_packed_symbols(&self, br: &mut BitReader<'_>) -> PackedSymbol {
        let (symbol, bits) = self.packed_symbol(br.prefetch_bits());
        br.skip_bits(bits);
        symbol
    }

    /// What the next bits, `bits`, are, and how many of them it takes.
    #[inline(always)]
    pub(super) fn packed_symbol(&self, bits: u32) -> (PackedSymbol, u32) {
        let code = self.packed_table[bits as usize & (HUFFMAN_PACKED_TABLE_SIZE - 1)];
        if code.bits < BITS_SPECIAL_MARKER {
            (PackedSymbol::Literal(code.value), code.bits)
        } else {
            let bits = code.bits - BITS_SPECIAL_MARKER;
            (PackedSymbol::NonLiteral(code.value as usize), bits)
        }
    }

    /// Builds the table that gives several channels in one step, unless another
    /// way is as fast or most pixels would not be in it.
    pub(super) fn build_pixel_table(
        &mut self,
        tables: &HuffmanTables,
        memory: &mut Budget,
    ) -> Result<(), DecodeError> {
        if !self.is_trivial_code && !self.use_packed_table {
            let [green, red, blue, alpha, _] = self.htrees;
            let opaque = tables.get(alpha as usize).bits() == 0;
            memory.take::<PixelTable>(1)?;
            self.pixel_table = PixelTable::new(tables, [green, red, blue], opaque);
            if self.pixel_table.is_none() {
                memory.give_back::<PixelTable>(1);
            }
        }
        Ok(())
    }

    /// `BuildPackedTable`. Every literal's codes add up to fewer than
    /// [`HUFFMAN_PACKED_BITS`] bits.
    pub(super) fn build_packed_table(&mut self, tables: &HuffmanTables) {
        for (code, huff) in self.packed_table.iter_mut().enumerate() {
            let hcode = tables.get(self.htrees[GREEN] as usize + code);
            if hcode.value() >= NUM_LITERAL_CODES {
                huff.bits = hcode.bits() + BITS_SPECIAL_MARKER;
                huff.value = hcode.value() as u32;
                continue;
            }
            *huff = HuffmanCode32::default();
            let mut bits = code;
            for (tree, shift) in [(GREEN, 8), (RED, 16), (BLUE, 0), (ALPHA, 24)] {
                let hcode = tables.get(self.htrees[tree] as usize + bits);
                huff.bits += hcode.bits();
                huff.value |= (hcode.value() as u32) << shift;
                bits >>= hcode.bits() & 31;
            }
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::lossless_dec as oracle;

    use super::*;

    fn xorshift(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    impl HuffmanTables {
        /// `table` with its second-level tables after the first level, each known
        /// by its distance from the entry that leads to it.
        fn as_libwebp_has_it(&self, table: u32) -> Vec<HuffmanCode> {
            let mut entries = self.root(table).unwrap().to_vec();
            let size = entries.len();
            for (i, entry) in entries.iter_mut().enumerate() {
                if entry.bits() > HUFFMAN_TABLE_BITS {
                    let distance = size + entry.value() - i;
                    *entry = HuffmanCode::new(entry.bits(), distance as u16);
                }
            }
            let rest = self.second_level(table).unwrap();
            entries.extend(rest.iter().map(|&entry| HuffmanCode(entry)));
            entries
        }
    }

    fn build(code_lengths: &[u8]) -> Option<Vec<HuffmanCode>> {
        let mut tables = HuffmanTables::new();
        // Leftovers of another code do not matter.
        let mut code = CodeReader::new(code_lengths.len(), &mut { Budget::UNLIMITED }).unwrap();
        code.set_symbols(Some(1), Some(0)).unwrap();
        tables.build(&code, &mut { Budget::UNLIMITED }).unwrap();
        code.set_lengths(code_lengths.len(), |lengths| {
            assert!(lengths.iter().all(|&len| len == 0));
            lengths.copy_from_slice(code_lengths);
            Ok::<_, ()>(())
        })
        .unwrap()?;
        let longest = code_lengths.iter().max().unwrap();
        assert_eq!(code.max_length(), u32::from(*longest));
        let start = tables.build(&code, &mut { Budget::UNLIMITED }).unwrap();
        Some(tables.as_libwebp_has_it(start))
    }

    fn check(root_bits: u32, code_lengths: &[u8]) -> bool {
        let actual = if root_bits == LENGTHS_TABLE_BITS {
            let lengths: &[u8; 19] = code_lengths.try_into().unwrap();
            LengthsTable::new(lengths).map(|table| table.0.to_vec())
        } else {
            build(code_lengths)
        };
        let expected = oracle::build_huffman_table(root_bits, code_lengths);
        assert_eq!(
            actual.map(|table| table
                .iter()
                .map(|c| (c.bits() as u8, c.value() as u16))
                .collect::<Vec<_>>()),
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

    /// Codes of up to 15 bits in the same tables, some in each of three segments,
    /// and the lengths of each. Most have a second level.
    fn several_codes() -> (HuffmanTables, Vec<(CodeReader, u32, Vec<u8>)>) {
        let memory = &mut { Budget::UNLIMITED };
        let mut rng = 0x0bad_cafe;
        let mut tables = HuffmanTables::new();
        tables.expect_groups(32);
        let mut codes = Vec::new();
        let mut others = Vec::new();
        let mut other = CodeReader::new(256, memory).unwrap();
        for segment in 0..3 {
            // Up to the end of the last segment.
            while codes.len() + others.len() < segment * FIRST_SEGMENT_CODES {
                let symbol = others.len() as u16;
                other.set_symbols(Some(symbol), None).unwrap();
                others.push(tables.build(&other, memory).unwrap());
            }
            let mut all = vec![complete_lengths(40, 280, 8, &mut rng)];
            // One code of each length, and two of the longest.
            all.push((1..=15).chain([15]).collect());
            for (symbols, alphabet) in [(200, 256), (280, 280), (300, 2328), (2000, 2328)] {
                all.push(complete_lengths(symbols, alphabet, 15, &mut rng));
            }
            for (i, lengths) in all.into_iter().enumerate() {
                let mut code = CodeReader::new(lengths.len(), memory).unwrap();
                code.set_lengths(lengths.len(), |to| {
                    to.copy_from_slice(&lengths);
                    Ok::<_, ()>(())
                })
                .unwrap()
                .unwrap();
                assert_eq!(code.max_length() > HUFFMAN_TABLE_BITS, i > 0);
                let table = tables.build(&code, memory).unwrap();
                assert_eq!(table as usize >> OFFSET_BITS, segment);
                codes.push((code, table, lengths));
            }
        }
        for (symbol, table) in others.into_iter().enumerate() {
            let root = tables.root(table).unwrap();
            assert_eq!(*root, [HuffmanCode::new(0, symbol as u16); ROOT_SIZE]);
        }
        (tables, codes)
    }

    #[test]
    fn segments_are_in_proportion_to_the_codes_read() {
        let mut code = CodeReader::new(256, &mut { Budget::UNLIMITED }).unwrap();
        code.set_symbols(Some(7), None).unwrap();
        for num_groups in [1, 3, 8, 9, 20, 1000] {
            let mut memory = Budget::UNLIMITED;
            let mut tables = HuffmanTables::new();
            tables.expect_groups(num_groups);
            assert_eq!(memory.left(), Budget::UNLIMITED.left());
            let expected = num_groups * HUFFMAN_CODES_PER_META_CODE;
            let mut places = Vec::new();
            for num_codes in 1..=expected.min(500) {
                let table = tables.build(&code, &mut memory).unwrap();
                places.push((table, tables.root(table).unwrap().as_ptr()));
                let used = &tables.segments[..tables.num_segments];
                let reserved: usize = used.iter().map(|s| s.rest.capacity()).sum();
                let roots: usize = used.iter().map(|s| s.roots.capacity()).sum();
                assert_eq!(roots, reserved * ROOT_SIZE);
                assert!(reserved <= expected.min(FIRST_SEGMENT_CODES.max(2 * num_codes)));
                assert!(num_codes < expected || reserved == expected);
                let each = ROOT_SIZE * size_of::<HuffmanCode>() + size_of::<Box<[u32]>>();
                let counted = Budget::UNLIMITED.left() - memory.left();
                assert_eq!(counted, reserved * each);
            }
            // None was moved.
            for (table, place) in places {
                assert_eq!(tables.root(table).unwrap().as_ptr(), place);
            }
        }
    }

    #[test]
    fn numbers_fit_every_table_there_can_be_and_no_more() {
        let expected = (1 << 16) * HUFFMAN_CODES_PER_META_CODE;
        let (mut num_codes, mut num_segments) = (0, 0);
        while num_codes < expected {
            let codes = next_segment_codes(num_codes, expected);
            assert!(table_number(num_segments, (codes - 1) * ROOT_SIZE).is_ok());
            num_codes += codes;
            num_segments += 1;
        }
        assert_eq!((num_codes, num_segments), (expected, 14));

        let last = (1 << OFFSET_BITS) - ROOT_SIZE;
        assert_eq!(table_number(15, last), Ok(u32::MAX - 255));
        assert_eq!(table_number(16, 0), Err(LosslessError::HuffmanCode));
        let past = table_number(0, last + ROOT_SIZE);
        assert_eq!(past, Err(LosslessError::HuffmanCode));

        // One group at a time if none is expected, until there are no numbers left.
        let memory = &mut { Budget::UNLIMITED };
        let mut code = CodeReader::new(256, memory).unwrap();
        code.set_symbols(Some(7), None).unwrap();
        let mut tables = HuffmanTables::new();
        for _ in 0..NUM_SEGMENTS * HUFFMAN_CODES_PER_META_CODE {
            tables.build(&code, memory).unwrap();
        }
        let error = tables.build(&code, memory).unwrap_err();
        assert_eq!(error, DecodeError::from(LosslessError::HuffmanCode));
    }

    #[test]
    fn second_level_tables_fill_their_block() {
        let (tables, codes) = several_codes();
        for (code, table, lengths) in codes {
            let block = tables.second_level(table).unwrap();
            let size = second_level_size(code.code.count);
            assert_eq!(size, block.len(), "{lengths:?}");

            // One after the other, with nothing between them or left over.
            let mut seconds: Vec<_> = tables
                .root(table)
                .unwrap()
                .iter()
                .filter(|entry| entry.bits() > HUFFMAN_TABLE_BITS)
                .map(|entry| (entry.value(), 1usize << (entry.bits() - HUFFMAN_TABLE_BITS)))
                .collect();
            seconds.sort_unstable();
            let mut end = 0;
            for (start, size) in seconds {
                assert_eq!(start, end, "{lengths:?}");
                end += size;
            }
            assert_eq!(end, block.len(), "{lengths:?}");
            let has_bits = |&entry: &u32| HuffmanCode(entry).bits() > 0;
            assert!(block.iter().all(has_bits), "{lengths:?}");
        }
    }

    #[test]
    fn symbols_are_those_in_libwebps_tables() {
        let (tables, codes) = several_codes();
        for (_, table, lengths) in codes {
            let expected = oracle::build_huffman_table(HUFFMAN_TABLE_BITS, &lengths).unwrap();
            // Whatever the next 15 bits are.
            for bits in 0..1usize << MAX_ALLOWED_CODE_LENGTH {
                let root = bits % ROOT_SIZE;
                let (mut len, mut symbol) = expected[root];
                if u32::from(len) > HUFFMAN_TABLE_BITS {
                    let rest = (bits >> ROOT_BITS) % (1 << (usize::from(len) - ROOT_BITS));
                    (len, symbol) = expected[root + usize::from(symbol) + rest];
                    len += HUFFMAN_TABLE_BITS as u8;
                }
                let expected = (usize::from(symbol), u64::from(len));

                // After one bit, because a `Lookahead` does not start at the first.
                let mut data = [0; 32];
                data[..2].copy_from_slice(&((bits as u16) << 1).to_le_bytes());
                let mut start = BitReader::new(&data);
                start.read_bits(1);
                let used = |br: &BitReader<'_>| start.num_bits_left() - br.num_bits_left();
                let mut br = BitReader::new(&data);
                br.read_bits(1);
                let symbol = tables.read_symbol(table, &mut br);
                assert_eq!((symbol, used(&br)), expected, "{bits:#b}, {lengths:?}");

                let mut ahead = Lookahead::new(&start).unwrap();
                let entry = root_entry(tables.root(table).unwrap(), &ahead);
                let symbol = tables.finish_symbol(table, entry, &mut ahead);
                let mut br = BitReader::new(&data);
                ahead.finish(&mut br);
                assert_eq!((symbol, used(&br)), expected, "{bits:#b}, {lengths:?}");
            }
        }
    }

    #[test]
    fn codes_given_by_symbol_are_those_given_by_length() {
        for (first, second) in [(3, None), (3, Some(3)), (7, Some(200)), (200, Some(7))] {
            let mut code = CodeReader::new(256, &mut { Budget::UNLIMITED }).unwrap();
            code.set_symbols(Some(first), second).unwrap();
            let mut tables = HuffmanTables::new();
            tables.build(&code, &mut { Budget::UNLIMITED }).unwrap();
            let mut lengths = [0; 256];
            lengths[usize::from(first)] = 1;
            lengths[usize::from(second.unwrap_or(first))] = 1;
            assert_eq!(
                build(&lengths).unwrap(),
                tables.as_libwebp_has_it(0),
                "{first} {second:?}"
            );
        }
        let mut code = CodeReader::new(40, &mut { Budget::UNLIMITED }).unwrap();
        assert!(code.set_symbols(None, None).is_none());
        code.set_symbols(None, Some(5)).unwrap();
        assert_eq!((code.code.num_codes, code.code.sorted[0]), (1, 5));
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
