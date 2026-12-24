// Ported from libwebp 1.6.0 (4fa2191): the VP8LBitReader part of
// src/utils/bit_reader_utils.c and src/utils/bit_reader_utils.h.
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the unread bytes are a slice
// that shrinks instead of a buffer and a position; `ShiftBytes` takes all its
// bytes at once when 8 are left; `Lookahead` and `BitPosition` are new.

//! The bit reader for lossless images.

/// The most bits one [`BitReader::read_bits`] can return.
const MAX_NUM_BIT_READ: u32 = 24;
/// Number of bits prefetched.
const LBITS: u32 = 64;
/// Number of bits ready after [`BitReader::fill_bit_window`].
const WBITS: u32 = 32;

/// Reads bits, least significant first, 64 at a time.
///
/// Reading past the end gives zeros and is only noted, so that the hot loops
/// check once per pixel instead of once per read.
#[derive(Clone, Copy, Debug)]
pub(super) struct BitReader<'a> {
    /// Prefetched bits.
    val: u64,
    /// Bytes not yet in `val`.
    rest: &'a [u8],
    /// Position in `val` of the next bit to read.
    bit_pos: u32,
    /// Set once a bit past the end was read.
    eos: bool,
}

impl<'a> BitReader<'a> {
    /// `VP8LInitBitReader`.
    pub(super) fn new(data: &'a [u8]) -> Self {
        let (head, rest) = data.split_at(data.len().min(8));
        let mut val = 0;
        for (i, &byte) in head.iter().enumerate() {
            val |= u64::from(byte) << (8 * i);
        }
        Self {
            val,
            rest,
            bit_pos: 0,
            eos: false,
        }
    }

    /// The bits from the current position on. At least 32 are valid after
    /// [`Self::fill_bit_window`].
    #[inline(always)]
    pub(super) fn prefetch_bits(&self) -> u32 {
        (self.val >> (self.bit_pos & (LBITS - 1))) as u32
    }

    /// Steps over bits seen with [`Self::prefetch_bits`]. Does not notice the
    /// end of the data; [`Self::is_end_of_stream`] does.
    #[inline(always)]
    pub(super) fn skip_bits(&mut self, n_bits: u32) {
        self.bit_pos += n_bits;
    }

    /// Whether there was an attempt to read past the end.
    #[inline(always)]
    pub(super) fn is_end_of_stream(&self) -> bool {
        self.eos || (self.rest.is_empty() && self.bit_pos > LBITS)
    }

    /// Whether a past read was noticed to go past the end. Unlike
    /// [`Self::is_end_of_stream`], misses bits only skipped so far.
    pub(super) fn eos(&self) -> bool {
        self.eos
    }

    /// How many bits there are to read, or a few more at the end of the data.
    pub(super) fn num_bits_left(&self) -> u64 {
        self.rest.len() as u64 * 8 + u64::from(u64::BITS.saturating_sub(self.bit_pos))
    }

    /// Makes at least 32 bits available to [`Self::prefetch_bits`].
    #[inline(always)]
    pub(super) fn fill_bit_window(&mut self) {
        if self.bit_pos >= WBITS {
            match self.rest.split_first_chunk::<4>() {
                Some((bytes, rest)) if rest.len() > 4 => {
                    self.val >>= WBITS;
                    self.bit_pos -= WBITS;
                    self.val |= u64::from(u32::from_le_bytes(*bytes)) << (LBITS - WBITS);
                    self.rest = rest;
                }
                _ => *self = self.shift_bytes_near_end(),
            }
        }
    }

    /// [`Self::shift_bytes`] out of line, by value so that the reader can stay
    /// in registers around the call.
    #[cold]
    #[inline(never)]
    fn shift_bytes_near_end(mut self) -> Self {
        self.shift_bytes();
        self
    }

    /// Reloads the bytes used up: `ShiftBytes`.
    #[inline]
    fn shift_bytes(&mut self) {
        // Leaves 1 to 8 bits used, which is what `Lookahead` can start from.
        let used = self.bit_pos.saturating_sub(1) >> 3;
        if used < 8
            && let Some(next) = self.rest.first_chunk::<8>()
        {
            let next = u64::from_le_bytes(*next);
            // In two steps, for a shift by 64 when nothing is used up.
            self.val = (self.val >> (8 * used)) | ((next << (LBITS - 1 - 8 * used)) << 1);
            self.rest = &self.rest[used as usize..];
            self.bit_pos -= 8 * used;
            return;
        }
        self.shift_last_bytes();
    }

    /// [`Self::shift_bytes`] byte by byte.
    #[inline(never)]
    fn shift_last_bytes(&mut self) {
        while self.bit_pos >= 8
            && let Some((&byte, rest)) = self.rest.split_first()
        {
            self.val = (self.val >> 8) | (u64::from(byte) << (LBITS - 8));
            self.rest = rest;
            self.bit_pos -= 8;
        }
        if self.is_end_of_stream() {
            self.set_end_of_stream();
        }
    }

    fn set_end_of_stream(&mut self) {
        self.eos = true;
        self.bit_pos = 0;
    }

    /// Reads up to 24 bits: `VP8LReadBits`. Gives 0 once past the end.
    #[inline]
    pub(super) fn read_bits(&mut self, n_bits: u32) -> u32 {
        debug_assert!(n_bits <= MAX_NUM_BIT_READ);
        if self.eos {
            self.set_end_of_stream();
            return 0;
        }
        let val = self.prefetch_bits() & ((1 << n_bits) - 1);
        self.bit_pos += n_bits;
        self.shift_bytes();
        val
    }

    /// Reads one bit as a flag.
    #[inline]
    pub(super) fn read_flag(&mut self) -> bool {
        self.read_bits(1) != 0
    }
}

/// The part of a chunk's data that is there, without a start that is not needed
/// any more.
#[derive(Clone, Copy)]
pub(crate) struct ChunkData<'a> {
    pub(crate) bytes: &'a [u8],
    /// Where `bytes` starts in the chunk.
    pub(crate) base: usize,
}

impl<'a> ChunkData<'a> {
    /// All of a chunk.
    pub(crate) const fn whole(bytes: &'a [u8]) -> Self {
        Self { bytes, base: 0 }
    }

    /// Where `bytes` ends in the chunk.
    pub(crate) const fn end(&self) -> usize {
        self.base + self.bytes.len()
    }

    /// What is there between two places in the chunk.
    pub(crate) fn range(&self, start: usize, end: usize) -> &'a [u8] {
        let end = end.saturating_sub(self.base).min(self.bytes.len());
        let start = start.saturating_sub(self.base).min(end);
        &self.bytes[start..end]
    }
}

/// Where a [`BitReader`] is in a chunk, to go on when there is more of it.
#[derive(Clone, Copy, Debug)]
pub(super) struct BitPosition {
    /// The bits that were read.
    bits: u64,
    /// Whether it has read past the end.
    is_past_end: bool,
}

impl BitPosition {
    /// The position of a reader that was made for `data`.
    pub(super) fn of(br: &BitReader<'_>, data: &ChunkData<'_>) -> Self {
        let num_taken = data.end() - br.rest.len();
        // The bits in `val` are the last ones taken, up to the highest, unless
        // the whole chunk has fewer.
        let before = 8 * num_taken.saturating_sub(8) as u64;
        Self {
            bits: before + u64::from(br.bit_pos),
            is_past_end: br.is_end_of_stream(),
        }
    }

    /// The first byte that is still needed.
    ///
    /// It leaves 1 to 8 bits used, so that a [`Lookahead`] can start there.
    pub(super) const fn first_byte(&self) -> usize {
        (self.bits.saturating_sub(1) / 8) as usize
    }

    /// A reader of the same data, or of more of it, that goes on from here. It
    /// notices the end where one would that had read everything.
    pub(super) fn reader<'a>(&self, data: &ChunkData<'a>) -> BitReader<'a> {
        let is_short = data.end() < 8;
        let start = if is_short { 0 } else { self.first_byte() };
        let rest = data.range(start, usize::MAX);
        let missing = if is_short {
            0
        } else {
            8 * (8 - rest.len().min(8)) as u32
        };
        let mut br = BitReader::new(rest);
        br.val = br.val.checked_shl(missing).unwrap_or(0);
        br.bit_pos = (self.bits - 8 * start as u64) as u32 + missing;
        br.eos = self.is_past_end;
        br
    }
}

/// Bytes a [`Lookahead`] needs to have left for its next refills.
const LOOKAHEAD_BYTES: usize = 24;

/// A [`BitReader`] away from the end of the data, for loops that read many
/// symbols.
///
/// It is filled without a branch, and what was read is shifted out, so that a
/// symbol's bits are there one shift after its table entry.
///
/// A refill takes at most 7 bytes. So after [`Self::can_refill`] two of them
/// find the 8 bytes they load, and leave the 8 that [`Self::finish`] needs,
/// however the data ends. Reading more bits than are available gives wrong
/// values, but touches no memory.
pub(super) struct Lookahead<'a> {
    /// Bits not yet read, from the lowest on. Those from `num_bits` on are
    /// either zero or already those of `rest`.
    val: u64,
    /// At most 63.
    num_bits: u32,
    rest: &'a [u8],
}

impl<'a> Lookahead<'a> {
    /// Takes over from `br`, with 56 bits or more. Nothing near the end of the
    /// data, or if no bit of `br.val` was used, which is rare after a read.
    #[inline(always)]
    pub(super) fn new(br: &BitReader<'a>) -> Option<Self> {
        if br.rest.len() < LOOKAHEAD_BYTES || br.bit_pos >= LBITS || br.bit_pos == 0 {
            return None;
        }
        let mut lookahead = Self {
            val: br.val >> br.bit_pos,
            num_bits: LBITS - br.bit_pos,
            rest: br.rest,
        };
        lookahead.refill();
        Some(lookahead)
    }

    /// Hands back to `br`, which may then need its window filled, as after
    /// [`BitReader::skip_bits`].
    ///
    /// At least 8 bytes are left to be moved into `br.val`, so that nothing
    /// that was in it before can be seen past the end of the data.
    #[inline(always)]
    pub(super) fn finish(self, br: &mut BitReader<'a>) {
        br.bit_pos = LBITS - self.num_bits;
        br.val = self.val << (br.bit_pos & (LBITS - 1));
        br.rest = self.rest;
    }

    /// Whether [`Self::refill`] can be called twice.
    #[inline(always)]
    pub(super) fn can_refill(&self) -> bool {
        self.rest.len() >= LOOKAHEAD_BYTES
    }

    /// Makes at least 56 bits available. Bits seen before stay the same.
    #[inline(always)]
    pub(super) fn refill(&mut self) {
        if let Some(next) = self.rest.first_chunk::<8>() {
            self.val |= u64::from_le_bytes(*next) << (self.num_bits & (LBITS - 1));
            let used = ((self.num_bits ^ (LBITS - 1)) & (LBITS - 1)) >> 3;
            self.rest = &self.rest[used as usize..];
            self.num_bits |= LBITS - 8;
        }
    }

    /// The next bits.
    #[inline(always)]
    pub(super) fn bits(&self) -> u64 {
        self.val
    }

    /// Reads at most as many bits as are available, up to 24.
    #[inline(always)]
    pub(super) fn read_bits(&mut self, n_bits: u32) -> u32 {
        debug_assert!(n_bits <= MAX_NUM_BIT_READ);
        let val = self.val as u32 & ((1 << (n_bits & 31)) - 1);
        self.skip_bits(n_bits);
        val
    }

    /// Steps over at most as many bits as are available, fewer than 64.
    #[inline(always)]
    pub(super) fn skip_bits(&mut self, n_bits: u32) {
        self.val >>= n_bits & (LBITS - 1);
        self.num_bits = self.num_bits.wrapping_sub(n_bits);
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::lossless_dec as oracle;

    use super::*;

    #[test]
    fn reads_bits_least_significant_first() {
        // 10011100 01000001 11100001
        let mut br = BitReader::new(&[0x9c, 0x41, 0xe1]);
        assert_eq!(br.read_bits(3), 0b100);
        assert_eq!(br.read_bits(2), 0b11);
        assert_eq!(br.read_bits(6), 0b001100);
        assert_eq!(br.read_bits(10), 0b0000101000);
        assert_eq!(br.read_bits(3), 0b111);
        assert!(!br.is_end_of_stream());
    }

    #[test]
    fn a_reader_goes_on_as_if_it_never_stopped() {
        let data: Vec<u8> = (0..40u32).map(|i| (i * 151 + 17) as u8).collect();
        for len in 0..data.len() {
            for first in 1..=MAX_NUM_BIT_READ {
                let sizes = (0..40).map(|i| (first + i * 7) % 25);
                let mut br = BitReader::new(&data[..len]);
                let mut chunk = ChunkData::whole(&data[..len]);
                let mut position = BitPosition::of(&br, &chunk);
                for n in sizes {
                    let mut resumed = position.reader(&chunk);
                    let (expected, actual) = (br.read_bits(n), resumed.read_bits(n));
                    let is_past_end = br.is_end_of_stream();
                    assert_eq!(resumed.is_end_of_stream(), is_past_end, "{len} bytes");
                    if is_past_end {
                        // What was read is not used.
                        break;
                    }
                    assert_eq!(actual, expected, "{len} bytes, {position:?}");
                    position = BitPosition::of(&resumed, &chunk);
                    if len >= 8 {
                        // What was read is not needed.
                        let start = position.first_byte().min(len);
                        chunk = ChunkData {
                            bytes: &data[start..len],
                            base: start,
                        };
                    }
                }
            }
        }
    }

    #[test]
    fn reads_like_libwebp_up_to_and_past_the_end() {
        let data: Vec<u8> = (0..40u32).map(|i| (i * 151 + 17) as u8).collect();
        for len in 0..data.len() {
            for first in 0..=MAX_NUM_BIT_READ {
                let sizes: Vec<u32> = (0..40).map(|i| (first + i * 7) % 25).collect();
                let mut br = BitReader::new(&data[..len]);
                let actual: Vec<(u32, bool)> = sizes
                    .iter()
                    .map(|&n| (br.read_bits(n), br.is_end_of_stream()))
                    .collect();
                assert_eq!(actual, oracle::read_bits(&data[..len], &sizes), "{len}");
            }
        }
    }

    #[test]
    fn filling_the_window_loses_no_bits() {
        let data: Vec<u8> = (0..60u32).map(|i| (i * 73 + 5) as u8).collect();
        for step in 1..=15 {
            let mut filled = BitReader::new(&data);
            let mut read = BitReader::new(&data);
            for _ in 0..(8 * data.len() as u32) / step {
                filled.fill_bit_window();
                let bits = filled.prefetch_bits() & ((1 << step) - 1);
                filled.skip_bits(step);
                assert_eq!(bits, read.read_bits(step));
                assert!(!filled.is_end_of_stream());
            }
        }
    }

    #[test]
    fn a_lookahead_reads_the_same_bits() {
        let data: Vec<u8> = (0..90u32).map(|i| (i * i * 37 + 11) as u8).collect();
        for step in 1..=28 {
            for skipped in 1..64 {
                let mut expected = BitReader::new(&data);
                let mut br = BitReader::new(&data);
                for n in [skipped / 3, skipped / 3, skipped - 2 * (skipped / 3)] {
                    expected.read_bits(n);
                }
                br.skip_bits(skipped);
                let mut ahead = Lookahead::new(&br).unwrap();
                while ahead.can_refill() {
                    ahead.refill();
                    for _ in 0..2 {
                        let bits = ahead.bits() as u32 & ((1 << step) - 1);
                        ahead.skip_bits(step);
                        let low = expected.read_bits(step.min(14));
                        let high = expected.read_bits(step - step.min(14));
                        assert_eq!(bits, low | (high << step.min(14)));
                    }
                }
                ahead.finish(&mut br);
                assert!(Lookahead::new(&br).is_none());
                br.fill_bit_window();
                for _ in 0..30 {
                    assert_eq!(br.read_bits(9), expected.read_bits(9));
                    assert_eq!(br.is_end_of_stream(), expected.is_end_of_stream());
                }
            }
        }
    }
}
