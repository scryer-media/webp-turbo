// Ported from libwebp 1.6.0 (4fa2191): src/utils/bit_reader_utils.c,
// src/utils/bit_reader_inl_utils.h
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; bytes come from a slice that is
// shortened as they are read; only the variant with 56 bits at a time is here;
// the range is held shifted to the top of its integer, and what follows it is
// worked out from it by one multiply-add for either bit.

//! The boolean decoder (Section 7 of RFC 6386).

use std::hint::select_unpredictable;

/// Bits read at a time.
const BITS: i32 = 56;

/// Reads bits coded with probabilities.
///
/// Past the end of the data it returns arbitrary bits and sets [`eof`], which
/// callers look at once in a while instead of after every bit.
///
/// [`eof`]: BitReader::eof
#[derive(Clone, Copy)]
pub(super) struct BitReader<'a> {
    /// Current value.
    value: u64,
    /// Current range, in [128, 255], in the high eight bits.
    range: u32,
    /// Number of valid bits left.
    bits: i32,
    /// True if input is exhausted.
    eof: bool,
    /// What is left to read.
    buf: &'a [u8],
}

/// The place of [`BitReader::range`] in its integer.
const RANGE_SHIFT: u32 = 24;

impl<'a> BitReader<'a> {
    pub(super) fn new(buf: &'a [u8]) -> Self {
        let mut br = BitReader {
            value: 0,
            range: 255 << RANGE_SHIFT,
            bits: -8, // to load the very first 8bits
            eof: false,
            buf,
        };
        br.load_new_bytes();
        br
    }

    /// Whether more bits were asked for than there are.
    pub(super) const fn eof(&self) -> bool {
        self.eof
    }

    /// Makes sure `value` has at least `BITS` bits worth of data.
    #[inline(always)]
    fn load_new_bytes(&mut self) {
        // Read 'BITS' bits at a time if possible.
        if let Some(bytes) = self.buf.first_chunk::<8>() {
            let bits = u64::from_be_bytes(*bytes) >> (64 - BITS);
            self.buf = &self.buf[(BITS >> 3) as usize..];
            self.value = bits | (self.value << BITS);
            self.bits += BITS;
        } else {
            *self = self.load_final_bytes(); // no need to be inlined
        }
    }

    /// Special case for the tail byte-reading. By value, so that the reader can
    /// stay in registers around the call.
    #[cold]
    #[inline(never)]
    fn load_final_bytes(mut self) -> Self {
        // Only read 8bits at a time
        if let Some((&byte, rest)) = self.buf.split_first() {
            self.bits += 8;
            self.value = u64::from(byte) | (self.value << 8);
            self.buf = rest;
        } else if !self.eof {
            self.value <<= 8;
            self.bits += 8;
            self.eof = true;
        } else {
            self.bits = 0; // This is to avoid undefined behaviour with shifts.
        }
        self
    }

    /// What `get_bit` compares and keeps: the split between the two halves of
    /// the range, and the range that follows if the bit is zero, with 32 more
    /// bits below it.
    ///
    /// The split is `1 + (((range - 1) * prob) >> 8)`. That is the high part of
    /// `range * prob + (256 - prob)`, one multiply-add on the range.
    #[inline(always)]
    fn split(&self, prob: u8) -> (u32, u64) {
        // In eight bits: written as a difference of wider integers, the
        // compiler folds it into the factor of the multiplication, and the range
        // has further to go.
        let complement = u64::from(prob.wrapping_neg()) << RANGE_SHIFT;
        let below = u64::from(self.range) * u64::from(prob) + complement;
        ((below >> 32) as u32, below)
    }

    /// The range that follows if the bit is one, `range - split`, in the same
    /// form. Worked out from the range alone, so that the next bit does not wait
    /// for the split: `range - split` is the high part of
    /// `range * (256 - prob) + prob - 1`.
    #[inline(always)]
    fn above(&self, prob: u8) -> u64 {
        let rest = u64::from(prob.wrapping_sub(1)) << RANGE_SHIFT;
        u64::from(self.range) * u64::from(prob.wrapping_neg()) + rest
    }

    /// Makes the range the high part of `range`, which is in [1, 255], moved to
    /// the top.
    #[inline(always)]
    fn normalize(&mut self, range: u64) {
        // At least 24 as the high part is below 256, and at most 31.
        let zeros = range.leading_zeros();
        self.range = ((range >> 32) as u32) << (zeros & 31);
        self.bits = self.bits + RANGE_SHIFT as i32 - zeros as i32;
    }

    /// Read a bit with proba 'prob'. Speed-critical function!
    ///
    /// `prob` is not zero. A probability read from a file goes through
    /// [`BitReader::get_proba`].
    ///
    /// For a bit that decides what is read next: the reader's state follows from
    /// the branch the processor predicts.
    #[inline(always)]
    pub(super) fn get_bit(&mut self, prob: u8) -> bool {
        if self.bits < 0 {
            self.load_new_bytes();
        }
        // `bits` is in [0, BITS] here, so the shifts are in range.
        let pos = self.bits as u32;
        let (split, below) = self.split(prob);
        // A partition that starts with a byte of 255 has more in `value` than the
        // range allows. What is read then depends on the low 32 bits alone, as
        // in the original.
        if (self.value >> pos) as u32 >= split {
            self.value = self.value.wrapping_sub(u64::from(split) << pos);
            self.normalize(self.above(prob));
            true
        } else {
            self.normalize(below);
            false
        }
    }

    /// As `get_bit`, without a branch, giving 0 or 1. For a bit that only goes
    /// into a value: a wrong prediction would cost more than the wait.
    #[inline(always)]
    pub(super) fn get_bit_value(&mut self, prob: u8) -> u8 {
        if self.bits < 0 {
            self.load_new_bytes();
        }
        let pos = self.bits as u32;
        let (split, below) = self.split(prob);
        let bit = (self.value >> pos) as u32 >= split;
        let rest = self.value.wrapping_sub(u64::from(split) << pos);
        self.value = select_unpredictable(bit, rest, self.value);
        self.normalize(select_unpredictable(bit, self.above(prob), below));
        u8::from(bit)
    }

    /// Simplified version of `get_bit()` for prob=0x80, giving `v` or `-v`.
    /// Cannot be used for the very first bit: only after another one is the
    /// range below 255 and moves by one place here.
    #[inline(always)]
    pub(super) fn get_signed(&mut self, v: i32) -> i32 {
        if self.bits < 0 {
            self.load_new_bytes();
        }
        let pos = self.bits as u32;
        // Half of the range, rounded up if the bit is zero and down if not, and
        // moved by one place: the range rounded to an even number.
        const ONE: u32 = 1 << RANGE_SHIFT;
        let range_up = self.range.wrapping_add(ONE) & !ONE;
        let split = range_up >> (RANGE_SHIFT + 1);
        // The sign counts, not the borrow: see `get_bit`.
        let bit = ((self.value >> pos) as u32).wrapping_sub(split) as i32 >= 0;
        let above = self.value.wrapping_sub(u64::from(split) << pos);
        self.value = select_unpredictable(bit, above, self.value);
        self.range = select_unpredictable(bit, self.range & !ONE, range_up);
        self.bits -= 1;
        select_unpredictable(bit, -v, v)
    }

    /// A bit as likely to be set as not.
    pub(super) fn get(&mut self) -> bool {
        self.get_bit(0x80)
    }

    /// A probability. Zero gives the same split as one for every range, and is
    /// read as one.
    pub(super) fn get_proba(&mut self) -> u8 {
        (self.get_value(8) as u8).max(1)
    }

    /// An unsigned value of `bits` bits, at most 31.
    pub(super) fn get_value(&mut self, bits: u32) -> i32 {
        (0..bits).fold(0, |v, _| (v << 1) | i32::from(self.get()))
    }

    /// A value of `bits` bits and a sign.
    pub(super) fn get_signed_value(&mut self, bits: u32) -> i32 {
        let value = self.get_value(bits);
        if self.get() { -value } else { value }
    }

    /// A signed value after a flag that says whether it is there, or zero.
    pub(super) fn get_optional_signed_value(&mut self, bits: u32) -> i32 {
        if self.get() {
            self.get_signed_value(bits)
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossy::arithmetic_decoder::ArithmeticDecoder;

    /// Data and probabilities with a fixed seed.
    fn numbers(seed: u32, len: usize) -> Vec<u8> {
        let mut x = seed;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 11) as u8
            })
            .collect()
    }

    #[test]
    fn reads_the_bits_of_the_other_decoder() {
        for len in [1, 3, 7, 8, 9, 16, 61] {
            let data = numbers(0x1234_5678 + len as u32, len);
            let probs = numbers(77, 8 * len);
            let mut chunks = vec![[0; 4]; len.div_ceil(4)];
            chunks.as_flattened_mut()[..len].copy_from_slice(&data);
            let mut other = ArithmeticDecoder::new();
            other.init(chunks, len).unwrap();
            let mut res = other.start_accumulated_result();

            let mut br = BitReader::new(&data);
            for (n, &prob) in probs.iter().enumerate() {
                let bit = if n % 3 == 0 {
                    br.get_bit_value(prob.max(1)) == 1
                } else {
                    br.get_bit(prob.max(1))
                };
                if br.eof() {
                    break;
                }
                let expected = other.read_bool(prob.max(1)).or_accumulate(&mut res);
                assert_eq!(bit, expected, "bit {n} of {len} bytes");
                let negative = br.get_signed(5) < 0;
                if br.eof() {
                    break;
                }
                let expected = other.read_flag().or_accumulate(&mut res);
                assert_eq!(negative, expected, "sign {n} of {len} bytes");
            }
            assert!(other.check(res, ()).is_ok());
        }
    }

    #[test]
    fn the_range_follows_the_definition() {
        for range in 128..=255_u32 {
            for prob in 1..=255_u8 {
                let br = BitReader {
                    value: 0,
                    range: range << RANGE_SHIFT,
                    bits: 0,
                    eof: false,
                    buf: &[],
                };
                let expected = 1 + (((range - 1) * u32::from(prob)) >> 8);
                let (split, below) = br.split(prob);
                assert_eq!(split, expected);
                if prob == 1 {
                    // What a probability of zero gives by the definition.
                    assert_eq!(split, 1);
                }
                for (kept, wide) in [(split, below), (range - split, br.above(prob))] {
                    let mut next = br;
                    next.normalize(wide);
                    let shift = kept.leading_zeros() - 24;
                    assert_eq!(next.range, kept << (shift + RANGE_SHIFT));
                    assert_eq!(next.bits, -(shift as i32));
                }
            }
        }
    }

    #[test]
    fn the_end_of_the_data_is_noticed() {
        let mut br = BitReader::new(&[]);
        assert!(br.eof());
        // Reading on is harmless.
        for prob in 1..=255 {
            br.get_bit(prob);
            br.get_signed(3);
        }
        let mut br = BitReader::new(&[0x5a; 20]);
        assert!(!br.eof());
        br.get_value(31);
        assert!(!br.eof());
        for _ in 0..200 {
            br.get();
        }
        assert!(br.eof());
    }
}
