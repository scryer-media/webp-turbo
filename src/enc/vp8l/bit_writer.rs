// Ported from libwebp 1.6.0 (4fa2191): src/utils/bit_writer_utils.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the output is a
// `Vec`, filled 32 bits at a time on every target.

//! Writes the bits of a lossless image, the lowest first.

/// The bits written so far. An allocation that fails sets [`Self::error`]
/// and drops the output.
#[derive(Clone, Debug, Default)]
pub(super) struct BitWriter {
    buf: Vec<u8>,
    /// Bits not yet in `buf`.
    bits: u64,
    /// The number of bits in `bits`, below 32 between calls.
    used: u32,
    error: bool,
}

/// A position in the output of a [`BitWriter`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Mark {
    len: usize,
    bits: u64,
    used: u32,
}

impl BitWriter {
    pub(super) fn new() -> BitWriter {
        BitWriter::default()
    }

    /// Appends the low `n_bits` of `bits`. There are at most 32, and the bits
    /// above them are zero.
    #[inline]
    pub(super) fn put_bits(&mut self, bits: u32, n_bits: u32) {
        debug_assert!(n_bits <= 32);
        debug_assert!(n_bits == 32 || bits >> n_bits == 0);
        self.bits |= u64::from(bits) << self.used;
        self.used += n_bits;
        if self.used >= 32 {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.buf.try_reserve(4).is_err() {
            self.buf = Vec::new();
            self.error = true;
        }
        if !self.error {
            self.buf
                .extend_from_slice(&(self.bits as u32).to_le_bytes());
        }
        self.bits >>= 32;
        self.used -= 32;
    }

    /// The size of the output if it ended here, the last byte included.
    pub(super) fn num_bytes(&self) -> usize {
        self.buf.len() + self.used.div_ceil(8) as usize
    }

    /// The current position.
    pub(super) fn mark(&self) -> Mark {
        Mark {
            len: self.buf.len(),
            bits: self.bits,
            used: self.used,
        }
    }

    /// Goes back to a position of this writer or of the one it was cloned
    /// from.
    pub(super) fn reset(&mut self, mark: Mark) {
        self.buf.truncate(mark.len);
        self.bits = mark.bits;
        self.used = mark.used;
    }

    /// Whether an allocation has failed.
    pub(super) fn error(&self) -> bool {
        self.error
    }

    /// The output, its last byte completed with zeros.
    pub(super) fn finish(mut self) -> Vec<u8> {
        let tail = self.bits.to_le_bytes();
        let tail = &tail[..self.used.div_ceil(8) as usize];
        self.buf.extend_from_slice(tail);
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_are_packed_lowest_first() {
        let mut bw = BitWriter::new();
        bw.put_bits(1, 1);
        bw.put_bits(0b10, 2);
        bw.put_bits(0xFFFF_FFFF, 32);
        let mark = bw.mark();
        bw.put_bits(0x1234, 16);
        assert_eq!(bw.num_bytes(), 7);
        bw.reset(mark);
        bw.put_bits(0, 0);
        assert_eq!(bw.num_bytes(), 5);
        assert_eq!(bw.finish(), [0xFD, 0xFF, 0xFF, 0xFF, 0x07]);
    }
}
