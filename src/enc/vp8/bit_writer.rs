// Ported from libwebp 1.6.0 (4fa2191): src/utils/bit_writer_utils.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the buffer is a Vec, so there is no
// error state for a failed allocation.

//! The boolean encoder of VP8.

/// Writes bits with given probabilities.
#[derive(Clone, Debug)]
pub(crate) struct BitWriter {
    range: i32, // range-1
    value: i32,
    run: usize,   // number of outstanding bits
    nb_bits: i32, // number of pending bits
    buf: Vec<u8>,
}

// renorm_sizes[i] = 8 - log2(i)
#[rustfmt::skip]
const NORM: [u8; 128] = [
       7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0,
];

// range = ((range + 1) << NORM[range]) - 1
#[rustfmt::skip]
const NEW_RANGE: [u8; 128] = [
    127, 127, 191, 127, 159, 191, 223, 127, 143, 159, 175, 191, 207, 223, 239,
    127, 135, 143, 151, 159, 167, 175, 183, 191, 199, 207, 215, 223, 231, 239,
    247, 127, 131, 135, 139, 143, 147, 151, 155, 159, 163, 167, 171, 175, 179,
    183, 187, 191, 195, 199, 203, 207, 211, 215, 219, 223, 227, 231, 235, 239,
    243, 247, 251, 127, 129, 131, 133, 135, 137, 139, 141, 143, 145, 147, 149,
    151, 153, 155, 157, 159, 161, 163, 165, 167, 169, 171, 173, 175, 177, 179,
    181, 183, 185, 187, 189, 191, 193, 195, 197, 199, 201, 203, 205, 207, 209,
    211, 213, 215, 217, 219, 221, 223, 225, 227, 229, 231, 233, 235, 237, 239,
    241, 243, 245, 247, 249, 251, 253, 127,
];

impl BitWriter {
    pub(crate) fn new(expected_size: usize) -> Self {
        BitWriter {
            range: 255 - 1,
            value: 0,
            run: 0,
            nb_bits: -8,
            buf: Vec::with_capacity(expected_size),
        }
    }

    fn flush(&mut self) {
        let s = 8 + self.nb_bits;
        let bits = self.value >> s;
        debug_assert!(self.nb_bits >= 0);
        self.value -= bits << s;
        self.nb_bits -= 8;
        if bits & 0xff != 0xff {
            let carry = bits & 0x100 != 0;
            if carry {
                // overflow -> propagate carry over pending 0xff's
                if let Some(last) = self.buf.last_mut() {
                    *last = last.wrapping_add(1);
                }
            }
            if self.run > 0 {
                let value = if carry { 0x00 } else { 0xff };
                self.buf.resize(self.buf.len() + self.run, value);
                self.run = 0;
            }
            self.buf.push(bits as u8);
        } else {
            self.run += 1; // delay writing of bytes 0xff, pending eventual carry.
        }
    }

    /// Writes `bit`, whose probability of being zero is `prob / 256`.
    #[inline]
    pub(crate) fn put_bit(&mut self, bit: bool, prob: u8) -> bool {
        let split = (self.range * i32::from(prob)) >> 8;
        if bit {
            self.value += split + 1;
            self.range -= split + 1;
        } else {
            self.range = split;
        }
        if self.range < 127 {
            // emit 'shift' bits out and renormalize
            let range = (self.range & 127) as usize;
            let shift = i32::from(NORM[range]);
            self.range = i32::from(NEW_RANGE[range]);
            self.value <<= shift;
            self.nb_bits += shift;
            if self.nb_bits > 0 {
                self.flush();
            }
        }
        bit
    }

    /// Writes `bit` with even odds.
    #[inline]
    pub(crate) fn put_bit_uniform(&mut self, bit: bool) -> bool {
        let split = self.range >> 1;
        if bit {
            self.value += split + 1;
            self.range -= split + 1;
        } else {
            self.range = split;
        }
        if self.range < 127 {
            self.range = i32::from(NEW_RANGE[(self.range & 127) as usize]);
            self.value <<= 1;
            self.nb_bits += 1;
            if self.nb_bits > 0 {
                self.flush();
            }
        }
        bit
    }

    /// Writes the low `nb_bits` bits of `value`, the highest first.
    pub(crate) fn put_bits(&mut self, value: u32, nb_bits: u32) {
        debug_assert!(nb_bits > 0 && nb_bits < 32);
        for n in (0..nb_bits).rev() {
            self.put_bit_uniform(value & (1 << n) != 0);
        }
    }

    /// Writes whether `value` is not zero, then its magnitude and sign.
    pub(crate) fn put_signed_bits(&mut self, value: i32, nb_bits: u32) {
        if !self.put_bit_uniform(value != 0) {
            return;
        }
        let sign = u32::from(value < 0);
        self.put_bits((value.unsigned_abs() << 1) | sign, nb_bits + 1);
    }

    /// Flushes the pending bits. Nothing but [`BitWriter::append`] may follow.
    pub(crate) fn finish(&mut self) {
        self.put_bits(0, (9 - self.nb_bits) as u32);
        self.nb_bits = 0; // pad with zeroes
        self.flush();
    }

    /// Appends bytes after [`BitWriter::finish`].
    pub(crate) fn append(&mut self, data: &[u8]) {
        debug_assert!(self.nb_bits == -8); // flush() must have been called
        self.buf.extend_from_slice(data);
    }

    /// Approximate write position, in bits.
    pub(crate) fn pos(&self) -> u64 {
        let nb_bits = (8 + self.nb_bits) as u64; // nb_bits is <= 0, note
        (self.buf.len() + self.run) as u64 * 8 + nb_bits
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    pub(crate) fn len(&self) -> usize {
        self.buf.len()
    }
}
