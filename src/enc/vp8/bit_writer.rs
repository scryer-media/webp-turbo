// Ported from libwebp 1.6.0 (4fa2191): src/utils/bit_writer_utils.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the buffer is a Vec, so there is no
// error state for a failed allocation; the bits gather in a 64-bit word and are
// written several bytes at a time, with a carry that goes back through the buffer;
// many bits in a row are written with the state in local values; the range is kept
// in the highest byte of a word, and that of the bit's value comes from a single
// multiplication without a branch on the bit.

//! The boolean encoder of VP8.

/// Bytes are written this many at a time.
const FLUSH_BYTES: u32 = 6;

/// The arithmetic of the coder.
#[derive(Clone, Copy, Debug)]
struct State {
    /// In [128..255], in the highest byte: a part of it then only needs a shift by
    /// its leading zeros.
    range: u32,
    /// The low `pending + 8` bits are to be written, and there may be a carry
    /// above them.
    value: u64,
    pending: u32,
}

/// Writes bits with given probabilities.
#[derive(Clone, Debug)]
pub(crate) struct BitWriter {
    state: State,
    buf: Vec<u8>,
}

/// A `BitWriter` while many bits are written: its state is a local value, which
/// can stay in registers.
pub(crate) struct Run<'a> {
    state: State,
    buf: &'a mut Vec<u8>,
}

impl Run<'_> {
    /// Moves the highest `N` bytes of `value` to the buffer.
    #[inline(always)]
    fn flush<const N: u32>(&mut self) {
        let state = &mut self.state;
        (state.value, state.pending) = flush::<N>(self.buf, state.value, state.pending);
    }

    /// Writes `bit`, whose probability of being zero is `prob / 256`.
    #[inline(always)]
    pub(crate) fn put_bit(&mut self, bit: bool, prob: u8) -> bool {
        // The part of the range that is for a zero is
        //     ((range - 1) * prob + 256) >> 8
        // and what remains is for a one. Both are `range * odds + rounding`, which
        // is quicker, for each bit has to wait for the range of the one before.
        let one = u32::from(bit);
        let mask = one.wrapping_neg();
        // 256 - prob for a one
        let odds = (u32::from(prob) ^ (mask & 255)) + one;
        let rounding = 256 - one.wrapping_add(odds) as i32; // -1 for a one and `prob` 0
        let scaled = u64::from(self.state.range) * u64::from(odds);
        let scaled = scaled.wrapping_add_signed(i64::from(rounding) << 24);
        let range = (scaled >> 32) as u32;
        let low = ((self.state.range >> 24) - range) & mask;
        let zeros = range.leading_zeros();
        // at most 7 bits
        self.shift(low, range << zeros, zeros - 24);
        bit
    }

    /// The same for a bit that the caller branches on, with code of its own for
    /// either value.
    #[inline(always)]
    pub(crate) fn put_branch(&mut self, bit: bool, prob: u8) -> bool {
        if bit {
            self.put_bit(true, prob)
        } else {
            self.put_bit(false, prob)
        }
    }

    /// Goes on with this `range`, which is `shift` bits longer, above `low`.
    #[inline(always)]
    fn shift(&mut self, low: u32, range: u32, shift: u32) {
        let state = &mut self.state;
        state.range = range;
        state.value = (state.value + u64::from(low)) << shift;
        state.pending += shift;
        // Between 1 and 8 bits must remain for `finish`, as in libwebp.
        if state.pending > 8 * FLUSH_BYTES {
            self.flush::<FLUSH_BYTES>();
        }
    }

    /// Writes `bit` with even odds.
    #[inline(always)]
    pub(crate) fn put_bit_uniform(&mut self, bit: bool) -> bool {
        // The same as `put_bit` for 128: half of the range needs a shift by one,
        // except for the larger half of the largest range.
        let one = u32::from(bit);
        let range = self.state.range;
        let low = ((range >> 24) + 1) >> 1 & one.wrapping_neg();
        let twice = (u64::from(range) + (u64::from(one ^ 1) << 24)) & !(1 << 24);
        let whole = (twice >> 32) as u32;
        self.shift(low, (twice >> whole) as u32, 1 - whole);
        bit
    }
}

/// Moves the highest `N` bytes of a `value` with this many `pending` bits to the
/// buffer. Returns what is left of both. It is not inlined, for this happens once
/// in many bits, which are in registers.
#[inline(never)]
fn flush<const N: u32>(buf: &mut Vec<u8>, value: u64, pending: u32) -> (u64, u32) {
    debug_assert!(pending >= 8 * N);
    let pending = pending - 8 * N;
    let s = pending + 8;
    let bits = value >> s;
    if bits >> (8 * N) != 0 {
        carry(buf);
    }
    let bytes = (bits << (64 - 8 * N)).to_be_bytes();
    buf.extend_from_slice(&bytes[..N as usize]);
    (value & ((1 << s) - 1), pending)
}

/// Adds one to the number that the bytes are.
#[cold]
fn carry(buf: &mut [u8]) {
    for byte in buf.iter_mut().rev() {
        *byte = byte.wrapping_add(1);
        if *byte != 0 {
            break;
        }
    }
}

impl BitWriter {
    pub(crate) fn new(expected_size: usize) -> Self {
        BitWriter {
            state: State {
                range: 255 << 24,
                value: 0,
                pending: 0,
            },
            buf: Vec::with_capacity(expected_size),
        }
    }

    /// Has the bytes written into the memory of `buf` if that is larger. Must come
    /// before the first bit.
    pub(crate) fn write_into(&mut self, mut buf: Vec<u8>) {
        debug_assert!(self.buf.is_empty());
        if self.buf.is_empty() && buf.capacity() > self.buf.capacity() {
            buf.clear();
            self.buf = buf;
        }
    }

    /// Writes the bits that `write` writes.
    #[inline(always)]
    pub(crate) fn run<R>(&mut self, write: impl FnOnce(&mut Run) -> R) -> R {
        let mut run = Run {
            state: self.state,
            buf: &mut self.buf,
        };
        let result = write(&mut run);
        self.state = run.state;
        result
    }

    /// Writes `bit`, whose probability of being zero is `prob / 256`.
    #[inline(always)]
    pub(crate) fn put_bit(&mut self, bit: bool, prob: u8) -> bool {
        self.run(|run| run.put_bit(bit, prob))
    }

    /// Writes `bit` with even odds.
    #[inline(always)]
    pub(crate) fn put_bit_uniform(&mut self, bit: bool) -> bool {
        self.run(|run| run.put_bit_uniform(bit))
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

    /// Flushes the pending bits. Nothing may follow.
    pub(crate) fn finish(&mut self) {
        // libwebp writes a byte as soon as more than 8 bits are pending.
        let write_all = |bw: &mut Self| {
            while bw.state.pending > 8 {
                bw.run(|run| run.flush::<1>());
            }
        };
        write_all(self);
        self.put_bits(0, 17 - self.state.pending);
        write_all(self);
        self.state.pending = 8; // pad with zeroes
        self.run(|run| run.flush::<1>());
        // It also delays bytes of 0xff until it knows whether a carry follows,
        // so that it never writes the last ones.
        while self.buf.last() == Some(&0xff) {
            self.buf.pop();
        }
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    pub(crate) fn len(&self) -> usize {
        self.buf.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads one bit: RFC 6386, section 7.3.
    fn read(input: &mut impl Iterator<Item = u8>, state: &mut (u32, u32, u32), prob: u8) -> bool {
        let (range, value, count) = state;
        let split = 1 + (((*range - 1) * u32::from(prob)) >> 8);
        let bit = *value >= split << 8;
        if bit {
            *range -= split;
            *value -= split << 8;
        } else {
            *range = split;
        }
        while *range < 128 {
            *value <<= 1;
            *range <<= 1;
            *count += 1;
            if *count == 8 {
                *count = 0;
                *value |= u32::from(input.next().unwrap_or(0));
            }
        }
        bit
    }

    #[test]
    fn bits_can_be_read_back() {
        let mut seed = 1u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for len in (0..200).chain([5000, 20000]) {
            // Unlikely bits make long shifts, and likely ones runs of 0xff.
            let sticky = len % 3 == 0;
            let bits: Vec<_> = (0..len)
                .map(|_| {
                    let prob = random() as u8;
                    let bit = if sticky {
                        prob < 250
                    } else {
                        random() & 1 != 0
                    };
                    (bit, if prob.is_multiple_of(16) { 128 } else { prob })
                })
                .collect();
            let mut bw = BitWriter::new(0);
            bw.run(|bw| {
                for (n, &(bit, prob)) in bits.iter().enumerate() {
                    let written = match n % 4 {
                        _ if prob == 128 => bw.put_bit_uniform(bit),
                        0 => bw.put_bit(bit, prob),
                        _ => bw.put_branch(bit, prob),
                    };
                    assert_eq!(written, bit);
                }
            });
            bw.finish();
            let mut input = bw.as_bytes().iter().copied();
            let mut next = || u32::from(input.next().unwrap_or(0));
            let first = next() << 8 | next();
            let mut state = (255, first, 0);
            for (n, &(bit, prob)) in bits.iter().enumerate() {
                assert_eq!(read(&mut input, &mut state, prob), bit, "bit {n} of {len}");
            }
        }
    }
}
