// Ported from libwebp 1.6.0 (4fa2191): src/utils/random_utils.c,
// src/utils/random_utils.h
//
// Copyright 2013 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the table is brought up to
// date as a whole, once all of it is used, and numbers can be had many at a time.

//! The pseudo-random numbers used for dithering.

/// Fixed-point precision of the amplitude.
const DITHER_FIX: u32 = 8;
const TABLE_SIZE: usize = 55;
/// What is subtracted from an entry is this far ahead of it, going round.
const LAG: usize = 31;

/// 31-bit values.
#[rustfmt::skip]
const RANDOM_TABLE: [u32; TABLE_SIZE] = [
    0x0de15230, 0x03b31886, 0x775faccb, 0x1c88626a, 0x68385c55, 0x14b3b828,
    0x4a85fef8, 0x49ddb84b, 0x64fcf397, 0x5c550289, 0x4a290000, 0x0d7ec1da,
    0x5940b7ab, 0x5492577d, 0x4e19ca72, 0x38d38c69, 0x0c01ee65, 0x32a1755f,
    0x5437f652, 0x5abb2c32, 0x0faa57b1, 0x73f533e7, 0x685feeda, 0x7563cce2,
    0x6e990e83, 0x4730a7ed, 0x4fc0d9c6, 0x496b153c, 0x4f1403fa, 0x541afb0c,
    0x73990b32, 0x26d7cb1c, 0x6fcc3706, 0x2cbb77d8, 0x75762f2a, 0x6425ccdd,
    0x24b35461, 0x0a7d8715, 0x220414a8, 0x141ebf67, 0x56b41583, 0x73e502e3,
    0x44cab16f, 0x28264d42, 0x73baaefb, 0x0a50ebed, 0x1d6ab6fb, 0x0d3ad40b,
    0x35db3b68, 0x2b081e83, 0x77ce6b95, 0x5181e5f0, 0x78853bbc, 0x009f9494,
    0x27e5ed3c
];

/// Knuth's difference-based random generator.
pub(super) struct Random {
    /// The next numbers, from `next` on, before they are given their range.
    table: [u32; TABLE_SIZE],
    next: usize,
    amplitude: i32,
}

impl Random {
    /// A generator with an amplitude in 0.0..=1.0.
    pub(super) fn new(dithering: f32) -> Random {
        Random {
            table: RANDOM_TABLE,
            // The first numbers are made from the table.
            next: TABLE_SIZE,
            amplitude: ((1 << DITHER_FIX) as f32 * dithering.clamp(0.0, 1.0)) as i32,
        }
    }

    /// Replaces each number of the table with its difference from another,
    /// modulo 2^31. The later ones use the new values of the earlier ones.
    fn refill(&mut self) {
        let subtract = |to: &mut [u32], from: &[u32]| {
            for (to, &from) in to.iter_mut().zip(from) {
                *to = to.wrapping_sub(from) & (u32::MAX >> 1);
            }
        };
        const FIRST: usize = TABLE_SIZE - LAG;
        let (first, rest) = self.table.split_at_mut(LAG);
        subtract(first, rest);
        let (first, rest) = self.table.split_at_mut(FIRST);
        subtract(&mut rest[..FIRST], first);
        let (first, rest) = self.table.split_at_mut(2 * FIRST);
        subtract(rest, &first[FIRST..]);
        self.next = 0;
    }

    /// Numbers of `num_bits` bits, centred on half of the range.
    #[inline]
    pub(super) fn fill(&mut self, num_bits: u32, mut dst: &mut [i32]) {
        debug_assert!(num_bits + DITHER_FIX <= 31);
        while !dst.is_empty() {
            if self.next == TABLE_SIZE {
                self.refill();
            }
            let numbers = &self.table[self.next..];
            let count = numbers.len().min(dst.len());
            let (now, later) = dst.split_at_mut(count);
            for (dst, &number) in now.iter_mut().zip(numbers) {
                // Sign-extend and centre on zero.
                let number = (number << 1) as i32 >> (32 - num_bits);
                // Restrict the range, then centre on a half again.
                *dst = ((number * self.amplitude) >> DITHER_FIX) + (1 << (num_bits - 1));
            }
            self.next += count;
            dst = later;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers as libwebp makes them, one by one.
    #[test]
    fn numbers_follow_the_recurrence() {
        let (mut table, mut index) = (RANDOM_TABLE, 0);
        let mut one = |num_bits: u32, amplitude: i32| {
            let diff = table[index].wrapping_sub(table[(index + LAG) % TABLE_SIZE]) & 0x7FFF_FFFF;
            table[index] = diff;
            index = (index + 1) % TABLE_SIZE;
            let diff = (diff << 1) as i32 >> (32 - num_bits);
            ((diff * amplitude) >> DITHER_FIX) + (1 << (num_bits - 1))
        };
        let mut random = Random::new(0.75);
        for len in 0..150 {
            let num_bits = 16 + 2 * (len as u32 % 2);
            let mut numbers = vec![0; len];
            random.fill(num_bits, &mut numbers);
            for number in numbers {
                assert_eq!(number, one(num_bits, 192));
            }
        }
    }
}
