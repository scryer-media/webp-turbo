// Ported from libwebp 1.6.0 (4fa2191): src/utils/color_cache_utils.h.
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the table always has the
// largest size, so that no access needs a bounds check; many colours are put
// in a small cache from the last one back, until all its keys have theirs.

//! The cache of recently used colours.

use crate::decoder::DecodingError;
use crate::decoder::memory::Budget;

/// Largest log2 of the cache's size.
pub(super) const MAX_CACHE_BITS: u32 = 11;

const HASH_MUL: u32 = 0x1e35_a7bd;
const MAX_SIZE: usize = 1 << MAX_CACHE_BITS;
/// Log2 of the largest size of a [`SmallCache`], which has a bit for each key.
const MAX_SMALL_BITS: u32 = 5;

/// Colours by hash.
#[derive(Clone, Debug)]
pub(super) struct ColorCache {
    colors: Box<[u32; MAX_SIZE]>,
    hash_bits: u32,
    /// The keys of all colours so far, for a [`SmallCache`].
    keys: u32,
    /// What all pixels have besides green, where only that is kept of them.
    pub(super) rest: u32,
}

impl ColorCache {
    /// A cache of `1 << hash_bits` colours, `hash_bits` in `1..=11`.
    pub(super) fn new(hash_bits: u32, memory: &mut Budget) -> Result<Self, DecodingError> {
        debug_assert!((1..=MAX_CACHE_BITS).contains(&hash_bits));
        memory.take::<u32>(MAX_SIZE)?;
        Ok(Self {
            colors: Box::new([0; MAX_SIZE]),
            hash_bits,
            keys: 0,
            rest: 0,
        })
    }

    /// The number of colours the cache holds.
    pub(super) fn size(&self) -> usize {
        1 << self.hash_bits
    }

    #[inline(always)]
    fn key(&self, argb: u32) -> usize {
        let hash_shift = 32 - self.hash_bits;
        (argb.wrapping_mul(HASH_MUL) >> (hash_shift & 31)) as usize & (MAX_SIZE - 1)
    }

    /// The same cache, if it is small.
    pub(super) fn as_small(&mut self) -> Option<SmallCache<'_>> {
        (self.hash_bits <= MAX_SMALL_BITS).then_some(SmallCache(self))
    }
}

/// A cache that is faster at inserting many colours. It keeps track of the keys
/// that were used, which takes some time for each literal.
pub(super) struct SmallCache<'a>(&'a mut ColorCache);

/// What the loop over the pixels does with the cache of an image, or without
/// one.
pub(super) trait Cache<P: Copy> {
    /// Whether there is a cache to keep up to date.
    const KEEPS_COLORS: bool;

    /// The colour for a key, which is below the cache's size.
    fn get(&self, key: usize) -> Option<P>;

    fn insert(&mut self, pixel: P);

    /// Has to be told about a pixel that is new, rather than a copy, and is to
    /// be inserted later.
    fn expect(&mut self, pixel: P);

    /// Inserts the pixels in order. Those that were read as literals have to be
    /// [expected](Self::expect).
    #[inline(always)]
    fn insert_all(&mut self, pixels: impl DoubleEndedIterator<Item = P>) {
        for pixel in pixels {
            self.insert(pixel);
        }
    }
}

impl Cache<u32> for ColorCache {
    const KEEPS_COLORS: bool = true;

    #[inline(always)]
    fn get(&self, key: usize) -> Option<u32> {
        Some(self.colors[key & (MAX_SIZE - 1)])
    }

    #[inline(always)]
    fn insert(&mut self, argb: u32) {
        let key = self.key(argb);
        self.colors[key] = argb;
    }

    #[inline(always)]
    fn expect(&mut self, _: u32) {}
}

impl Cache<u32> for SmallCache<'_> {
    const KEEPS_COLORS: bool = true;

    #[inline(always)]
    fn get(&self, key: usize) -> Option<u32> {
        self.0.get(key)
    }

    #[inline(always)]
    fn insert(&mut self, argb: u32) {
        self.expect(argb);
        self.0.insert(argb);
    }

    #[inline(always)]
    fn expect(&mut self, argb: u32) {
        self.0.keys |= 1 << (self.0.key(argb) & 31);
    }

    /// Goes back from the last pixel, until all keys have been seen. Only the
    /// last colour of each matters.
    #[inline(always)]
    fn insert_all(&mut self, pixels: impl DoubleEndedIterator<Item = u32>) {
        let mut missing = self.0.keys;
        for argb in pixels.rev() {
            let key = self.0.key(argb);
            let bit = 1 << (key & 31);
            if missing & bit != 0 {
                self.0.colors[key] = argb;
                missing ^= bit;
                if missing == 0 {
                    break;
                }
            }
        }
    }
}

/// A cache for pixels that all have the same besides green, given with it, and
/// that are only green.
pub(super) struct GreenCache<'a, C>(pub(super) &'a mut C, pub(super) u32);

impl<C: Cache<u32>> Cache<u8> for GreenCache<'_, C> {
    const KEEPS_COLORS: bool = true;

    /// Nothing for a key that has no colour yet. It stands for transparent
    /// black, which is not one of these pixels, unless they have no more than
    /// green.
    #[inline(always)]
    fn get(&self, key: usize) -> Option<u8> {
        let argb = self.0.get(key)?;
        (argb != 0 || self.1 == 0).then_some((argb >> 8) as u8)
    }

    #[inline(always)]
    fn insert(&mut self, green: u8) {
        self.0.insert(self.1 | (u32::from(green) << 8));
    }

    #[inline(always)]
    fn expect(&mut self, green: u8) {
        self.0.expect(self.1 | (u32::from(green) << 8));
    }

    #[inline(always)]
    fn insert_all(&mut self, pixels: impl DoubleEndedIterator<Item = u8>) {
        let rest = self.1;
        self.0
            .insert_all(pixels.map(|green| rest | (u32::from(green) << 8)));
    }
}

/// The cache of an image that has none.
pub(super) struct NoCache;

impl<P: Copy> Cache<P> for NoCache {
    const KEEPS_COLORS: bool = false;

    #[inline(always)]
    fn get(&self, _: usize) -> Option<P> {
        None
    }

    #[inline(always)]
    fn insert(&mut self, _: P) {}

    #[inline(always)]
    fn expect(&mut self, _: P) {}

    #[inline(always)]
    fn insert_all(&mut self, _: impl DoubleEndedIterator<Item = P>) {}
}
