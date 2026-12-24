// Ported from libwebp 1.6.0 (4fa2191): src/utils/color_cache_utils.h.
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the table always has the
// largest size, so that no access needs a bounds check.

//! The cache of recently used colours.

use crate::decoder::DecodingError;
use crate::decoder::memory::Budget;

/// Largest log2 of the cache's size.
pub(super) const MAX_CACHE_BITS: u32 = 11;

const HASH_MUL: u32 = 0x1e35_a7bd;
const MAX_SIZE: usize = 1 << MAX_CACHE_BITS;

/// Colours by hash.
#[derive(Clone, Debug)]
pub(super) struct ColorCache {
    colors: Box<[u32; MAX_SIZE]>,
    hash_bits: u32,
}

impl ColorCache {
    /// A cache of `1 << hash_bits` colours, `hash_bits` in `1..=11`.
    pub(super) fn new(hash_bits: u32, memory: &mut Budget) -> Result<Self, DecodingError> {
        debug_assert!((1..=MAX_CACHE_BITS).contains(&hash_bits));
        memory.take::<u32>(MAX_SIZE)?;
        Ok(Self {
            colors: Box::new([0; MAX_SIZE]),
            hash_bits,
        })
    }

    /// The number of colours the cache holds.
    pub(super) fn size(&self) -> usize {
        1 << self.hash_bits
    }
}

/// What the loop over the pixels does with the cache of an image, or without
/// one.
pub(super) trait Cache<P: Copy> {
    /// Whether there is a cache to keep up to date.
    const KEEPS_COLORS: bool;

    /// The colour for a key, which is below the cache's size.
    fn get(&self, key: usize) -> Option<P>;

    fn insert(&mut self, pixel: P);

    #[inline(always)]
    fn insert_all(&mut self, pixels: &[P]) {
        for &pixel in pixels {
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
        let hash_shift = 32 - self.hash_bits;
        let key = argb.wrapping_mul(HASH_MUL) >> (hash_shift & 31);
        self.colors[key as usize & (MAX_SIZE - 1)] = argb;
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
    fn insert_all(&mut self, _: &[P]) {}
}
