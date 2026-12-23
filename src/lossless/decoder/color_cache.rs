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
    pub(super) fn new(hash_bits: u32) -> Self {
        debug_assert!((1..=MAX_CACHE_BITS).contains(&hash_bits));
        Self {
            colors: Box::new([0; MAX_SIZE]),
            hash_bits,
        }
    }

    /// The number of colours the cache holds.
    pub(super) fn size(&self) -> usize {
        1 << self.hash_bits
    }

    #[inline(always)]
    pub(super) fn insert_all(&mut self, pixels: &[u32]) {
        let hash_shift = 32 - self.hash_bits;
        for &argb in pixels {
            let key = argb.wrapping_mul(HASH_MUL) >> (hash_shift & 31);
            self.colors[key as usize & (MAX_SIZE - 1)] = argb;
        }
    }

    #[inline(always)]
    pub(super) fn lookup(&self, key: usize) -> u32 {
        self.colors[key & (MAX_SIZE - 1)]
    }
}
