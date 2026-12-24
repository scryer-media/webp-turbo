// Ported from libwebp 1.6.0 (4fa2191): src/utils/color_cache_utils.c, src/utils/color_cache_utils.h
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the encoder's part
// only.

//! The cache of recent colours.

const HASH_MUL: u32 = 0x1E35_A7BD;

/// The slot of a colour in a table of `1 << (32 - shift)` entries.
#[inline]
pub(super) fn hash_pix(argb: u32, shift: u32) -> usize {
    (argb.wrapping_mul(HASH_MUL) >> shift) as usize
}

pub(super) struct ColorCache {
    colors: Vec<u32>,
    hash_shift: u32,
}

impl ColorCache {
    /// A cache of `1 << hash_bits` transparent pixels. `hash_bits` is 1 to 11.
    pub(super) fn new(hash_bits: u32) -> ColorCache {
        debug_assert!((1..=11).contains(&hash_bits));
        ColorCache {
            colors: vec![0; 1 << hash_bits],
            hash_shift: 32 - hash_bits,
        }
    }

    #[inline]
    pub(super) fn lookup(&self, key: usize) -> u32 {
        self.colors[key]
    }

    #[inline]
    pub(super) fn set(&mut self, key: usize, argb: u32) {
        self.colors[key] = argb;
    }

    #[inline]
    pub(super) fn insert(&mut self, argb: u32) {
        let key = self.index(argb);
        self.colors[key] = argb;
    }

    /// The slot a colour belongs in.
    #[inline]
    pub(super) fn index(&self, argb: u32) -> usize {
        hash_pix(argb, self.hash_shift)
    }

    /// The slot of a colour, if the cache holds it.
    #[inline]
    pub(super) fn contains(&self, argb: u32) -> Option<usize> {
        let key = self.index(argb);
        (self.colors[key] == argb).then_some(key)
    }

    /// The slot of a colour if the cache holds it; otherwise stores it.
    #[inline]
    pub(super) fn find_or_insert(&mut self, argb: u32) -> Option<usize> {
        let key = self.index(argb);
        let slot = &mut self.colors[key];
        if *slot == argb {
            return Some(key);
        }
        *slot = argb;
        None
    }
}
