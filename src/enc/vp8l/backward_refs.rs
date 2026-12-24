// Ported from libwebp 1.6.0 (4fa2191): src/enc/backward_references_enc.c,
// src/enc/backward_references_enc.h
//
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the references hold the copies
// and which of the other pixels are in the cache, but not the pixels, and are
// gone through in pieces of a tile; the search for a cache size counts the hits
// of a pixel once, at the smallest size that has it, which one cache and a bit
// for each slot of the others tell; the matches with the row above and with the
// previous pixel are extended from one position to the next, and others several
// pixels at a time; small images have a small table of hashes; at high
// qualities, where a sample of the image shows many positions with the same
// hash, they are sorted into buckets, and tags tell which of them has the
// longest match; where only the green differs, that is compared several pixels
// at a time from bytes of its own; the pixels are colours or bytes that stand
// for them.

//! Finds the backward references of an image, and the size of its colour
//! cache.

use std::borrow::Cow;

use super::{
    backward_refs_cost::trace_backwards,
    color_cache::{ColorCache, hash_pix},
    histogram::{ALPHA, BLUE, Histogram, LITERAL, NUM_LENGTH_CODES, NUM_LITERAL_CODES, RED},
    pixels::{Pixel, Pixels},
    try_vec,
};
use crate::{
    dsp::lossless_enc::{
        closest_tag, find_last_tag, prefetch, prefix_encode_bits, same_tags, sub_sample_size,
    },
    enc::EncodeError,
};

/// The largest size of the colour cache, as a power of two.
pub(super) const MAX_COLOR_CACHE_BITS: u32 = 10;

const HASH_BITS: u32 = 18;
const HASH_SIZE: usize = 1 << HASH_BITS;

// MAX_LENGTH_BITS + WINDOW_SIZE_BITS <= 32, as both are in one integer of the
// hash chain.
const MAX_LENGTH_BITS: u32 = 12;
const WINDOW_SIZE_BITS: u32 = 20;
/// The longest copy: the max value is attainable and stored in
/// `MAX_LENGTH_BITS` bits.
pub(super) const MAX_LENGTH: usize = (1 << MAX_LENGTH_BITS) - 1;

/// 1M window (4M bytes) minus 120 special codes for short distances.
const WINDOW_SIZE: usize = (1 << WINDOW_SIZE_BITS) - 120;

/// Minimum number of pixels for which it is cheaper to encode a distance +
/// length instead of each pixel as a literal.
const MIN_LENGTH: usize = 4;

/// The kinds of backward references to try.
pub(super) const LZ77_STANDARD: u32 = 1;
pub(super) const LZ77_RLE: u32 = 2;
pub(super) const LZ77_BOX: u32 = 4;

// -----------------------------------------------------------------------------

/// A symbol of the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PixOrCopy {
    Literal(u32),
    /// The slot of a colour in the cache.
    CacheIdx(u16),
    Copy {
        distance: u32,
        len: u16,
    },
}

impl PixOrCopy {
    /// The number of pixels it stands for.
    #[cfg(test)]
    pub(super) fn len(self) -> usize {
        match self {
            PixOrCopy::Copy { len, .. } => usize::from(len),
            _ => 1,
        }
    }
}

/// A copy and the number of pixels before it that are coded one by one.
#[derive(Clone, Copy)]
struct CopyAfter {
    singles: u32,
    /// The distance less one, and in the lower 12 bits the length.
    distance_length: u32,
}

impl CopyAfter {
    #[inline]
    fn new(singles: u32, distance: u32, len: usize) -> CopyAfter {
        debug_assert!((1..=1 << WINDOW_SIZE_BITS).contains(&distance));
        debug_assert!((1..=MAX_LENGTH).contains(&len));
        CopyAfter {
            singles,
            distance_length: (distance - 1) << MAX_LENGTH_BITS | len as u32,
        }
    }

    #[inline]
    fn distance(self) -> u32 {
        (self.distance_length >> MAX_LENGTH_BITS) + 1
    }

    #[inline]
    fn len(self) -> usize {
        self.distance_length as usize & MAX_LENGTH
    }
}

/// Some symbols that follow each other, for [`BackwardRefs::for_each_piece`].
pub(super) enum Piece<'a, P> {
    /// Pixels that are not in a copy, from a position on.
    Singles {
        pos: usize,
        pixels: &'a [P],
    },
    Copy {
        distance: u32,
        len: u32,
    },
}

/// The symbols of an image, in order.
///
/// Only the copies are stored. The pixels between them are those of the image,
/// which is needed again to read the symbols, and there is a bit for each that
/// is in the colour cache.
///
/// The copies are in blocks, so that the memory they take follows their number
/// and none of them moves when there are more.
pub(super) struct BackwardRefs {
    /// The blocks that have copies are full but for the last of them. The
    /// others are kept for later.
    blocks: Vec<Vec<CopyAfter>>,
    /// The block that takes the next copy, if it has room.
    current: usize,
    block_size: usize,
    /// The number of pixels after the last copy.
    singles: u32,
    /// The size of the colour cache as a power of two, or 0 for none.
    cache_bits: u32,
    /// If there is a cache, whether it has each pixel that is not in a copy, 64
    /// in a number from the lowest bit on.
    cached: Vec<u64>,
}

impl BackwardRefs {
    /// No symbols, with blocks that suit an image of `pix_count` pixels.
    pub(super) fn new(pix_count: usize) -> BackwardRefs {
        const BLOCKS_PER_IMAGE: usize = 64;
        const MIN_BLOCK_SIZE: usize = 256;
        BackwardRefs {
            blocks: Vec::new(),
            current: 0,
            block_size: (pix_count.saturating_sub(1) / BLOCKS_PER_IMAGE + 1).max(MIN_BLOCK_SIZE),
            singles: 0,
            cache_bits: 0,
            cached: Vec::new(),
        }
    }

    pub(super) fn clear(&mut self) {
        for block in &mut self.blocks {
            block.clear();
        }
        self.current = 0;
        self.singles = 0;
        self.cache_bits = 0;
    }

    /// Adds a pixel.
    #[inline]
    pub(super) fn push_single(&mut self) {
        self.singles += 1;
    }

    /// Adds a copy of some pixels, which are at most [`MAX_LENGTH`].
    #[inline]
    pub(super) fn push_copy(&mut self, distance: u32, len: usize) -> Result<(), EncodeError> {
        let copy = CopyAfter::new(std::mem::take(&mut self.singles), distance, len);
        self.push(copy)
    }

    #[inline]
    fn push(&mut self, copy: CopyAfter) -> Result<(), EncodeError> {
        if let Some(block) = self.blocks.get_mut(self.current)
            && block.len() < block.capacity()
        {
            block.push(copy);
            return Ok(());
        }
        self.push_in_next_block(copy)
    }

    #[cold]
    #[inline(never)]
    fn push_in_next_block(&mut self, copy: CopyAfter) -> Result<(), EncodeError> {
        if !self.blocks.is_empty() {
            self.current += 1;
        }
        if self.current == self.blocks.len() {
            let mut block = Vec::new();
            block
                .try_reserve_exact(self.block_size)
                .map_err(|_| EncodeError::OutOfMemory)?;
            self.blocks.push(block);
        }
        self.blocks[self.current].push(copy);
        Ok(())
    }

    /// Takes over the symbols of others that have no cache yet.
    fn clone_from(&mut self, from: &BackwardRefs) -> Result<(), EncodeError> {
        debug_assert!(from.cache_bits == 0);
        self.clear();
        for &copy in from.blocks.iter().flatten() {
            self.push(copy)?;
        }
        self.singles = from.singles;
        Ok(())
    }

    /// Calls a function for each run of pixels between copies, which may be
    /// empty, with the copy that follows. The last one has none.
    #[inline]
    fn for_each_run(&self, mut f: impl FnMut(usize, Option<CopyAfter>)) {
        for &copy in self.blocks.iter().flatten() {
            f(copy.singles as usize, Some(copy));
        }
        f(self.singles as usize, None);
    }

    /// Calls a function for each symbol. `argb` is the image they are for.
    #[cfg(test)]
    pub(super) fn for_each(&self, argb: &[u32], mut f: impl FnMut(PixOrCopy)) {
        let mut pos = 0;
        self.for_each_run(|singles, copy| {
            for (i, &pixel) in (pos..).zip(&argb[pos..pos + singles]) {
                f(self.single(i, pixel));
            }
            pos += singles;
            if let Some(copy) = copy {
                pos += copy.len();
                f(PixOrCopy::Copy {
                    distance: copy.distance(),
                    len: copy.len() as u16,
                });
            }
        });
    }

    /// Whether there is no colour cache, so that each pixel that is not in a copy
    /// is a literal.
    #[inline]
    pub(super) fn has_no_cache(&self) -> bool {
        self.cache_bits == 0
    }

    /// The symbol of a pixel that is not in a copy, whose position is `i`.
    #[inline]
    pub(super) fn single(&self, i: usize, pixel: u32) -> PixOrCopy {
        let is_cached = self.cache_bits != 0 && self.cached[i / 64] >> (i % 64) & 1 != 0;
        if is_cached {
            PixOrCopy::CacheIdx(hash_pix(pixel, 32 - self.cache_bits) as u16)
        } else {
            PixOrCopy::Literal(pixel)
        }
    }

    /// Calls a function for each copy, and for the pixels between them in
    /// pieces, each of which is in one row of a tile. It gets the index of the
    /// tile too. If `tile_bits` is 0, there is one tile of any width.
    #[inline(always)]
    pub(super) fn for_each_piece<P: Pixel>(
        &self,
        argb: Pixels<'_, P>,
        width: usize,
        tile_bits: u32,
        mut f: impl FnMut(usize, Piece<'_, P>),
    ) {
        let tiles_per_row = sub_sample_size(width, tile_bits);
        let (mut x, mut y, mut pos) = (0, 0, 0);
        self.for_each_run(|singles, copy| {
            let mut pixels = &argb[pos..pos + singles];
            while !pixels.is_empty() {
                let (mut tile, mut len) = (0, pixels.len());
                if tile_bits != 0 {
                    let column = x >> tile_bits;
                    tile = (y >> tile_bits) * tiles_per_row + column;
                    let tile_end = ((column + 1) << tile_bits).min(width);
                    len = len.min(tile_end - x);
                    x += len;
                    if x == width {
                        x = 0;
                        y += 1;
                    }
                }
                let (piece, rest) = pixels.split_at(len);
                f(tile, Piece::Singles { pos, pixels: piece });
                pos += len;
                pixels = rest;
            }
            if let Some(copy) = copy {
                let (distance, len) = (copy.distance(), copy.len());
                pos += len;
                let mut tile = 0;
                if tile_bits != 0 {
                    tile = (y >> tile_bits) * tiles_per_row + (x >> tile_bits);
                    x += len;
                    while x >= width {
                        x -= width;
                        y += 1;
                    }
                }
                f(
                    tile,
                    Piece::Copy {
                        distance,
                        len: len as u32,
                    },
                );
            }
        });
    }

    /// Finds the pixels that a cache of `1 << cache_bits` colours has when it is
    /// their turn. There was no cache before. For none, `cache_bits` is 0.
    pub(super) fn use_cache<P: Pixel>(
        &mut self,
        argb: Pixels<'_, P>,
        cache_bits: u32,
    ) -> Result<(), EncodeError> {
        debug_assert!(self.cache_bits == 0);
        if cache_bits == 0 {
            return Ok(());
        }
        let mut cached = std::mem::take(&mut self.cached);
        cached.clear();
        let len = argb.len().div_ceil(64);
        cached
            .try_reserve_exact(len)
            .map_err(|_| EncodeError::OutOfMemory)?;
        cached.resize(len, 0);
        let mut colors = ColorCache::new(cache_bits);
        let mut pos = 0;
        self.for_each_run(|singles, copy| {
            for (i, &pixel) in (pos..).zip(&argb[pos..pos + singles]) {
                cached[i / 64] |= u64::from(colors.replace(argb.color(pixel))) << (i % 64);
            }
            pos += singles;
            let len = copy.map_or(0, CopyAfter::len);
            for_each_change(&argb[pos..pos + len], |pixel| {
                colors.insert(argb.color(pixel));
            });
            pos += len;
        });
        self.cached = cached;
        self.cache_bits = cache_bits;
        Ok(())
    }
}

/// Calls a function for each pixel that is not the same as the one before it.
#[inline(always)]
fn for_each_change<P: Pixel>(pixels: &[P], mut f: impl FnMut(P)) {
    let mut previous = match pixels {
        [first, ..] => !*first,
        [] => return,
    };
    let mut pixels = pixels;
    while let Some((&pixel, rest)) = pixels.split_first() {
        pixels = rest;
        if pixel != previous {
            f(pixel);
            previous = pixel;
        } else {
            while let Some((several, rest)) = pixels.split_first_chunk::<8>()
                && *several == [previous; 8]
            {
                pixels = rest;
            }
        }
    }
}

// -----------------------------------------------------------------------------

#[rustfmt::skip]
static PLANE_TO_CODE_LUT: [u8; 128] = [
     96,  73,  55,  39,  23,  13,   5,   1, 255, 255, 255, 255, 255, 255, 255, 255,
    101,  78,  58,  42,  26,  16,   8,   2,   0,   3,   9,  17,  27,  43,  59,  79,
    102,  86,  62,  46,  32,  20,  10,   6,   4,   7,  11,  21,  33,  47,  63,  87,
    105,  90,  70,  52,  37,  28,  18,  14,  12,  15,  19,  29,  38,  53,  71,  91,
    110,  99,  82,  66,  48,  35,  30,  24,  22,  25,  31,  36,  49,  67,  83, 100,
    115, 108,  94,  76,  64,  50,  44,  40,  34,  41,  45,  51,  65,  77,  95, 109,
    118, 113, 103,  92,  80,  68,  60,  56,  54,  57,  61,  69,  81,  93, 104, 114,
    119, 116, 111, 106,  97,  88,  84,  74,  72,  75,  85,  89,  98, 107, 112, 117,
];

/// The code of a distance in pixels, which is short for the pixels around the
/// current one.
pub(super) fn distance_to_plane_code(xsize: usize, dist: u32) -> u32 {
    let xsize = xsize as i32;
    let dist = dist as i32;
    let yoffset = dist / xsize;
    let xoffset = dist - yoffset * xsize;
    if xoffset <= 8 && yoffset < 8 {
        u32::from(PLANE_TO_CODE_LUT[(yoffset * 16 + 8 - xoffset) as usize]) + 1
    } else if xoffset > xsize - 8 && yoffset < 7 {
        let index = (yoffset + 1) * 16 + 8 + (xsize - xoffset);
        u32::from(PLANE_TO_CODE_LUT[index as usize]) + 1
    } else {
        dist as u32 + 120
    }
}

/// Returns the exact index where the two arrays are different. For an index
/// inferior or equal to best_len_match, the return value just has to be
/// strictly inferior to best_len_match. The current behavior is to return 0 if
/// this index is best_len_match, and the index itself otherwise.
/// If no two elements are the same, it returns max_limit.
#[inline]
fn find_match_length<P: Pixel>(
    argb: &[P],
    pos1: usize,
    pos2: usize,
    best_len_match: usize,
    max_limit: usize,
) -> usize {
    // Before 'expensive' linear match, check if the two arrays match at the
    // current best length index.
    if argb[pos1 + best_len_match] != argb[pos2 + best_len_match] {
        return 0;
    }
    P::mismatch(&argb[pos1..][..max_limit], &argb[pos2..][..max_limit])
}

// -----------------------------------------------------------------------------
// Hash chains

/// The offset of a match. It is in the 20 most significant bits, which are the
/// limit defined by the window size.
#[inline]
pub(super) fn match_offset(offset_length: u32) -> u32 {
    offset_length >> MAX_LENGTH_BITS
}

/// The length of a match, which is in the lower 12 bits.
#[inline]
pub(super) fn match_length(offset_length: u32) -> usize {
    offset_length as usize & MAX_LENGTH
}

/// The best match of each pixel with pixels before it.
pub(super) struct HashChain {
    /// To be read with [`match_offset`] and [`match_length`].
    offset_length: Vec<u32>,
}

/// A number for each hash of a small image, zero at first. It is far smaller
/// than a table of all hashes.
struct FewHashes {
    /// Each has a hash and below it its number, or is zero. A hash is in the
    /// first free one from the one its lowest bits tell on.
    slots: Vec<u32>,
}

impl FewHashes {
    const VALUE_BITS: u32 = 32 - HASH_BITS;
    /// The most hashes there can be, which is one more than the largest number.
    const MAX_SIZE: usize = 1 << FewHashes::VALUE_BITS;

    /// Room for `size` hashes at most.
    fn new(size: usize) -> Result<FewHashes, EncodeError> {
        debug_assert!(size <= FewHashes::MAX_SIZE);
        // At least half of them stay free.
        Ok(FewHashes {
            slots: try_vec((2 * size).next_power_of_two(), 0)?,
        })
    }

    /// The index of the slot of a hash.
    #[inline]
    fn find(&self, hash: usize) -> usize {
        let mask = self.slots.len() - 1;
        let mut index = hash & mask;
        while self.slots[index] != 0 && self.slots[index] >> FewHashes::VALUE_BITS != hash as u32 {
            index = (index + 1) & mask;
        }
        index
    }

    #[inline]
    fn get(&self, hash: usize) -> u32 {
        self.slots[self.find(hash)] & (FewHashes::MAX_SIZE as u32 - 1)
    }

    /// Changes the number of a hash to one that is not zero, and returns what it
    /// was.
    #[inline]
    fn replace(&mut self, hash: usize, new: impl FnOnce(u32) -> u32) -> u32 {
        let index = self.find(hash);
        let slot = &mut self.slots[index];
        let old = *slot & (FewHashes::MAX_SIZE as u32 - 1);
        let new = new(old);
        debug_assert!((1..FewHashes::MAX_SIZE as u32).contains(&new));
        *slot = (hash as u32) << FewHashes::VALUE_BITS | new;
        old
    }
}

/// How far the pixels match those at a fixed distance before them, for
/// positions that only go down. What was found for a position is used for those
/// before it.
struct FixedMatch {
    distance: usize,
    /// The lowest position seen so far.
    position: usize,
    /// Where the match of that position ends.
    end: usize,
}

impl FixedMatch {
    /// No match may go past `end`.
    fn new(distance: usize, end: usize) -> FixedMatch {
        FixedMatch {
            distance,
            position: end,
            end,
        }
    }

    /// The length of the match of a position, which is at least `distance`.
    #[inline]
    fn length_at<P: Pixel>(&mut self, argb: &[P], position: usize) -> usize {
        let pixels = &argb[position..self.position];
        let before = &argb[position - self.distance..][..pixels.len()];
        let len = P::mismatch(pixels, before);
        if len < pixels.len() {
            self.end = position + len;
        }
        self.position = position;
        self.end - position
    }
}

/// The hash of two consecutive pixels.
#[inline]
fn get_pix_pair_hash64(argb0: u32, argb1: u32) -> usize {
    const HASH_MULTIPLIER_HI: u32 = 0xC6A4_A793;
    const HASH_MULTIPLIER_LO: u32 = 0x5BD1_E996;
    let key = argb1
        .wrapping_mul(HASH_MULTIPLIER_HI)
        .wrapping_add(argb0.wrapping_mul(HASH_MULTIPLIER_LO));
    (key >> (32 - HASH_BITS)) as usize
}

/// Returns the maximum number of hash chain lookups to do for a given
/// compression quality. Return value in range [8, 86].
fn get_max_iters_for_quality(quality: i32) -> i32 {
    8 + (quality * quality) / 128
}

fn get_window_size_for_hash_chain(quality: i32, xsize: usize) -> usize {
    let max_window_size = match quality {
        76.. => WINDOW_SIZE,
        51.. => xsize << 8,
        26.. => xsize << 6,
        _ => xsize << 4,
    };
    max_window_size.min(WINDOW_SIZE)
}

/// More than [`get_max_iters_for_quality`] returns.
const MAX_CANDIDATES: usize = 128;

/// A search ends at a match of this length.
const GOOD_LENGTH: usize = 256;

/// What to compare a position with.
struct Search {
    base_position: usize,
    /// The start of the window.
    min_pos: usize,
    /// The longest a match can be.
    max_len: usize,
    /// How many of the nearest positions with the same hash to look at.
    max_candidates: usize,
}

/// Finds the best match for a position among those before it that have the same
/// hash.
trait Finder<P: Pixel> {
    /// Returns the length and the distance of the best match: the one given, or
    /// the nearest of the longest ones if they are longer than that. `chain`
    /// has what the finder wrote there up to the position. The positions are to
    /// be given in descending order.
    fn find(
        &self,
        argb: Pixels<'_, P>,
        chain: &[u32],
        search: &Search,
        best: (usize, usize),
    ) -> (usize, usize);

    /// To be called for each position, before the match of that position
    /// replaces what is in `chain`.
    fn reach(&mut self, argb: Pixels<'_, P>, chain: &mut [u32], position: usize);

    /// To be called instead for the lowest of some positions with nothing to
    /// find.
    fn pass(&mut self, argb: Pixels<'_, P>, chain: &mut [u32], position: usize);
}

/// The size of an image from which on it may be worth setting up [`Buckets`].
const MIN_SIZE_FOR_BUCKETS: usize = 1 << 16;

/// Whether a hash chain visits so many positions that it is worth setting up
/// [`Buckets`], judged from the matches within a few parts of the image.
///
/// There are few where the pixels are all different, as in a photograph with
/// noise, and where most of them only extend a match, as in a drawing. The image
/// is larger than [`MIN_SIZE_FOR_BUCKETS`].
///
/// It is also not worth it for the indices of a palette with low effort: little
/// else is in memory then, so that they would be a large part of all of it.
#[inline(never)]
fn has_many_candidates<P: Pixel>(
    argb: Pixels<'_, P>,
    xsize: usize,
    window_size: usize,
    max_candidates: usize,
    low_effort: bool,
) -> Result<bool, EncodeError> {
    const PARTS: usize = 4;
    const MAX_PART: usize = 1 << 13;
    /// How many visits there are to 16 pixels for it to be worth it.
    const MIN_VISITS: usize = 72;
    let size = argb.len();
    if xsize > size / 2 {
        return Ok(false);
    }
    let len = (size / (16 * PARTS)).min(MAX_PART);
    // How many more positions there are in the window than in a part.
    let scale = (window_size.min(size / 2) / len).max(1);
    let mut numbers = FewHashes::new(len)?;
    let mut matches = [0; MAX_PART];
    let matches = &mut matches[..len];
    let mut visits = 0;
    let part_start = |part| xsize + (size - xsize - len) * (2 * part + 1) / (2 * PARTS);
    if low_effort {
        let first = argb.color(argb[0]);
        let parts = (0..PARTS).flat_map(|part| &argb.stored()[part_start(part)..][..len]);
        if parts.fold(0, |bits, &pixel| bits | argb.color(pixel) ^ first) & 0xFFFF_00FF == 0 {
            return Ok(false);
        }
    }
    for part in 0..PARTS {
        let start = part_start(part);
        let pixels = argb.part(start..start + len);
        let links = Links::new(pixels, matches)?;
        find_matches(pixels, matches, (xsize, 8, len, false), links);
        // How many positions have each hash.
        numbers.slots.fill(0);
        let hash = |pair: &[P]| get_pix_pair_hash64(argb.color(pair[0]), argb.color(pair[1]));
        for pair in pixels.windows(2) {
            numbers.replace(hash(pair), |number| number + 1);
        }
        let above = &argb[start - xsize..];
        for (i, pair) in pixels.windows(2).enumerate().skip(1) {
            // Where a pixel is the one before it or the one above, or the match
            // of the next position goes on, there is no search.
            let (this, next) = (matches[i], matches[i + 1]);
            if pair[0] == pixels[i - 1]
                || pair[0] == above[i]
                || (this != 0 && match_offset(this) == match_offset(next))
            {
                continue;
            }
            let others = numbers.get(hash(pair)) as usize - 1;
            visits += (others * scale).min(max_candidates);
        }
    }
    Ok(visits * 16 > MIN_VISITS * PARTS * len)
}

/// A bucket of a segment.
#[derive(Clone, Copy, Default)]
struct Bucket {
    /// Where its positions start. No bucket starts at zero.
    first: u32,
    len: u32,
}

/// The positions of a part of the image, grouped by their hash and in order
/// within each group: what a hash chain links, next to each other.
///
/// Before the first position and tag of each bucket is where those with the
/// same hash are in the segment before: their number and their start.
struct Segment {
    start: usize,
    buckets: Vec<Bucket>,
    positions: Vec<u32>,
    /// What tells the pixels at each position from others, see [`tag_limit`].
    tags: Vec<u32>,
}

/// The place of a position in its segment and the number of those before it in
/// its bucket, up to [`MAX_RANK`], in one integer of the hash chain. It is zero
/// for a position in no bucket.
#[inline]
fn pack_place(index: usize, rank: usize) -> u32 {
    (index as u32) << RANK_BITS | rank.min(MAX_RANK) as u32
}

#[inline]
fn unpack_place(place: u32) -> (usize, usize) {
    ((place >> RANK_BITS) as usize, place as usize & MAX_RANK)
}

// A segment has at most half more than WINDOW_SIZE positions, and as many
// buckets as there are hashes, and each position has fewer candidates than
// MAX_RANK.
const RANK_BITS: u32 = 11;
const MAX_RANK: usize = (1 << RANK_BITS) - 1;

/// The part of a tag that stands for a pixel, in the lowest byte.
#[inline]
fn tag_byte(argb: u32) -> u32 {
    argb.wrapping_mul(0x9E37_79B1) >> 24
}

/// How much the tags of two positions with the same hash may differ, as an
/// exclusive or, if their match is longer than `length`.
///
/// A tag has a byte for the first pixel, which is the highest, and for the
/// three after the two of the hash.
#[inline]
fn tag_limit(length: usize) -> u32 {
    const LIMITS: [u32; 5] = [0xFF_FFFF, 0xFF_FFFF, 0xFFFF, 0xFF, 0];
    LIMITS[length.min(4)]
}

/// The longest match there can be if this many bytes of the tags are the same,
/// from the highest one on. If all are, that is no limit.
const LONGEST_MATCH: [usize; 5] = [0, 2, 3, 4, MAX_LENGTH];

impl Segment {
    /// A segment with room for `capacity` positions, or none if that is zero.
    /// The memory for them is only used as far as a segment needs it.
    fn new(capacity: usize) -> Result<Segment, EncodeError> {
        let with_capacity = || -> Result<Vec<u32>, EncodeError> {
            let mut vec = Vec::new();
            vec.try_reserve_exact(capacity + capacity.min(HASH_SIZE))
                .map_err(|_| EncodeError::OutOfMemory)?;
            Ok(vec)
        };
        Ok(Segment {
            start: 0,
            buckets: try_vec(if capacity == 0 { 0 } else { HASH_SIZE }, Bucket::default())?,
            positions: with_capacity()?,
            tags: with_capacity()?,
        })
    }

    /// Fills the segment with the positions from `start` to `end`, whose places
    /// go to `chain`. `next` is the segment that starts at `end`.
    ///
    /// `run` is the number of positions from `end` on whose pixel is the same
    /// as the next two.
    fn fill<P: Pixel>(
        &mut self,
        argb: Pixels<'_, P>,
        chain: &mut [u32],
        start: usize,
        end: usize,
        run: &mut usize,
        next: &mut Segment,
    ) {
        const NO_BUCKET: u32 = u32::MAX;
        if self.start != 0 {
            self.buckets.fill(Bucket::default());
        }
        self.start = start;
        let chain = &mut chain[start..end];
        // Count the positions of each bucket, and the places that all need: one
        // for each position and one for each bucket.
        let mut size = 0;
        let mut after = argb.get(end + 1).copied();
        let mut following = argb[end];
        for (&pixel, code) in argb[start..end].iter().zip(&mut *chain).rev() {
            // Consecutive pixels with the same color would share the same
            // hash. We therefore use a different hash: the color and its
            // repetition length.
            let second = if pixel == following && after == Some(pixel) {
                *run += 1;
                *run as u32
            } else {
                *run = 0;
                argb.color(following)
            };
            after = Some(following);
            following = pixel;
            if *run > MAX_LENGTH {
                // They match for distance=1 and length>MAX_LENGTH, which the
                // search checks anyway.
                *code = NO_BUCKET;
                continue;
            }
            let hash = get_pix_pair_hash64(argb.color(pixel), second);
            *code = hash as u32;
            let bucket = &mut self.buckets[hash];
            size += 1 + usize::from(bucket.len == 0);
            bucket.len += 1;
        }
        // A position in no bucket still reads the first tag.
        let size = size.max(1);
        if self.positions.len() < size {
            self.positions.resize(size, 0);
            self.tags.resize(size, 0);
        }
        // Give out the places. The buckets are in the order in which they are
        // met. While that is done, their length is that of what they have.
        let mut unused = 0;
        let byte = |pos: usize| {
            argb.get(pos)
                .map_or(0, |&pixel| tag_byte(argb.color(pixel)))
        };
        let mut following = byte(start + 2) << 8 | byte(start + 3);
        for (pos, code) in (start..end).zip(chain) {
            following = following << 8 | byte(pos + 4);
            let tag = tag_byte(argb.color(argb[pos])) << 24 | following & 0xFF_FFFF;
            let hash = *code as usize;
            let Some(bucket) = self.buckets.get_mut(hash) else {
                *code = 0;
                continue;
            };
            if bucket.first == 0 {
                self.positions[unused] = 0;
                self.tags[unused] = 0;
                bucket.first = unused as u32 + 1;
                unused += 1 + bucket.len as usize;
                if let Some(next_bucket) = next.buckets.get(hash)
                    && next_bucket.first != 0
                {
                    let header = next_bucket.first as usize - 1;
                    next.positions[header] = bucket.len;
                    next.tags[header] = bucket.first;
                }
                bucket.len = 0;
            }
            let rank = bucket.len as usize;
            let index = bucket.first as usize + rank;
            bucket.len += 1;
            self.positions[index] = pos as u32;
            self.tags[index] = tag;
            *code = pack_place(index, rank);
        }
    }
}

/// The candidates for the matches of the positions of an image, from its end to
/// its start.
///
/// A position is in one segment, and the window before it reaches into the one
/// before that at most.
///
/// All candidates of a position are looked at at once, and only the best of them
/// is compared pixel by pixel. That makes up for the time it takes to sort them
/// where there are many, or where the window does not fit in a cache.
struct Buckets {
    /// The number of positions of a segment.
    len: usize,
    current: Segment,
    before: Segment,
    run: usize,
}

/// Tags and as many positions.
type Candidates<'a> = (&'a [u32], &'a [u32]);

impl Buckets {
    /// Writes the places of the last positions to `chain`. The segments have
    /// `len` positions, and room for `capacity`.
    fn new<P: Pixel>(
        argb: Pixels<'_, P>,
        chain: &mut [u32],
        len: usize,
        capacity: usize,
    ) -> Result<Buckets, EncodeError> {
        // The last position has no pair.
        let end = argb.len() - 1;
        let start = (end - 1) / len * len;
        let mut buckets = Buckets {
            len,
            current: Segment::new(if start == 0 { 0 } else { capacity })?,
            before: Segment::new(capacity)?,
            run: 0,
        };
        let Buckets {
            current,
            before,
            run,
            ..
        } = &mut buckets;
        before.fill(argb, chain, start, end, run, current);
        buckets.advance(argb, chain);
        Ok(buckets)
    }

    /// Goes to the segment before the current one.
    #[cold]
    #[inline(never)]
    fn advance<P: Pixel>(&mut self, argb: Pixels<'_, P>, chain: &mut [u32]) {
        std::mem::swap(&mut self.current, &mut self.before);
        let end = self.current.start;
        if end != 0 {
            let start = end - self.len;
            self.before
                .fill(argb, chain, start, end, &mut self.run, &mut self.current);
        }
    }

    /// The tag of a position, whose place is given, and up to `max` candidates
    /// for it, the nearest last: those in its segment, and those in the one
    /// before if some of that is not before `min_pos`.
    #[inline]
    fn candidates(&self, place: u32, max: usize, min_pos: usize) -> (u32, [Candidates<'_>; 2]) {
        let (index, rank) = unpack_place(place);
        let mut candidates: [Candidates<'_>; 2] = Default::default();
        let tag = self.current.tags[index];
        let number = rank.min(max);
        let first = index - number;
        candidates[0] = (
            &self.current.tags[first..index],
            &self.current.positions[first..index],
        );
        if number < max && place != 0 && min_pos < self.current.start {
            let len = self.current.positions[first - 1] as usize;
            let end = self.current.tags[first - 1] as usize + len;
            let first = end - len.min(max - number);
            candidates[1] = (
                &self.before.tags[first..end],
                &self.before.positions[first..end],
            );
        }
        (tag, candidates)
    }
}

impl<P: Pixel> Finder<P> for Buckets {
    #[inline]
    fn find(
        &self,
        argb: Pixels<'_, P>,
        chain: &[u32],
        &Search {
            base_position,
            min_pos,
            max_len,
            max_candidates,
        }: &Search,
        (mut best_length, mut best_distance): (usize, usize),
    ) -> (usize, usize) {
        let length_max = max_len.min(GOOD_LENGTH);
        let (tag, candidates) = self.candidates(chain[base_position], max_candidates, min_pos);
        let [closest, closest_before] = &candidates;
        let closest = closest_tag(closest.0, closest.1, tag, min_pos as u32);
        let closest = closest.max(closest_tag(
            closest_before.0,
            closest_before.1,
            tag,
            min_pos as u32,
        ));

        // The best match is the longest one, and the nearest of those. The
        // tags tell which it is unless different pixels have the same.
        let equal = (closest >> 28) as usize;
        let nearest = closest as usize & ((1 << 28) - 1);
        let longest = LONGEST_MATCH[equal];
        if equal < 4 && max_len >= 4 {
            // Without branches for what is hard to predict: whether there is
            // such a match, and how long it is.
            let pixels = |pos: usize| {
                let pixels = argb[pos..].first_chunk::<4>();
                let [a, b, c, d] = pixels.map_or([0; 4], |pixels| pixels.map(Into::into));
                let pair = |a: u32, b: u32| u64::from(a) | u64::from(b) << 32;
                (pair(a, b), pair(c, d))
            };
            let (pixels1, pixels2) = (pixels(nearest), pixels(base_position));
            const MASKS: [(u64, u64); 4] = [(0, 0), (!0, 0), (!0, 0xFFFF_FFFF), (!0, !0)];
            let masks = MASKS[equal];
            let different = (pixels1.0 ^ pixels2.0) & masks.0 | (pixels1.1 ^ pixels2.1) & masks.1;
            if different == 0 {
                let is_longer = longest > best_length;
                return std::hint::select_unpredictable(
                    is_longer,
                    (longest, base_position - nearest),
                    (best_length, best_distance),
                );
            }
        }
        if best_length >= longest {
            return (best_length, best_distance);
        }
        let start = (best_length, best_distance);
        // First only go through those that are the same in all of the tag. They
        // are all over the window, so ask for all of them at once.
        if equal == 4 && length_max > 4 {
            let mut same = [0; MAX_CANDIDATES];
            let mut number = 0;
            'candidates: for (tags, positions) in &candidates {
                for (tags, positions) in tags.rchunks(64).zip(positions.rchunks(64)) {
                    let mut bits = same_tags(tags, tag);
                    while bits != 0 {
                        let last = bits.ilog2();
                        bits ^= 1 << last;
                        let candidate = positions[last as usize] as usize;
                        if candidate < min_pos {
                            break 'candidates;
                        }
                        prefetch(&argb, candidate);
                        same[number] = candidate;
                        number += 1;
                    }
                }
            }
            let same = &same[..number];
            let mut best_argb = argb[base_position + best_length];
            for &candidate in same {
                if argb[candidate + best_length] != best_argb {
                    continue;
                }
                let curr_length = P::mismatch(
                    &argb[candidate..][..max_len],
                    &argb[base_position..][..max_len],
                );
                if best_length < curr_length {
                    best_length = curr_length;
                    best_distance = base_position - candidate;
                    best_argb = argb[base_position + best_length];
                    // Stop if we have reached a good enough length.
                    if best_length >= length_max {
                        break;
                    }
                }
            }
            if best_length > 4 {
                return (best_length, best_distance);
            }
        }
        // Otherwise all may have the longest match.
        (best_length, best_distance) = start;
        let mut best_argb = argb[base_position + best_length];
        'search: for (tags, positions) in candidates {
            let mut end = tags.len();
            while let Some(index) = find_last_tag(&tags[..end], tag, tag_limit(best_length)) {
                end = index;
                let candidate = positions[index] as usize;
                if candidate < min_pos {
                    break 'search;
                }
                if argb[candidate + best_length] != best_argb {
                    continue;
                }
                let curr_length = P::mismatch(
                    &argb[candidate..][..max_len],
                    &argb[base_position..][..max_len],
                );
                if best_length < curr_length {
                    best_length = curr_length;
                    best_distance = base_position - candidate;
                    best_argb = argb[base_position + best_length];
                    // Stop if we have reached a good enough length.
                    if best_length >= length_max {
                        break 'search;
                    }
                }
            }
        }
        (best_length, best_distance)
    }

    #[inline]
    fn pass(&mut self, argb: Pixels<'_, P>, chain: &mut [u32], position: usize) {
        if position < self.current.start {
            self.advance(argb, chain);
        }
    }

    #[inline]
    fn reach(&mut self, argb: Pixels<'_, P>, chain: &mut [u32], position: usize) {
        self.pass(argb, chain, position);
        // What the search will read for the positions that follow, first that in
        // this segment, and once that is there, that in the one before.
        if position < self.current.start + 32 {
            return;
        }
        let Some(places) = chain[position - 32..].first_chunk::<17>() else {
            return;
        };
        let (index, rank) = unpack_place(places[0]);
        for first in [index, index.saturating_sub(rank.min(64) + 1)] {
            prefetch(&self.current.tags, first);
            prefetch(&self.current.positions, first);
        }
        let (index, rank) = unpack_place(places[16]);
        if index != 0 && rank < 64 {
            let header = index - rank - 1;
            let len = self.current.positions[header];
            let last = (self.current.tags[header] + len) as usize;
            for last in [last, last.saturating_sub(24)] {
                prefetch(&self.before.tags, last);
                prefetch(&self.before.positions, last);
            }
        }
    }
}

/// The hash chain itself: `chain` has the position before each one that has the
/// same hash, or [`Links::NONE`].
///
/// The candidates are read one after another, each from where the one before
/// says. That is the least work for few of them in a small window.
struct Links;

impl Links {
    /// It is above any position.
    const NONE: u32 = u32::MAX;

    fn new<P: Pixel>(argb: Pixels<'_, P>, chain: &mut [u32]) -> Result<Links, EncodeError> {
        if argb.len() <= FewHashes::MAX_SIZE {
            let mut latest = FewHashes::new(argb.len())?;
            Links::link(argb, chain, |hash, pos| {
                // One more, as zero stands for no position.
                latest.replace(hash, |_| pos + 1).wrapping_sub(1)
            });
        } else {
            let mut latest = try_vec(HASH_SIZE, Links::NONE)?;
            Links::link(argb, chain, |hash, pos| {
                std::mem::replace(&mut latest[hash], pos)
            });
        }
        Ok(Links)
    }

    /// Fills the chain. `latest` replaces the last position that had a hash, and
    /// returns it.
    #[inline(always)]
    fn link<P: Pixel>(
        argb: Pixels<'_, P>,
        chain: &mut [u32],
        mut latest: impl FnMut(usize, u32) -> u32,
    ) {
        const NONE: u32 = Links::NONE;
        let size = argb.len();
        let hash_at =
            |pos: usize| get_pix_pair_hash64(argb.color(argb[pos]), argb.color(argb[pos + 1]));
        let mut link = |chain: &mut [u32], pos: usize, hash_code: usize| {
            chain[pos] = latest(hash_code, pos as u32);
        };

        // Fill the chain linking pixels with the same hash.
        let mut argb_comp = argb[0] == argb[1];
        let mut pos = 0;
        while pos < size - 2 {
            let argb_comp_next = argb[pos + 1] == argb[pos + 2];
            if argb_comp && argb_comp_next {
                // Consecutive pixels with the same color will share the same
                // hash. We therefore use a different hash: the color and its
                // repetition length.
                let color = argb[pos];
                // Figure out how far the pixels are the same.
                // The last pixel has a different 64 bit hash, as its next pixel
                // does not have the same color, so we just need to get to the
                // last pixel equal to its follower.
                let mut len = 1;
                while pos + len + 2 < size && argb[pos + len + 2] == color {
                    len += 1;
                }
                if len > MAX_LENGTH {
                    // Skip the pixels that match for distance=1 and
                    // length>MAX_LENGTH because they are linked to their
                    // predecessor and we automatically check that in the main
                    // for loop below. Skipping means setting no predecessor in
                    // the chain.
                    let skipped = len - MAX_LENGTH;
                    chain[pos..pos + skipped].fill(NONE);
                    pos += skipped;
                    len = MAX_LENGTH;
                }
                // Process the rest of the hash chain.
                while len > 0 {
                    link(
                        chain,
                        pos,
                        get_pix_pair_hash64(argb.color(color), len as u32),
                    );
                    len -= 1;
                    pos += 1;
                }
                argb_comp = false;
            } else {
                // Just move one pixel forward.
                link(chain, pos, hash_at(pos));
                pos += 1;
                argb_comp = argb_comp_next;
            }
        }
        // Process the penultimate pixel.
        link(chain, pos, hash_at(pos));
    }
}

impl<P: Pixel> Finder<P> for Links {
    #[inline]
    fn find(
        &self,
        argb: Pixels<'_, P>,
        chain: &[u32],
        &Search {
            base_position,
            min_pos,
            max_len,
            max_candidates,
        }: &Search,
        (mut best_length, mut best_distance): (usize, usize),
    ) -> (usize, usize) {
        let length_max = max_len.min(GOOD_LENGTH);
        let mut iter = max_candidates + 1;
        let mut pos = chain[base_position];
        let mut best_argb = argb[base_position + best_length];

        while pos != Links::NONE && pos as usize >= min_pos {
            iter -= 1;
            if iter == 0 {
                break;
            }
            let candidate = pos as usize;
            pos = chain[candidate];
            if argb[candidate + best_length] != best_argb {
                continue;
            }
            // Most of the others differ just before that.
            if best_length >= 3
                && argb[candidate + best_length - 3..][..3]
                    != argb[base_position + best_length - 3..][..3]
            {
                continue;
            }

            let curr_length = P::mismatch(
                &argb[candidate..][..max_len],
                &argb[base_position..][..max_len],
            );
            if best_length < curr_length {
                best_length = curr_length;
                best_distance = base_position - candidate;
                best_argb = argb[base_position + best_length];
                // Stop if we have reached a good enough length.
                if best_length >= length_max {
                    break;
                }
            }
        }
        (best_length, best_distance)
    }

    #[inline]
    fn reach(&mut self, _: Pixels<'_, P>, _: &mut [u32], _: usize) {}

    #[inline]
    fn pass(&mut self, _: Pixels<'_, P>, _: &mut [u32], _: usize) {}
}

/// The hash chain for an image whose pixels only differ in the green channel, as
/// the indices of a palette and alpha planes do, and those bytes.
///
/// Eight of them are compared at a time, which gives the length of most matches
/// without branches that are hard to predict.
struct GreenLinks<'a> {
    window_size: usize,
    /// The first position that `green` has.
    start: usize,
    /// The green of the pixels of a window and the longest match after it, of as
    /// many more before them as [`GreenLinks::STEP`] tells, and
    /// [`GreenLinks::AT_ONCE`] zeros.
    /// If the pixels are bytes, it is all of them and nothing else.
    green: Cow<'a, [u8]>,
}

impl<'a> GreenLinks<'a> {
    const AT_ONCE: usize = 8;
    /// How many positions there are until the next window is needed.
    const STEP: usize = 1 << 18;

    /// Returns nothing if there is more than the green channel.
    fn new<P: Pixel>(
        argb: Pixels<'a, P>,
        chain: &mut [u32],
        window_size: usize,
    ) -> Result<Option<GreenLinks<'a>>, EncodeError> {
        const OTHERS: u32 = 0xFFFF_00FF;
        if let Some(bytes) = P::bytes(argb.stored()) {
            Links::new(argb, chain)?;
            return Ok(Some(GreenLinks {
                window_size,
                start: 0,
                green: Cow::Borrowed(bytes),
            }));
        }
        let first = argb.color(argb[0]);
        let is_green = |pixels: &[P]| {
            let different = |bits, &pixel: &P| bits | argb.color(pixel) ^ first;
            pixels.iter().fold(0, different) & OTHERS == 0
        };
        if !argb.chunks(256).all(is_green) {
            return Ok(None);
        }
        Links::new(argb, chain)?;
        let len = argb.len().min(window_size + MAX_LENGTH + GreenLinks::STEP);
        let mut links = GreenLinks {
            window_size,
            start: argb.len(),
            green: Cow::Owned(try_vec(len + GreenLinks::AT_ONCE, 0)?),
        };
        links.advance(argb, argb.len());
        Ok(Some(links))
    }

    /// Gets the pixels for the positions before `end`.
    #[cold]
    #[inline(never)]
    fn advance<P: Pixel>(&mut self, argb: Pixels<'_, P>, end: usize) {
        let green = self.green.to_mut();
        let len = green.len() - GreenLinks::AT_ONCE;
        self.start = end.max(len) - len;
        let pixels = &argb[self.start..][..len];
        for (green, &pixel) in green.iter_mut().zip(pixels) {
            *green = (argb.color(pixel) >> 8) as u8;
        }
    }
}

impl<P: Pixel> Finder<P> for GreenLinks<'_> {
    #[inline]
    fn find(
        &self,
        _: Pixels<'_, P>,
        chain: &[u32],
        &Search {
            base_position,
            min_pos,
            max_len,
            max_candidates,
        }: &Search,
        (mut best_length, mut best_distance): (usize, usize),
    ) -> (usize, usize) {
        const AT_ONCE: usize = GreenLinks::AT_ONCE;
        let length_max = max_len.min(GOOD_LENGTH);
        // What is in the window, so that a position before it, or none, is out
        // of bounds. Those of the candidates count from its start.
        let links = &chain[min_pos..base_position];
        let green = &self.green[min_pos - self.start..];
        let word = |pos: usize| Some(u64::from_le_bytes(*green.get(pos..)?.first_chunk()?));
        let next = |link: u32| (link as usize).wrapping_sub(min_pos);
        let base = base_position - min_pos;
        let mut candidate = next(chain[base_position]);
        let mut left = max_candidates;

        // While the best match is short, the next pixels tell the length of any
        // other, unless they are all the same.
        // Near the end of the image a match may not be that long.
        let is_near_end = max_len < AT_ONCE;
        if best_length < AT_ONCE && left > 0 && !is_near_end {
            let base_word = word(base).unwrap_or(0);
            // As long as `links` where it matters, to have one check for both.
            let words = &green[..links.len() + AT_ONCE];
            let mut best = base - best_distance.min(base);
            while let Some(&link) = links.get(candidate)
                && let Some(word) = words.get(candidate..candidate + AT_ONCE)
                && let Some(word) = word.first_chunk()
            {
                let different = u64::from_le_bytes(*word) ^ base_word;
                if different == 0 {
                    break;
                }
                let length = different.trailing_zeros() as usize / 8;
                let is_longer = length > best_length;
                best_length = std::hint::select_unpredictable(is_longer, length, best_length);
                best = std::hint::select_unpredictable(is_longer, candidate, best);
                candidate = next(link);
                left -= 1;
                if left == 0 {
                    break;
                }
            }
            best_distance = base - best;
        }

        // Any that is longer than a long one is the same up to the pixel after.
        let end = |length: usize| (length + 1).saturating_sub(AT_ONCE);
        let mut offset = end(best_length);
        let mut base_word = word(base + offset);
        while left > 0
            && let Some(&link) = links.get(candidate)
        {
            left -= 1;
            let position = candidate;
            candidate = next(link);
            if word(position + offset) != base_word && !is_near_end {
                continue;
            }
            let length = u8::mismatch(&green[position..][..max_len], &green[base..][..max_len]);
            if best_length < length {
                best_length = length;
                best_distance = base - position;
                // Stop if we have reached a good enough length.
                if best_length >= length_max {
                    break;
                }
                offset = end(best_length);
                base_word = word(base + offset);
            }
        }
        (best_length, best_distance)
    }

    #[inline]
    fn reach(&mut self, argb: Pixels<'_, P>, chain: &mut [u32], position: usize) {
        self.pass(argb, chain, position);
    }

    #[inline]
    fn pass(&mut self, argb: Pixels<'_, P>, _: &mut [u32], position: usize) {
        if position < self.start + self.window_size && self.start != 0 {
            // A match may go on for as long as that after the position.
            self.advance(argb, (position + MAX_LENGTH).min(argb.len()));
        }
    }
}

impl HashChain {
    /// A chain for images of up to `size` pixels. The memory for them is only
    /// used as far as an image needs it: with a palette, several pixels are
    /// coded as one.
    pub(super) fn new(size: usize) -> Result<HashChain, EncodeError> {
        let mut offset_length = Vec::new();
        offset_length
            .try_reserve_exact(size)
            .map_err(|_| EncodeError::OutOfMemory)?;
        Ok(HashChain { offset_length })
    }

    /// What the chain has for the first pixels of an image, which are as many as
    /// it was made for at most.
    fn first(&mut self, size: usize) -> &mut [u32] {
        debug_assert!(size <= self.offset_length.capacity());
        if self.offset_length.len() < size {
            self.offset_length.resize(size, 0);
        }
        &mut self.offset_length[..size]
    }

    #[inline]
    pub(super) fn find_offset(&self, base_position: usize) -> u32 {
        match_offset(self.offset_length[base_position])
    }

    #[inline]
    pub(super) fn find_length(&self, base_position: usize) -> usize {
        match_length(self.offset_length[base_position])
    }

    /// The match of every pixel.
    #[inline]
    pub(super) fn matches(&self) -> &[u32] {
        &self.offset_length
    }

    /// Finds the matches of the pixels of an image, which may be smaller than
    /// the one the chain was made for.
    pub(super) fn fill<P: Pixel>(
        &mut self,
        quality: i32,
        argb: Pixels<'_, P>,
        xsize: usize,
        ysize: usize,
        low_effort: bool,
    ) -> Result<(), EncodeError> {
        let size = xsize * ysize;
        let argb = argb.part(0..size);
        let iter_max = get_max_iters_for_quality(quality) as usize;
        let window_size = get_window_size_for_hash_chain(quality, xsize);
        // It has what helps to find the candidates first. The matches replace
        // that from the end, where it is no longer needed.
        let max_size = self.offset_length.capacity();
        let chain = self.first(size);

        if size <= 2 {
            chain[0] = 0;
            chain[size - 1] = 0;
            return Ok(());
        }

        let settings = (xsize, iter_max, window_size, low_effort);
        if quality > 50
            && size > MIN_SIZE_FOR_BUCKETS
            && has_many_candidates(argb, xsize, window_size, iter_max, low_effort)?
        {
            let len = window_size.max(HASH_SIZE);
            // The same for each way to code an image, whether it packs pixels or
            // not, so that the allocator can use the memory of one for the next.
            let capacity = max_size.min(len + len / 2);
            // No second segment for a few positions: it has a table of buckets
            // as large as that of the first.
            let len = if size - 1 <= len + len / 2 {
                size - 1
            } else {
                len
            };
            let buckets = Buckets::new(argb, chain, len, capacity)?;
            find_matches(argb, chain, settings, buckets);
        } else if let Some(links) = GreenLinks::new(argb, chain, window_size)? {
            find_matches(argb, chain, settings, links);
        } else {
            let links = Links::new(argb, chain)?;
            find_matches(argb, chain, settings, links);
        }
        Ok(())
    }
}

/// Finds the matches of the pixels of an image, which replace what `finder` has
/// in `chain`. The settings are the width of the image, the number of
/// candidates, the size of the window, and whether to leave out the matches
/// next to each pixel.
///
/// It is not inlined, so that the loop has the registers to itself.
#[inline(never)]
fn find_matches<P: Pixel>(
    argb: Pixels<'_, P>,
    chain: &mut [u32],
    (xsize, iter_max, window_size, low_effort): (usize, usize, usize, bool),
    mut finder: impl Finder<P>,
) {
    const AT_ONCE: usize = 8;
    let size = argb.len();
    // Find the best match interval at each pixel, defined by an offset to
    // the pixel and a length. The right-most pixel cannot match anything to
    // the right (hence a best length of 0) and the left-most pixel nothing
    // to the left (hence an offset of 0).
    let mut above = FixedMatch::new(xsize, size - 1);
    let mut previous = FixedMatch::new(1, size - 1);
    let mut base_position = size - 2;
    while base_position > 0 {
        let max_len = (size - 1 - base_position).min(MAX_LENGTH);
        let mut iter = iter_max;
        let mut best_length = 0;
        let mut best_distance = 0;
        let min_pos = base_position.saturating_sub(window_size);

        if !low_effort {
            // Heuristic: use the comparison with the above line as an
            // initialization.
            if base_position >= xsize {
                let curr_length = above.length_at(&argb, base_position).min(max_len);
                if curr_length > best_length {
                    best_length = curr_length;
                    best_distance = xsize;
                }
                iter -= 1;
            }
            // Heuristic: compare to the previous pixel.
            let curr_length = previous.length_at(&argb, base_position).min(max_len);
            if curr_length > best_length {
                best_length = curr_length;
                best_distance = 1;
            }
            iter -= 1;
        }

        // Skip the search if we already have the maximum.
        if best_length < MAX_LENGTH {
            (best_length, best_distance) = finder.find(
                argb,
                chain,
                &Search {
                    base_position,
                    min_pos,
                    max_len,
                    max_candidates: iter - 1,
                },
                (best_length, best_distance),
            );
        }
        // We have the best match but in case the two intervals continue
        // matching to the left, we have the best matches for the
        // left-extended pixels.
        let mut max_base_position = base_position;
        let mut several = true;
        loop {
            debug_assert!(best_length <= MAX_LENGTH);
            debug_assert!(best_distance <= WINDOW_SIZE);
            // What follows, for several pixels at once where the intervals
            // are long. Where some differ, they are so near that it is not worth
            // trying again.
            while several
                && best_length >= AT_ONCE
                && let Some(before) = base_position.checked_sub(best_distance + AT_ONCE)
            {
                several = argb[before..].first_chunk::<AT_ONCE>()
                    == argb[before + best_distance..].first_chunk();
                if !several {
                    break;
                }
                let step = if best_length + AT_ONCE <= MAX_LENGTH {
                    1
                } else if best_length == MAX_LENGTH && best_distance == 1 {
                    0
                } else {
                    break;
                };
                let highest = (best_distance << MAX_LENGTH_BITS | best_length) as u32;
                let first = base_position + 1 - AT_ONCE;
                for (place, i) in chain[first..=base_position].iter_mut().rev().zip(0..) {
                    *place = highest + step * i;
                }
                base_position -= AT_ONCE;
                finder.pass(argb, chain, base_position);
                if step != 0 {
                    best_length += AT_ONCE;
                    max_base_position = base_position;
                }
            }
            chain[base_position] = (best_distance as u32) << MAX_LENGTH_BITS | best_length as u32;
            base_position -= 1;
            if base_position == 0 {
                break;
            }
            finder.reach(argb, chain, base_position);
            // Stop if we don't have a match, or if we cannot extend the matching
            // intervals to the left. That is one branch, as each is hard to
            // predict.
            let before = argb[base_position.saturating_sub(best_distance)];
            if (best_distance == 0)
                | (base_position < best_distance)
                | (before != argb[base_position])
            {
                break;
            }
            // Stop if we are matching at its limit because there could be a
            // closer matching interval with the same maximum length. Then
            // again, if the matching interval is as close as possible
            // (best_distance == 1), we will never find anything better so
            // let's continue.
            if best_length == MAX_LENGTH
                && best_distance != 1
                && base_position + MAX_LENGTH < max_base_position
            {
                break;
            }
            if best_length < MAX_LENGTH {
                best_length += 1;
                max_base_position = base_position;
            }
        }
    }
    chain[0] = 0;
    chain[size - 1] = 0;
}

// -----------------------------------------------------------------------------

fn backward_references_rle<P: Pixel>(
    xsize: usize,
    ysize: usize,
    argb: &[P],
    refs: &mut BackwardRefs,
) -> Result<(), EncodeError> {
    let pix_count = xsize * ysize;
    refs.clear();
    // Add first pixel as literal.
    refs.push_single();
    let mut i = 1;
    while i < pix_count {
        let max_len = (pix_count - i).min(MAX_LENGTH);
        let rle_len = find_match_length(argb, i, i - 1, 0, max_len);
        let prev_row_len = if i < xsize {
            0
        } else {
            find_match_length(argb, i, i - xsize, 0, max_len)
        };
        if rle_len >= prev_row_len && rle_len >= MIN_LENGTH {
            refs.push_copy(1, rle_len)?;
            i += rle_len;
        } else if prev_row_len >= MIN_LENGTH {
            refs.push_copy(xsize as u32, prev_row_len)?;
            i += prev_row_len;
        } else {
            refs.push_single();
            i += 1;
        }
    }
    Ok(())
}

fn backward_references_lz77(
    xsize: usize,
    ysize: usize,
    hash_chain: &HashChain,
    refs: &mut BackwardRefs,
) -> Result<(), EncodeError> {
    let pix_count = xsize * ysize;
    let matches = &hash_chain.matches()[..pix_count];
    refs.clear();
    // The first position whose reach has not been checked yet, less one.
    let mut i_last_check = None::<usize>;
    let mut i = 0;
    while i < pix_count {
        // Alternative#1: Code the pixels starting at 'i' using backward
        // reference.
        let offset = match_offset(matches[i]);
        let mut len = match_length(matches[i]);
        if len >= MIN_LENGTH {
            let mut max_reach = 0;
            let j_max = (i + len).min(pix_count - 1);
            // Only start from what we have not checked already.
            let first = i_last_check.map_or(i, |last| last.max(i));
            i_last_check = Some(first);
            // We know the best match for the current pixel but we try to find
            // the best matches for the current pixel AND the next one combined.
            // The naive method would use the intervals:
            // [i,i+len) + [i+len, length of best match at i+len)
            // while we check if we can use:
            // [i,j) (where j<=i+len) + [j, length of best match at j)
            let mut ahead = matches.get(first + 1..=j_max).unwrap_or_default();
            let mut j = first + 1;
            // 1 for single literal.
            let reach_of = |next: u32| match match_length(next) as u32 {
                len if len >= MIN_LENGTH as u32 => len,
                _ => 1,
            };
            // Nothing reaches farther than the end, so stop there. At the end
            // of a flat image that is at once for each of many positions.
            while max_reach < pix_count
                && let Some((several, rest)) = ahead.split_first_chunk::<16>()
            {
                let mut reaches = [0; 16];
                for ((reach, &next), i) in reaches.iter_mut().zip(several).zip(0..) {
                    *reach = i + reach_of(next);
                }
                let largest = reaches.iter().fold(0, |a, &b| a.max(b));
                if j + largest as usize > max_reach {
                    max_reach = j + largest as usize;
                    len = j + reaches
                        .iter()
                        .take_while(|&&reach| reach != largest)
                        .count()
                        - i;
                }
                j += several.len();
                ahead = rest;
            }
            for (j, &next) in (j..).zip(ahead) {
                if max_reach >= pix_count {
                    break;
                }
                let reach = j + reach_of(next) as usize;
                if reach > max_reach {
                    len = j - i;
                    max_reach = reach;
                }
            }
        } else {
            len = 1;
        }
        // Go with literal or backward reference.
        debug_assert!(len > 0);
        if len == 1 {
            refs.push_single();
        } else {
            refs.push_copy(offset, len)?;
        }
        i += len;
    }
    Ok(())
}

/// Compute an LZ77 by forcing matches to happen within a given distance cost.
/// We therefore limit the algorithm to the lowest 32 values in the PlaneCode
/// definition. The matches are left in `hash_chain`.
fn backward_references_lz77_box<P: Pixel>(
    xsize: usize,
    ysize: usize,
    argb: &[P],
    hash_chain_best: &HashChain,
    hash_chain: &mut HashChain,
    refs: &mut BackwardRefs,
) -> Result<(), EncodeError> {
    const WINDOW_OFFSETS_SIZE_MAX: usize = 32;

    let pix_count = xsize * ysize;
    // counts[i] counts how many times a pixel is repeated starting at position
    // i, up to MAX_LENGTH.
    let mut counts = try_vec(pix_count, 1u16)?;
    let mut repeated = 1;
    for (count, pixels) in counts.iter_mut().zip(argb.windows(2)).rev() {
        let longer = (repeated + 1).min(MAX_LENGTH as u16);
        repeated = if pixels[0] == pixels[1] { longer } else { 1 };
        *count = repeated;
    }

    // Figure out the window offsets around a pixel. They are stored in a
    // spiraling order around the pixel as defined by distance_to_plane_code.
    let mut window_offsets = [0; WINDOW_OFFSETS_SIZE_MAX];
    for y in 0..=6 {
        for x in -6..=6 {
            let offset = y * xsize as i32 + x;
            // Ignore offsets that bring us after the pixel.
            if offset <= 0 {
                continue;
            }
            let plane_code = distance_to_plane_code(xsize, offset as u32) as usize - 1;
            if plane_code < WINDOW_OFFSETS_SIZE_MAX {
                window_offsets[plane_code] = offset as usize;
            }
        }
    }
    // For narrow images, not all plane codes are reached, so remove those.
    let mut window_offsets_size = 0;
    for i in 0..WINDOW_OFFSETS_SIZE_MAX {
        if window_offsets[i] != 0 {
            window_offsets[window_offsets_size] = window_offsets[i];
            window_offsets_size += 1;
        }
    }
    let window_offsets = &window_offsets[..window_offsets_size];
    // Given a pixel P, find the offsets that reach pixels unreachable from P-1
    // with any of the offsets in window_offsets[].
    let mut window_offsets_new = [0; WINDOW_OFFSETS_SIZE_MAX];
    let mut window_offsets_new_size = 0;
    for &offset in window_offsets {
        if !window_offsets.contains(&(offset - 1)) {
            window_offsets_new[window_offsets_new_size] = offset;
            window_offsets_new_size += 1;
        }
    }
    let window_offsets_new = &window_offsets_new[..window_offsets_new_size];

    let mut best_offset_prev = 0;
    let mut best_length_prev = 0;
    let chain = hash_chain.first(pix_count);
    chain[0] = 0;
    for i in 1..pix_count {
        let mut best_length = hash_chain_best.find_length(i);
        let mut best_offset = hash_chain_best.find_offset(i) as usize;
        // Do not recompute the best match if we already have a maximal one in
        // the window.
        if best_length < MAX_LENGTH || !window_offsets.contains(&best_offset) {
            // Figure out if we should use the offset/length from the previous
            // pixel as an initial guess and therefore only inspect the offsets
            // in window_offsets_new[].
            let use_prev = best_length_prev > 1 && best_length_prev < MAX_LENGTH;
            let offsets = if use_prev {
                best_length = best_length_prev - 1;
                best_offset = best_offset_prev;
                window_offsets_new
            } else {
                best_length = 0;
                best_offset = 0;
                window_offsets
            };
            let first = argb[i];
            let mut after_best = argb.get(i + best_length);
            // Find the longest match in a window around the pixel.
            for &offset in offsets {
                if offset > i || argb[i - offset] != first {
                    continue;
                }
                // A longer match has the pixel after the best one too.
                if after_best != Some(&argb[i - offset + best_length]) {
                    continue;
                }
                let mut curr_length = 0;
                let mut j = i;
                let mut j_offset = i - offset;
                // The longest match is the sum of how many times each pixel is
                // repeated.
                loop {
                    let counts_j_offset = usize::from(counts[j_offset]);
                    let counts_j = usize::from(counts[j]);
                    if counts_j_offset != counts_j {
                        curr_length += counts_j_offset.min(counts_j);
                        break;
                    }
                    // The same color is repeated counts_pos times at j_offset
                    // and j.
                    curr_length += counts_j_offset;
                    j_offset += counts_j_offset;
                    j += counts_j_offset;
                    if curr_length > MAX_LENGTH || j >= pix_count || argb[j_offset] != argb[j] {
                        break;
                    }
                }
                if best_length < curr_length {
                    best_offset = offset;
                    if curr_length >= MAX_LENGTH {
                        best_length = MAX_LENGTH;
                        break;
                    }
                    best_length = curr_length;
                    after_best = argb.get(i + best_length);
                }
            }
        }

        debug_assert!(i + best_length <= pix_count);
        if best_length <= MIN_LENGTH {
            chain[i] = 0;
            best_offset_prev = 0;
            best_length_prev = 0;
        } else {
            chain[i] = (best_offset as u32) << MAX_LENGTH_BITS | best_length as u32;
            best_offset_prev = best_offset;
            best_length_prev = best_length;
        }
    }

    backward_references_lz77(xsize, ysize, hash_chain, refs)
}

// -----------------------------------------------------------------------------

fn backward_references_2d_locality(xsize: usize, refs: &mut BackwardRefs) {
    for copy in refs.blocks.iter_mut().flatten() {
        let distance = distance_to_plane_code(xsize, copy.distance());
        *copy = CopyAfter::new(copy.singles, distance, copy.len());
    }
}

/// The colour caches of all sizes up to `1 << max`, with what tells the smallest
/// that has a colour.
///
/// A slot of a cache holds the last colour that belongs in it, and the keys of
/// the slots are the first bits of one hash. So the slots are the nodes of
/// binary trees, whose leaves are the slots of the largest cache: a slot holds
/// what its last used child holds. A colour is in a cache if it is in the
/// largest one and each node on the way there, from its slot in that cache on,
/// was last left towards it. There is a bit for each node that tells where to,
/// and only the largest cache needs colours.
struct NestedCaches {
    max: u32,
    colors: Vec<u32>,
    /// The nodes for the first five bits of a key, and for each value of these
    /// those for the last five: node `i` is followed by `2 * i` and `2 * i + 1`.
    first: u32,
    last: [u32; 32],
}

/// For the five bits of a part of a key the nodes they lead through, and those
/// of them that are left by a one.
const PATHS: [(u32, u32); 32] = {
    let mut paths = [(0, 0); 32];
    let mut bits = 0;
    while bits < 32 {
        let mut node = 1;
        let mut i = 5;
        while i > 0 {
            i -= 1;
            let bit = bits as u32 >> i & 1;
            paths[bits].0 |= 1 << node;
            paths[bits].1 |= bit << node;
            node = 2 * node + bit;
        }
        bits += 1;
    }
    paths
};

/// The smallest cache that has a colour of the largest one, by the number of
/// leading zeros of the nodes that lead elsewhere: those for the last bits of
/// the key and below them those for the first.
const SMALLEST_CACHE: [u8; 65] = {
    let mut sizes = [1; 65];
    let mut zeros = 0;
    while zeros < 64 {
        let node = 63 - zeros as u32;
        let level = if node > 32 {
            5 + (node - 32).ilog2()
        } else if node > 0 && node < 32 {
            node.ilog2()
        } else {
            0
        };
        sizes[zeros] = level as u8 + 1;
        zeros += 1;
    }
    sizes
};

impl NestedCaches {
    fn new(max: u32) -> Result<NestedCaches, EncodeError> {
        debug_assert!((1..=MAX_COLOR_CACHE_BITS).contains(&max));
        Ok(NestedCaches {
            max,
            colors: try_vec(1 << max, 0)?,
            first: 0,
            last: [0; 32],
        })
    }

    /// Puts a colour in all caches, whose key in the largest one is given.
    /// Returns the size of the smallest that had it as a power of two, or one
    /// more than that of the largest if none did.
    #[inline(always)]
    fn insert(&mut self, color: u32, key: usize) -> u32 {
        let slot = &mut self.colors[key];
        let is_known = *slot == color;
        *slot = color;
        // The bits that a smaller key does not have are zero, and so are their
        // nodes.
        let key = key << (MAX_COLOR_CACHE_BITS - self.max);
        let (first, last) = (key >> 5 & 31, key & 31);
        let (path, ones) = PATHS[first];
        // The first node is not the slot of a cache.
        let first_others = (self.first ^ ones) & path & !2;
        self.first ^= first_others;
        let (path, ones) = PATHS[last];
        let last_others = (self.last[first] ^ ones) & path;
        self.last[first] ^= last_others;
        let others = u64::from(last_others) << 32 | u64::from(first_others);
        let smallest = u32::from(SMALLEST_CACHE[others.leading_zeros() as usize]);
        std::hint::select_unpredictable(is_known, smallest, self.max + 1)
    }
}

/// What the symbols of an image are with each size of the colour cache.
struct CacheCounts {
    /// The literals, by the size of the smallest cache that has them, which is
    /// one more than that of the largest cache if none does.
    literals: Vec<[[u32; 256]; 4]>,
    /// How often each slot of the largest cache was hit, for each such size.
    hits: Vec<u32>,
    lengths: [u32; NUM_LENGTH_CODES],
}

/// Counts the symbols of an image with caches of all sizes up to `1 << max`.
///
/// Inlined, so that there is a loop for the usual `max`.
#[inline(always)]
fn count_with_caches<P: Pixel>(
    argb: Pixels<'_, P>,
    refs: &BackwardRefs,
    max: u32,
) -> Result<CacheCounts, EncodeError> {
    let mut caches = NestedCaches::new(max)?;
    // A literal is counted once, at the size of the smallest cache that has it.
    let mut literals = try_vec(max as usize + 2, [[0u32; 256]; 4])?;
    // There is one size more, so that those that no cache has need no branch.
    let mut hits = try_vec((max as usize + 1) << max, 0u32)?;
    let mut lengths = [0u32; NUM_LENGTH_CODES];

    let mut pos = 0;
    refs.for_each_run(|singles, copy| {
        for &pixel in &argb[pos..pos + singles] {
            let pix = argb.color(pixel);
            let key = hash_pix(pix, 32 - max);
            let size = caches.insert(pix, key);
            let [blue, green, red, alpha] = pix.to_le_bytes();
            let counts = &mut literals[size as usize];
            for (counts, component) in counts.iter_mut().zip([green, red, blue, alpha]) {
                counts[usize::from(component)] += 1;
            }
            hits[(size as usize - 1) << max | key] += 1;
        }
        pos += singles;
        let Some(copy) = copy else { return };
        // We should compute the contribution of the (distance,length)
        // histograms but those are the same independently from the cache size.
        // As those constant contributions are in the end added to the other
        // histogram contributions, we can ignore them, except for the length
        // prefix that is part of the 'literal' histogram.
        let (code, _) = prefix_encode_bits(copy.len() as u32);
        lengths[code as usize] += 1;
        // Update the color caches.
        let pixels = &argb[pos..pos + copy.len()];
        // Efficiency: insert only if the color changes.
        for_each_change(pixels, |pixel| {
            let pix = argb.color(pixel);
            caches.insert(pix, hash_pix(pix, 32 - max));
        });
        pos += pixels.len();
    });
    Ok(CacheCounts {
        literals,
        hits,
        lengths,
    })
}

/// Evaluate optimal cache bits for the local color cache.
/// `cache_bits_max` sets the maximum cache bits to use (passing 0 implies
/// disabling the local color cache). The local color cache is also disabled for
/// the lower (<= 25) quality.
fn calculate_best_cache_size<P: Pixel>(
    argb: Pixels<'_, P>,
    quality: i32,
    refs: &BackwardRefs,
    cache_bits_max: u32,
) -> Result<u32, EncodeError> {
    debug_assert!(cache_bits_max <= MAX_COLOR_CACHE_BITS);
    if quality <= 25 || cache_bits_max == 0 {
        // Local color cache is disabled.
        return Ok(0);
    }

    let max = cache_bits_max;
    let CacheCounts {
        mut literals,
        mut hits,
        lengths,
    } = if max == MAX_COLOR_CACHE_BITS {
        count_with_caches(argb, refs, MAX_COLOR_CACHE_BITS)?
    } else {
        count_with_caches(argb, refs, max)?
    };

    // From here on the literals of each size are those that no cache of less
    // than that size has.
    for size in (1..literals.len() - 1).rev() {
        if let [counts, larger] = &mut literals[size..size + 2] {
            for (count, &larger) in counts
                .as_flattened_mut()
                .iter_mut()
                .zip(larger.as_flattened())
            {
                *count += larger;
            }
        }
    }

    // Find the cache_bits giving the lowest entropy. The search is done in a
    // brute-force way as the function (entropy w.r.t cache_bits) can be
    // anything in practice.
    let mut best_cache_bits = 0;
    let mut entropy_min = u64::MAX;
    let (hits, larger_hits) = hits.split_at_mut(1 << max);
    let mut larger_hits = larger_hits.chunks_exact(1 << max);
    for cache_bits in 0..=max {
        let mut histo = Histogram::new(cache_bits)?;
        // The literals are the pixels that this cache does not have.
        let counts = &literals[cache_bits as usize + 1];
        for (index, counts) in [LITERAL, RED, BLUE, ALPHA].into_iter().zip(counts) {
            histo.population_mut(index)[..NUM_LITERAL_CODES].copy_from_slice(counts);
        }
        let codes = &mut histo.population_mut(LITERAL)[NUM_LITERAL_CODES..];
        let (length_codes, slots) = codes.split_at_mut(NUM_LENGTH_CODES);
        length_codes.copy_from_slice(&lengths);
        if cache_bits > 0 {
            if cache_bits > 1
                && let Some(counts) = larger_hits.next()
            {
                for (total, &count) in hits.iter_mut().zip(counts) {
                    *total += count;
                }
            }
            for (slot, counts) in slots
                .iter_mut()
                .zip(hits.chunks_exact(1 << (max - cache_bits)))
            {
                *slot = counts.iter().sum();
            }
        }
        let entropy = histo.estimate_bits();
        if entropy < entropy_min {
            entropy_min = entropy;
            best_cache_bits = cache_bits;
        }
    }
    Ok(best_cache_bits)
}

fn estimate_bits<P: Pixel>(
    argb: Pixels<'_, P>,
    refs: &BackwardRefs,
    cache_bits: u32,
) -> Result<u64, EncodeError> {
    let histo = Histogram::create(argb, refs, cache_bits, |distance| distance)?;
    Ok(histo.estimate_bits())
}

#[expect(clippy::too_many_arguments, reason = "the signature is libwebp's")]
fn get_backward_references_best<P: Pixel>(
    width: usize,
    height: usize,
    argb: Pixels<'_, P>,
    quality: i32,
    lz77_types_to_try: u32,
    cache_bits_max: u32,
    do_no_cache: bool,
    hash_chain: &HashChain,
    refs: &mut [BackwardRefs],
) -> Result<u32, EncodeError> {
    // Index 0 is for a color cache, index 1 for no cache (if needed).
    let mut lz77_types_best = [0; 2];
    let mut bit_costs_best = [u64::MAX; 2];
    let mut cache_bits_best = 0;
    let mut hash_chain_box = None;
    let tmp = if do_no_cache { 2 } else { 1 };

    for lz77_type in [LZ77_STANDARD, LZ77_RLE, LZ77_BOX] {
        if lz77_types_to_try & lz77_type == 0 {
            continue;
        }
        let refs_tmp = &mut refs[tmp];
        match lz77_type {
            LZ77_RLE => backward_references_rle(width, height, &argb, refs_tmp)?,
            // Compute LZ77 with no cache (0 bits), as the ideal LZ77 with a
            // color cache is not that different in practice.
            LZ77_STANDARD => {
                backward_references_lz77(width, height, hash_chain, refs_tmp)?;
            }
            _ => {
                let chain = hash_chain_box.insert(HashChain::new(width * height)?);
                backward_references_lz77_box(width, height, &argb, hash_chain, chain, refs_tmp)?;
            }
        }

        // Start with the no color cache case.
        let mut bit_cost = 0;
        if do_no_cache {
            bit_cost = estimate_bits(argb, &refs[tmp], 0)?;
            if bit_cost < bit_costs_best[1] {
                // Do not swap as the full cache analysis would have the wrong
                // references to start with.
                let (best, refs_tmp) = refs.split_at_mut(tmp);
                best[1].clone_from(&refs_tmp[0])?;
                bit_costs_best[1] = bit_cost;
                lz77_types_best[1] = lz77_type;
            }
        }
        // Try with a color cache.
        let cache_bits = calculate_best_cache_size(argb, quality, &refs[tmp], cache_bits_max)?;
        refs[tmp].use_cache(argb, cache_bits)?;
        // No need to re-compute bit_cost if it was computed without a cache.
        if !do_no_cache || cache_bits > 0 {
            bit_cost = estimate_bits(argb, &refs[tmp], cache_bits)?;
        }
        if bit_cost < bit_costs_best[0] {
            refs.swap(tmp, 0);
            bit_costs_best[0] = bit_cost;
            lz77_types_best[0] = lz77_type;
            cache_bits_best = cache_bits;
        }
    }
    debug_assert!(lz77_types_best[0] > 0);
    debug_assert!(!do_no_cache || lz77_types_best[1] > 0);

    // Improve on simple LZ77 but only for high quality (TraceBackwards is
    // costly).
    for i in if do_no_cache { &[1, 0][..] } else { &[0] } {
        let i = *i;
        if quality >= 25 {
            let hash_chain_tmp = match lz77_types_best[i] {
                LZ77_STANDARD => Some(hash_chain),
                LZ77_BOX => hash_chain_box.as_ref(),
                _ => None,
            };
            if let Some(hash_chain_tmp) = hash_chain_tmp {
                let cache_bits = if i == 1 { 0 } else { cache_bits_best };
                let (best, refs_tmp) = refs.split_at_mut(tmp);
                trace_backwards(
                    width,
                    height,
                    argb,
                    cache_bits,
                    hash_chain_tmp,
                    &best[i],
                    &mut refs_tmp[0],
                )?;
                let bit_cost_trace = estimate_bits(argb, &refs[tmp], cache_bits)?;
                if bit_cost_trace < bit_costs_best[i] {
                    refs.swap(tmp, i);
                }
            }
        }

        backward_references_2d_locality(width, &mut refs[i]);

        if i == 1 && lz77_types_best[0] == lz77_types_best[1] && cache_bits_best == 0 {
            // If the best cache size is 0 and we have the same best LZ77, just
            // copy the data over and stop here.
            let (first, second) = refs.split_at_mut(1);
            first[0].clone_from(&second[0])?;
            break;
        }
    }
    Ok(cache_bits_best)
}

/// Finds the best symbols for an image, and the best size of its cache, which
/// is returned. The symbols are in `refs[0]`, and those without a cache are in
/// `refs[1]` if `do_no_cache`. The next slot is for temporary data.
#[expect(clippy::too_many_arguments, reason = "the signature is libwebp's")]
pub(super) fn get_backward_references<P: Pixel>(
    width: usize,
    height: usize,
    argb: Pixels<'_, P>,
    quality: i32,
    low_effort: bool,
    lz77_types_to_try: u32,
    cache_bits_max: u32,
    do_no_cache: bool,
    hash_chain: &HashChain,
    refs: &mut [BackwardRefs],
) -> Result<u32, EncodeError> {
    let argb = argb.part(0..width * height);
    if low_effort {
        backward_references_lz77(width, height, hash_chain, &mut refs[0])?;
        backward_references_2d_locality(width, &mut refs[0]);
        Ok(0)
    } else {
        get_backward_references_best(
            width,
            height,
            argb,
            quality,
            lz77_types_to_try,
            cache_bits_max,
            do_no_cache,
            hash_chain,
            refs,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{super::pixels::ColorTable, *};

    /// The pixels the symbols stand for, with distances in pixels.
    fn expand(image: &[u32], refs: &BackwardRefs) -> Vec<u32> {
        let mut argb = Vec::new();
        refs.for_each(image, |v| match v {
            PixOrCopy::Literal(pixel) => argb.push(pixel),
            PixOrCopy::CacheIdx(_) => unreachable!(),
            PixOrCopy::Copy { distance, len } => {
                for _ in 0..len {
                    argb.push(argb[argb.len() - distance as usize]);
                }
            }
        });
        argb
    }

    #[test]
    fn buckets_find_what_the_chain_finds() {
        let size = 12_000;
        let mut seed = 1u32;
        let mut random = |n: u32| {
            seed = (u64::from(seed) * 48271 % 2_147_483_647) as u32;
            seed % n
        };
        // Few colours give long matches, and many of them none.
        for colors in [2, 60, 1 << 24] {
            let mut argb: Vec<u32> = (0..size).map(|_| random(colors)).collect();
            // Rows like others, and runs longer than the longest copy and than
            // a segment.
            argb.copy_within(1000..2500, 3500);
            argb.copy_within(1000..2000, 10_900);
            argb[5000..10_500].fill(1);
            argb[300..600].fill(1);
            for (iter_max, window_size, len) in [
                (86, 2000, 2000),
                (30, 1500, 4000),
                (8, 100_000, size - 1),
                (86, 300, 500),
            ] {
                for low_effort in [false, true] {
                    let settings = (100, iter_max, window_size, low_effort);
                    let mut expected = vec![0; size];
                    let links = Links::new(Pixels::argb(&argb), &mut expected).unwrap();
                    find_matches(Pixels::argb(&argb), &mut expected, settings, links);
                    let mut chain = vec![0; size];
                    let buckets = Buckets::new(Pixels::argb(&argb), &mut chain, len, len).unwrap();
                    find_matches(Pixels::argb(&argb), &mut chain, settings, buckets);
                    assert!(chain == expected);
                }
            }
        }
    }

    #[test]
    fn green_pixels_have_the_matches_of_others() {
        let mut state = 1u32;
        let mut random = |n: u32| {
            state = state.wrapping_mul(0x915F_77F5).wrapping_add(0x2545_F491);
            (state >> 8) % n
        };
        let check = |argb: &[u32], xsize: usize, iter_max: usize, window_size: usize| {
            for low_effort in [false, true] {
                let settings = (xsize, iter_max, window_size, low_effort);
                let mut expected = vec![0; argb.len()];
                let links = Links::new(Pixels::argb(&argb), &mut expected).unwrap();
                find_matches(Pixels::argb(&argb), &mut expected, settings, links);
                let mut chain = vec![0; argb.len()];
                let links = GreenLinks::new(Pixels::argb(&argb), &mut chain, window_size)
                    .unwrap()
                    .unwrap();
                find_matches(Pixels::argb(&argb), &mut chain, settings, links);
                assert!(chain == expected, "{} pixels, {settings:?}", argb.len());
            }
        };
        // Few values give matches of all lengths. The other channels are as in
        // the indices of a palette.
        for values in [2, 3, 8, 256] {
            for size in [3, 7, 12, 40, 900, 12_000] {
                let mut argb: Vec<u32> = (0..size)
                    .map(|_| 0xFF00_0000 | random(values) << 8)
                    .collect();
                if size > 10_000 {
                    argb.copy_within(1000..2500, 3500);
                    argb.copy_within(1000..2000, 10_900);
                    argb[5000..10_500].fill(0xFF00_0100);
                }
                for (iter_max, window_size) in [(8, 100_000), (30, 700), (86, 5000)] {
                    check(&argb, 100, iter_max, window_size);
                }
            }
        }
        // More than there are bytes for at once.
        let size = 2 * GreenLinks::STEP + MAX_LENGTH + 5000;
        let mut argb: Vec<u32> = (0..size).map(|_| random(40) << 8).collect();
        for end in [GreenLinks::STEP, size - GreenLinks::STEP] {
            argb[end - 9000..end + 3000].fill(0x700);
            argb.copy_within(end - 3000..end + 3000, end + 3000);
        }
        check(&argb, 640, 8, 2000);
        // What differs in another channel is not for this.
        argb[size / 2] ^= 1;
        let links = GreenLinks::new(Pixels::argb(&argb), &mut vec![0; size], 2000).unwrap();
        assert!(links.is_none());
    }

    /// What [`find_matches`] finds, with one pixel at a time.
    fn plain_matches(argb: &[u32], xsize: usize, iter_max: usize, window_size: usize) -> Vec<u32> {
        let size = argb.len();
        let mut chain = vec![0; size];
        let links = Links::new(Pixels::argb(&argb), &mut chain).unwrap();
        let mut pos = size - 2;
        while pos > 0 {
            let max_len = (size - 1 - pos).min(MAX_LENGTH);
            let mut best = (0, 0);
            for distance in [xsize, 1] {
                let length = (0..max_len)
                    .take_while(|i| pos >= distance && argb[pos + i] == argb[pos + i - distance])
                    .count();
                if length > best.0 {
                    best = (length, distance);
                }
            }
            if best.0 < MAX_LENGTH {
                let search = Search {
                    base_position: pos,
                    min_pos: pos.saturating_sub(window_size),
                    max_len,
                    max_candidates: iter_max - usize::from(pos >= xsize) - 2,
                };
                best = links.find(Pixels::argb(argb), &chain, &search, best);
            }
            let (mut length, distance) = best;
            let mut highest = pos;
            loop {
                chain[pos] = (distance << MAX_LENGTH_BITS | length) as u32;
                pos -= 1;
                if pos == 0
                    || distance == 0
                    || pos < distance
                    || argb[pos - distance] != argb[pos]
                    || length == MAX_LENGTH && distance != 1 && pos + MAX_LENGTH < highest
                {
                    break;
                }
                if length < MAX_LENGTH {
                    length += 1;
                    highest = pos;
                }
            }
        }
        chain[0] = 0;
        chain[size - 1] = 0;
        chain
    }

    #[test]
    fn steps_of_several_pixels_find_what_steps_of_one_do() {
        let mut state = 1u32;
        let mut random = |n: u32| {
            state = state.wrapping_mul(0x915F_77F5).wrapping_add(0x2545_F491);
            (state >> 8) % n
        };
        for xsize in [5, 64, 211] {
            // Rows like the ones above but for some pixels, runs, and a copy
            // longer than the longest match.
            let mut argb: Vec<u32> = (0..xsize as u32).map(|_| random(9)).collect();
            while argb.len() < 24_000 / xsize * xsize {
                let above = argb[argb.len() - xsize];
                argb.push(if random(40) == 0 { random(9) } else { above });
            }
            argb[2000..2300].fill(3);
            argb[12_000..18_000].fill(4);
            argb.copy_within(3000..9000, 17_000);
            for (iter_max, window_size) in [(8, 1000), (30, 100_000)] {
                let expected = plain_matches(&argb, xsize, iter_max, window_size);
                let settings = (xsize, iter_max, window_size, false);
                let mut chain = vec![0; argb.len()];
                let links = Links::new(Pixels::argb(&argb), &mut chain).unwrap();
                find_matches(Pixels::argb(&argb), &mut chain, settings, links);
                assert!(chain == expected, "links, width {xsize}");
                // The window reaches into one other segment at most.
                let len = window_size.max(argb.len() / 3).min(argb.len() - 1);
                let buckets = Buckets::new(Pixels::argb(&argb), &mut chain, len, len).unwrap();
                find_matches(Pixels::argb(&argb), &mut chain, settings, buckets);
                assert!(chain == expected, "buckets, width {xsize}");

                // The references: each copy ends where the one that follows
                // reaches farthest.
                let ysize = argb.len() / xsize;
                let pix_count = xsize * ysize;
                let hash_chain = HashChain {
                    offset_length: chain,
                };
                let mut refs = BackwardRefs::new(pix_count);
                backward_references_lz77(xsize, ysize, &hash_chain, &mut refs).unwrap();
                let mut lengths = Vec::new();
                refs.for_each(&argb, |symbol| lengths.push(symbol.len()));
                let (mut i, mut checked) = (0, 0);
                for len in lengths {
                    let mut expected = hash_chain.find_length(i);
                    if expected < MIN_LENGTH {
                        expected = 1;
                    } else {
                        checked = checked.max(i);
                        let mut max_reach = 0;
                        for j in checked + 1..=(i + expected).min(pix_count - 1) {
                            let reach = match hash_chain.find_length(j) {
                                len if len >= MIN_LENGTH => j + len,
                                _ => j + 1,
                            };
                            if reach > max_reach {
                                (max_reach, expected) = (reach, j - i);
                            }
                        }
                    }
                    assert_eq!(len, expected, "at {i}, width {xsize}");
                    i += len;
                }
                assert_eq!(i, pix_count);
            }
        }
    }

    /// What an image that is coded with these pixels has: the matches, the size
    /// of the cache and the symbols of both ways, and the last histogram.
    fn found<P: Pixel>(
        argb: Pixels<'_, P>,
        xsize: usize,
        quality: i32,
    ) -> (Vec<u32>, u32, [Vec<PixOrCopy>; 2], Vec<u32>) {
        let ysize = argb.len() / xsize;
        let mut hash_chain = HashChain::new(argb.len()).unwrap();
        hash_chain.fill(quality, argb, xsize, ysize, false).unwrap();
        let mut refs: [_; 3] = std::array::from_fn(|_| BackwardRefs::new(argb.len()));
        let types = LZ77_STANDARD | LZ77_RLE | LZ77_BOX;
        let cache_bits = get_backward_references(
            xsize,
            ysize,
            argb,
            quality,
            false,
            types,
            MAX_COLOR_CACHE_BITS,
            true,
            &hash_chain,
            &mut refs,
        )
        .unwrap();
        let colors: Vec<u32> = argb.iter().map(|&pixel| argb.color(pixel)).collect();
        let symbols = [&refs[0], &refs[1]].map(|refs| {
            let mut symbols = Vec::new();
            refs.for_each(&colors, |symbol| symbols.push(symbol));
            symbols
        });
        let histogram = Histogram::create(argb, &refs[0], cache_bits, |distance| distance);
        let counts = histogram.unwrap().population(LITERAL).to_vec();
        (hash_chain.offset_length, cache_bits, symbols, counts)
    }

    #[test]
    fn bytes_have_the_references_of_their_colours() {
        let mut state = 1u32;
        let mut random = |n: u32| {
            state = state.wrapping_mul(0x915F_77F5).wrapping_add(0x2545_F491);
            (state >> 8) % n
        };
        let tables: [ColorTable; 2] = [
            std::array::from_fn(|i| 0xFF00_0000 | (i as u32) << 8),
            // Any colours, each once.
            std::array::from_fn(|i| (i as u32 + 1).wrapping_mul(0x9E37_79B1)),
        ];
        // The larger one has enough pixels for buckets.
        for (xsize, size) in [(90, 9000), (300, 90_000)] {
            for values in [3, 40, 256] {
                let mut bytes: Vec<u8> = (0..size).map(|_| random(values) as u8).collect();
                bytes.copy_within(1000..2500, 3500);
                bytes[5000..7000].fill(1);
                for colors in &tables {
                    let argb: Vec<u32> = bytes.iter().map(|&i| colors[usize::from(i)]).collect();
                    for quality in [32, 75, 100] {
                        let expected = found(Pixels::argb(&argb), xsize, quality);
                        let ours = found(Pixels::bytes(&bytes, colors), xsize, quality);
                        assert!(ours == expected, "{size}, {values}, quality {quality}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_candidates_are_judged_from_parts_of_the_image() {
        let (xsize, size) = (500, 200_000);
        let mut state = 1u32;
        let mut random = |n: u32| {
            state = state.wrapping_mul(0x915F_77F5).wrapping_add(0x2545_F491);
            (state >> 8) % n
        };
        // Pairs of few colours are everywhere, those of many are not.
        let few: Vec<u32> = (0..size).map(|_| random(30)).collect();
        assert!(has_many_candidates(Pixels::argb(&few), xsize, WINDOW_SIZE, 76, false).unwrap());
        let many: Vec<u32> = (0..size).map(|_| random(1 << 24)).collect();
        assert!(!has_many_candidates(Pixels::argb(&many), xsize, WINDOW_SIZE, 76, false).unwrap());
        // Rows that are all the same only extend matches.
        let rows: Vec<u32> = (0..size).map(|i| few[i % xsize]).collect();
        assert!(!has_many_candidates(Pixels::argb(&rows), xsize, WINDOW_SIZE, 76, false).unwrap());
        // With a palette there are none for little effort.
        let indices: Vec<u32> = few.iter().map(|i| 0xFF00_0000 | i << 8).collect();
        for (low_effort, expected) in [(false, true), (true, false)] {
            let is_worth_it =
                has_many_candidates(Pixels::argb(&indices), xsize, WINDOW_SIZE, 76, low_effort)
                    .unwrap();
            assert_eq!(is_worth_it, expected);
        }
        // The widest image has no parts to look at.
        assert!(!has_many_candidates(Pixels::argb(&few), size, WINDOW_SIZE, 76, false).unwrap());
    }

    #[test]
    fn references_stand_for_the_image() {
        let xsize = 37;
        let ysize = 300;
        let mut argb: Vec<u32> = (0..xsize as u32 * ysize as u32)
            .map(|i| i.wrapping_mul(i / 5) % 7)
            .collect();
        // Runs longer than the longest copy.
        argb[1000..10_000].fill(3);
        let mut hash_chain = HashChain::new(argb.len()).unwrap();
        for quality in [0, 30, 60, 100] {
            for low_effort in [false, true] {
                hash_chain
                    .fill(quality, Pixels::argb(&argb), xsize, ysize, low_effort)
                    .unwrap();
                let mut refs = BackwardRefs::new(argb.len());
                backward_references_rle(xsize, ysize, &argb, &mut refs).unwrap();
                assert!(expand(&argb, &refs) == argb);
                backward_references_lz77(xsize, ysize, &hash_chain, &mut refs).unwrap();
                assert!(expand(&argb, &refs) == argb);
                let mut traced = BackwardRefs::new(argb.len());
                trace_backwards(
                    xsize,
                    ysize,
                    Pixels::argb(&argb),
                    0,
                    &hash_chain,
                    &refs,
                    &mut traced,
                )
                .unwrap();
                assert!(expand(&argb, &traced) == argb);
                let mut chain = HashChain::new(argb.len()).unwrap();
                backward_references_lz77_box(
                    xsize,
                    ysize,
                    &argb,
                    &hash_chain,
                    &mut chain,
                    &mut refs,
                )
                .unwrap();
                assert!(expand(&argb, &refs) == argb);
            }
        }
    }

    #[test]
    fn a_table_of_few_hashes_keeps_a_number_for_each() {
        let mut table = FewHashes::new(300).unwrap();
        let mut expected = vec![0; HASH_SIZE];
        for i in 0..2000 {
            // Many have the same lowest bits.
            let hash = ((i * 7 % 300) << 9) + i % 2;
            let hash = hash % (150 << 9);
            assert_eq!(table.get(hash), expected[hash]);
            let new = i as u32 + 1;
            assert_eq!(table.replace(hash, |old| old.max(new)), expected[hash]);
            expected[hash] = new;
        }
        assert_eq!(table.get(HASH_SIZE - 1), 0);
        // The largest image has room for all of its positions.
        let size = FewHashes::MAX_SIZE;
        let argb: Vec<u32> = (0..size as u32).map(|i| i.wrapping_mul(i)).collect();
        let mut chain = vec![0; size];
        Links::new(Pixels::argb(&argb), &mut chain).unwrap();
        let mut latest = vec![Links::NONE; HASH_SIZE];
        for (pos, pair) in argb.windows(2).enumerate() {
            let hash = get_pix_pair_hash64(pair[0], pair[1]);
            assert_eq!(chain[pos], latest[hash]);
            latest[hash] = pos as u32;
        }
    }

    #[test]
    fn pieces_have_all_symbols_and_their_tiles() {
        let (xsize, ysize) = (45, 60);
        let argb: Vec<u32> = (0..xsize as u32 * ysize as u32)
            .map(|i| (i.wrapping_mul(i / 9) % 40) << 8)
            .collect();
        let mut hash_chain = HashChain::new(argb.len()).unwrap();
        hash_chain
            .fill(75, Pixels::argb(&argb), xsize, ysize, false)
            .unwrap();
        for cache_bits in [0, 4] {
            let mut refs = BackwardRefs::new(argb.len());
            backward_references_lz77(xsize, ysize, &hash_chain, &mut refs).unwrap();
            refs.use_cache(Pixels::argb(&argb), cache_bits).unwrap();
            assert_eq!(refs.has_no_cache(), cache_bits == 0);
            let mut symbols = Vec::new();
            let mut pos = 0;
            refs.for_each(&argb, |symbol| {
                symbols.push((pos, symbol));
                pos += symbol.len();
            });
            for tile_bits in [0, 3] {
                let mut found = Vec::new();
                let mut next = 0;
                refs.for_each_piece(Pixels::argb(&argb), xsize, tile_bits, |tile, piece| {
                    let expected = |pos: usize| match tile_bits {
                        0 => 0,
                        bits => {
                            ((pos / xsize) >> bits) * xsize.div_ceil(1 << bits)
                                + ((pos % xsize) >> bits)
                        }
                    };
                    match piece {
                        Piece::Singles { pos, pixels } => {
                            assert_eq!((pos, &argb[pos..][..pixels.len()]), (next, pixels));
                            for (pos, &pixel) in (pos..).zip(pixels) {
                                assert_eq!(tile, expected(pos));
                                found.push((pos, refs.single(pos, pixel)));
                            }
                            next += pixels.len();
                        }
                        Piece::Copy { distance, len } => {
                            assert_eq!(tile, expected(next));
                            let len = len as u16;
                            found.push((next, PixOrCopy::Copy { distance, len }));
                            next += usize::from(len);
                        }
                    }
                });
                assert!(found == symbols);
            }
        }
    }

    #[test]
    fn a_copy_keeps_its_distance_and_length() {
        for distance in [1, 121, 1 << WINDOW_SIZE_BITS] {
            for len in [1, 2, MAX_LENGTH] {
                let copy = CopyAfter::new(5, distance, len);
                assert_eq!((copy.distance(), copy.len()), (distance, len));
            }
        }
    }

    #[test]
    fn symbols_with_a_cache_are_those_of_a_plain_one() {
        let (xsize, ysize) = (41, 90);
        let argb: Vec<u32> = (0..xsize as u32 * ysize as u32)
            .map(|i| (i.wrapping_mul(i / 7) % 300).wrapping_mul(0x0101_4001))
            .collect();
        let mut hash_chain = HashChain::new(argb.len()).unwrap();
        hash_chain
            .fill(75, Pixels::argb(&argb), xsize, ysize, false)
            .unwrap();
        let mut plain = BackwardRefs::new(argb.len());
        backward_references_lz77(xsize, ysize, &hash_chain, &mut plain).unwrap();
        for max in [3, MAX_COLOR_CACHE_BITS] {
            let counts = count_with_caches(Pixels::argb(&argb), &plain, max).unwrap();
            for bits in 1..=max {
                // The symbols, with every pixel put into the cache in turn.
                let mut colors = vec![0; 1 << bits];
                let mut expected = Vec::new();
                let mut pos = 0;
                plain.for_each(&argb, |symbol| {
                    let pixels = &argb[pos..pos + symbol.len()];
                    let key = hash_pix(pixels[0], 32 - bits);
                    expected.push(match symbol {
                        PixOrCopy::Literal(pixel) if colors[key] == pixel => {
                            PixOrCopy::CacheIdx(key as u16)
                        }
                        symbol => symbol,
                    });
                    for &pixel in pixels {
                        colors[hash_pix(pixel, 32 - bits)] = pixel;
                    }
                    pos += pixels.len();
                });
                assert_eq!(pos, argb.len());

                let mut refs = BackwardRefs::new(argb.len());
                refs.clone_from(&plain).unwrap();
                refs.use_cache(Pixels::argb(&argb), bits).unwrap();
                let mut symbols = Vec::new();
                refs.for_each(&argb, |symbol| symbols.push(symbol));
                assert!(symbols == expected, "{bits} bits");

                // The counts of the greens and of the slots of the cache.
                let mut greens = [0; 256];
                let mut slots = vec![0; 1 << bits];
                for symbol in expected {
                    match symbol {
                        PixOrCopy::Literal(pixel) => greens[pixel as usize >> 8 & 0xFF] += 1,
                        PixOrCopy::CacheIdx(key) => slots[usize::from(key)] += 1,
                        PixOrCopy::Copy { .. } => {}
                    }
                }
                let mut counted_greens = [0; 256];
                for counts in &counts.literals[bits as usize + 1..] {
                    for (total, count) in counted_greens.iter_mut().zip(counts[0]) {
                        *total += count;
                    }
                }
                assert_eq!(counted_greens, greens, "{bits} of {max} bits");
                let mut counted_slots = vec![0; 1 << bits];
                for hits in counts.hits.chunks_exact(1 << max).take(bits as usize) {
                    for (key, count) in hits.iter().enumerate() {
                        counted_slots[key >> (max - bits)] += count;
                    }
                }
                assert_eq!(counted_slots, slots, "{bits} of {max} bits");
            }
        }
    }

    #[test]
    fn nested_caches_are_caches_of_each_size() {
        for max in 1..=MAX_COLOR_CACHE_BITS {
            let mut nested = NestedCaches::new(max).unwrap();
            let mut caches: Vec<ColorCache> = (1..=max).map(ColorCache::new).collect();
            let mut state = 0x1234_5678u32;
            // Few colours at first, then more than there are slots. Zero is what
            // an empty slot has.
            for i in 0..30_000u32 {
                state = state.wrapping_mul(0x915F_77F5).wrapping_add(0x2545_F491);
                let color = (state >> 8) % (1 + i / 10);
                let mut smallest = max + 1;
                for (size, cache) in (1..).zip(&mut caches) {
                    if cache.replace(color) {
                        smallest = smallest.min(size);
                    }
                }
                let key = hash_pix(color, 32 - max);
                assert_eq!(
                    nested.insert(color, key),
                    smallest,
                    "{color:x}, up to {max}"
                );
            }
        }
    }
}
