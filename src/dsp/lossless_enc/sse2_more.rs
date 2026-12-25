//! More kernels for x86 SSE2, which libwebp has none for.

// Where the target always has these instructions, the compiler asks for no
// `unsafe` to call the functions that use them.
#![allow(unused_unsafe)]

use crate::dsp::sse::*;

use super::{
    BitEntropy, LosslessEncDsp, Streaks, fast_slog2,
    portable::{self, add_streak},
    run_counter::streaks_of_sums,
    sse2,
};

/// Installs the kernels of this file.
///
/// # Safety
///
/// The CPU has SSE2.
pub(super) unsafe fn init(dsp: &mut LosslessEncDsp) {
    dsp.get_entropy_unrefined = get_entropy_unrefined;
    dsp.get_combined_entropy_unrefined = get_combined_entropy_unrefined;
    dsp.closest_tag = closest_tag;
    dsp.find_last_tag = find_last_tag;
    dsp.combined_streaks = combined_streaks;
}

/// Installs the kernel of this file that POPCNT makes faster.
///
/// # Safety
///
/// The CPU has SSE2 and POPCNT.
#[cfg(not(target_arch = "wasm32"))]
pub(super) unsafe fn init_popcnt(dsp: &mut LosslessEncDsp) {
    dsp.combined_streaks = |x, y| {
        // SAFETY: only this function hands the closure out, and its caller
        // promises SSE2 and POPCNT.
        unsafe { combined_streaks_popcnt(x, y) }
    };
}

fn get_entropy_unrefined(x: &[u32], bit_entropy: &mut BitEntropy, stats: &mut Streaks) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE2.
    unsafe { entropy_of_runs::<false>(x, x, bit_entropy, stats) }
}

fn get_combined_entropy_unrefined(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut BitEntropy,
    stats: &mut Streaks,
) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // SSE2.
    unsafe { entropy_of_runs::<true>(x, y, bit_entropy, stats) }
}

#[inline]
pub(crate) fn combined_streaks(x: &[u32], y: &[u32]) -> Streaks {
    // SAFETY: as for `closest_tag`.
    unsafe { combined_streaks_sse2(x, y) }
}

/// Says that the value at an index is about to be read. The index may be past
/// the end.
#[cfg(target_feature = "sse2")]
#[inline]
pub(crate) fn prefetch<T>(values: &[T], index: usize) {
    let address = values.as_ptr().wrapping_add(index);
    // SAFETY: the instruction is a hint, which any address may be given to. All
    // CPUs this function is built for have it, as SSE2 comes with SSE.
    unsafe { _mm_prefetch::<_MM_HINT_T0>(address.cast()) }
}

#[inline]
pub(crate) fn closest_tag(tags: &[u32], positions: &[u32], tag: u32, min_position: u32) -> u32 {
    // SAFETY: either `init` handed this function out, and its caller promises
    // SSE2, or it is called directly, in a build for CPUs that all have SSE2.
    unsafe { closest_tag_sse2(tags, positions, tag, min_position) }
}

#[inline]
pub(crate) fn find_last_tag(tags: &[u32], tag: u32, limit: u32) -> Option<usize> {
    // SAFETY: as for `closest_tag`.
    unsafe { find_last_tag_sse2(tags, tag, limit) }
}

/// The highest bit. There are only comparisons of signed values: two values
/// compare as unsigned ones if this bit of both is inverted.
pub(super) const SIGN: u32 = 1 << 31;

/// One more than the largest differences between tags whose first, first two,
/// first three and all four bytes are the same.
pub(super) const DIFFERENCES: [u32; 4] = [1 << 24, 1 << 16, 1 << 8, 1];

/// The largest of each pair of signed values.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn max(a: __m128i, b: __m128i) -> __m128i {
    let greater = _mm_cmpgt_epi32(a, b);
    _mm_or_si128(_mm_and_si128(greater, a), _mm_andnot_si128(greater, b))
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn closest_tag_sse2(
    tags: &[u32],
    positions: &[u32],
    tag: u32,
    min_position: u32,
) -> u32 {
    let len = tags.len().min(positions.len());
    if len < 4 {
        return portable::closest_tag(tags, positions, tag, min_position);
    }
    let tag = _mm_set1_epi32((tag ^ SIGN) as i32);
    let [below1, below2, below3, below4] = DIFFERENCES.map(|difference| {
        // SAFETY: the caller has SSE2, as the target feature says.
        unsafe { _mm_set1_epi32((difference ^ SIGN) as i32) }
    });
    // No position is above this one, and what is compared has no sign.
    let min_position = _mm_set1_epi32(min_position.min(1 << 28) as i32);
    let mut closest = _mm_setzero_si128();
    let mut i = 0;
    loop {
        // SAFETY: `i + 4 <= len`, the length of the shorter slice, and the
        // loads need no alignment.
        let (tags, positions) = unsafe {
            (
                _mm_loadu_si128(tags.as_ptr().add(i).cast()),
                _mm_loadu_si128(positions.as_ptr().add(i).cast()),
            )
        };
        let difference = _mm_xor_si128(tags, tag);
        // Each byte in common takes one off.
        let equal = _mm_add_epi32(
            _mm_add_epi32(
                _mm_cmpgt_epi32(below1, difference),
                _mm_cmpgt_epi32(below2, difference),
            ),
            _mm_add_epi32(
                _mm_cmpgt_epi32(below3, difference),
                _mm_cmpgt_epi32(below4, difference),
            ),
        );
        let value = _mm_sub_epi32(positions, _mm_slli_epi32::<28>(equal));
        let value = _mm_andnot_si128(_mm_cmpgt_epi32(min_position, positions), value);
        // The highest bit of the values is not set.
        closest = max(value, closest);
        if i + 4 == len {
            break;
        }
        // The last block may overlap the one before.
        i = (i + 4).min(len - 4);
    }
    closest = max(closest, _mm_shuffle_epi32::<0b01_00_11_10>(closest));
    closest = max(closest, _mm_shuffle_epi32::<0b10_11_00_01>(closest));
    _mm_cvtsi128_si32(closest) as u32
}

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn find_last_tag_sse2(tags: &[u32], tag: u32, limit: u32) -> Option<usize> {
    let tag_v = _mm_set1_epi32((tag ^ SIGN) as i32);
    let limit_v = _mm_set1_epi32((limit ^ SIGN) as i32);
    let mut end = tags.len();
    while end >= 4 {
        // SAFETY: the four values end at `end`, which is not past the slice,
        // and the load needs no alignment.
        let values = unsafe { _mm_loadu_si128(tags.as_ptr().add(end - 4).cast()) };
        let above = _mm_cmpgt_epi32(_mm_xor_si128(values, tag_v), limit_v);
        // Four bits for each value.
        let close = !(_mm_movemask_epi8(above) as u32) & 0xFFFF;
        if close != 0 {
            return Some(end - 4 + (close.ilog2() / 4) as usize);
        }
        end -= 4;
    }
    tags[..end].iter().rposition(|&value| value ^ tag <= limit)
}

/// As [`portable::same_tags`].
#[cfg(any(target_feature = "sse2", target_arch = "wasm32"))]
#[inline]
pub(crate) fn same_tags(tags: &[u32], tag: u32) -> u64 {
    // SAFETY: this function is there only in a build for CPUs that all have
    // SSE2, or for WebAssembly's vectors.
    unsafe { same_tags_sse2(tags, tag) }
}

#[cfg(any(target_feature = "sse2", target_arch = "wasm32"))]
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn same_tags_sse2(tags: &[u32], tag: u32) -> u64 {
    let (blocks, rest) = tags[..tags.len().min(64)].as_chunks::<8>();
    let tag_v = _mm_set1_epi32(tag as i32);
    let mut bits = portable::same_tags(rest, tag);
    for block in blocks.iter().rev() {
        // SAFETY: the block holds the 32 bytes read, and the loads need no
        // alignment.
        let (first, second) = unsafe {
            (
                _mm_loadu_si128(block.as_ptr().cast()),
                _mm_loadu_si128(block.as_ptr().add(4).cast()),
            )
        };
        let same = _mm_packs_epi32(
            _mm_cmpeq_epi32(first, tag_v),
            _mm_cmpeq_epi32(second, tag_v),
        );
        #[cfg(target_arch = "wasm32")]
        let same = movemask_epi16(same);
        #[cfg(not(target_arch = "wasm32"))]
        let same = _mm_movemask_epi8(_mm_packs_epi16(same, same)) as u64 & 0xFF;
        bits = bits << 8 | same;
    }
    bits
}

/// The number of pixels that [`short_mismatch`] compares.
#[cfg(all(target_feature = "sse2", not(target_feature = "avx2")))]
pub(super) const SHORT: usize = 12;

/// The length of the common prefix of two slices of the same length. `None` if
/// their first [`SHORT`] pixels are the same and there are more.
#[cfg(all(target_feature = "sse2", not(target_feature = "avx2")))]
#[inline]
pub(super) fn short_mismatch(array1: &[u32], array2: &[u32]) -> Option<usize> {
    let size = array1.len().min(array2.len());
    let start = size.min(SHORT);
    // SAFETY: this function is there only in a build for CPUs that all have
    // SSE2.
    let len = unsafe { sse2::vector_mismatch_sse2(&array1[..start], &array2[..start]) };
    (len < start || start == size).then_some(len)
}

/// The runs of a histogram found so far: of the sum of X and Y if `COMBINED`
/// is set, of X if not. Both have the same length.
///
/// The kernels find where a value differs from the one before, which is the
/// part that vectorizes, and give the positions to this. Its methods are always
/// inlined, so that they use the instructions of the kernel.
pub(super) struct Runs<'a, const COMBINED: bool> {
    x: &'a [u32],
    y: &'a [u32],
    /// The value of the current run and where it starts.
    prev: u32,
    i_prev: usize,
    entropy: BitEntropy,
    streaks: Streaks,
}

impl<'a, const COMBINED: bool> Runs<'a, COMBINED> {
    /// The run that starts with the first value, which there must be.
    #[inline(always)]
    pub(super) fn new(x: &'a [u32], y: &'a [u32]) -> Self {
        let mut runs = Runs {
            x,
            y,
            prev: 0,
            i_prev: 0,
            entropy: BitEntropy::default(),
            streaks: Streaks::default(),
        };
        runs.prev = runs.value(0);
        runs
    }

    #[inline(always)]
    fn value(&self, i: usize) -> u32 {
        if COMBINED {
            self.x[i].wrapping_add(self.y[i])
        } else {
            self.x[i]
        }
    }

    /// Ends the current run before the value `i`, which differs from it.
    #[inline(always)]
    fn change(&mut self, i: usize) {
        let streak = i - self.i_prev;
        add_streak(
            self.prev,
            self.i_prev,
            streak,
            &mut self.entropy,
            &mut self.streaks,
        );
        self.prev = self.value(i);
        self.i_prev = i;
    }

    /// Takes a bit for each value from `start` on, the first one the lowest,
    /// set where the value differs from the one before.
    #[inline(always)]
    pub(super) fn changes(&mut self, start: usize, mut changes: u64) {
        while changes != 0 {
            self.change(start + changes.trailing_zeros() as usize);
            changes &= changes - 1;
        }
    }

    /// Goes through the values from `start` to the end one by one.
    #[inline(always)]
    pub(super) fn rest(&mut self, start: usize) {
        for i in start..self.x.len() {
            if self.value(i) != self.prev {
                self.change(i);
            }
        }
    }

    /// Ends the last run.
    #[inline(always)]
    pub(super) fn finish(mut self, bit_entropy: &mut BitEntropy, stats: &mut Streaks) {
        let streak = self.x.len() - self.i_prev;
        add_streak(
            self.prev,
            self.i_prev,
            streak,
            &mut self.entropy,
            &mut self.streaks,
        );
        self.entropy.entropy = fast_slog2(self.entropy.sum).wrapping_sub(self.entropy.entropy);
        *bit_entropy = self.entropy;
        *stats = self.streaks;
    }
}

/// Four values of X from a position on, or of X + Y.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn load_values<const COMBINED: bool>(x: &[u32; 17], y: &[u32; 17], at: usize) -> __m128i {
    assert!(at + 4 <= 17);
    // SAFETY: the 16 bytes from `at` on are in the arrays, as just checked,
    // and the loads need no alignment.
    unsafe {
        let x = _mm_loadu_si128(x.as_ptr().add(at).cast());
        if COMBINED {
            _mm_add_epi32(x, _mm_loadu_si128(y.as_ptr().add(at).cast()))
        } else {
            x
        }
    }
}

/// All bits set for each of the four values after `at` that is the same as the
/// one before it.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn same<const COMBINED: bool>(x: &[u32; 17], y: &[u32; 17], at: usize) -> __m128i {
    _mm_cmpeq_epi32(
        load_values::<COMBINED>(x, y, at),
        load_values::<COMBINED>(x, y, at + 1),
    )
}

/// A bit for each of 16 values, the first one the lowest. The masks have all
/// or no bits set for each value.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn to_bits([a, b, c, d]: [__m128i; 4]) -> u16 {
    // The masks are 0 or -1, which packing with signed saturation keeps.
    let (low, high) = (_mm_packs_epi32(a, b), _mm_packs_epi32(c, d));
    _mm_movemask_epi8(_mm_packs_epi16(low, high)) as u16
}

/// A bit for each value but the first, set where it differs from the one
/// before.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn changes<const COMBINED: bool>(x: &[u32; 17], y: &[u32; 17]) -> u64 {
    let same = to_bits([
        same::<COMBINED>(x, y, 0),
        same::<COMBINED>(x, y, 4),
        same::<COMBINED>(x, y, 8),
        same::<COMBINED>(x, y, 12),
    ]);
    u64::from(!same)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn entropy_of_runs<const COMBINED: bool>(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut BitEntropy,
    stats: &mut Streaks,
) {
    let len = x.len().min(y.len());
    let (x, y) = (&x[..len], &y[..len]);
    if len == 0 {
        *bit_entropy = BitEntropy::default();
        *stats = Streaks::default();
        return;
    }
    let mut runs = Runs::<COMBINED>::new(x, y);
    // The values up to and with `done` are in `runs`.
    let mut done = 0;
    while let (Some(x), Some(y)) = (x[done..].first_chunk(), y[done..].first_chunk()) {
        runs.changes(done + 1, changes::<COMBINED>(x, y));
        done += 16;
    }
    if let (Some(x), Some(y)) = (x.last_chunk(), y.last_chunk()) {
        // The last 16 values, less those that were in the blocks above. There
        // are at most 15 left, so at least one is.
        let start = len - 17;
        let seen = done - start;
        runs.changes(done + 1, changes::<COMBINED>(x, y) >> seen);
    } else {
        runs.rest(done + 1);
    }
    runs.finish(bit_entropy, stats);
}

#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn combined_streaks_sse2(x: &[u32], y: &[u32]) -> Streaks {
    streaks_of_sums(x, y, _mm_setzero_si128(), |x, y, last| {
        // SAFETY: the caller has SSE2, as the target feature says.
        unsafe { compare_sums(x, y, last) }
    })
}

/// The one above with an instruction to count bits.
#[cfg(not(target_arch = "wasm32"))]
#[target_feature(enable = "sse2,popcnt")]
fn combined_streaks_popcnt(x: &[u32], y: &[u32]) -> Streaks {
    streaks_of_sums(x, y, _mm_setzero_si128(), |x, y, last| {
        // SAFETY: the caller has SSE2, as the target feature says.
        unsafe { compare_sums(x, y, last) }
    })
}

/// Which of 64 sums are the same as the one before them, and which are not
/// zero. `last` has the last sums of the block before.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn compare_sums(x: &[u32; 64], y: &[u32; 64], last: &mut __m128i) -> (u64, u64) {
    let zero = _mm_setzero_si128();
    let (mut same, mut nonzero) = (0, 0);
    for i in 0..4 {
        let x = x.as_chunks::<16>().0[i].as_chunks::<4>().0;
        let y = y.as_chunks::<16>().0[i].as_chunks::<4>().0;
        let mut sames = [zero; 4];
        let mut zeros = [zero; 4];
        for j in 0..4 {
            let sums = _mm_add_epi32(sse2::load(&x[j]), sse2::load(&y[j]));
            let before = _mm_or_si128(_mm_slli_si128::<4>(sums), _mm_srli_si128::<12>(*last));
            sames[j] = _mm_cmpeq_epi32(sums, before);
            zeros[j] = _mm_cmpeq_epi32(sums, zero);
            *last = sums;
        }
        same |= u64::from(to_bits(sames)) << (16 * i);
        nonzero |= u64::from(!to_bits(zeros)) << (16 * i);
    }
    (same, nonzero)
}
