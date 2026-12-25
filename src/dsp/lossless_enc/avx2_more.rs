//! More kernels for x86 AVX2, which libwebp has none for.

// Where the target always has these instructions, the compiler asks for no
// `unsafe` to call the functions that use them.
#![allow(unused_unsafe)]

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{
    BitEntropy, LosslessEncDsp, Streaks, avx2,
    run_counter::streaks_of_sums,
    sse2_more::{self, DIFFERENCES, Runs, SIGN},
};

/// Installs the kernels of this file.
///
/// # Safety
///
/// The CPU has AVX2 and POPCNT.
pub(super) unsafe fn init(dsp: &mut LosslessEncDsp) {
    dsp.get_entropy_unrefined = get_entropy_unrefined;
    dsp.get_combined_entropy_unrefined = get_combined_entropy_unrefined;
    dsp.closest_tag = closest_tag;
    dsp.find_last_tag = find_last_tag;
    dsp.combined_streaks = combined_streaks;
}

fn get_entropy_unrefined(x: &[u32], bit_entropy: &mut BitEntropy, stats: &mut Streaks) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // AVX2.
    unsafe { entropy_of_runs::<false>(x, x, bit_entropy, stats) }
}

fn get_combined_entropy_unrefined(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut BitEntropy,
    stats: &mut Streaks,
) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // AVX2.
    unsafe { entropy_of_runs::<true>(x, y, bit_entropy, stats) }
}

#[inline]
pub(crate) fn closest_tag(tags: &[u32], positions: &[u32], tag: u32, min_position: u32) -> u32 {
    // SAFETY: either `init` handed this function out, and its caller promises
    // AVX2, or it is called directly, in a build for CPUs that all have AVX2.
    unsafe { closest_tag_avx2(tags, positions, tag, min_position) }
}

#[inline]
pub(crate) fn find_last_tag(tags: &[u32], tag: u32, limit: u32) -> Option<usize> {
    // SAFETY: as for `closest_tag`.
    unsafe { find_last_tag_avx2(tags, tag, limit) }
}

pub(crate) fn combined_streaks(x: &[u32], y: &[u32]) -> Streaks {
    // SAFETY: as for `closest_tag`, and `init` is promised POPCNT too. A build for
    // CPUs that all have AVX2 leaves POPCNT out if they need not have it.
    unsafe { combined_streaks_avx2(x, y) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn closest_tag_avx2(tags: &[u32], positions: &[u32], tag: u32, min_position: u32) -> u32 {
    let len = tags.len().min(positions.len());
    if len < 8 {
        return sse2_more::closest_tag_sse2(tags, positions, tag, min_position);
    }
    let tag = _mm256_set1_epi32((tag ^ SIGN) as i32);
    let [below1, below2, below3, below4] = DIFFERENCES.map(|difference| {
        // SAFETY: the caller has AVX2, as the target feature says.
        unsafe { _mm256_set1_epi32((difference ^ SIGN) as i32) }
    });
    // No position is above this one, and what is compared has no sign.
    let min_position = _mm256_set1_epi32(min_position.min(1 << 28) as i32);
    let mut closest = _mm256_setzero_si256();
    let mut i = 0;
    loop {
        // SAFETY: `i + 8 <= len`, the length of the shorter slice, and the
        // loads need no alignment.
        let (tags, positions) = unsafe {
            (
                _mm256_loadu_si256(tags.as_ptr().add(i).cast()),
                _mm256_loadu_si256(positions.as_ptr().add(i).cast()),
            )
        };
        let difference = _mm256_xor_si256(tags, tag);
        // Each byte in common takes one off.
        let equal = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_cmpgt_epi32(below1, difference),
                _mm256_cmpgt_epi32(below2, difference),
            ),
            _mm256_add_epi32(
                _mm256_cmpgt_epi32(below3, difference),
                _mm256_cmpgt_epi32(below4, difference),
            ),
        );
        let value = _mm256_sub_epi32(positions, _mm256_slli_epi32::<28>(equal));
        let value = _mm256_andnot_si256(_mm256_cmpgt_epi32(min_position, positions), value);
        // The highest bit of the values is not set.
        closest = _mm256_max_epi32(value, closest);
        if i + 8 == len {
            break;
        }
        // The last block may overlap the one before.
        i = (i + 8).min(len - 8);
    }
    let closest = _mm_max_epi32(
        _mm256_castsi256_si128(closest),
        _mm256_extracti128_si256::<1>(closest),
    );
    let closest = _mm_max_epi32(closest, _mm_shuffle_epi32::<0b01_00_11_10>(closest));
    let closest = _mm_max_epi32(closest, _mm_shuffle_epi32::<0b10_11_00_01>(closest));
    _mm_cvtsi128_si32(closest) as u32
}

#[inline]
#[target_feature(enable = "avx2")]
fn find_last_tag_avx2(tags: &[u32], tag: u32, limit: u32) -> Option<usize> {
    let tag_v = _mm256_set1_epi32((tag ^ SIGN) as i32);
    let limit_v = _mm256_set1_epi32((limit ^ SIGN) as i32);
    let mut end = tags.len();
    while end >= 8 {
        // SAFETY: the eight values end at `end`, which is not past the slice,
        // and the load needs no alignment.
        let values = unsafe { _mm256_loadu_si256(tags.as_ptr().add(end - 8).cast()) };
        let above = _mm256_cmpgt_epi32(_mm256_xor_si256(values, tag_v), limit_v);
        // Four bits for each value.
        let close = !(_mm256_movemask_epi8(above) as u32);
        if close != 0 {
            return Some(end - 8 + (close.ilog2() / 4) as usize);
        }
        end -= 8;
    }
    sse2_more::find_last_tag_sse2(&tags[..end], tag, limit)
}

/// Eight values of X from a position on, or of X + Y.
#[inline]
#[target_feature(enable = "avx2")]
fn load_values<const COMBINED: bool>(x: &[u32; 33], y: &[u32; 33], at: usize) -> __m256i {
    assert!(at + 8 <= 33);
    // SAFETY: the 32 bytes from `at` on are in the arrays, as just checked,
    // and the loads need no alignment.
    unsafe {
        let x = _mm256_loadu_si256(x.as_ptr().add(at).cast());
        if COMBINED {
            _mm256_add_epi32(x, _mm256_loadu_si256(y.as_ptr().add(at).cast()))
        } else {
            x
        }
    }
}

/// All bits set for each of the eight values after `at` that is the same as
/// the one before it.
#[inline]
#[target_feature(enable = "avx2")]
fn same<const COMBINED: bool>(x: &[u32; 33], y: &[u32; 33], at: usize) -> __m256i {
    _mm256_cmpeq_epi32(
        load_values::<COMBINED>(x, y, at),
        load_values::<COMBINED>(x, y, at + 1),
    )
}

/// A bit for each of 32 values, the first one the lowest. The masks have all
/// or no bits set for each value.
#[inline]
#[target_feature(enable = "avx2")]
fn to_bits([a, b, c, d]: [__m256i; 4]) -> u32 {
    // The masks are 0 or -1, which packing with signed saturation keeps.
    let (low, high) = (_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
    let packed = _mm256_packs_epi16(low, high);
    // Packing works on each half of the vectors: the lower half holds the
    // first four values of each group of eight and the upper half the others.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    _mm256_movemask_epi8(_mm256_permutevar8x32_epi32(packed, order)) as u32
}

/// A bit for each value but the first, set where it differs from the one
/// before.
#[inline]
#[target_feature(enable = "avx2")]
fn changes<const COMBINED: bool>(x: &[u32; 33], y: &[u32; 33]) -> u64 {
    let same = to_bits([
        same::<COMBINED>(x, y, 0),
        same::<COMBINED>(x, y, 8),
        same::<COMBINED>(x, y, 16),
        same::<COMBINED>(x, y, 24),
    ]);
    u64::from(!same)
}

#[target_feature(enable = "avx2")]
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
        done += 32;
    }
    if let (Some(x), Some(y)) = (x.last_chunk(), y.last_chunk()) {
        // The last 32 values, less those that were in the blocks above. There
        // are at most 31 left, so at least one is.
        let start = len - 33;
        let seen = done - start;
        runs.changes(done + 1, changes::<COMBINED>(x, y) >> seen);
    } else {
        runs.rest(done + 1);
    }
    runs.finish(bit_entropy, stats);
}

#[cfg_attr(
    any(not(target_feature = "avx2"), target_feature = "popcnt"),
    target_feature(enable = "avx2,popcnt")
)]
#[cfg_attr(
    all(target_feature = "avx2", not(target_feature = "popcnt")),
    target_feature(enable = "avx2")
)]
fn combined_streaks_avx2(x: &[u32], y: &[u32]) -> Streaks {
    streaks_of_sums(x, y, _mm256_setzero_si256(), |x, y, last| {
        // SAFETY: the caller has AVX2, as the target feature says.
        unsafe { compare_sums(x, y, last) }
    })
}

/// Which of 64 sums are the same as the one before them, and which are not
/// zero. `last` has the last sums of the block before.
#[inline]
#[target_feature(enable = "avx2")]
fn compare_sums(x: &[u32; 64], y: &[u32; 64], last: &mut __m256i) -> (u64, u64) {
    let zero = _mm256_setzero_si256();
    let (mut same, mut nonzero) = (0, 0);
    for i in 0..2 {
        let x = x.as_chunks::<32>().0[i].as_chunks::<8>().0;
        let y = y.as_chunks::<32>().0[i].as_chunks::<8>().0;
        let mut sames = [zero; 4];
        let mut zeros = [zero; 4];
        for j in 0..4 {
            let sums = _mm256_add_epi32(avx2::load(&x[j]), avx2::load(&y[j]));
            // The upper half of the last sums and the lower one of these.
            let middle = _mm256_permute2x128_si256::<0x21>(*last, sums);
            let before = _mm256_alignr_epi8::<12>(sums, middle);
            sames[j] = _mm256_cmpeq_epi32(sums, before);
            zeros[j] = _mm256_cmpeq_epi32(sums, zero);
            *last = sums;
        }
        same |= u64::from(to_bits(sames)) << (32 * i);
        nonzero |= u64::from(!to_bits(zeros)) << (32 * i);
    }
    (same, nonzero)
}
