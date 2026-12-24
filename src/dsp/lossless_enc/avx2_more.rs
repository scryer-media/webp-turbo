//! More kernels for x86 AVX2, which libwebp has none for.

// Where the target always has these instructions, the compiler asks for no
// `unsafe` to call the functions that use them.
#![allow(unused_unsafe)]

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{BitEntropy, LosslessEncDsp, Streaks, sse2_more::Runs};

/// Installs the kernels of this file.
///
/// # Safety
///
/// The CPU has AVX2.
pub(super) unsafe fn init(dsp: &mut LosslessEncDsp) {
    dsp.get_entropy_unrefined = get_entropy_unrefined;
    dsp.get_combined_entropy_unrefined = get_combined_entropy_unrefined;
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

/// A bit for each value but the first, set where it differs from the one
/// before.
#[inline]
#[target_feature(enable = "avx2")]
fn changes<const COMBINED: bool>(x: &[u32; 33], y: &[u32; 33]) -> u64 {
    // The masks are 0 or -1, which packing with signed saturation keeps.
    let low = _mm256_packs_epi32(same::<COMBINED>(x, y, 0), same::<COMBINED>(x, y, 8));
    let high = _mm256_packs_epi32(same::<COMBINED>(x, y, 16), same::<COMBINED>(x, y, 24));
    let packed = _mm256_packs_epi16(low, high);
    // Packing works on each half of the vectors: the lower half holds the
    // first four values of each group of eight and the upper half the others.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let same = _mm256_movemask_epi8(_mm256_permutevar8x32_epi32(packed, order)) as u32;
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
