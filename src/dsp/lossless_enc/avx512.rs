//! The kernels for x86 AVX-512 (F, BW, DQ and VL), which libwebp has none for.
//!
//! What is left after the last whole vector goes through a load and a store
//! with a mask, which do not touch the memory of the elements left out.

// Where the target always has these instructions, the compiler asks for no
// `unsafe` to call the functions that use them.
#![allow(unused_unsafe)]

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{
    ARGB_BLACK, BitEntropy, LosslessEncDsp, Multipliers, Streaks, avx2, fast_slog2, sse2_more::Runs,
};

/// Installs the kernels of this file.
///
/// # Safety
///
/// The CPU has AVX-512 F, BW, DQ and VL.
pub(super) unsafe fn init(dsp: &mut LosslessEncDsp) {
    dsp.subtract_green = subtract_green;
    dsp.transform_color = transform_color;
    dsp.collect_color_blue = collect_color_blue;
    dsp.collect_color_red = collect_color_red;
    dsp.added_slog2 = added_slog2;
    dsp.shannon_entropy = shannon_entropy;
    dsp.get_entropy_unrefined = get_entropy_unrefined;
    dsp.get_combined_entropy_unrefined = get_combined_entropy_unrefined;
    dsp.add_vector = add_vector;
    dsp.add_vector_eq = add_vector_eq;
    dsp.vector_mismatch = vector_mismatch;
    dsp.bundle_color_map = bundle_color_map;
    dsp.predictors_sub = [
        predictor_sub::<0>,
        predictor_sub::<1>,
        predictor_sub::<2>,
        predictor_sub::<3>,
        predictor_sub::<4>,
        predictor_sub::<5>,
        predictor_sub::<6>,
        predictor_sub::<7>,
        predictor_sub::<8>,
        predictor_sub::<9>,
        predictor_sub::<10>,
        predictor_sub::<11>,
        predictor_sub::<12>,
        predictor_sub::<13>,
        predictor_sub::<0>, // <- padding sentinels
        predictor_sub::<0>,
    ];
}

fn subtract_green(argb_data: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe { subtract_green_avx512(argb_data) }
}

fn transform_color(m: &Multipliers, argb_data: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe { transform_color_avx512(m, argb_data) }
}

fn collect_color_blue(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_blue: i32,
    red_to_blue: i32,
    histo: &mut [u32; 256],
) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe {
        // The 256 adds red itself to the change from it, so that subtracting
        // the sum from a pixel leaves only the change.
        let mult = mk_cst_16(cst_5b(red_to_blue) + 256, cst_5b(green_to_blue));
        count_tile::<true>(argb, stride, tile_width, tile_height, mult, histo);
    }
}

fn collect_color_red(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    green_to_red: i32,
    histo: &mut [u32; 256],
) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe {
        let mult = mk_cst_16(0, cst_5b(green_to_red));
        count_tile::<false>(argb, stride, tile_width, tile_height, mult, histo);
    }
}

fn added_slog2(x: &[u32; 256], y: &[u32; 256], slog2_y: &[u64; 256]) -> u64 {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe { added_slog2_avx512(x, y, slog2_y) }
}

fn shannon_entropy(x: &[u32]) -> u64 {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe { shannon_entropy_avx512(x) }
}

fn get_entropy_unrefined(x: &[u32], bit_entropy: &mut BitEntropy, stats: &mut Streaks) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe { entropy_of_runs::<false>(x, x, bit_entropy, stats) }
}

fn get_combined_entropy_unrefined(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut BitEntropy,
    stats: &mut Streaks,
) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe { entropy_of_runs::<true>(x, y, bit_entropy, stats) }
}

fn add_vector(a: &[u32], b: &[u32], out: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe { add_vector_avx512(a, b, out) }
}

fn add_vector_eq(a: &[u32], out: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe { add_vector_eq_avx512(a, out) }
}

fn vector_mismatch(array1: &[u32], array2: &[u32]) -> usize {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe { vector_mismatch_avx512(array1, array2) }
}

fn bundle_color_map(row: &[u8], xbits: u32, dst: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe { bundle_color_map_avx512(row, xbits, dst) }
}

fn predictor_sub<const MODE: usize>(input: &[u32], upper: &[u32], out: &mut [u32]) {
    // SAFETY: only `init` hands this function out, and its caller promises
    // these features.
    unsafe { predictor_sub_avx512::<MODE>(input, upper, out) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn load(values: &[u32; 16]) -> __m512i {
    // SAFETY: the array holds the 64 bytes read, and the load needs no
    // alignment.
    unsafe { _mm512_loadu_si512(values.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn store(out: &mut [u32; 16], value: __m512i) {
    // SAFETY: the array holds the 64 bytes written, and the store needs no
    // alignment.
    unsafe { _mm512_storeu_si512(out.as_mut_ptr().cast(), value) }
}

/// A bit for each of the first `len` elements of a vector, or for all if there
/// are fewer.
#[inline]
fn first(len: usize) -> __mmask16 {
    ((1u32 << len.min(16)) - 1) as __mmask16
}

/// The values, up to 16, and zeros after them.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn load_partial(values: &[u32]) -> __m512i {
    // SAFETY: only elements within the slice are in the mask, and the others
    // are not read. The load needs no alignment.
    unsafe { _mm512_maskz_loadu_epi32(first(values.len()), values.as_ptr().cast()) }
}

/// Stores as many elements as the slice holds, up to 16.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn store_partial(out: &mut [u32], value: __m512i) {
    // SAFETY: only elements within the slice are in the mask, and the others
    // are not written. The store needs no alignment.
    unsafe { _mm512_mask_storeu_epi32(out.as_mut_ptr().cast(), first(out.len()), value) }
}

/// A signed multiplier with 5 fractional bits, such that the upper half of its
/// 32-bit product with a value shifted by 8 has none.
#[inline]
fn cst_5b(x: i32) -> i32 {
    i32::from(x as i8) << 3
}

/// Repeats a pair of 16-bit values.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn mk_cst_16(high: i32, low: i32) -> __m512i {
    _mm512_set1_epi32((high << 16) | (low & 0xFFFF))
}

//------------------------------------------------------------------------------
// Transforms

/// Moves bytes within each group of four pixels; -1 gives a zero.
macro_rules! shuffle {
    ($pixels:expr, $($index:literal),+) => {
        // The instruction takes its indices from each 128-bit lane for that
        // lane, so that no byte crosses to another.
        _mm512_shuffle_epi8($pixels, _mm512_broadcast_i32x4(_mm_setr_epi8($($index),+)))
    };
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn subtract_green_avx512(argb_data: &mut [u32]) {
    let (chunks, rest) = argb_data.as_chunks_mut::<16>();
    for pixels in chunks {
        store(pixels, green_subtracted(load(pixels)));
    }
    let last = green_subtracted(load_partial(rest));
    store_partial(rest, last);
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn green_subtracted(argb: __m512i) -> __m512i {
    let green = shuffle!(
        argb, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1
    );
    _mm512_sub_epi8(argb, green)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn transform_color_avx512(m: &Multipliers, argb_data: &mut [u32]) {
    let from_green = mk_cst_16(
        cst_5b(i32::from(m.green_to_red)),
        cst_5b(i32::from(m.green_to_blue)),
    );
    let from_red = mk_cst_16(cst_5b(i32::from(m.red_to_blue)), 0);
    let (chunks, rest) = argb_data.as_chunks_mut::<16>();
    for pixels in chunks {
        store(
            pixels,
            color_transformed(load(pixels), from_green, from_red),
        );
    }
    let last = color_transformed(load_partial(rest), from_green, from_red);
    store_partial(rest, last);
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn color_transformed(argb: __m512i, from_green: __m512i, from_red: __m512i) -> __m512i {
    // Green in the upper byte of both halves of a pixel, so that the product
    // is signed; and red in the upper byte of the upper half.
    let green = shuffle!(
        argb, -1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13
    );
    let red = _mm512_slli_epi16::<8>(argb);
    // The upper 16 bits of the products are the changes: of red and blue, and
    // of blue, which is in the upper half and has to go to the lower one.
    let changes = _mm512_mulhi_epi16(green, from_green);
    let blue_change = _mm512_srli_epi32::<16>(_mm512_mulhi_epi16(red, from_red));
    // Only their lower bytes matter.
    let changes = _mm512_add_epi8(changes, blue_change);
    let changes = _mm512_and_si512(changes, _mm512_set1_epi32(0x00FF_00FF));
    _mm512_sub_epi8(argb, changes)
}

//------------------------------------------------------------------------------
// Cross-colour histograms

/// The new blue of each pixel if `BLUE` is set, or its new red, in the lowest
/// byte of the pixel; the other bytes have no meaning.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn new_color<const BLUE: bool>(argb: __m512i, mult: __m512i) -> __m512i {
    if BLUE {
        // Green in the upper byte of the lower half, red in that of the upper.
        let colors = shuffle!(
            argb, -1, 1, -1, 2, -1, 5, -1, 6, -1, 9, -1, 10, -1, 13, -1, 14
        );
        // The lower halves are the blue less the change from green. The lower
        // bytes of the upper ones are minus the change from red.
        let new = _mm512_sub_epi16(argb, _mm512_mulhi_epi16(colors, mult));
        _mm512_add_epi16(new, _mm512_srli_epi32::<16>(new))
    } else {
        // The upper half of each pixel is zero, so the sum of the products is
        // that of the lower half, 32 bits wide. Its upper half is the change.
        let green = _mm512_and_si512(argb, _mm512_set1_epi32(0x0000_FF00));
        let change = _mm512_madd_epi16(green, mult);
        _mm512_srli_epi32::<16>(_mm512_sub_epi16(argb, change))
    }
}

/// Adds the new blue or red of the pixels of a tile to a histogram.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn count_tile<const BLUE: bool>(
    argb: &[u32],
    stride: usize,
    tile_width: usize,
    tile_height: usize,
    mult: __m512i,
    histo: &mut [u32; 256],
) {
    let rows = Rows {
        argb,
        stride,
        width: tile_width,
        height: tile_height,
    };
    // Values next to each other go to separate histograms where there are
    // enough of them: an increment of a count that was just stored has to wait
    // for it.
    match tile_width * tile_height {
        ..256 => count_rows::<BLUE, 1>(rows, mult, std::array::from_mut(histo)),
        256..1024 => {
            let mut parts = [[0; 256]; 2];
            count_rows::<BLUE, 2>(rows, mult, &mut parts);
            for part in &parts {
                add_vector_eq_avx512(part, histo);
            }
        }
        1024.. => {
            let mut parts = [[0; 256]; 4];
            count_rows::<BLUE, 4>(rows, mult, &mut parts);
            for part in &parts {
                add_vector_eq_avx512(part, histo);
            }
        }
    }
}

struct Rows<'a> {
    argb: &'a [u32],
    stride: usize,
    width: usize,
    height: usize,
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn count_rows<const BLUE: bool, const PARTS: usize>(
    rows: Rows<'_>,
    mult: __m512i,
    parts: &mut [[u32; 256]; PARTS],
) {
    for row in rows.argb.chunks(rows.stride).take(rows.height) {
        let (chunks, rest) = row[..rows.width].as_chunks::<16>();
        for pixels in chunks {
            let values = low_bytes(new_color::<BLUE>(load(pixels), mult));
            for (i, value) in values.into_iter().enumerate() {
                parts[i % PARTS][usize::from(value)] += 1;
            }
        }
        if !rest.is_empty() {
            let values = low_bytes(new_color::<BLUE>(load_partial(rest), mult));
            for (i, &value) in values.iter().take(rest.len()).enumerate() {
                parts[i % PARTS][usize::from(value)] += 1;
            }
        }
    }
}

/// The lowest byte of each element.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn low_bytes(values: __m512i) -> [u8; 16] {
    let mut bytes = [0; 16];
    // This conversion drops the upper bits, with no saturation.
    // SAFETY: the array holds the 16 bytes written, and the store needs no
    // alignment.
    unsafe { _mm_storeu_si128(bytes.as_mut_ptr().cast(), _mm512_cvtepi32_epi8(values)) }
    bytes
}

//------------------------------------------------------------------------------
// Entropy

/// A bit for each of 64 counts, set where it is not zero.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn nonzero_mask(counts: &[u32; 64]) -> u64 {
    let mut mask = 0;
    for (i, counts) in counts.as_chunks::<16>().0.iter().enumerate() {
        let counts = load(counts);
        mask |= u64::from(_mm512_test_epi32_mask(counts, counts)) << (16 * i);
    }
    mask
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn added_slog2_avx512(x: &[u32; 256], y: &[u32; 256], slog2_y: &[u64; 256]) -> u64 {
    let mut sum = 0u64;
    let y = y.as_chunks::<64>().0;
    let slog2_y = slog2_y.as_chunks::<64>().0;
    for ((x, y), slog2_y) in x.as_chunks::<64>().0.iter().zip(y).zip(slog2_y) {
        let mut mask = nonzero_mask(x);
        while mask != 0 {
            let j = mask.trailing_zeros() as usize % 64;
            sum = sum
                .wrapping_add(fast_slog2(x[j]))
                .wrapping_add(fast_slog2(x[j].wrapping_add(y[j])))
                .wrapping_sub(slog2_y[j]);
            mask &= mask - 1;
        }
    }
    sum
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn shannon_entropy_avx512(x: &[u32]) -> u64 {
    let mut slog2 = 0u64;
    let mut sum = 0u32;
    let (chunks, rest) = x.as_chunks::<64>();
    for x in chunks {
        let mut mask = nonzero_mask(x);
        while mask != 0 {
            let value = x[mask.trailing_zeros() as usize % 64];
            sum = sum.wrapping_add(value);
            slog2 = slog2.wrapping_add(fast_slog2(value));
            mask &= mask - 1;
        }
    }
    for &value in rest {
        // The term of a zero is zero.
        sum = sum.wrapping_add(value);
        slog2 = slog2.wrapping_add(fast_slog2(value));
    }
    fast_slog2(sum).wrapping_sub(slog2)
}

/// A bit for each value of X but the first, or of X + Y if `COMBINED` is set,
/// where it differs from the one before. There are 65 values at most.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn last_changes<const COMBINED: bool>(x: &[u32], y: &[u32]) -> u64 {
    let len = x.len() - 1;
    let mut changes = 0;
    for start in (0..len).step_by(16) {
        let end = len.min(start + 16);
        let mut before = load_partial(&x[start..end]);
        let mut values = load_partial(&x[start + 1..=end]);
        if COMBINED {
            before = _mm512_add_epi32(before, load_partial(&y[start..end]));
            values = _mm512_add_epi32(values, load_partial(&y[start + 1..=end]));
        }
        // Past the end, both are zero and equal.
        changes |= u64::from(_mm512_cmpneq_epi32_mask(before, values)) << start;
    }
    changes
}

/// The same for 65 values.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn changes<const COMBINED: bool>(x: &[u32; 65], y: &[u32; 65]) -> u64 {
    let before = x[..64].as_chunks::<16>().0.iter();
    let before = before.zip(y[..64].as_chunks::<16>().0);
    let values = x[1..].as_chunks::<16>().0.iter();
    let values = values.zip(y[1..].as_chunks::<16>().0);
    let mut changes = 0;
    for (i, ((x0, y0), (x1, y1))) in before.zip(values).enumerate() {
        let (mut before, mut values) = (load(x0), load(x1));
        if COMBINED {
            before = _mm512_add_epi32(before, load(y0));
            values = _mm512_add_epi32(values, load(y1));
        }
        changes |= u64::from(_mm512_cmpneq_epi32_mask(before, values)) << (16 * i);
    }
    changes
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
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
        done += 64;
    }
    runs.changes(done + 1, last_changes::<COMBINED>(&x[done..], &y[done..]));
    runs.finish(bit_entropy, stats);
}

//------------------------------------------------------------------------------
// Vectors

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn add_vector_avx512(a: &[u32], b: &[u32], out: &mut [u32]) {
    let size = out.len().min(a.len()).min(b.len());
    let (a, a_rest) = a[..size].as_chunks::<16>();
    let (b, b_rest) = b[..size].as_chunks::<16>();
    let (out, out_rest) = out[..size].as_chunks_mut::<16>();
    for ((a, b), out) in a.iter().zip(b).zip(out) {
        store(out, _mm512_add_epi32(load(a), load(b)));
    }
    let last = _mm512_add_epi32(load_partial(a_rest), load_partial(b_rest));
    store_partial(out_rest, last);
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn add_vector_eq_avx512(a: &[u32], out: &mut [u32]) {
    let size = out.len().min(a.len());
    let (a, a_rest) = a[..size].as_chunks::<16>();
    let (out, out_rest) = out[..size].as_chunks_mut::<16>();
    for (a, out) in a.iter().zip(out) {
        let sum = _mm512_add_epi32(load(a), load(out));
        store(out, sum);
    }
    let last = _mm512_add_epi32(load_partial(a_rest), load_partial(out_rest));
    store_partial(out_rest, last);
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn vector_mismatch_avx512(array1: &[u32], array2: &[u32]) -> usize {
    let length = array1.len().min(array2.len());
    let (chunks1, rest1) = array1[..length].as_chunks::<16>();
    let (chunks2, rest2) = array2[..length].as_chunks::<16>();
    let mut match_len = 0;
    for (values1, values2) in chunks1.iter().zip(chunks2) {
        let different = _mm512_cmpneq_epi32_mask(load(values1), load(values2));
        if different != 0 {
            return match_len + different.trailing_zeros() as usize;
        }
        match_len += 16;
    }
    // Past the end, both are zero and equal.
    let different = _mm512_cmpneq_epi32_mask(load_partial(rest1), load_partial(rest2));
    if different != 0 {
        match_len + different.trailing_zeros() as usize
    } else {
        length
    }
}

/// Packs 1, 2, 4 or 8 palette indices into the green of each pixel, the first
/// one in its lowest bits.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn bundle_color_map_avx512(row: &[u8], xbits: u32, dst: &mut [u32]) {
    let black = _mm512_set1_epi32(ARGB_BLACK as i32);
    // 16 pixels of output for each step, or 8 of one-bit indices.
    let done = match xbits {
        0 => {
            let (chunks, _) = row.as_chunks::<16>();
            for (indices, dst) in chunks.iter().zip(dst.as_chunks_mut::<16>().0) {
                // SAFETY: the array holds the 16 bytes read, and the load needs
                // no alignment.
                let indices = unsafe { _mm_loadu_si128(indices.as_ptr().cast()) };
                let green = _mm512_slli_epi32::<8>(_mm512_cvtepu8_epi32(indices));
                store(dst, _mm512_or_si512(green, black));
            }
            chunks.len() * 16
        }
        1 => {
            let (chunks, _) = row.as_chunks::<32>();
            let multiplier = _mm256_set1_epi16(0x0110);
            let mask = _mm256_set1_epi16(0xFF00_u16 as i16);
            for (indices, dst) in chunks.iter().zip(dst.as_chunks_mut::<16>().0) {
                // SAFETY: the array holds the 32 bytes read, and the load needs
                // no alignment.
                let indices = unsafe { _mm256_loadu_si256(indices.as_ptr().cast()) };
                // From 0x0b0a to 0xba00: the product is a << 8 | a << 4 | b << 12,
                // and what is beyond 16 bits is zero, as an index has 4 bits.
                let green = _mm256_and_si256(_mm256_mullo_epi16(indices, multiplier), mask);
                // In order, where unpacking would work on each lane.
                let green = _mm512_cvtepu16_epi32(green);
                store(dst, _mm512_or_si512(green, black));
            }
            chunks.len() * 32
        }
        2 => {
            let (chunks, _) = row.as_chunks::<64>();
            let multiplier = _mm512_set1_epi16(0x0104);
            let mask = _mm512_set1_epi16(0x0F00);
            for (indices, dst) in chunks.iter().zip(dst.as_chunks_mut::<16>().0) {
                // SAFETY: the array holds the 64 bytes read, and the load needs
                // no alignment.
                let indices = unsafe { _mm512_loadu_si512(indices.as_ptr().cast()) };
                // The first two indices to the lowest 4 bits of green, and the
                // other two to the lowest 4 bits of alpha.
                let pairs = _mm512_and_si512(_mm512_mullo_epi16(indices, multiplier), mask);
                // The latter from there to the upper bits of green. What is
                // left in alpha is covered by the black.
                let green = _mm512_or_si512(pairs, _mm512_srli_epi32::<12>(pairs));
                store(dst, _mm512_or_si512(green, black));
            }
            chunks.len() * 64
        }
        _ => {
            debug_assert_eq!(xbits, 3);
            let (chunks, _) = row.as_chunks::<64>();
            let one = _mm512_set1_epi8(1);
            for (indices, dst) in chunks.iter().zip(dst.as_chunks_mut::<8>().0) {
                // SAFETY: the array holds the 64 bytes read, and the load needs
                // no alignment.
                let indices = unsafe { _mm512_loadu_si512(indices.as_ptr().cast()) };
                let bits = _mm512_test_epi8_mask(indices, one);
                for (dst, bits) in dst.iter_mut().zip(bits.to_le_bytes()) {
                    *dst = ARGB_BLACK | (u32::from(bits) << 8);
                }
            }
            chunks.len() * 64
        }
    };
    if done < row.len() {
        avx2::bundle_color_map_avx2(&row[done..], xbits, &mut dst[done >> xbits..]);
    }
}

//------------------------------------------------------------------------------
// Predictors

/// `(a + b) >> 1` for each byte.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn average2(a: __m512i, b: __m512i) -> __m512i {
    // The instruction rounds up, so subtract the lowest bit of the sum. That is
    // (a ^ b) & 1: bits 3 and 5 of the truth table, for 0, 1, 1 and 1, 0, 1.
    let odd = _mm512_ternarylogic_epi32::<0x28>(a, b, _mm512_set1_epi8(1));
    _mm512_sub_epi8(_mm512_avg_epu8(a, b), odd)
}

/// The absolute differences of bytes, added in pairs to 16 bits.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn abs_diff_pairs(a: __m512i, b: __m512i) -> __m512i {
    // One of the two is zero, the other the difference.
    let diff = _mm512_or_si512(_mm512_subs_epu8(a, b), _mm512_subs_epu8(b, a));
    // The first operand is the unsigned one. The sums are at most 510, far from
    // where they would saturate.
    _mm512_maddubs_epi16(diff, _mm512_set1_epi8(1))
}

/// The one of left and top that is farther from top left than the other is.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn select(left: __m512i, top_left: __m512i, top: __m512i) -> __m512i {
    let left_diff = abs_diff_pairs(left, top_left);
    let top_diff = abs_diff_pairs(top, top_left);
    // Signed, from -510 to 510, and added in pairs to 32 bits.
    let diff = _mm512_madd_epi16(_mm512_sub_epi16(left_diff, top_diff), _mm512_set1_epi16(1));
    let use_left = _mm512_cmpgt_epi32_mask(diff, _mm512_setzero_si512());
    _mm512_mask_blend_epi32(use_left, top, left)
}

/// `left + top - top_left`, each byte held to 0..=255.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn clamped_add_subtract_full(left: __m512i, top_left: __m512i, top: __m512i) -> __m512i {
    let zero = _mm512_setzero_si512();
    // Unpacking and packing work on each lane alike, which leaves the bytes
    // where they were.
    let low = _mm512_sub_epi16(
        _mm512_add_epi16(
            _mm512_unpacklo_epi8(left, zero),
            _mm512_unpacklo_epi8(top, zero),
        ),
        _mm512_unpacklo_epi8(top_left, zero),
    );
    let high = _mm512_sub_epi16(
        _mm512_add_epi16(
            _mm512_unpackhi_epi8(left, zero),
            _mm512_unpackhi_epi8(top, zero),
        ),
        _mm512_unpackhi_epi8(top_left, zero),
    );
    // From signed values, -255 to 510, to unsigned bytes with saturation.
    _mm512_packus_epi16(low, high)
}

/// `average + (average - top_left) / 2` for 16-bit values.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn add_subtract_half(average: __m512i, top_left: __m512i) -> __m512i {
    let diff = _mm512_sub_epi16(average, top_left);
    // The shift rounds down. One more for negative values makes it round
    // towards zero, as the division does.
    let diff = _mm512_add_epi16(diff, _mm512_srli_epi16::<15>(diff));
    _mm512_add_epi16(average, _mm512_srai_epi16::<1>(diff))
}

/// The average of left and top, plus half of what it is above top left, each
/// byte held to 0..=255.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn clamped_add_subtract_half(left: __m512i, top_left: __m512i, top: __m512i) -> __m512i {
    let zero = _mm512_setzero_si512();
    let average = average2(left, top);
    let low = add_subtract_half(
        _mm512_unpacklo_epi8(average, zero),
        _mm512_unpacklo_epi8(top_left, zero),
    );
    let high = add_subtract_half(
        _mm512_unpackhi_epi8(average, zero),
        _mm512_unpackhi_epi8(top_left, zero),
    );
    _mm512_packus_epi16(low, high)
}

/// The prediction `MODE` from the pixels to the left, above to the left,
/// above, and above to the right.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn predictor<const MODE: usize>(l: __m512i, tl: __m512i, t: __m512i, tr: __m512i) -> __m512i {
    match MODE {
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => average2(average2(l, tr), t),
        6 => average2(l, tl),
        7 => average2(l, t),
        8 => average2(tl, t),
        9 => average2(t, tr),
        10 => average2(average2(l, tl), average2(t, tr)),
        11 => select(l, tl, t),
        12 => clamped_add_subtract_full(l, tl, t),
        13 => clamped_add_subtract_half(l, tl, t),
        _ => _mm512_set1_epi32(ARGB_BLACK as i32),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn predictor_sub_avx512<const MODE: usize>(input: &[u32], upper: &[u32], out: &mut [u32]) {
    let num_pixels = out.len();
    let left = &input[..num_pixels];
    // The first two predictors do not use the row above, which may be missing.
    let (top_left, top, top_right) = if MODE < 2 {
        (left, left, left)
    } else {
        (
            &upper[..num_pixels],
            &upper[1..=num_pixels],
            &upper[2..num_pixels + 2],
        )
    };
    let (out, out_rest) = out.as_chunks_mut::<16>();
    let (src, src_rest) = input[1..=num_pixels].as_chunks::<16>();
    let (left, left_rest) = left.as_chunks::<16>();
    let (top_left, top_left_rest) = top_left.as_chunks::<16>();
    let (top, top_rest) = top.as_chunks::<16>();
    let (top_right, top_right_rest) = top_right.as_chunks::<16>();
    let neighbours = left.iter().zip(top_left).zip(top.iter().zip(top_right));
    for ((out, src), ((l, tl), (t, tr))) in out.iter_mut().zip(src).zip(neighbours) {
        let pred = predictor::<MODE>(load(l), load(tl), load(t), load(tr));
        store(out, _mm512_sub_epi8(load(src), pred));
    }
    if !out_rest.is_empty() {
        let pred = predictor::<MODE>(
            load_partial(left_rest),
            load_partial(top_left_rest),
            load_partial(top_rest),
            load_partial(top_right_rest),
        );
        let residual = _mm512_sub_epi8(load_partial(src_rest), pred);
        store_partial(out_rest, residual);
    }
}
