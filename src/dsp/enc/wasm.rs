// Ported from libwebp 1.6.0 (4fa2191): src/dsp/enc_neon.c, src/dsp/enc_sse2.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// Copyright 2012 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust and to the instructions of
// WebAssembly; pointers became slices; bounds are checked once for a block; the
// transforms and the texture distortion take two blocks at a time; the predictions
// of a 4x4 block are tried two at a time, and the source is transformed once for all
// of them; only the bins of a histogram that matter are counted; the chroma
// predictions are new; the quantisation of two blocks counts their levels.

//! The lossy encoder's kernels for WebAssembly's `simd128` that take most of the
//! time there. What is not here comes from the SSE kernels, by way of
//! `sse_on_wasm.rs`.
//!
//! The transforms have the shape of those in `neon.rs`: two blocks side by side,
//! a register for each row. The sums of products use the one instruction that
//! WebAssembly has for them, and products that keep all their bits the widening
//! ones.

use std::arch::wasm32::*;
use std::mem::MaybeUninit;

use super::sse2::{K1, K2, ftransform, itransform_one, next_blocks};
use super::*;

//------------------------------------------------------------------------------
// Memory

#[inline(always)]
fn load16(src: &[u8]) -> v128 {
    let src = &src[..16];
    // SAFETY: `src` is 16 bytes, and the load takes any alignment.
    unsafe { v128_load(src.as_ptr().cast()) }
}

#[inline(always)]
fn store16(dst: &mut [u8], v: v128) {
    let dst = &mut dst[..16];
    // SAFETY: `dst` is 16 writable bytes, and the store takes any alignment.
    unsafe { v128_store(dst.as_mut_ptr().cast(), v) }
}

/// Eight bytes, and zeros above them.
#[inline(always)]
fn load8(src: &[u8]) -> v128 {
    let src = &src[..8];
    // SAFETY: `src` is 8 bytes, and the load takes any alignment.
    unsafe { v128_load64_zero(src.as_ptr().cast()) }
}

/// Eight bytes as 16-bit values.
#[inline(always)]
fn load8_wide(src: &[u8]) -> v128 {
    let src = &src[..8];
    // SAFETY: `src` is 8 bytes, and the load takes any alignment.
    unsafe { u16x8_load_extend_u8x8(src.as_ptr()) }
}

/// The low eight bytes of `v`.
#[inline(always)]
fn store8(dst: &mut [u8], v: v128) {
    let dst = &mut dst[..8];
    // SAFETY: `dst` is 8 writable bytes, and the store takes any alignment.
    unsafe { v128_store64_lane::<0>(v, dst.as_mut_ptr().cast()) }
}

#[inline(always)]
fn load_s16(src: &[i16]) -> v128 {
    let src = &src[..8];
    // SAFETY: `src` is 16 bytes, and the load takes any alignment.
    unsafe { v128_load(src.as_ptr().cast()) }
}

#[inline(always)]
fn store_s16(dst: &mut [i16], v: v128) {
    let dst = &mut dst[..8];
    // SAFETY: `dst` is 16 writable bytes, and the store takes any alignment.
    unsafe { v128_store(dst.as_mut_ptr().cast(), v) }
}

#[inline(always)]
fn load_u16(src: &[u16]) -> v128 {
    let src = &src[..8];
    // SAFETY: `src` is 16 bytes, and the load takes any alignment.
    unsafe { v128_load(src.as_ptr().cast()) }
}

#[inline(always)]
fn load_u32(src: &[u32]) -> v128 {
    let src = &src[..4];
    // SAFETY: `src` is 16 bytes, and the load takes any alignment.
    unsafe { v128_load(src.as_ptr().cast()) }
}

/// Four rows of eight samples as 16-bit values, with the stride `BPS`.
#[inline(always)]
fn load4x8(src: &[u8]) -> [v128; 4] {
    let src = &src[..3 * BPS + 8];
    let row = |y: usize| load8_wide(&src[y * BPS..]);
    [row(0), row(1), row(2), row(3)]
}

/// The rows of a 4x4 block, each twice in its register.
#[inline(always)]
fn load4x4_twice(src: &[u8]) -> [v128; 4] {
    let src = &src[..3 * BPS + 4];
    let row = |y: usize| {
        let row = &src[y * BPS..][..4];
        // SAFETY: `row` is 4 bytes, and the load takes any alignment.
        unsafe { v128_load32_splat(row.as_ptr().cast()) }
    };
    [row(0), row(1), row(2), row(3)]
}

//------------------------------------------------------------------------------
// Transforms

/// Transposes two 4x4 blocks that are side by side.
#[inline(always)]
fn transpose(v: [v128; 4]) -> [v128; 4] {
    let a = i16x8_shuffle::<0, 8, 2, 10, 4, 12, 6, 14>(v[0], v[1]);
    let b = i16x8_shuffle::<1, 9, 3, 11, 5, 13, 7, 15>(v[0], v[1]);
    let c = i16x8_shuffle::<0, 8, 2, 10, 4, 12, 6, 14>(v[2], v[3]);
    let d = i16x8_shuffle::<1, 9, 3, 11, 5, 13, 7, 15>(v[2], v[3]);
    [
        i32x4_shuffle::<0, 4, 2, 6>(a, c),
        i32x4_shuffle::<0, 4, 2, 6>(b, d),
        i32x4_shuffle::<1, 5, 3, 7>(a, c),
        i32x4_shuffle::<1, 5, 3, 7>(b, d),
    ]
}

/// The low halves of both.
#[inline(always)]
fn zip_low(a: v128, b: v128) -> v128 {
    i64x2_shuffle::<0, 2>(a, b)
}

/// The high halves of both.
#[inline(always)]
fn zip_high(a: v128, b: v128) -> v128 {
    i64x2_shuffle::<1, 3>(a, b)
}

/// The high halves of the eight 32-bit values of both.
#[inline(always)]
fn high_halves(a: v128, b: v128) -> v128 {
    i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(a, b)
}

/// `(a * b) >> 16`, signed.
#[inline(always)]
fn mul_high(a: v128, b: v128) -> v128 {
    high_halves(i32x4_extmul_low_i16x8(a, b), i32x4_extmul_high_i16x8(a, b))
}

/// The rows of the coefficients of two blocks, side by side.
#[inline(always)]
fn load_two_blocks(input: &[i16]) -> [v128; 4] {
    let input = &input[..32];
    let (a01, a23) = (load_s16(input), load_s16(&input[8..]));
    let (b01, b23) = (load_s16(&input[16..]), load_s16(&input[24..]));
    [
        zip_low(a01, b01),
        zip_high(a01, b01),
        zip_low(a23, b23),
        zip_high(a23, b23),
    ]
}

/// Stores the rows of two blocks side by side as one block after the other.
#[inline(always)]
fn store_two_blocks(rows: [v128; 4], out: &mut [i16]) {
    let out = &mut out[..32];
    store_s16(out, zip_low(rows[0], rows[1]));
    store_s16(&mut out[8..], zip_low(rows[2], rows[3]));
    store_s16(&mut out[16..], zip_high(rows[0], rows[1]));
    store_s16(&mut out[24..], zip_high(rows[2], rows[3]));
}

/// The inverse transform of two blocks side by side added to their predictions, all
/// in rows of 16-bit values.
#[inline(always)]
fn itransform_rows(preds: [v128; 4], input: [v128; 4]) -> [v128; 4] {
    // See `sse2.rs` for the factors.
    let (k1, k2) = (i16x8_splat(K1), i16x8_splat(K2));
    let pass = |v: [v128; 4]| {
        let mul1 = |v: v128| i16x8_add(v, mul_high(v, k1));
        let mul2 = |v: v128| i16x8_add(v, mul_high(v, k2));
        let a = i16x8_add(v[0], v[2]);
        let b = i16x8_sub(v[0], v[2]);
        let c = i16x8_sub(mul2(v[1]), mul1(v[3]));
        let d = i16x8_add(mul1(v[1]), mul2(v[3]));
        transpose([
            i16x8_add(a, d),
            i16x8_add(b, c),
            i16x8_sub(b, c),
            i16x8_sub(a, d),
        ])
    };
    let v = pass(input);
    let rows = pass([i16x8_add(v[0], i16x8_splat(4)), v[1], v[2], v[3]]);
    let add = |y: usize| i16x8_add(preds[y], i16x8_shr(rows[y], 3));
    [add(0), add(1), add(2), add(3)]
}

fn itransform(reference: &[u8], input: &[i16], dst: &mut [u8], do_two: bool) {
    if !do_two {
        return itransform_one(reference, input, dst);
    }
    let rows = itransform_rows(load4x8(reference), load_two_blocks(input));
    let dst = &mut dst[..3 * BPS + 8];
    let (top, bottom) = (
        u8x16_narrow_i16x8(rows[0], rows[1]),
        u8x16_narrow_i16x8(rows[2], rows[3]),
    );
    store8(dst, top);
    store8(&mut dst[BPS..], zip_high(top, top));
    store8(&mut dst[2 * BPS..], bottom);
    store8(&mut dst[3 * BPS..], zip_high(bottom, bottom));
}

/// Transforms the differences of two blocks side by side and their predictions,
/// all in rows of 16-bit values.
#[inline(always)]
fn ftransform_rows(src: [v128; 4], reference: [v128; 4]) -> [v128; 4] {
    let butterfly = |v: [v128; 4]| {
        [
            i16x8_add(v[0], v[3]),
            i16x8_add(v[1], v[2]),
            i16x8_sub(v[1], v[2]),
            i16x8_sub(v[0], v[3]),
        ]
    };
    // a2 * 2217 + a3 * 5352 and a3 * 2217 - a2 * 5352, each plus a rounding.
    let rotate = |a2: v128, a3: v128, rounding: [i32; 2]| {
        let low = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a2, a3);
        let high = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a2, a3);
        let sums = |k: v128, rounding: i32| {
            let rounding = i32x4_splat(rounding);
            [low, high].map(|v| i32x4_add(i32x4_dot_i16x8(v, k), rounding))
        };
        let plus = i16x8(2217, 5352, 2217, 5352, 2217, 5352, 2217, 5352);
        let minus = i16x8(-5352, 2217, -5352, 2217, -5352, 2217, -5352, 2217);
        [sums(plus, rounding[0]), sums(minus, rounding[1])]
    };

    // First pass
    let row = |y: usize| i16x8_sub(src[y], reference[y]);
    let [a0, a1, a2, a3] = butterfly(transpose([row(0), row(1), row(2), row(3)]));
    let descale =
        |[low, high]: [v128; 2]| i16x8_narrow_i32x4(i32x4_shr(low, 9), i32x4_shr(high, 9));
    let [sum, difference] = rotate(a2, a3, [1812, 937]);
    let v = transpose([
        i16x8_shl(i16x8_add(a0, a1), 3),
        descale(sum),
        i16x8_shl(i16x8_sub(a0, a1), 3),
        descale(difference),
    ]);

    // Second pass
    let [a0, a1, a2, a3] = butterfly(v);
    let a0 = i16x8_add(a0, i16x8_splat(7));
    // The 1 << 16 is for the 1 that is added unless a3 is 0: the comparison takes
    // it off again if it is.
    let [sum, difference] = rotate(a2, a3, [12000 + (1 << 16), 51000]);
    let is_zero = i16x8_eq(a3, i16x8_splat(0));
    [
        i16x8_shr(i16x8_add(a0, a1), 4),
        i16x8_add(high_halves(sum[0], sum[1]), is_zero),
        i16x8_shr(i16x8_sub(a0, a1), 4),
        high_halves(difference[0], difference[1]),
    ]
}

fn ftransform2(src: &[u8], reference: &[u8], out: &mut [i16]) {
    store_two_blocks(ftransform_rows(load4x8(src), load4x8(reference)), out);
}

//------------------------------------------------------------------------------
// Compute susceptibility based on DCT-coeff histograms.

/// The bins of the coefficients of up to two blocks in each register. The order of
/// the coefficients does not matter.
struct AllBins {
    bins: [MaybeUninit<v128>; DSP_SCAN.len()],
    len: usize,
}

impl AllBins {
    #[inline(always)]
    fn new() -> Self {
        AllBins {
            bins: [MaybeUninit::uninit(); DSP_SCAN.len()],
            len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, bins: v128) {
        self.bins[self.len].write(bins);
        self.len += 1;
    }

    #[inline(always)]
    fn get(&self) -> &[v128] {
        let bins = &self.bins[..self.len];
        // SAFETY: `push` alone changes `len`, and it writes each entry below it. A
        // `MaybeUninit` has the layout of what is in it.
        unsafe { std::slice::from_raw_parts(bins.as_ptr().cast(), bins.len()) }
    }
}

fn collect_histogram(
    reference: &[u8],
    pred: &[u8],
    start_block: usize,
    end_block: usize,
) -> Vp8Histogram {
    let mut all = AllBins::new();
    let mut last = u8x16_splat(0);
    // min(abs(v) >> 3, MAX_COEFF_THRESH) of sixteen coefficients
    let mut add = |low: v128, high: v128| {
        let [low, high] = [low, high].map(|v| u16x8_shr(i16x8_abs(v), 3));
        let bins = u8x16_min(
            u8x16_narrow_i16x8(low, high),
            u8x16_splat(MAX_COEFF_THRESH as u8),
        );
        last = u8x16_max(last, bins);
        all.push(bins);
    };
    let mut blocks = &DSP_SCAN[start_block..end_block];
    while let Some((scan, two)) = next_blocks(&mut blocks) {
        let (reference, pred) = (&reference[scan..], &pred[scan..]);
        if two {
            let rows = ftransform_rows(load4x8(reference), load4x8(pred));
            add(rows[0], rows[1]);
            add(rows[2], rows[3]);
        } else {
            let mut out = [0; 16];
            ftransform(reference, pred, &mut out);
            add(load_s16(&out), load_s16(&out[8..]));
        }
    }
    let mut lanes = [0; 16];
    store16(&mut lanes, last);
    let last_bin = lanes.into_iter().fold(0, u8::max);

    let bins = all.get();
    if bins.is_empty() {
        return set_histogram_data(&[0; MAX_COEFF_THRESH + 1]);
    }
    // See `Bins::histogram`.
    let mut max_value = 0;
    let mut left = 16 * bins.len() as i32;
    for bin in 0..=last_bin {
        let bin = u8x16_splat(bin);
        // Each match is -1.
        let matches = bins.iter().fold(u8x16_splat(0), |sum, &bins| {
            i8x16_sub(sum, i8x16_eq(bins, bin))
        });
        let value = sum_bytes(matches);
        max_value = max_value.max(value);
        left -= value;
        if left <= max_value {
            break;
        }
    }
    Vp8Histogram {
        max_value,
        last_non_zero: last_bin.into(),
    }
}

/// The sum of 16 bytes.
#[inline(always)]
fn sum_bytes(v: v128) -> i32 {
    sum_i32(u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(v)))
}

#[inline(always)]
fn sum_i32(v: v128) -> i32 {
    let v = i32x4_add(v, i64x2_shuffle::<1, 0>(v, v));
    i32x4_extract_lane::<0>(v).wrapping_add(i32x4_extract_lane::<1>(v))
}

/// The sums of the lanes 0 and 1, and of 2 and 3.
#[inline(always)]
fn sum_pairs(v: v128) -> [i32; 2] {
    let v = i32x4_add(v, i32x4_shuffle::<1, 0, 3, 2>(v, v));
    [i32x4_extract_lane::<0>(v), i32x4_extract_lane::<2>(v)]
}

//------------------------------------------------------------------------------
// Metrics

/// The absolute differences of 16 bytes.
#[inline(always)]
fn abs_diff(a: v128, b: v128) -> v128 {
    v128_or(u8x16_sub_sat(a, b), u8x16_sub_sat(b, a))
}

/// The sums of the squares of each four of 16 bytes.
#[inline(always)]
fn squares(v: v128) -> v128 {
    i32x4_add(
        u32x4_extadd_pairwise_u16x8(u16x8_extmul_low_u8x16(v, v)),
        u32x4_extadd_pairwise_u16x8(u16x8_extmul_high_u8x16(v, v)),
    )
}

#[inline(always)]
fn sse_16xn<const HEIGHT: usize>(a: &[u8], b: &[u8]) -> i32 {
    let len = (HEIGHT - 1) * BPS + 16;
    let (a, b) = (&a[..len], &b[..len]);
    let mut sum = i32x4_splat(0);
    for y in 0..HEIGHT {
        let diff = abs_diff(load16(&a[y * BPS..]), load16(&b[y * BPS..]));
        sum = i32x4_add(sum, squares(diff));
    }
    sum_i32(sum)
}

/// The weights of the spectral distortion, each row twice in its register.
#[inline(always)]
fn load_weights(w: &[u16; 16]) -> [v128; 4] {
    let (w0, w8) = (load_u16(w), load_u16(&w[8..]));
    [
        zip_low(w0, w0),
        zip_high(w0, w0),
        zip_low(w8, w8),
        zip_high(w8, w8),
    ]
}

/// The absolute values of the Hadamard transforms of two blocks side by side.
#[inline(always)]
fn hadamard(rows: [v128; 4]) -> [v128; 4] {
    let pass = |v: [v128; 4]| {
        let a0 = i16x8_add(v[0], v[2]);
        let a1 = i16x8_add(v[1], v[3]);
        let a2 = i16x8_sub(v[1], v[3]);
        let a3 = i16x8_sub(v[0], v[2]);
        [
            i16x8_add(a0, a1),
            i16x8_add(a3, a2),
            i16x8_sub(a3, a2),
            i16x8_sub(a0, a1),
        ]
    };
    // The vertical pass comes first, which saves a transposition: the weights are
    // symmetric.
    pass(transpose(pass(rows))).map(|v| i16x8_abs(v))
}

/// The weighted sums of two blocks side by side, each in two parts.
#[inline(always)]
fn weigh(v: [v128; 4], w: [v128; 4]) -> v128 {
    let dot = |i: usize| i32x4_dot_i16x8(v[i], w[i]);
    i32x4_add(i32x4_add(dot(0), dot(1)), i32x4_add(dot(2), dot(3)))
}

// The sum of the distortions of 16 blocks, two at a time.
fn disto16x16(a: &[u8], b: &[u8], w: &[u16; 16]) -> i32 {
    let (a, b) = (&a[..15 * BPS + 16], &b[..15 * BPS + 16]);
    let w = load_weights(w);
    let mut sum = i32x4_splat(0);
    for y in 0..4 {
        let rows = |p: &[u8]| {
            let row = |i: usize| load16(&p[(4 * y + i) * BPS..]);
            [row(0), row(1), row(2), row(3)]
        };
        let (a, b) = (rows(a), rows(b));
        // The transforms are at most 16 * 255, so their difference fits.
        let two = |a: [v128; 4], b: [v128; 4]| {
            let (a, b) = (hadamard(a), hadamard(b));
            let diff = |i: usize| i16x8_sub(a[i], b[i]);
            weigh([diff(0), diff(1), diff(2), diff(3)], w)
        };
        let low = |v: v128| u16x8_extend_low_u8x16(v);
        let high = |v: v128| u16x8_extend_high_u8x16(v);
        let (first, second) = (two(a.map(low), b.map(low)), two(a.map(high), b.map(high)));
        let blocks = i32x4_add(
            i32x4_shuffle::<0, 2, 4, 6>(first, second),
            i32x4_shuffle::<1, 3, 5, 7>(first, second),
        );
        sum = i32x4_add(sum, u32x4_shr(i32x4_abs(blocks), 5));
    }
    sum_i32(sum)
}

//------------------------------------------------------------------------------
// Quantization

/// Puts values in zigzag order.
#[inline(always)]
fn zigzag(low: v128, high: v128) -> [v128; 2] {
    [
        i16x8_shuffle::<0, 1, 4, 8, 5, 2, 3, 6>(low, high),
        i16x8_shuffle::<9, 12, 13, 10, 7, 11, 14, 15>(low, high),
    ]
}

/// Gives the levels saturated to bytes, in zigzag order.
#[inline(always)]
fn do_quantize_block<const SHARPEN: bool>(
    input: &mut [i16; 16],
    out: &mut [i16; 16],
    mtx: &Vp8Matrix,
) -> v128 {
    // Quantises the 8 values at `at`, in natural order.
    let mut half = |at: usize| {
        let v = load_s16(&input[at..]);
        let sign = i16x8_shr(v, 15);
        let mut coeff = i16x8_abs(v);
        if SHARPEN {
            coeff = i16x8_add(coeff, load_u16(&mtx.sharpen[at..]));
        }
        // (coeff * iq + bias) >> QFIX
        let iq = load_u16(&mtx.iq[at..]);
        let low = u32x4_extmul_low_u16x8(coeff, iq);
        let high = u32x4_extmul_high_u16x8(coeff, iq);
        let low = i32x4_add(low, load_u32(&mtx.bias[at..]));
        let high = i32x4_add(high, load_u32(&mtx.bias[at + 4..]));
        const { assert!(QFIX == 17) };
        let level = u16x8_shr(high_halves(low, high), 1);
        let level = i16x8_min(level, i16x8_splat(MAX_LEVEL as i16));
        // The sign of the coefficient
        let level = i16x8_sub(v128_xor(level, sign), sign);
        store_s16(&mut input[at..], i16x8_mul(level, load_u16(&mtx.q[at..])));
        level
    };
    let [z0, z8] = zigzag(half(0), half(8));
    store_s16(out, z0);
    store_s16(&mut out[8..], z8);
    i8x16_narrow_i16x8(z0, z8)
}

/// The number of bytes that are not zero.
#[inline(always)]
fn count_non_zero(v: v128) -> u8 {
    i8x16_bitmask(i8x16_ne(v, i8x16_splat(0))).count_ones() as u8
}

fn quantize_block(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    v128_any_true(do_quantize_block::<true>(input, out, mtx))
}

fn quantize_block_wht(input: &mut [i16; 16], out: &mut [i16; 16], mtx: &Vp8Matrix) -> bool {
    v128_any_true(do_quantize_block::<false>(input, out, mtx))
}

fn quantize2_blocks(input: &mut [i16; 32], out: &mut [i16; 32], mtx: &Vp8Matrix) -> [u8; 2] {
    let mut counts = [0; 2];
    let blocks = input.as_chunks_mut().0.iter_mut();
    for (count, (input, out)) in counts.iter_mut().zip(blocks.zip(out.as_chunks_mut().0)) {
        *count = count_non_zero(do_quantize_block::<true>(input, out, mtx));
    }
    counts
}

//------------------------------------------------------------------------------
// All predictions of a 4x4 block

fn transform_modes(src: &[u8], preds: &[u8], out: &mut I4Coeffs) {
    let src = load4x4_twice(src).map(|v| u16x8_extend_low_u8x16(v));
    for (out, pair) in out.as_chunks_mut::<2>().0.iter_mut().zip(I4_PAIRS) {
        let rows = ftransform_rows(src, load4x8(&preds[pair..]));
        store_two_blocks(rows, out.as_flattened_mut());
    }
}

fn quantize_modes(
    coeffs: &mut I4Coeffs,
    levels: &mut I4Coeffs,
    mtx: &Vp8Matrix,
) -> [u8; NUM_BMODES] {
    let mut counts = [0; NUM_BMODES];
    for (count, (coeffs, levels)) in counts.iter_mut().zip(coeffs.iter_mut().zip(levels)) {
        *count = count_non_zero(do_quantize_block::<true>(coeffs, levels, mtx));
    }
    counts
}

/// The squared errors of two blocks side by side, given as two rows in each
/// register.
#[inline(always)]
fn sse_pair(a: [v128; 2], b: [v128; 2]) -> [i32; 2] {
    let [top, bottom] = [0, 1].map(|i| {
        let diff = abs_diff(a[i], b[i]);
        // Of a row each: the sums of the first block, then those of the second.
        i32x4_add(
            u32x4_extadd_pairwise_u16x8(u16x8_extmul_low_u8x16(diff, diff)),
            u32x4_extadd_pairwise_u16x8(u16x8_extmul_high_u8x16(diff, diff)),
        )
    });
    sum_pairs(i32x4_add(top, bottom))
}

fn score_modes(
    src: &[u8],
    preds: &[u8],
    coeffs: &I4Coeffs,
    weights: Option<&[u16; 16]>,
    out: &mut I4Scores,
) {
    let rows = load4x4_twice(src);
    let src = [zip_low(rows[0], rows[1]), zip_low(rows[2], rows[3])];
    let texture = weights.map(|w| {
        let w = load_weights(w);
        let v = hadamard(rows.map(|v| u16x8_extend_low_u8x16(v)));
        (w, weigh(v, w))
    });
    let samples = out.samples.as_chunks_mut::<2>().0.iter_mut();
    let sse = out.sse.as_chunks_mut::<2>().0.iter_mut();
    let disto = out.disto.as_chunks_mut::<2>().0.iter_mut();
    let pairs = coeffs.as_chunks::<2>().0.iter().zip(I4_PAIRS);
    for (((coeffs, pair), samples), (sse, disto)) in pairs.zip(samples).zip(sse.zip(disto)) {
        let coeffs = load_two_blocks(coeffs.as_flattened());
        let rows = itransform_rows(load4x8(&preds[pair..]), coeffs);
        // Two rows of both blocks each.
        let top = u8x16_narrow_i16x8(rows[0], rows[1]);
        let bottom = u8x16_narrow_i16x8(rows[2], rows[3]);
        let [first, second] = samples;
        store16(
            first.as_flattened_mut(),
            i32x4_shuffle::<0, 2, 4, 6>(top, bottom),
        );
        store16(
            second.as_flattened_mut(),
            i32x4_shuffle::<1, 3, 5, 7>(top, bottom),
        );
        *sse = sse_pair(src, [top, bottom]);
        *disto = match texture {
            Some((w, source)) => {
                let rows = [
                    u16x8_extend_low_u8x16(top),
                    u16x8_extend_high_u8x16(top),
                    u16x8_extend_low_u8x16(bottom),
                    u16x8_extend_high_u8x16(bottom),
                ];
                let sums = sum_pairs(i32x4_sub(weigh(hadamard(rows), w), source));
                sums.map(|sum| sum.abs() >> 5)
            }
            None => [0; 2],
        };
    }
}

fn sse_modes(src: &[u8], preds: &[u8]) -> [i32; NUM_BMODES] {
    let rows = load4x4_twice(src);
    let src = [zip_low(rows[0], rows[1]), zip_low(rows[2], rows[3])];
    let mut sse = [0; NUM_BMODES];
    for (sse, pair) in sse.as_chunks_mut::<2>().0.iter_mut().zip(I4_PAIRS) {
        let preds = &preds[pair..][..3 * BPS + 8];
        let row = |y: usize| load8(&preds[y * BPS..]);
        let preds = [zip_low(row(0), row(1)), zip_low(row(2), row(3))];
        *sse = sse_pair(src, preds);
    }
    sse
}

//------------------------------------------------------------------------------
// Predictions

/// The rows of a prediction of U and, to the right of it, V.
#[inline(always)]
fn fill_uv(dst: &mut [u8], row: impl Fn(usize) -> v128) {
    let dst = &mut dst[..7 * BPS + 16];
    for y in 0..8 {
        store16(&mut dst[BPS * y..], row(y));
    }
}

fn intra_chroma_preds(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>) {
    // The samples of U and V, the first eight and the others, and those at the
    // top left.
    let left = left.map(|left| {
        let left = &left[..25];
        let samples = zip_low(load8(&left[1..]), load8(&left[17..]));
        (samples, [left[0], left[16]])
    });
    let top = top.map(load16);

    // DC
    let sums = |v: v128| {
        let v = u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(v));
        sum_pairs(v)
    };
    let [u, v] = match (left.map(|(left, _)| sums(left)), top.map(sums)) {
        (Some(left), Some(top)) => [0, 1].map(|i| (left[i] + top[i] + 8) >> 4),
        (Some(sums), None) | (None, Some(sums)) => sums.map(|sum| (sum + 4) >> 3),
        (None, None) => [0x80; 2],
    };
    let dc = zip_low(u8x16_splat(u as u8), u8x16_splat(v as u8));
    fill_uv(&mut dst[C8DC8..], |_| dc);

    // Vertical
    let above = top.unwrap_or(u8x16_splat(127));
    fill_uv(&mut dst[C8VE8..], |_| above);

    // Horizontal, and true motion: see `true_motion` in `sse2.rs` for the edges.
    let Some((left, [u, v])) = left else {
        let above = top.unwrap_or(u8x16_splat(129));
        fill_uv(&mut dst[C8HE8..], |_| u8x16_splat(129));
        return fill_uv(&mut dst[C8TM8..], |_| above);
    };
    let before = |y: usize| {
        let first_row = u8x16(0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8);
        u8x16_swizzle(left, u8x16_add(first_row, u8x16_splat(y as u8)))
    };
    fill_uv(&mut dst[C8HE8..], before);
    let Some(top) = top else {
        return fill_uv(&mut dst[C8TM8..], before);
    };
    let u = i16x8_sub(u16x8_extend_low_u8x16(top), i16x8_splat(u.into()));
    let v = i16x8_sub(u16x8_extend_high_u8x16(top), i16x8_splat(v.into()));
    fill_uv(&mut dst[C8TM8..], |y| {
        let before = before(y);
        u8x16_narrow_i16x8(
            i16x8_add(u, u16x8_extend_low_u8x16(before)),
            i16x8_add(v, u16x8_extend_high_u8x16(before)),
        )
    });
}

//------------------------------------------------------------------------------

/// The kernels.
pub(super) const TABLE: EncDsp = EncDsp {
    itransform,
    ftransform2,
    pred_chroma8: intra_chroma_preds,
    sse16x16: sse_16xn::<16>,
    sse16x8: sse_16xn::<8>,
    tdisto16x16: disto16x16,
    quantize_block,
    quantize2_blocks,
    quantize_block_wht,
    transform_modes,
    quantize_modes,
    score_modes,
    sse_modes,
    collect_histogram,
    ..super::sse41::TABLE
};
