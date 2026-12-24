// Ported from libwebp 1.6.0 (4fa2191): src/dsp/yuv_sse2.c,
// src/dsp/upsampling_sse2.c, src/dsp/common_sse2.h
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the output format is a type
// parameter instead of a macro argument, and is RGB, RGBA or BGRA only; the
// SSE4.1 kernels use the same loops with another way of storing RGB.

//! The upsampler and the sampler for x86 SSE2.

use crate::dsp::sse::*;

use super::portable::{self, Format};
use super::{ChromaRows, RowPair, YuvDsp};

/// Puts every kernel of this file into `dsp`.
pub(super) fn init(dsp: &mut YuvDsp) {
    dsp.upsample_rgb = upsample_rgb;
    dsp.upsample_rgba = upsample_rgba;
    dsp.upsample_bgra = upsample_bgra;
    dsp.sample_rgb = sample_rgb;
    dsp.sample_rgba = sample_rgba;
    dsp.sample_bgra = sample_bgra;
}

/// Eight pixels of one channel per register, for 32 pixels.
type Channel = [__m128i; 4];

/// Stores 32 pixels in a layout.
pub(super) trait Store: Format {
    /// Stores 32 pixels, given as 16-bit values to clip.
    ///
    /// # Safety
    ///
    /// The CPU has the instructions the implementation was compiled for, and
    /// `32 * STEP` bytes are writable at `dst`.
    unsafe fn store_32(r: Channel, g: Channel, b: Channel, dst: *mut u8);
}

impl Store for portable::Rgb {
    #[inline]
    #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
    unsafe fn store_32(r: Channel, g: Channel, b: Channel, dst: *mut u8) {
        // SAFETY: the caller guarantees the 96 bytes.
        unsafe { store_24b(planar_to_24b(pack_planar(r, g, b)), dst) }
    }
}

impl Store for portable::Rgba {
    #[inline]
    #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
    unsafe fn store_32(r: Channel, g: Channel, b: Channel, dst: *mut u8) {
        // SAFETY: the caller guarantees the 128 bytes.
        unsafe { pack_and_store_4(r, g, b, dst) }
    }
}

impl Store for portable::Bgra {
    #[inline]
    #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
    unsafe fn store_32(r: Channel, g: Channel, b: Channel, dst: *mut u8) {
        // SAFETY: the caller guarantees the 128 bytes.
        unsafe { pack_and_store_4(b, g, r, dst) }
    }
}

/// Clips three channels to bytes and stores 32 pixels of them, in this order
/// and followed by an alpha of 255.
///
/// # Safety
///
/// 128 bytes are writable at `dst`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn pack_and_store_4(r: Channel, g: Channel, b: Channel, dst: *mut u8) {
    let alpha = _mm_set1_epi16(255);
    for (n, ((r, g), b)) in r.into_iter().zip(g).zip(b).enumerate() {
        let rb = _mm_packus_epi16(r, b);
        let ga = _mm_packus_epi16(g, alpha);
        let rg = _mm_unpacklo_epi8(rb, ga);
        let ba = _mm_unpackhi_epi8(rb, ga);
        // SAFETY: the caller guarantees 128 bytes, and each of the four rounds
        // stores 32.
        unsafe {
            let dst = dst.add(32 * n);
            _mm_storeu_si128(dst.cast(), _mm_unpacklo_epi16(rg, ba));
            _mm_storeu_si128(dst.add(16).cast(), _mm_unpackhi_epi16(rg, ba));
        }
    }
}

/// Clips to bytes: two registers of red, two of green and two of blue.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn pack_planar(r: Channel, g: Channel, b: Channel) -> [__m128i; 6] {
    [
        _mm_packus_epi16(r[0], r[1]),
        _mm_packus_epi16(r[2], r[3]),
        _mm_packus_epi16(g[0], g[1]),
        _mm_packus_epi16(g[2], g[3]),
        _mm_packus_epi16(b[0], b[1]),
        _mm_packus_epi16(b[2], b[3]),
    ]
}

/// Stores 32 packed RGB pixels.
///
/// # Safety
///
/// 96 bytes are writable at `dst`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn store_24b(rgb: [__m128i; 6], dst: *mut u8) {
    for (n, v) in rgb.into_iter().enumerate() {
        // SAFETY: the caller guarantees six times sixteen bytes.
        unsafe { _mm_storeu_si128(dst.add(16 * n).cast(), v) }
    }
}

/// Moves one byte in two to the first three registers, and the others to the
/// last three.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn planar_to_24b_helper(v: [__m128i; 6]) -> [__m128i; 6] {
    let mask = _mm_set1_epi16(0x00ff);
    let [in0, in1, in2, in3, in4, in5] = v;
    [
        // Take one every two upper 8b values.
        _mm_packus_epi16(_mm_and_si128(in0, mask), _mm_and_si128(in1, mask)),
        _mm_packus_epi16(_mm_and_si128(in2, mask), _mm_and_si128(in3, mask)),
        _mm_packus_epi16(_mm_and_si128(in4, mask), _mm_and_si128(in5, mask)),
        // Take one every two lower 8b values.
        _mm_packus_epi16(_mm_srli_epi16::<8>(in0), _mm_srli_epi16::<8>(in1)),
        _mm_packus_epi16(_mm_srli_epi16::<8>(in2), _mm_srli_epi16::<8>(in3)),
        _mm_packus_epi16(_mm_srli_epi16::<8>(in4), _mm_srli_epi16::<8>(in5)),
    ]
}

/// Packs `rrrr... rrrr... gggg... gggg... bbbb... bbbb...` as `rgbrgb...`.
///
/// Shown with 6 registers of four 8b values, the input
/// `r0r1r2r3 | r4r5r6r7 | g0g1g2g3 | g4g5g6g7 | b0b1b2b3 | b4b5b6b7`
/// is split in two sets of 3 registers, the even bytes and the odd ones:
/// `r0r2r4r6 | g0g2g4g6 | b0b2b4b6 | r1r3r5r7 | g1g3g5g7 | b1b3b5b7`.
/// The same permutation twice more gives
/// `r0g0b0r1 | g1b1r2g2 | b2r3g3b3 | r4g4b4r5 | g5b5r6g6 | b6r7g7b7`.
/// Sixteen bytes take two more rounds.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn planar_to_24b(planar: [__m128i; 6]) -> [__m128i; 6] {
    let mut v = planar;
    for _ in 0..5 {
        v = planar_to_24b_helper(v);
    }
    v
}

//------------------------------------------------------------------------------
// Colour conversion

/// Converts eight pixels, given in the upper half of 16-bit words:
///
/// ```text
/// R = (19077 * y             + 26149 * v - 14234) >> 6
/// G = (19077 * y -  6419 * u - 13320 * v +  8708) >> 6
/// B = (19077 * y + 33050 * u             - 17685) >> 6
/// ```
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn convert_yuv444_to_rgb(y0: __m128i, u0: __m128i, v0: __m128i) -> (__m128i, __m128i, __m128i) {
    let k19077 = _mm_set1_epi16(19077);
    let k26149 = _mm_set1_epi16(26149);
    let k14234 = _mm_set1_epi16(14234);
    // 33050 doesn't fit in a signed short: only use this with unsigned arithmetic
    let k33050 = _mm_set1_epi16(33050_u16 as i16);
    let k17685 = _mm_set1_epi16(17685);
    let k6419 = _mm_set1_epi16(6419);
    let k13320 = _mm_set1_epi16(13320);
    let k8708 = _mm_set1_epi16(8708);

    let y1 = _mm_mulhi_epu16(y0, k19077);

    let r0 = _mm_mulhi_epu16(v0, k26149);
    let r1 = _mm_sub_epi16(y1, k14234);
    let r2 = _mm_add_epi16(r1, r0);

    let g0 = _mm_mulhi_epu16(u0, k6419);
    let g1 = _mm_mulhi_epu16(v0, k13320);
    let g2 = _mm_add_epi16(y1, k8708);
    let g3 = _mm_add_epi16(g0, g1);
    let g4 = _mm_sub_epi16(g2, g3);

    // be careful with the saturated *unsigned* arithmetic here!
    let b0 = _mm_mulhi_epu16(u0, k33050);
    let b1 = _mm_adds_epu16(b0, y1);
    let b2 = _mm_subs_epu16(b1, k17685);

    // use logical shift for B2, which can be larger than 32767
    (
        _mm_srai_epi16::<6>(r2), // range: [-14234, 30815]
        _mm_srai_epi16::<6>(g4), // range: [-10953, 27710]
        _mm_srli_epi16::<6>(b2), // range: [0, 34238]
    )
}

/// Loads eight bytes into the *upper* part of 16b words. That's "<< 8",
/// basically.
///
/// # Safety
///
/// Eight bytes are readable at `src`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn load_hi_16(src: *const u8) -> __m128i {
    // SAFETY: the caller guarantees eight bytes.
    let bytes = unsafe { _mm_loadl_epi64(src.cast()) };
    _mm_unpacklo_epi8(_mm_setzero_si128(), bytes)
}

/// Loads four U or V samples and repeats each.
///
/// # Safety
///
/// Four bytes are readable at `src`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn load_uv_hi_8(src: *const u8) -> __m128i {
    // SAFETY: the caller guarantees four bytes; the read is unaligned.
    let bytes = _mm_cvtsi32_si128(unsafe { src.cast::<i32>().read_unaligned() });
    let words = _mm_unpacklo_epi8(_mm_setzero_si128(), bytes);
    _mm_unpacklo_epi16(words, words)
}

/// Converts 32 pixels with as many samples of U and V.
///
/// # Safety
///
/// 32 bytes are readable at `y`, and 32 pixels are writable at `dst`. The CPU
/// has what `F::store_32` was compiled for.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn convert_32<F: Store>(y: *const u8, u: &[u8; 32], v: &[u8; 32], dst: *mut u8) {
    let zero = _mm_setzero_si128();
    let (mut r, mut g, mut b) = ([zero; 4], [zero; 4], [zero; 4]);
    for n in 0..4 {
        // SAFETY: eight bytes from `8 * n` are within the 32 of each row.
        let (y, u, v) = unsafe {
            (
                load_hi_16(y.add(8 * n)),
                load_hi_16(u.as_ptr().add(8 * n)),
                load_hi_16(v.as_ptr().add(8 * n)),
            )
        };
        (r[n], g[n], b[n]) = convert_yuv444_to_rgb(y, u, v);
    }
    // SAFETY: the caller guarantees the 32 pixels and the instructions.
    unsafe { F::store_32(r, g, b, dst) }
}

//------------------------------------------------------------------------------
// Fancy upsampler
//
// We compute (9*a + 3*b + 3*c + d + 8) / 16 as follows
// u = (9*a + 3*b + 3*c + d + 8) / 16
//   = (a + (a + 3*b + 3*c + d) / 8 + 1) / 2
//   = (a + m + 1) / 2
// where m = (a + 3*b + 3*c + d) / 8
//         = ((a + b + c + d) / 2 + b + c) / 4
//
// Let's say  k = (a + b + c + d) / 4.
// We can compute k as
// k = (s + t + 1) / 2 - ((a^d) | (b^c) | (s^t)) & 1
// where s = (a + d + 1) / 2 and t = (b + c + 1) / 2
//
// Then m can be written as
// m = (k + t + 1) / 2 - (((b^c) & (s^t)) | (k^t)) & 1

/// `(k + in + 1) / 2 - ((ij & (s^t)) | (k^in)) & 1`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn get_m(k: __m128i, st: __m128i, ij: __m128i, input: __m128i) -> __m128i {
    let tmp0 = _mm_avg_epu8(k, input); // (k + in + 1) / 2
    let tmp1 = _mm_and_si128(ij, st); // (ij) & (s^t)
    let tmp2 = _mm_xor_si128(k, input); // (k^in)
    let tmp3 = _mm_or_si128(tmp1, tmp2); // ((ij) & (s^t)) | (k^in)
    let tmp4 = _mm_and_si128(tmp3, _mm_set1_epi8(1)); // & 1 -> lsb_correction
    _mm_sub_epi8(tmp0, tmp4) // (k + in + 1) / 2 - lsb_correction
}

/// Averages and interleaves the two alternating pixels of a row.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn pack(a: __m128i, b: __m128i, da: __m128i, db: __m128i) -> [u8; 32] {
    let t_a = _mm_avg_epu8(a, da); // (9a + 3b + 3c +  d + 8) / 16
    let t_b = _mm_avg_epu8(b, db); // (3a + 9b +  c + 3d + 8) / 16
    let mut out = [0; 32];
    // SAFETY: `out` has the 32 bytes stored.
    unsafe {
        _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_unpacklo_epi8(t_a, t_b));
        _mm_storeu_si128(out.as_mut_ptr().add(16).cast(), _mm_unpackhi_epi8(t_a, t_b));
    }
    out
}

/// Loads 17 samples each from rows `r1` and `r2` and generates 32 for the row
/// near `r1` and 32 for the one near `r2`.
///
/// # Safety
///
/// Seventeen bytes are readable at `r1` and at `r2`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn upsample_32_pixels(r1: *const u8, r2: *const u8) -> ([u8; 32], [u8; 32]) {
    // SAFETY: bytes 0 to 16 of both rows are read, which the caller
    // guarantees.
    let (a, b, c, d) = unsafe {
        (
            _mm_loadu_si128(r1.cast()),
            _mm_loadu_si128(r1.add(1).cast()),
            _mm_loadu_si128(r2.cast()),
            _mm_loadu_si128(r2.add(1).cast()),
        )
    };

    let s = _mm_avg_epu8(a, d); // s = (a + d + 1) / 2
    let t = _mm_avg_epu8(b, c); // t = (b + c + 1) / 2
    let st = _mm_xor_si128(s, t); // st = s^t

    let ad = _mm_xor_si128(a, d); // ad = a^d
    let bc = _mm_xor_si128(b, c); // bc = b^c

    let t1 = _mm_or_si128(ad, bc); // (a^d) | (b^c)
    let t2 = _mm_or_si128(t1, st); // (a^d) | (b^c) | (s^t)
    let t3 = _mm_and_si128(t2, _mm_set1_epi8(1)); // (a^d) | (b^c) | (s^t) & 1
    let t4 = _mm_avg_epu8(s, t);
    let k = _mm_sub_epi8(t4, t3); // k = (a + b + c + d) / 4

    let diag1 = get_m(k, st, bc, t); // diag1 = (a + 3b + 3c + d) / 8
    let diag2 = get_m(k, st, ad, s); // diag2 = (3a + b + c + 3d) / 8

    (pack(a, b, diag1, diag2), pack(c, d, diag2, diag1))
}

/// Makes the first pixel of each row, which has no chroma to its left.
#[inline(always)]
pub(super) fn first_pixels<F: Format>(
    top: &mut RowPair<'_>,
    bottom: &mut Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
) {
    let diag = |a: u8, b: u8| ((u32::from(a) + u32::from(b)) >> 1) + 1;
    let near = |a: u8, diag: u32| ((u32::from(a) + diag) >> 1) as u8;
    let u_diag = diag(uv.top_u[0], uv.cur_u[0]);
    let v_diag = diag(uv.top_v[0], uv.cur_v[0]);
    let (u0, v0) = (near(uv.top_u[0], u_diag), near(uv.top_v[0], v_diag));
    F::put(top.y[0], u0, v0, top.dst);
    if let Some(bottom) = bottom {
        let (u0, v0) = (near(uv.cur_u[0], u_diag), near(uv.cur_v[0], v_diag));
        F::put(bottom.y[0], u0, v0, bottom.dst);
    }
}

/// The last block's samples, with the last one repeated up to seventeen.
#[inline]
pub(super) fn last_block(samples: &[u8]) -> [u8; 17] {
    let last = samples.last().copied().unwrap_or(0);
    let mut block = [last; 17];
    for (out, &sample) in block.iter_mut().zip(samples) {
        *out = sample;
    }
    block
}

/// Converts the last pixels of a row, `start` to `len`, at most 32.
///
/// # Safety
///
/// The CPU has what `F::store_32` was compiled for.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn convert_rest<F: Store>(
    row: RowPair<'_>,
    u: &[u8; 32],
    v: &[u8; 32],
    start: usize,
    len: usize,
) {
    let (mut tmp_y, mut tmp_dst) = ([0u8; 32], [0u8; 4 * 32]);
    let count = len - start;
    tmp_y[..count].copy_from_slice(&row.y[start..len]);
    // SAFETY: the luma and output arrays hold 32 pixels, and the caller
    // guarantees the instructions.
    unsafe { convert_32::<F>(tmp_y.as_ptr(), u, v, tmp_dst.as_mut_ptr()) }
    row.dst[start * F::STEP..len * F::STEP].copy_from_slice(&tmp_dst[..count * F::STEP]);
}

/// # Safety
///
/// As [`super::UpsampleFn`], and the CPU has what `F::store_32` was compiled
/// for.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn upsample_line_pair<F: Store>(
    mut top: RowPair<'_>,
    mut bottom: Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
    len: usize,
) {
    first_pixels::<F>(&mut top, &mut bottom, uv);

    let (mut pos, mut uv_pos) = (1, 0);
    while pos + 32 < len {
        // SAFETY: `pos` is `2 * uv_pos + 1` and `pos + 33 <= len`, so the
        // chroma rows have `uv_pos + 17` samples or more and the luma and
        // output rows hold pixels `pos` to `pos + 31`. The caller guarantees
        // the instructions.
        unsafe {
            let (top_u, cur_u) =
                upsample_32_pixels(uv.top_u.as_ptr().add(uv_pos), uv.cur_u.as_ptr().add(uv_pos));
            let (top_v, cur_v) =
                upsample_32_pixels(uv.top_v.as_ptr().add(uv_pos), uv.cur_v.as_ptr().add(uv_pos));
            convert_32::<F>(
                top.y.as_ptr().add(pos),
                &top_u,
                &top_v,
                top.dst.as_mut_ptr().add(pos * F::STEP),
            );
            if let Some(bottom) = &mut bottom {
                convert_32::<F>(
                    bottom.y.as_ptr().add(pos),
                    &cur_u,
                    &cur_v,
                    bottom.dst.as_mut_ptr().add(pos * F::STEP),
                );
            }
        }
        pos += 32;
        uv_pos += 16;
    }

    if len > 1 {
        let uv_len = len.div_ceil(2);
        // SAFETY: `last_block` gives arrays of seventeen samples, at most 32
        // pixels are left, and the caller guarantees the instructions.
        unsafe {
            let (top_u, cur_u) = upsample_32_pixels(
                last_block(&uv.top_u[uv_pos..uv_len]).as_ptr(),
                last_block(&uv.cur_u[uv_pos..uv_len]).as_ptr(),
            );
            let (top_v, cur_v) = upsample_32_pixels(
                last_block(&uv.top_v[uv_pos..uv_len]).as_ptr(),
                last_block(&uv.cur_v[uv_pos..uv_len]).as_ptr(),
            );
            convert_rest::<F>(top, &top_u, &top_v, pos, len);
            if let Some(bottom) = bottom {
                convert_rest::<F>(bottom, &cur_u, &cur_v, pos, len);
            }
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn upsample_rgb(
    top: RowPair<'_>,
    bottom: Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
    len: usize,
) {
    // SAFETY: the promise of `UpsampleFn`; the store needs SSE2 only.
    unsafe { upsample_line_pair::<portable::Rgb>(top, bottom, uv, len) }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn upsample_rgba(
    top: RowPair<'_>,
    bottom: Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
    len: usize,
) {
    // SAFETY: the promise of `UpsampleFn`; the store needs SSE2 only.
    unsafe { upsample_line_pair::<portable::Rgba>(top, bottom, uv, len) }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn upsample_bgra(
    top: RowPair<'_>,
    bottom: Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
    len: usize,
) {
    // SAFETY: the promise of `UpsampleFn`; the store needs SSE2 only.
    unsafe { upsample_line_pair::<portable::Bgra>(top, bottom, uv, len) }
}

//------------------------------------------------------------------------------
// Point sampler

/// # Safety
///
/// As [`super::SampleFn`], and the CPU has what `F::store_32` was compiled
/// for.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) unsafe fn sample_row<F: Store>(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    len: usize,
) {
    let zero = _mm_setzero_si128();
    let blocks = len / 32;
    for block in 0..blocks {
        let (mut r, mut g, mut b) = ([zero; 4], [zero; 4], [zero; 4]);
        for n in 0..4 {
            // SAFETY: a block has 32 luma and 16 chroma samples, all inside
            // rows of `len` pixels, and each round reads eight and four.
            let (y, u, v) = unsafe {
                (
                    load_hi_16(y.as_ptr().add(32 * block + 8 * n)),
                    load_uv_hi_8(u.as_ptr().add(16 * block + 4 * n)),
                    load_uv_hi_8(v.as_ptr().add(16 * block + 4 * n)),
                )
            };
            (r[n], g[n], b[n]) = convert_yuv444_to_rgb(y, u, v);
        }
        // SAFETY: the 32 pixels of the block are inside the output row, and
        // the caller guarantees the instructions.
        unsafe { F::store_32(r, g, b, dst.as_mut_ptr().add(32 * block * F::STEP)) }
    }
    let (x, uv) = (32 * blocks, 16 * blocks);
    portable::sample_row::<F>(
        &y[x..],
        &u[uv..],
        &v[uv..],
        &mut dst[x * F::STEP..],
        len - x,
    );
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn sample_rgb(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], len: usize) {
    // SAFETY: the promise of `SampleFn`; the store needs SSE2 only.
    unsafe { sample_row::<portable::Rgb>(y, u, v, dst, len) }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn sample_rgba(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], len: usize) {
    // SAFETY: the promise of `SampleFn`; the store needs SSE2 only.
    unsafe { sample_row::<portable::Rgba>(y, u, v, dst, len) }
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
unsafe fn sample_bgra(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], len: usize) {
    // SAFETY: the promise of `SampleFn`; the store needs SSE2 only.
    unsafe { sample_row::<portable::Bgra>(y, u, v, dst, len) }
}
