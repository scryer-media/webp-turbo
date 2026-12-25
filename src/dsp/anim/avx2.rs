//! The animation kernels with AVX2. The arithmetic is that of the SSE2 ones.
//! Unpacking bytes to words and packing them again both work within a 128-bit
//! lane, so the order of the pixels is kept.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{AnimKernels, portable, sse2, sse41};

/// Only for CPUs with AVX2: `select` hands this out after checking.
pub(super) static KERNELS: AnimKernels = AnimKernels {
    // SAFETY: (all four) this table is private to `anim` and only returned
    // when the CPU has AVX2, the one feature these functions need.
    blend_row: |frame, canvas| unsafe { blend_row(frame, canvas) },
    // SAFETY: as above.
    blend_row_premultiplied: |frame, canvas| unsafe { blend_row_premultiplied(frame, canvas) },
    // SAFETY: as above.
    rgb_to_rgba: |rgb, rgba| unsafe { rgb_to_rgba(rgb, rgba) },
    // SAFETY: as above.
    rgba_to_rgb: |rgba, rgb| unsafe { rgba_to_rgb(rgba, rgb) },
};

/// The alpha of an RGBA pixel.
const ALPHA: i32 = 0xFF00_0000_u32 as i32;

/// Loads the 32 bytes from `at` on.
#[inline]
#[target_feature(enable = "avx2")]
fn load(bytes: &[u8], at: usize) -> __m256i {
    let part = &bytes[at..][..32];
    // SAFETY: `part` is 32 bytes, and the load needs no alignment.
    unsafe { _mm256_loadu_si256(part.as_ptr().cast()) }
}

/// Stores the 32 bytes from `at` on.
#[inline]
#[target_feature(enable = "avx2")]
fn store(bytes: &mut [u8], at: usize, value: __m256i) {
    let part = &mut bytes[at..][..32];
    // SAFETY: `part` is 32 bytes, and the store needs no alignment.
    unsafe { _mm256_storeu_si256(part.as_mut_ptr().cast(), value) }
}

/// `blended` but for the pixels that are opaque or fully transparent, which are
/// those of `src` and `dst`.
#[inline]
#[target_feature(enable = "avx2")]
fn keep_whole(src: __m256i, dst: __m256i, blended: __m256i) -> __m256i {
    let alpha = _mm256_srli_epi32::<24>(src);
    let opaque = _mm256_cmpeq_epi32(alpha, _mm256_set1_epi32(255));
    let transparent = _mm256_cmpeq_epi32(alpha, _mm256_setzero_si256());
    let blended = _mm256_blendv_epi8(blended, dst, transparent);
    _mm256_blendv_epi8(blended, src, opaque)
}

/// Blends pixels over opaque ones.
#[inline]
#[target_feature(enable = "avx2")]
fn blend_over_opaque(src: __m256i, dst: __m256i) -> __m256i {
    let zero = _mm256_setzero_si256();
    // Four pixels, as words.
    let blend = |src, dst| {
        let alpha = _mm256_shufflehi_epi16::<0xFF>(_mm256_shufflelo_epi16::<0xFF>(src));
        let rest = _mm256_sub_epi16(_mm256_set1_epi16(255), alpha);
        let sum = _mm256_add_epi16(
            _mm256_mullo_epi16(src, alpha),
            _mm256_mullo_epi16(dst, rest),
        );
        // (sum - 1) / 255, or 0 for 0.
        let less = _mm256_subs_epu16(sum, _mm256_set1_epi16(1));
        _mm256_srli_epi16::<8>(_mm256_add_epi16(sum, _mm256_srli_epi16::<8>(less)))
    };
    let low = blend(
        _mm256_unpacklo_epi8(src, zero),
        _mm256_unpacklo_epi8(dst, zero),
    );
    let high = blend(
        _mm256_unpackhi_epi8(src, zero),
        _mm256_unpackhi_epi8(dst, zero),
    );
    let blended = _mm256_or_si256(_mm256_packus_epi16(low, high), _mm256_set1_epi32(ALPHA));
    keep_whole(src, dst, blended)
}

/// Blends pixels over any others.
#[inline]
#[target_feature(enable = "avx2")]
fn blend_over_any(src: __m256i, dst: __m256i) -> __m256i {
    let src_alpha = _mm256_srli_epi32::<24>(src);
    let dst_alpha = _mm256_srli_epi32::<24>(dst);
    let rest = _mm256_sub_epi32(_mm256_set1_epi32(256), src_alpha);
    let dst_factor = _mm256_srli_epi32::<8>(_mm256_mullo_epi16(dst_alpha, rest));
    let alpha = _mm256_add_epi32(src_alpha, dst_factor);
    // 2^24 / alpha, rounded down: see the SSE2 version.
    let scale = _mm256_cvttps_epi32(_mm256_div_ps(
        _mm256_set1_ps(16_777_216.),
        _mm256_cvtepi32_ps(alpha),
    ));

    // The weights of a channel of `src`, in the low word, and of `dst`.
    let weights = _mm256_or_si256(src_alpha, _mm256_slli_epi32::<16>(dst_factor));
    let (low, high) = (_mm256_set1_epi32(0xFF), _mm256_set1_epi32(0xFF_0000));
    // The blended channel is the top byte of each result.
    let blend = |src, dst| {
        let pair = _mm256_or_si256(_mm256_and_si256(src, low), _mm256_and_si256(dst, high));
        _mm256_mullo_epi32(_mm256_madd_epi16(pair, weights), scale)
    };
    let r = blend(src, _mm256_slli_epi32::<16>(dst));
    let g = blend(_mm256_srli_epi32::<8>(src), _mm256_slli_epi32::<8>(dst));
    let b = blend(_mm256_srli_epi32::<16>(src), dst);
    let g = _mm256_and_si256(_mm256_srli_epi32::<16>(g), _mm256_set1_epi32(0xFF00));
    let b = _mm256_and_si256(_mm256_srli_epi32::<8>(b), high);
    let blended = _mm256_or_si256(
        _mm256_or_si256(_mm256_srli_epi32::<24>(r), g),
        _mm256_or_si256(b, _mm256_slli_epi32::<24>(alpha)),
    );
    keep_whole(src, dst, blended)
}

#[target_feature(enable = "avx2")]
fn blend_row(frame: &[u8], canvas: &mut [u8]) {
    let (blocks, frame) = frame.as_chunks::<64>();
    let (canvas_blocks, canvas) = canvas.as_chunks_mut::<64>();
    let alpha = _mm256_set1_epi32(ALPHA);
    for (block, canvas) in blocks.iter().zip(canvas_blocks) {
        let src = [load(block, 0), load(block, 32)];
        // Whether every bit of alpha is set in both.
        if _mm256_testc_si256(_mm256_and_si256(src[0], src[1]), alpha) != 0 {
            *canvas = *block;
            continue;
        }
        // Whether none is in either.
        if _mm256_testz_si256(_mm256_or_si256(src[0], src[1]), alpha) != 0 {
            continue;
        }
        let dst = [load(canvas, 0), load(canvas, 32)];
        if _mm256_testc_si256(_mm256_and_si256(dst[0], dst[1]), alpha) != 0 {
            store(canvas, 0, blend_over_opaque(src[0], dst[0]));
            store(canvas, 32, blend_over_opaque(src[1], dst[1]));
        } else {
            store(canvas, 0, blend_over_any(src[0], dst[0]));
            store(canvas, 32, blend_over_any(src[1], dst[1]));
        }
    }
    let (frame, frame_rest) = frame.as_chunks::<32>();
    let (canvas, canvas_rest) = canvas.as_chunks_mut::<32>();
    for (frame, canvas) in frame.iter().zip(canvas) {
        let blended = blend_over_any(load(frame, 0), load(canvas, 0));
        store(canvas, 0, blended);
    }
    (sse2::KERNELS.blend_row)(frame_rest, canvas_rest);
}

/// The portable loop, compiled for this level.
#[target_feature(enable = "avx2")]
fn blend_row_premultiplied(frame: &[u8], canvas: &mut [u8]) {
    portable::blend_row_premultiplied(frame, canvas);
}

#[target_feature(enable = "avx2")]
fn rgb_to_rgba(rgb: &[u8], rgba: &mut [u8]) {
    let (rgb, rgb_rest) = rgb.as_chunks::<96>();
    let (rgba, rgba_rest) = rgba.as_chunks_mut::<128>();
    let spread = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1,
    ));
    // Four pixels to the start of each lane, from the first 24 bytes and from
    // the last.
    let from_start = _mm256_setr_epi32(0, 1, 2, 2, 3, 4, 5, 5);
    let from_end = _mm256_setr_epi32(2, 3, 4, 4, 5, 6, 7, 7);
    let expand = |rgb, lanes| {
        let pixels = _mm256_shuffle_epi8(_mm256_permutevar8x32_epi32(rgb, lanes), spread);
        _mm256_or_si256(pixels, _mm256_set1_epi32(ALPHA))
    };
    for (rgb, rgba) in rgb.iter().zip(rgba) {
        store(rgba, 0, expand(load(rgb, 0), from_start));
        store(rgba, 32, expand(load(rgb, 24), from_start));
        store(rgba, 64, expand(load(rgb, 48), from_start));
        // The 24 bytes from 72 on, which are the last ones.
        store(rgba, 96, expand(load(rgb, 64), from_end));
    }
    (sse41::KERNELS.rgb_to_rgba)(rgb_rest, rgba_rest);
}

#[target_feature(enable = "avx2")]
fn rgba_to_rgb(rgba: &[u8], rgb: &mut [u8]) {
    let (rgba, rgba_rest) = rgba.as_chunks::<128>();
    let (rgb, rgb_rest) = rgb.as_chunks_mut::<96>();
    // Four pixels to the first 12 bytes of each lane.
    let gather = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
    ));
    // Those are six values of 32 bits, 0 to 2 and 4 to 6, and 3 and 7 are zero.
    // Each part puts its own where they go in the output.
    let part = |rgba, lanes| _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(rgba, gather), lanes);
    for (rgba, rgb) in rgba.iter().zip(rgb) {
        let a = part(load(rgba, 0), _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 3, 3));
        let b = part(load(rgba, 32), _mm256_setr_epi32(2, 4, 5, 6, 3, 3, 0, 1));
        let c = part(load(rgba, 64), _mm256_setr_epi32(5, 6, 3, 3, 0, 1, 2, 4));
        let d = part(load(rgba, 96), _mm256_setr_epi32(3, 3, 0, 1, 2, 4, 5, 6));
        store(rgb, 0, _mm256_blend_epi32::<0b1100_0000>(a, b));
        store(rgb, 32, _mm256_blend_epi32::<0b1111_0000>(b, c));
        store(rgb, 64, _mm256_blend_epi32::<0b1111_1100>(c, d));
    }
    (sse41::KERNELS.rgba_to_rgb)(rgba_rest, rgb_rest);
}
