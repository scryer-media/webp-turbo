//! The animation kernels with AVX-512, 16 pixels at a time. The arithmetic is
//! that of the SSE2 ones. Masks take the end of a row.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{AnimKernels, portable};

/// Only for CPUs with AVX-512: `select` hands this out after checking.
pub(super) static KERNELS: AnimKernels = AnimKernels {
    // SAFETY: (all four) this table is private to `anim` and only returned
    // when the CPU has AVX-512 F and BW, the features these functions need.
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

#[inline]
#[target_feature(enable = "avx512f")]
fn load(bytes: &[u8; 64]) -> __m512i {
    // SAFETY: `bytes` is 64 bytes, and the load needs no alignment.
    unsafe { _mm512_loadu_si512(bytes.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn store(bytes: &mut [u8; 64], value: __m512i) {
    // SAFETY: `bytes` is 64 bytes, and the store needs no alignment.
    unsafe { _mm512_storeu_si512(bytes.as_mut_ptr().cast(), value) }
}

/// A mask of the first `n` bytes, at most 64.
#[inline(always)]
fn first(n: usize) -> __mmask64 {
    if n >= 64 { u64::MAX } else { (1 << n) - 1 }
}

/// Loads up to 64 bytes, with zeros after them.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn load_part(bytes: &[u8]) -> __m512i {
    // SAFETY: the mask has no more bits than `bytes` has elements, and those
    // that are masked off are neither read nor able to fault.
    unsafe { _mm512_maskz_loadu_epi8(first(bytes.len()), bytes.as_ptr().cast()) }
}

/// Stores the first bytes, as many as there are, up to 64.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn store_part(bytes: &mut [u8], value: __m512i) {
    let mask = first(bytes.len());
    // SAFETY: the mask has no more bits than `bytes` has elements, and nothing
    // else is written.
    unsafe { _mm512_mask_storeu_epi8(bytes.as_mut_ptr().cast(), mask, value) }
}

/// The pixels of `src` that are neither opaque nor fully transparent, and those
/// that are opaque.
#[inline]
#[target_feature(enable = "avx512f")]
fn classify(src: __m512i) -> (__mmask16, __mmask16) {
    let alpha = _mm512_set1_epi32(ALPHA);
    let opaque = _mm512_cmpeq_epi32_mask(_mm512_and_si512(src, alpha), alpha);
    (_mm512_test_epi32_mask(src, alpha) & !opaque, opaque)
}

/// The pixels of a canvas after blending, given what `classify` says of `src`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn blend(src: __m512i, dst: __m512i, (partial, opaque): (__mmask16, __mmask16)) -> __m512i {
    let whole = _mm512_mask_mov_epi32(dst, opaque, src);
    if partial == 0 {
        return whole;
    }
    let alpha = _mm512_set1_epi32(ALPHA);
    // Only the pixels that are blended matter.
    let blended =
        if _mm512_mask_cmpneq_epi32_mask(partial, _mm512_and_si512(dst, alpha), alpha) == 0 {
            blend_over_opaque(src, dst)
        } else {
            blend_over_any(src, dst)
        };
    _mm512_mask_mov_epi32(whole, partial, blended)
}

/// Blends pixels over opaque ones. Those of `src` have to be neither opaque nor
/// fully transparent.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn blend_over_opaque(src: __m512i, dst: __m512i) -> __m512i {
    let zero = _mm512_setzero_si512();
    // Eight pixels, as words.
    let blend = |src, dst| {
        let alpha = _mm512_shufflehi_epi16::<0xFF>(_mm512_shufflelo_epi16::<0xFF>(src));
        let rest = _mm512_sub_epi16(_mm512_set1_epi16(255), alpha);
        let sum = _mm512_add_epi16(
            _mm512_mullo_epi16(src, alpha),
            _mm512_mullo_epi16(dst, rest),
        );
        // (sum - 1) / 255, or 0 for 0.
        let less = _mm512_subs_epu16(sum, _mm512_set1_epi16(1));
        _mm512_srli_epi16::<8>(_mm512_add_epi16(sum, _mm512_srli_epi16::<8>(less)))
    };
    let low = blend(
        _mm512_unpacklo_epi8(src, zero),
        _mm512_unpacklo_epi8(dst, zero),
    );
    let high = blend(
        _mm512_unpackhi_epi8(src, zero),
        _mm512_unpackhi_epi8(dst, zero),
    );
    _mm512_or_si512(_mm512_packus_epi16(low, high), _mm512_set1_epi32(ALPHA))
}

/// Blends pixels over any others. Those of `src` have to be neither opaque nor
/// fully transparent.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn blend_over_any(src: __m512i, dst: __m512i) -> __m512i {
    let src_alpha = _mm512_srli_epi32::<24>(src);
    let dst_alpha = _mm512_srli_epi32::<24>(dst);
    let rest = _mm512_sub_epi32(_mm512_set1_epi32(256), src_alpha);
    let dst_factor = _mm512_srli_epi32::<8>(_mm512_mullo_epi16(dst_alpha, rest));
    let alpha = _mm512_add_epi32(src_alpha, dst_factor);
    // 2^24 / alpha, rounded down: see the SSE2 version.
    let scale = _mm512_cvttps_epi32(_mm512_div_ps(
        _mm512_set1_ps(16_777_216.),
        _mm512_cvtepi32_ps(alpha),
    ));

    // The weights of a channel of `src`, in the low word, and of `dst`.
    let weights = _mm512_or_si512(src_alpha, _mm512_slli_epi32::<16>(dst_factor));
    let (low, high) = (_mm512_set1_epi32(0xFF), _mm512_set1_epi32(0xFF_0000));
    // The blended channel is the top byte of each result.
    let blend = |src, dst| {
        let pair = _mm512_or_si512(_mm512_and_si512(src, low), _mm512_and_si512(dst, high));
        _mm512_mullo_epi32(_mm512_madd_epi16(pair, weights), scale)
    };
    let r = blend(src, _mm512_slli_epi32::<16>(dst));
    let g = blend(_mm512_srli_epi32::<8>(src), _mm512_slli_epi32::<8>(dst));
    let b = blend(_mm512_srli_epi32::<16>(src), dst);
    let g = _mm512_and_si512(_mm512_srli_epi32::<16>(g), _mm512_set1_epi32(0xFF00));
    let b = _mm512_and_si512(_mm512_srli_epi32::<8>(b), high);
    _mm512_or_si512(
        _mm512_or_si512(_mm512_srli_epi32::<24>(r), g),
        _mm512_or_si512(b, _mm512_slli_epi32::<24>(alpha)),
    )
}

#[target_feature(enable = "avx512f,avx512bw")]
fn blend_row(frame: &[u8], canvas: &mut [u8]) {
    let (frame, frame_rest) = frame.as_chunks::<64>();
    let (canvas, canvas_rest) = canvas.as_chunks_mut::<64>();
    for (frame, canvas) in frame.iter().zip(canvas) {
        let src = load(frame);
        match classify(src) {
            (0, 0) => {}
            (_, 0xFFFF) => store(canvas, src),
            kinds => {
                let blended = blend(src, load(canvas), kinds);
                store(canvas, blended);
            }
        }
    }
    // The zeros after the end are transparent.
    let src = load_part(frame_rest);
    let blended = blend(src, load_part(canvas_rest), classify(src));
    store_part(canvas_rest, blended);
}

/// The portable loop, compiled for this level.
#[target_feature(enable = "avx512f,avx512bw")]
fn blend_row_premultiplied(frame: &[u8], canvas: &mut [u8]) {
    portable::blend_row_premultiplied(frame, canvas);
}

#[target_feature(enable = "avx512f,avx512bw")]
fn rgb_to_rgba(rgb: &[u8], rgba: &mut [u8]) {
    let lanes = _mm512_setr_epi32(0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11);
    let spread = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1,
    ));
    // Sixteen pixels from the first 48 bytes.
    let expand = |rgb| {
        let pixels = _mm512_shuffle_epi8(_mm512_permutexvar_epi32(lanes, rgb), spread);
        _mm512_or_si512(pixels, _mm512_set1_epi32(ALPHA))
    };
    let (rgba, rgba_rest) = rgba.as_chunks_mut::<64>();
    let rgb_rest = &rgb[48 * rgba.len()..];
    for (i, out) in rgba.iter_mut().enumerate() {
        let input = &rgb[48 * i..];
        // A load may read past the 48 bytes where the row goes on.
        let pixels = match input.first_chunk() {
            Some(input) => load(input),
            None => load_part(&input[..48]),
        };
        store(out, expand(pixels));
    }
    store_part(rgba_rest, expand(load_part(rgb_rest)));
}

#[target_feature(enable = "avx512f,avx512bw")]
fn rgba_to_rgb(rgba: &[u8], rgb: &mut [u8]) {
    let gather = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
    ));
    let lanes = _mm512_setr_epi32(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 3, 3, 3, 3);
    // Sixteen pixels to the first 48 bytes, with zeros after them.
    let compress = |rgba| _mm512_permutexvar_epi32(lanes, _mm512_shuffle_epi8(rgba, gather));
    let (rgba, rgba_rest) = rgba.as_chunks::<64>();
    for (i, input) in rgba.iter().enumerate() {
        let pixels = compress(load(input));
        let out = &mut rgb[48 * i..];
        // A store may write past the 48 bytes where the row goes on, since the
        // rest of it is written later.
        match out.first_chunk_mut() {
            Some(out) => store(out, pixels),
            None => store_part(&mut out[..48], pixels),
        }
    }
    let rgb_rest = &mut rgb[48 * rgba.len()..];
    store_part(rgb_rest, compress(load_part(rgba_rest)));
}
