//! The animation kernels with SSE2.

use crate::dsp::sse::*;

use super::{AnimKernels, portable};

/// Only for CPUs with SSE2: `select` hands this out after checking.
pub(super) static KERNELS: AnimKernels = AnimKernels {
    // SAFETY: (all three) this table is private to `anim` and only returned
    // when the CPU has SSE2, the one feature these functions need.
    blend_row: |frame, canvas| unsafe { blend_row(frame, canvas) },
    // The compiler vectorises this one.
    blend_row_premultiplied: portable::blend_row_premultiplied,
    // SAFETY: as above.
    rgb_to_rgba: |rgb, rgba| unsafe { rgb_to_rgba(rgb, rgba) },
    // SAFETY: as above.
    rgba_to_rgb: |rgba, rgb| unsafe { rgba_to_rgb(rgba, rgb) },
};

/// How many pixels the loops take at a time. Most often they are alike.
pub(super) const BLOCK: usize = 16;

/// The alpha of four RGBA pixels.
const ALPHA: i32 = 0xFF00_0000_u32 as i32;

/// Loads part `i` of `bytes`, in parts of 16.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn load(bytes: &[u8], i: usize) -> __m128i {
    let part = &bytes[16 * i..][..16];
    // SAFETY: `part` is 16 bytes, and the load needs no alignment.
    unsafe { _mm_loadu_si128(part.as_ptr().cast()) }
}

/// Stores part `i` of `bytes`, in parts of 16.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn store(bytes: &mut [u8], i: usize, value: __m128i) {
    let part = &mut bytes[16 * i..][..16];
    // SAFETY: `part` is 16 bytes, and the store needs no alignment.
    unsafe { _mm_storeu_si128(part.as_mut_ptr().cast(), value) }
}

/// `a` where the bits of `mask` are set, `b` elsewhere.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn select(mask: __m128i, a: __m128i, b: __m128i) -> __m128i {
    _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b))
}

/// Whether the alpha of each of four pixels is `alpha`, which is in its place.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn all_have_alpha(pixels: __m128i, alpha: i32) -> bool {
    let pixels = _mm_and_si128(pixels, _mm_set1_epi32(ALPHA));
    _mm_movemask_epi8(_mm_cmpeq_epi32(pixels, _mm_set1_epi32(alpha))) == 0xFFFF
}

/// `blended` but for the pixels that are opaque or fully transparent, which are
/// those of `src` and `dst`.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn keep_whole(src: __m128i, dst: __m128i, blended: __m128i) -> __m128i {
    let alpha = _mm_srli_epi32::<24>(src);
    let opaque = _mm_cmpeq_epi32(alpha, _mm_set1_epi32(255));
    let transparent = _mm_cmpeq_epi32(alpha, _mm_setzero_si128());
    select(opaque, src, select(transparent, dst, blended))
}

/// Blends pixels over opaque ones.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn blend_over_opaque(src: __m128i, dst: __m128i) -> __m128i {
    let zero = _mm_setzero_si128();
    // Two pixels, as words.
    let blend = |src, dst| {
        let alpha = _mm_shufflehi_epi16::<0xFF>(_mm_shufflelo_epi16::<0xFF>(src));
        let rest = _mm_sub_epi16(_mm_set1_epi16(255), alpha);
        let sum = _mm_add_epi16(_mm_mullo_epi16(src, alpha), _mm_mullo_epi16(dst, rest));
        // The scale for a sum of 255 is rounded down, which turns the exact
        // quotients into the next lower ones: (sum - 1) / 255, or 0 for 0.
        // With less = sum - 1, that is (less + 1 + (less >> 8)) >> 8.
        let less = _mm_subs_epu16(sum, _mm_set1_epi16(1));
        _mm_srli_epi16::<8>(_mm_add_epi16(sum, _mm_srli_epi16::<8>(less)))
    };
    let low = blend(_mm_unpacklo_epi8(src, zero), _mm_unpacklo_epi8(dst, zero));
    let high = blend(_mm_unpackhi_epi8(src, zero), _mm_unpackhi_epi8(dst, zero));
    let blended = _mm_or_si128(_mm_packus_epi16(low, high), _mm_set1_epi32(ALPHA));
    keep_whole(src, dst, blended)
}

/// The top byte of each `sum * scale`, in the lowest byte. `sum` is below 2^16,
/// `scale` is at most 2^24, and their product is below 2^32.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn descale(sum: __m128i, scale: __m128i) -> __m128i {
    // The low words of the products with both halves of the scale.
    let twice = _mm_or_si128(sum, _mm_slli_epi32::<16>(sum));
    let low = _mm_mullo_epi16(twice, scale);
    // The high word of the product with the lower half.
    let carry = _mm_slli_epi32::<16>(_mm_mulhi_epu16(sum, scale));
    _mm_srli_epi32::<24>(_mm_add_epi32(low, carry))
}

/// Blends pixels over any others.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn blend_over_any(src: __m128i, dst: __m128i) -> __m128i {
    let (src_alpha, dst_alpha) = (_mm_srli_epi32::<24>(src), _mm_srli_epi32::<24>(dst));
    let rest = _mm_sub_epi32(_mm_set1_epi32(256), src_alpha);
    let dst_factor = _mm_srli_epi32::<8>(_mm_mullo_epi16(dst_alpha, rest));
    let alpha = _mm_add_epi32(src_alpha, dst_factor);
    // 2^24 / alpha, rounded down. The quotient in single precision is never
    // rounded up to a whole number, which the test over every alpha shows. An
    // alpha of 0 is only found where the canvas is kept.
    let scale = _mm_cvttps_epi32(_mm_div_ps(_mm_set1_ps(16_777_216.), _mm_cvtepi32_ps(alpha)));

    // The weights of a channel of `src`, in the low word, and of `dst`.
    let weights = _mm_or_si128(src_alpha, _mm_slli_epi32::<16>(dst_factor));
    let (low, high) = (_mm_set1_epi32(0xFF), _mm_set1_epi32(0xFF_0000));
    let blend = |src, dst| {
        let pair = _mm_or_si128(_mm_and_si128(src, low), _mm_and_si128(dst, high));
        descale(_mm_madd_epi16(pair, weights), scale)
    };
    let r = blend(src, _mm_slli_epi32::<16>(dst));
    let g = blend(_mm_srli_epi32::<8>(src), _mm_slli_epi32::<8>(dst));
    let b = blend(_mm_srli_epi32::<16>(src), dst);
    let blended = _mm_or_si128(
        _mm_or_si128(r, _mm_slli_epi32::<8>(g)),
        _mm_or_si128(_mm_slli_epi32::<16>(b), _mm_slli_epi32::<24>(alpha)),
    );
    keep_whole(src, dst, blended)
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn blend_row(frame: &[u8], canvas: &mut [u8]) {
    let (blocks, frame) = frame.as_chunks::<{ 4 * BLOCK }>();
    let (canvas_blocks, canvas) = canvas.as_chunks_mut::<{ 4 * BLOCK }>();
    for (block, canvas) in blocks.iter().zip(canvas_blocks) {
        let src = [
            load(block, 0),
            load(block, 1),
            load(block, 2),
            load(block, 3),
        ];
        let all = _mm_and_si128(_mm_and_si128(src[0], src[1]), _mm_and_si128(src[2], src[3]));
        if all_have_alpha(all, ALPHA) {
            *canvas = *block;
            continue;
        }
        let any = _mm_or_si128(_mm_or_si128(src[0], src[1]), _mm_or_si128(src[2], src[3]));
        if all_have_alpha(any, 0) {
            continue;
        }
        let dst = [
            load(canvas, 0),
            load(canvas, 1),
            load(canvas, 2),
            load(canvas, 3),
        ];
        let all = _mm_and_si128(_mm_and_si128(dst[0], dst[1]), _mm_and_si128(dst[2], dst[3]));
        if all_have_alpha(all, ALPHA) {
            for (i, (&src, &dst)) in src.iter().zip(&dst).enumerate() {
                store(canvas, i, blend_over_opaque(src, dst));
            }
        } else {
            for (i, (&src, &dst)) in src.iter().zip(&dst).enumerate() {
                store(canvas, i, blend_over_any(src, dst));
            }
        }
    }
    let (frame, frame_rest) = frame.as_chunks::<16>();
    let (canvas, canvas_rest) = canvas.as_chunks_mut::<16>();
    for (frame, canvas) in frame.iter().zip(canvas) {
        let blended = blend_over_any(load(frame, 0), load(canvas, 0));
        store(canvas, 0, blended);
    }
    (portable::KERNELS.blend_row)(frame_rest, canvas_rest);
}

/// Makes four pixels opaque out of the first 12 bytes.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn expand(rgb: __m128i) -> __m128i {
    let pixels = [
        _mm_and_si128(rgb, _mm_setr_epi32(0xFF_FFFF, 0, 0, 0)),
        _mm_and_si128(_mm_slli_si128::<1>(rgb), _mm_setr_epi32(0, 0xFF_FFFF, 0, 0)),
        _mm_and_si128(_mm_slli_si128::<2>(rgb), _mm_setr_epi32(0, 0, 0xFF_FFFF, 0)),
        _mm_and_si128(_mm_slli_si128::<3>(rgb), _mm_setr_epi32(0, 0, 0, 0xFF_FFFF)),
    ];
    _mm_or_si128(
        _mm_or_si128(
            _mm_or_si128(pixels[0], pixels[1]),
            _mm_or_si128(pixels[2], pixels[3]),
        ),
        _mm_set1_epi32(ALPHA),
    )
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn rgb_to_rgba(rgb: &[u8], rgba: &mut [u8]) {
    let (rgb, rgb_rest) = rgb.as_chunks::<{ 3 * BLOCK }>();
    let (rgba, rgba_rest) = rgba.as_chunks_mut::<{ 4 * BLOCK }>();
    for (rgb, rgba) in rgb.iter().zip(rgba) {
        let (a, b, c) = (load(rgb, 0), load(rgb, 1), load(rgb, 2));
        // Each part starts with the 12 bytes of four pixels.
        let second = _mm_or_si128(_mm_srli_si128::<12>(a), _mm_slli_si128::<4>(b));
        let third = _mm_or_si128(_mm_srli_si128::<8>(b), _mm_slli_si128::<8>(c));
        store(rgba, 0, expand(a));
        store(rgba, 1, expand(second));
        store(rgba, 2, expand(third));
        store(rgba, 3, expand(_mm_srli_si128::<4>(c)));
    }
    (portable::KERNELS.rgb_to_rgba)(rgb_rest, rgba_rest);
}

/// Stores 16 RGB pixels, of which each part holds four in its first 12 bytes,
/// and zeros after them.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
pub(super) fn join(a: __m128i, b: __m128i, c: __m128i, d: __m128i, rgb: &mut [u8; 3 * BLOCK]) {
    let second = _mm_or_si128(_mm_srli_si128::<4>(b), _mm_slli_si128::<8>(c));
    let third = _mm_or_si128(_mm_srli_si128::<8>(c), _mm_slli_si128::<4>(d));
    store(rgb, 0, _mm_or_si128(a, _mm_slli_si128::<12>(b)));
    store(rgb, 1, second);
    store(rgb, 2, third);
}

/// The colours of four pixels in the first 12 bytes, and zeros after them.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn compress(rgba: __m128i) -> __m128i {
    // Six bytes at the start of each half.
    let first = _mm_and_si128(rgba, _mm_setr_epi32(0xFF_FFFF, 0, 0xFF_FFFF, 0));
    let second = _mm_and_si128(rgba, _mm_setr_epi32(0, 0xFF_FFFF, 0, 0xFF_FFFF));
    let halves = _mm_or_si128(first, _mm_srli_epi64::<8>(second));
    let high = _mm_and_si128(halves, _mm_setr_epi32(0, 0, -1, -1));
    _mm_or_si128(_mm_move_epi64(halves), _mm_srli_si128::<2>(high))
}

#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse2"))]
fn rgba_to_rgb(rgba: &[u8], rgb: &mut [u8]) {
    let (rgba, rgba_rest) = rgba.as_chunks::<{ 4 * BLOCK }>();
    let (rgb, rgb_rest) = rgb.as_chunks_mut::<{ 3 * BLOCK }>();
    for (rgba, rgb) in rgba.iter().zip(rgb) {
        let part = |i| compress(load(rgba, i));
        join(part(0), part(1), part(2), part(3), rgb);
    }
    (portable::KERNELS.rgba_to_rgb)(rgba_rest, rgb_rest);
}
