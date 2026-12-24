//! The animation kernels with SSE4.1, whose shuffles serve the ones that add and
//! drop alpha. Blending is that of SSE2.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::sse2::{self, BLOCK, join, load, store};
use super::{AnimKernels, portable};

/// Only for CPUs with SSE4.1: `select` hands this out after checking.
pub(super) static KERNELS: AnimKernels = AnimKernels {
    blend_row: |frame, canvas| (sse2::KERNELS.blend_row)(frame, canvas),
    blend_row_premultiplied: portable::blend_row_premultiplied,
    // SAFETY: (both) this table is private to `anim` and only returned when the
    // CPU has SSE4.1, the one feature these functions need.
    rgb_to_rgba: |rgb, rgba| unsafe { rgb_to_rgba(rgb, rgba) },
    // SAFETY: as above.
    rgba_to_rgb: |rgba, rgb| unsafe { rgba_to_rgb(rgba, rgb) },
};

#[target_feature(enable = "sse4.1")]
fn rgb_to_rgba(rgb: &[u8], rgba: &mut [u8]) {
    let (rgb, rgb_rest) = rgb.as_chunks::<{ 3 * BLOCK }>();
    let (rgba, rgba_rest) = rgba.as_chunks_mut::<{ 4 * BLOCK }>();
    let spread = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    let opaque = _mm_set1_epi32(0xFF00_0000_u32 as i32);
    // Four pixels from the first 12 bytes.
    let expand = |rgb| _mm_or_si128(_mm_shuffle_epi8(rgb, spread), opaque);
    for (rgb, rgba) in rgb.iter().zip(rgba) {
        let (a, b, c) = (load(rgb, 0), load(rgb, 1), load(rgb, 2));
        store(rgba, 0, expand(a));
        store(rgba, 1, expand(_mm_alignr_epi8::<12>(b, a)));
        store(rgba, 2, expand(_mm_alignr_epi8::<8>(c, b)));
        store(rgba, 3, expand(_mm_srli_si128::<4>(c)));
    }
    (portable::KERNELS.rgb_to_rgba)(rgb_rest, rgba_rest);
}

#[target_feature(enable = "sse4.1")]
fn rgba_to_rgb(rgba: &[u8], rgb: &mut [u8]) {
    let (rgba, rgba_rest) = rgba.as_chunks::<{ 4 * BLOCK }>();
    let (rgb, rgb_rest) = rgb.as_chunks_mut::<{ 3 * BLOCK }>();
    let gather = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    for (rgba, rgb) in rgba.iter().zip(rgb) {
        let part = |i| _mm_shuffle_epi8(load(rgba, i), gather);
        join(part(0), part(1), part(2), part(3), rgb);
    }
    (portable::KERNELS.rgba_to_rgb)(rgba_rest, rgb_rest);
}
