//! The animation kernels with NEON.

use std::arch::aarch64::*;

use super::{AnimKernels, portable};

/// Only for CPUs with NEON: `select` hands this out after checking.
pub(super) static KERNELS: AnimKernels = AnimKernels {
    // SAFETY: (all three) this table is private to `anim` and only returned
    // when the CPU has NEON, the one feature these functions need.
    blend_row: |frame, canvas| unsafe { blend_row(frame, canvas) },
    // The compiler vectorises this one.
    blend_row_premultiplied: portable::blend_row_premultiplied,
    // SAFETY: as above.
    rgb_to_rgba: |rgb, rgba| unsafe { rgb_to_rgba(rgb, rgba) },
    // SAFETY: as above.
    rgba_to_rgb: |rgba, rgb| unsafe { rgba_to_rgb(rgba, rgb) },
};

/// How many pixels the loops take at a time.
const BLOCK: usize = 16;

/// `x * a + y * b` for the low and the high lanes.
#[inline]
#[target_feature(enable = "neon")]
fn weigh(x: uint8x16_t, a: uint8x16_t, y: uint8x16_t, b: uint8x16_t) -> [uint16x8_t; 2] {
    let low = vmull_u8(vget_low_u8(x), vget_low_u8(a));
    let high = vmull_high_u8(x, a);
    [
        vmlal_u8(low, vget_low_u8(y), vget_low_u8(b)),
        vmlal_high_u8(high, y, b),
    ]
}

/// `sum / 255`, rounded down, for sums up to 255 * 255.
#[inline]
#[target_feature(enable = "neon")]
fn divide_by_255([low, high]: [uint16x8_t; 2]) -> uint8x16_t {
    // sum / 255 = (sum + 1 + (sum >> 8)) >> 8
    let one = vdupq_n_u16(1);
    let low = vaddq_u16(vsraq_n_u16::<8>(low, low), one);
    let high = vaddq_u16(vsraq_n_u16::<8>(high, high), one);
    vuzp2q_u8(vreinterpretq_u8_u16(low), vreinterpretq_u8_u16(high))
}

/// `blended` but for the pixels that are opaque or fully transparent, which are
/// those of `src` and `dst`.
#[inline]
#[target_feature(enable = "neon")]
fn keep_whole(src: uint8x16x4_t, dst: uint8x16x4_t, blended: uint8x16x4_t) -> uint8x16x4_t {
    let opaque = vceqq_u8(src.3, vdupq_n_u8(255));
    let transparent = vceqzq_u8(src.3);
    let pick = |s, d, b| vbslq_u8(opaque, s, vbslq_u8(transparent, d, b));
    uint8x16x4_t(
        pick(src.0, dst.0, blended.0),
        pick(src.1, dst.1, blended.1),
        pick(src.2, dst.2, blended.2),
        pick(src.3, dst.3, blended.3),
    )
}

/// Blends pixels over opaque ones.
#[inline]
#[target_feature(enable = "neon")]
fn blend_over_opaque(src: uint8x16x4_t, dst: uint8x16x4_t) -> uint8x16x4_t {
    let rest = vmvnq_u8(src.3);
    let one = vdupq_n_u16(1);
    // The scale for a sum of 255 is rounded down, which turns the exact
    // quotients into the next lower ones.
    let blend = |s, d| {
        let [low, high] = weigh(s, src.3, d, rest);
        divide_by_255([vqsubq_u16(low, one), vqsubq_u16(high, one)])
    };
    let blended = uint8x16x4_t(
        blend(src.0, dst.0),
        blend(src.1, dst.1),
        blend(src.2, dst.2),
        dst.3,
    );
    keep_whole(src, dst, blended)
}

/// Blends pixels over others that are not all opaque.
#[inline]
#[target_feature(enable = "neon")]
fn blend_over_any(src: uint8x16x4_t, dst: uint8x16x4_t) -> uint8x16x4_t {
    // dst_alpha * (256 - src_alpha) / 256, rounded down.
    let rest = vmvnq_u8(src.3);
    let low = vmull_u8(vget_low_u8(dst.3), vget_low_u8(rest));
    let high = vmull_high_u8(dst.3, rest);
    let low = vaddw_u8(low, vget_low_u8(dst.3));
    let high = vaddw_high_u8(high, dst.3);
    let dst_factor = vuzp2q_u8(vreinterpretq_u8_u16(low), vreinterpretq_u8_u16(high));
    let alpha = vaddq_u8(src.3, dst_factor);

    // 2^24 / alpha, rounded down. The quotient in single precision is never
    // rounded up to a whole number, which the test over every alpha shows. An
    // alpha of 0 is only found where the canvas is kept.
    let unit = vdupq_n_f32(16_777_216.);
    let scale = |alpha| vcvtq_u32_f32(vdivq_f32(unit, vcvtq_f32_u32(alpha)));
    let (low, high) = (vmovl_u8(vget_low_u8(alpha)), vmovl_high_u8(alpha));
    let scales = [
        scale(vmovl_u16(vget_low_u16(low))),
        scale(vmovl_high_u16(low)),
        scale(vmovl_u16(vget_low_u16(high))),
        scale(vmovl_high_u16(high)),
    ];
    // The top byte of each product.
    let blend = |s, d| {
        let [low, high] = weigh(s, src.3, d, dst_factor);
        let products = [
            vmulq_u32(vmovl_u16(vget_low_u16(low)), scales[0]),
            vmulq_u32(vmovl_high_u16(low), scales[1]),
            vmulq_u32(vmovl_u16(vget_low_u16(high)), scales[2]),
            vmulq_u32(vmovl_high_u16(high), scales[3]),
        ]
        .map(|product| vreinterpretq_u16_u32(product));
        let low = vuzp2q_u16(products[0], products[1]);
        let high = vuzp2q_u16(products[2], products[3]);
        vuzp2q_u8(vreinterpretq_u8_u16(low), vreinterpretq_u8_u16(high))
    };
    let blended = uint8x16x4_t(
        blend(src.0, dst.0),
        blend(src.1, dst.1),
        blend(src.2, dst.2),
        alpha,
    );
    keep_whole(src, dst, blended)
}

#[target_feature(enable = "neon")]
fn blend_row(frame: &[u8], canvas: &mut [u8]) {
    let (frame, frame_rest) = frame.as_chunks::<{ 4 * BLOCK }>();
    let (canvas, canvas_rest) = canvas.as_chunks_mut::<{ 4 * BLOCK }>();
    for (frame, canvas) in frame.iter().zip(canvas) {
        // SAFETY: `frame` is 64 bytes.
        let src = unsafe { vld4q_u8(frame.as_ptr()) };
        if vminvq_u8(src.3) == 255 {
            *canvas = *frame;
            continue;
        }
        if vmaxvq_u8(src.3) == 0 {
            continue;
        }
        // SAFETY: `canvas` is 64 bytes.
        let dst = unsafe { vld4q_u8(canvas.as_ptr()) };
        let blended = if vminvq_u8(dst.3) == 255 {
            blend_over_opaque(src, dst)
        } else {
            blend_over_any(src, dst)
        };
        // SAFETY: `canvas` is 64 bytes.
        unsafe { vst4q_u8(canvas.as_mut_ptr(), blended) };
    }
    (portable::KERNELS.blend_row)(frame_rest, canvas_rest);
}

#[target_feature(enable = "neon")]
fn rgb_to_rgba(rgb: &[u8], rgba: &mut [u8]) {
    let (rgb, rgb_rest) = rgb.as_chunks::<{ 3 * BLOCK }>();
    let (rgba, rgba_rest) = rgba.as_chunks_mut::<{ 4 * BLOCK }>();
    let opaque = vdupq_n_u8(255);
    for (rgb, rgba) in rgb.iter().zip(rgba) {
        // SAFETY: `rgb` is 48 bytes.
        let uint8x16x3_t(r, g, b) = unsafe { vld3q_u8(rgb.as_ptr()) };
        // SAFETY: `rgba` is 64 bytes.
        unsafe { vst4q_u8(rgba.as_mut_ptr(), uint8x16x4_t(r, g, b, opaque)) };
    }
    (portable::KERNELS.rgb_to_rgba)(rgb_rest, rgba_rest);
}

#[target_feature(enable = "neon")]
fn rgba_to_rgb(rgba: &[u8], rgb: &mut [u8]) {
    let (rgba, rgba_rest) = rgba.as_chunks::<{ 4 * BLOCK }>();
    let (rgb, rgb_rest) = rgb.as_chunks_mut::<{ 3 * BLOCK }>();
    for (rgba, rgb) in rgba.iter().zip(rgb) {
        // SAFETY: `rgba` is 64 bytes.
        let uint8x16x4_t(r, g, b, _) = unsafe { vld4q_u8(rgba.as_ptr()) };
        // SAFETY: `rgb` is 48 bytes.
        unsafe { vst3q_u8(rgb.as_mut_ptr(), uint8x16x3_t(r, g, b)) };
    }
    (portable::KERNELS.rgba_to_rgb)(rgba_rest, rgb_rest);
}
