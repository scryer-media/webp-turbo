//! The animation kernels with NEON.

use std::arch::aarch64::*;

use super::{AnimKernels, portable};

/// Only for CPUs with NEON: `select` hands this out after checking.
pub(super) static KERNELS: AnimKernels = AnimKernels {
    // SAFETY: (all three) this table is private to `anim` and only returned
    // when the CPU has NEON, the one feature these functions need.
    blend_row: |frame, canvas| unsafe { blend_row(frame, canvas) },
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

/// `sum / divisor`, rounded down, where that is below 256.
#[inline]
#[target_feature(enable = "neon")]
fn divide(sum: [uint16x8_t; 2], divisor: [float32x4_t; 4]) -> uint8x16_t {
    // Single precision has the exact values, and is far finer than the
    // 1 / 255 that a quotient is at least below the next integer. The
    // portable version's multiplication gives the same.
    let quotient =
        |sum: uint16x4_t, divisor| vcvtq_u32_f32(vdivq_f32(vcvtq_f32_u32(vmovl_u16(sum)), divisor));
    let [low, high] = sum;
    let low = vuzp1q_u16(
        vreinterpretq_u16_u32(quotient(vget_low_u16(low), divisor[0])),
        vreinterpretq_u16_u32(quotient(vget_high_u16(low), divisor[1])),
    );
    let high = vuzp1q_u16(
        vreinterpretq_u16_u32(quotient(vget_low_u16(high), divisor[2])),
        vreinterpretq_u16_u32(quotient(vget_high_u16(high), divisor[3])),
    );
    vuzp1q_u8(vreinterpretq_u8_u16(low), vreinterpretq_u8_u16(high))
}

/// Blends pixels over others that are not all opaque.
#[inline]
#[target_feature(enable = "neon")]
fn blend_over_any(src: uint8x16x4_t, dst: uint8x16x4_t) -> uint8x16x4_t {
    let (src_alpha, dst_alpha) = (src.3, dst.3);
    // dst_alpha * (255 - src_alpha) / 255, rounded to nearest.
    let rest = vmvnq_u8(src_alpha);
    let low = vmull_u8(vget_low_u8(dst_alpha), vget_low_u8(rest));
    let high = vmull_high_u8(dst_alpha, rest);
    let dst_factor = vraddhn_high_u16(
        vraddhn_u16(low, vrshrq_n_u16::<8>(low)),
        high,
        vrshrq_n_u16::<8>(high),
    );
    let alpha = vaddq_u8(src_alpha, dst_factor);

    let (low, high) = (vmovl_u8(vget_low_u8(alpha)), vmovl_high_u8(alpha));
    let divisor = [
        vcvtq_f32_u32(vmovl_u16(vget_low_u16(low))),
        vcvtq_f32_u32(vmovl_high_u16(low)),
        vcvtq_f32_u32(vmovl_u16(vget_low_u16(high))),
        vcvtq_f32_u32(vmovl_high_u16(high)),
    ];
    // Nothing is blended where there is nothing to blend, which is also the
    // only place where the divisor can be 0.
    let keep = vceqzq_u8(src_alpha);
    let blend = |src, dst| {
        let blended = divide(weigh(src, src_alpha, dst, dst_factor), divisor);
        vbslq_u8(keep, dst, blended)
    };
    uint8x16x4_t(
        blend(src.0, dst.0),
        blend(src.1, dst.1),
        blend(src.2, dst.2),
        vbslq_u8(keep, dst_alpha, alpha),
    )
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
            let rest = vmvnq_u8(src.3);
            let blend = |s, d| divide_by_255(weigh(s, src.3, d, rest));
            uint8x16x4_t(
                blend(src.0, dst.0),
                blend(src.1, dst.1),
                blend(src.2, dst.2),
                dst.3,
            )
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
