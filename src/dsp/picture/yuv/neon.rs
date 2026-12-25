// Ported from libwebp 1.6.0 (4fa2191): src/dsp/yuv_neon.c
//
// Copyright 2017 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the RGB to YUV half only,
// with row widths taken from the slices; `accumulate_rgba` and what is in
// `Gamma` are new.

use std::arch::aarch64::*;

use super::{
    GammaTables, PixelBytes, YuvKernels,
    gamma::{ALPHA_FIX, GAMMA_TAB_SIZE},
    portable,
};
use crate::dsp::picture::neon::*;

/// Only for CPUs with NEON: `select` hands this out after checking.
pub(super) static KERNELS: YuvKernels = YuvKernels {
    // SAFETY: (all seven) this table is private to `yuv` and only returned when
    // the CPU has NEON, the one feature these functions need.
    rgb24_to_y: |rgb, y| unsafe { rgb24_to_y::<false>(rgb, y) },
    // SAFETY: as above.
    bgr24_to_y: |bgr, y| unsafe { rgb24_to_y::<true>(bgr, y) },
    // SAFETY: as above.
    argb_to_y: |argb, y| unsafe { argb_to_y(argb, y) },
    // SAFETY: as above.
    argb_to_uv: |argb, u, v, do_store| unsafe { argb_to_uv(argb, u, v, do_store) },
    // SAFETY: as above.
    rgba32_to_uv: |rgba, u, v| unsafe { rgba32_to_uv(rgba, u, v) },
    // SAFETY: as above.
    accumulate_rgba: |rows, channels, gamma, sums| unsafe {
        accumulate_rgba(rows, channels, gamma, sums)
    },
    // SAFETY: as above.
    convert_rows: |rows, bytes, gamma, y, u, v| unsafe {
        match bytes {
            PixelBytes::Rgb => convert_rows::<3, false>(rows, gamma, y, u, v),
            PixelBytes::Bgr => convert_rows::<3, true>(rows, gamma, y, u, v),
            PixelBytes::Rgbx => convert_rows::<4, false>(rows, gamma, y, u, v),
            PixelBytes::Bgrx => convert_rows::<4, true>(rows, gamma, y, u, v),
        }
    },
};

/// Luma of 16 pixels.
///
/// The coefficients 16839, 33059 and 6420 are split into bytes, so that all
/// products fit 16 bits. The sum of the low ones only matters by what it
/// carries into the high ones, as the rounding constant has no low byte.
#[inline]
#[target_feature(enable = "neon")]
fn luma_x16(r: uint8x16_t, g: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    let half = |r: uint8x8_t, g: uint8x8_t, b: uint8x8_t| {
        let rounding = vdupq_n_u16((16 << 8) + (1 << 7));
        let low = vmull_u8(r, vdup_n_u8((16839 & 0xFF) as u8));
        let low = vmlal_u8(low, g, vdup_n_u8((33059 & 0xFF) as u8));
        let low = vmlal_u8(low, b, vdup_n_u8((6420 & 0xFF) as u8));
        let high = vmlal_u8(rounding, r, vdup_n_u8((16839 >> 8) as u8));
        let high = vmlal_u8(high, g, vdup_n_u8((33059 >> 8) as u8));
        let high = vmlal_u8(high, b, vdup_n_u8((6420 >> 8) as u8));
        vreinterpretq_u8_u16(vsraq_n_u16::<8>(high, low))
    };
    let first = half(vget_low_u8(r), vget_low_u8(g), vget_low_u8(b));
    let second = half(vget_high_u8(r), vget_high_u8(g), vget_high_u8(b));
    vuzp2q_u8(first, second)
}

#[target_feature(enable = "neon")]
fn rgb24_to_y<const BGR: bool>(rgb: &[u8], y: &mut [u8]) {
    let width = y.len();
    let rgb = &rgb[..3 * width];
    let mut i = 0;
    while i + 16 <= width {
        let p = load_u8x16x3(rgb, 3 * i);
        let luma = if BGR {
            luma_x16(p.2, p.1, p.0)
        } else {
            luma_x16(p.0, p.1, p.2)
        };
        store_u8x16(y, i, luma);
        i += 16;
    }
    if BGR {
        portable::bgr24_to_y(&rgb[3 * i..], &mut y[i..]);
    } else {
        portable::rgb24_to_y(&rgb[3 * i..], &mut y[i..]);
    }
}

#[target_feature(enable = "neon")]
fn argb_to_y(argb: &[u32], y: &mut [u8]) {
    let width = y.len();
    let argb = &argb[..width];
    let mut i = 0;
    while i + 16 <= width {
        let p = load_argb_x16(argb, i);
        store_u8x16(y, i, luma_x16(p.2, p.1, p.0));
        i += 16;
    }
    portable::argb_to_y(&argb[i..], &mut y[i..]);
}

/// The tables of `GammaTables`, for vector lookups.
#[derive(Clone, Copy)]
struct Gamma {
    excess: [uint8x16x4_t; 4],
    start: uint8x16x2_t,
    step: uint8x16x2_t,
}

impl Gamma {
    #[inline]
    #[target_feature(enable = "neon")]
    fn new(gamma: &GammaTables) -> Self {
        let quarter = |at: usize| {
            let part = |i: usize| load_u8x16(&gamma.linear_excess, at + 16 * i);
            uint8x16x4_t(part(0), part(1), part(2), part(3))
        };
        let pair = |table: &[u8; GAMMA_TAB_SIZE]| {
            uint8x16x2_t(load_u8x16(table, 0), load_u8x16(table, 16))
        };
        Gamma {
            excess: [quarter(0), quarter(64), quarter(128), quarter(192)],
            start: pair(&gamma.gamma_start),
            step: pair(&gamma.gamma_step),
        }
    }

    /// `linear_excess` of 16 values.
    #[inline]
    #[target_feature(enable = "neon")]
    fn excess(&self, v: uint8x16_t) -> uint8x16_t {
        let e = vqtbl4q_u8(self.excess[0], v);
        let e = vqtbx4q_u8(e, self.excess[1], veorq_u8(v, vdupq_n_u8(0x40)));
        let e = vqtbx4q_u8(e, self.excess[2], veorq_u8(v, vdupq_n_u8(0x80)));
        vqtbx4q_u8(e, self.excess[3], veorq_u8(v, vdupq_n_u8(0xC0)))
    }

    /// The linear values of 16 others: the simple part, and what a lookup says is
    /// above it.
    #[inline]
    #[target_feature(enable = "neon")]
    fn to_linear(self, v: uint8x16_t) -> [uint16x8_t; 2] {
        let excess = self.excess(v);
        let small = vminq_u8(v, vmvnq_u8(v));
        let low = vaddl_u8(vget_low_u8(small), vget_low_u8(small));
        let high = vaddl_high_u8(small, small);
        [
            vaddw_u8(
                vaddq_u16(low, vshll_n_u8::<4>(vget_low_u8(v))),
                vget_low_u8(excess),
            ),
            vaddw_high_u8(vaddq_u16(high, vshll_high_n_u8::<4>(v)), excess),
        ]
    }

    /// The same as `GammaTables::from_linear`: between two values of a table.
    #[inline]
    #[target_feature(enable = "neon")]
    fn convert(self, linear: uint16x8_t) -> uint16x8_t {
        let position = vshrn_n_u16::<8>(linear);
        let position = vshr_n_u8::<1>(position);
        let x = vandq_u16(linear, vdupq_n_u16(0x1FF));
        let step = vmovl_u8(vqtbl2_u8(self.step, position));
        let start = vshll_n_u8::<2>(vqtbl2_u8(self.start, position));
        vrsraq_n_u16::<7>(start, vmulq_u16(step, x))
    }

    /// The gamma-corrected sums of eight 2x2 blocks of one channel, given its
    /// values in two rows. The same as `GammaTables::sum_4`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn sum_4_x8(&self, row0: uint8x16_t, row1: uint8x16_t) -> uint16x8_t {
        // To linear light as in `to_linear`.
        let sum = |a: uint8x16_t, b: uint8x16_t| vpadalq_u8(vpaddlq_u8(a), b);
        let small = |v: uint8x16_t| vminq_u8(v, vmvnq_u8(v));
        let linear = sum(self.excess(row0), self.excess(row1));
        let linear = vaddq_u16(linear, vshlq_n_u16::<1>(sum(small(row0), small(row1))));
        let linear = vaddq_u16(linear, vshlq_n_u16::<4>(sum(row0, row1)));
        self.convert(linear)
    }
}

/// See `YuvKernels::accumulate_rgba`.
#[target_feature(enable = "neon")]
fn accumulate_rgba(rows: [&[u8]; 2], channels: [usize; 4], gamma: &GammaTables, sums: &mut [u16]) {
    let tables = Gamma::new(gamma);
    let (steps, rest) = sums.as_chunks_mut::<32>();
    let done = steps.len();
    for (i, sums) in steps.iter_mut().enumerate() {
        // No `map` of arrays: the closures would stay calls.
        let load = |row: &[u8]| {
            let p = load_u8x16x4(row, 64 * i);
            let p = [p.0, p.1, p.2, p.3];
            let [r, g, b, a] = channels;
            [p[r % 4], p[g % 4], p[b % 4], p[a % 4]]
        };
        let (row0, row1) = (load(rows[0]), load(rows[1]));
        let widen = |a: uint8x16_t| [vmovl_u8(vget_low_u8(a)), vmovl_high_u8(a)];
        let (alpha0, alpha1) = (widen(row0[3]), widen(row1[3]));
        let total = vpadalq_u8(vpaddlq_u8(row0[3]), row1[3]);
        // This is INV_ALPHA: a quotient that is not whole is further below the
        // next whole number than the rounding to 24 bits can take it.
        let invert = |total: uint32x4_t| {
            let scale = vdupq_n_f32((1 << ALPHA_FIX) as f32);
            vcvtq_u32_f32(vdivq_f32(scale, vcvtq_f32_u32(total)))
        };
        let inverse = [
            invert(vmovl_u16(vget_low_u16(total))),
            invert(vmovl_high_u16(total)),
        ];
        // Without a weight, and also where the division was by zero.
        let plain = vorrq_u16(vceqzq_u16(total), vceqq_u16(total, vdupq_n_u16(4 * 0xFF)));
        let channel = |c: usize| {
            let linear = [tables.to_linear(row0[c]), tables.to_linear(row1[c])];
            let weighted = |half: usize| {
                let (v0, v1) = (linear[0][half], linear[1][half]);
                let (a0, a1) = (alpha0[half], alpha1[half]);
                let low = vmull_u16(vget_low_u16(v0), vget_low_u16(a0));
                let low = vmlal_u16(low, vget_low_u16(v1), vget_low_u16(a1));
                let high = vmlal_high_u16(vmull_high_u16(v0, a0), v1, a1);
                // The products fit 32 bits.
                vmulq_u32(vpaddq_u32(low, high), inverse[half])
            };
            const { assert!(ALPHA_FIX - 2 == 17) };
            let average = vshrn_high_n_u32::<16>(vshrn_n_u32::<16>(weighted(0)), weighted(1));
            let average = vshrq_n_u16::<1>(average);
            let sum = vpaddq_u16(
                vaddq_u16(linear[0][0], linear[1][0]),
                vaddq_u16(linear[0][1], linear[1][1]),
            );
            tables.convert(vbslq_u16(plain, sum, average))
        };
        let all = uint16x8x4_t(channel(0), channel(1), channel(2), total);
        store_u16x8x4(sums, 0, all);
    }
    let rows = rows.map(|row| &row[64 * done..]);
    portable::accumulate_rgba(rows, channels, gamma, rest);
}

#[target_feature(enable = "neon")]
fn convert_rows<const STEP: usize, const BGR: bool>(
    [row0, row1]: [&[u8]; 2],
    gamma: &GammaTables,
    [y0, y1]: [&mut [u8]; 2],
    u: &mut [u8],
    v: &mut [u8],
) -> usize {
    let width = y0.len();
    let gamma = Gamma::new(gamma);
    let load = |row: &[u8], i: usize| {
        let (a, b, c) = if STEP == 3 {
            let p = load_u8x16x3(row, 3 * i);
            (p.0, p.1, p.2)
        } else {
            let p = load_u8x16x4(row, 4 * i);
            (p.0, p.1, p.2)
        };
        if BGR { [c, b, a] } else { [a, b, c] }
    };
    let mut i = 0;
    while i + 16 <= width {
        let [r0, g0, b0] = load(row0, i);
        let [r1, g1, b1] = load(row1, i);
        store_u8x16(y0, i, luma_x16(r0, g0, b0));
        store_u8x16(y1, i, luma_x16(r1, g1, b1));
        let r = gamma.sum_4_x8(r0, r1);
        let g = gamma.sum_4_x8(g0, g1);
        let b = gamma.sum_4_x8(b0, b1);
        let (new_u, new_v) = convert_rgb_to_uv::<2>(r, g, b);
        store_u8x8(u, i / 2, new_u);
        store_u8x8(v, i / 2, new_v);
        i += 16;
    }
    i
}

/// Computes `((c0 * r + c1 * g + c2 * b) >> 16) + offset`.
#[inline]
#[target_feature(enable = "neon")]
fn multiply_16b(rgb: [int16x8_t; 3], c: [i16; 3], offset: i16) -> int16x8_t {
    let [r, g, b] = rgb;
    let lo = vmull_n_s16(vget_low_s16(r), c[0]);
    let hi = vmull_n_s16(vget_high_s16(r), c[0]);
    let lo = vmlal_n_s16(lo, vget_low_s16(g), c[1]);
    let hi = vmlal_n_s16(hi, vget_high_s16(g), c[1]);
    let lo = vmlal_n_s16(lo, vget_low_s16(b), c[2]);
    let hi = vmlal_n_s16(hi, vget_high_s16(b), c[2]);
    let sum = vcombine_s16(vshrn_n_s32::<16>(lo), vshrn_n_s32::<16>(hi));
    vaddq_s16(sum, vdupq_n_s16(offset))
}

/// The chroma of sums of `1 << SHIFT` pixels.
#[inline]
#[target_feature(enable = "neon")]
fn convert_rgb_to_uv<const SHIFT: i32>(
    r: uint16x8_t,
    g: uint16x8_t,
    b: uint16x8_t,
) -> (uint8x8_t, uint8x8_t) {
    let rgb = [
        vreinterpretq_s16_u16(r),
        vreinterpretq_s16_u16(g),
        vreinterpretq_s16_u16(b),
    ];
    let u = multiply_16b(rgb, [-9719, -19081, 28800], 128 << SHIFT);
    let v = multiply_16b(rgb, [28800, -24116, -4684], 128 << SHIFT);
    (vqrshrun_n_s16::<SHIFT>(u), vqrshrun_n_s16::<SHIFT>(v))
}

#[target_feature(enable = "neon")]
fn rgba32_to_uv(rgba: &[u16], u: &mut [u8], v: &mut [u8]) {
    let width = u.len();
    let rgba = &rgba[..4 * width];
    let v = &mut v[..width];
    let mut i = 0;
    while i + 8 <= width {
        let p = load_u16x8x4(rgba, 4 * i);
        let (new_u, new_v) = convert_rgb_to_uv::<2>(p.0, p.1, p.2);
        store_u8x8(u, i, new_u);
        store_u8x8(v, i, new_v);
        i += 8;
    }
    portable::rgba32_to_uv(&rgba[4 * i..], &mut u[i..], &mut v[i..]);
}

#[target_feature(enable = "neon")]
fn argb_to_uv(argb: &[u32], u: &mut [u8], v: &mut [u8], do_store: bool) {
    let src_width = argb.len();
    let mut i = 0;
    while i + 16 <= src_width {
        let p = load_argb_x16(argb, i);
        // Add pairs of neighbours.
        let r = vpaddlq_u8(p.2);
        let g = vpaddlq_u8(p.1);
        let b = vpaddlq_u8(p.0);
        let (mut new_u, mut new_v) = convert_rgb_to_uv::<1>(r, g, b);
        if !do_store {
            new_u = vrhadd_u8(new_u, load_u8x8(u, i / 2));
            new_v = vrhadd_u8(new_v, load_u8x8(v, i / 2));
        }
        store_u8x8(u, i / 2, new_u);
        store_u8x8(v, i / 2, new_v);
        i += 16;
    }
    portable::argb_to_uv(&argb[i..], &mut u[i / 2..], &mut v[i / 2..], do_store);
}
