// Ported from libwebp 1.6.0 (4fa2191): src/dsp/upsampling.c, src/dsp/yuv.h
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; U
// and V are interpolated apart rather than packed in one word.

// LANE-SEAM: duplicates src/dsp/dec (the YUV to RGB conversion and the fancy
// upsampler).

//! YUV 4:2:0 to ARGB, with the chroma interpolated.

/// Clips a value with 6 bits of fraction.
#[inline]
fn clip_8(v: i32) -> u32 {
    (v >> 6).clamp(0, 255) as u32
}

#[inline]
fn yuv_to_argb(y: u8, u: u32, v: u32) -> u32 {
    let mult_hi = |v: i32, coeff: i32| (v * coeff) >> 8;
    let (y, u, v) = (mult_hi(y.into(), 19077), u as i32, v as i32);
    let r = clip_8(y + mult_hi(v, 26149) - 14234);
    let g = clip_8(y - mult_hi(u, 6419) - mult_hi(v, 13320) + 8708);
    let b = clip_8(y + mult_hi(u, 33050) - 17685);
    0xFF00_0000 | r << 16 | g << 8 | b
}

/// Converts one row. `near` is the U and V row that covers it and `far` the
/// other one next to it. Given samples laid out in a square as
/// ```text
/// [a b]
/// [c d]
/// ```
/// the four pixels between them have, from the top left one,
/// `(9 * a + 3 * b + 3 * c + d + 8) / 16` and so on.
pub(super) fn upsample_row(y: &[u8], near: [&[u8]; 2], far: [&[u8]; 2], dst: &mut [u32]) {
    let len = y.len();
    let uv_width = len.div_ceil(2);
    let [near_u, near_v] = near.map(|row| &row[..uv_width]);
    let [far_u, far_v] = far.map(|row| &row[..uv_width]);
    let dst = &mut dst[..len];
    let edge = |near: u8, far: u8| (3 * u32::from(near) + u32::from(far) + 2) >> 2;

    dst[0] = yuv_to_argb(y[0], edge(near_u[0], far_u[0]), edge(near_v[0], far_v[0]));

    // The two pixels between each pair of chroma samples.
    let chroma =
        (near_u.windows(2).zip(far_u.windows(2))).zip(near_v.windows(2).zip(far_v.windows(2)));
    let pixels = y[1..].chunks_exact(2).zip(dst[1..].chunks_exact_mut(2));
    for ((y, dst), ((near_u, far_u), (near_v, far_v))) in pixels.zip(chroma) {
        let between = |near: &[u8], far: &[u8]| {
            let (a, b) = (u32::from(near[0]), u32::from(near[1]));
            let (c, d) = (u32::from(far[0]), u32::from(far[1]));
            let average = a + b + c + d + 8;
            let diagonal_12 = (average + 2 * (b + c)) >> 3;
            let diagonal_03 = (average + 2 * (a + d)) >> 3;
            [(diagonal_12 + a) >> 1, (diagonal_03 + b) >> 1]
        };
        let u = between(near_u, far_u);
        let v = between(near_v, far_v);
        dst[0] = yuv_to_argb(y[0], u[0], v[0]);
        dst[1] = yuv_to_argb(y[1], u[1], v[1]);
    }

    if len % 2 == 0 {
        let last = uv_width - 1;
        dst[len - 1] = yuv_to_argb(
            y[len - 1],
            edge(near_u[last], far_u[last]),
            edge(near_v[last], far_v[last]),
        );
    }
}
