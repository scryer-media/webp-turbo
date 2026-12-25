// Ported from libwebp 1.6.0 (4fa2191): sharpyuv/sharpyuv_csp.c,
// sharpyuv/sharpyuv_csp.h
//
// Copyright 2022 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust.

//! RGB to YUV matrices.

/// Weights of R, G and B and an offset for each of Y, U and V, in 16-bit fixed
/// point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConversionMatrix {
    pub(crate) rgb_to_y: [i32; 4],
    pub(crate) rgb_to_u: [i32; 4],
    pub(crate) rgb_to_v: [i32; 4],
}

impl ConversionMatrix {
    /// All twelve numbers, those of Y first.
    pub(crate) fn coefficients(&self) -> [i32; 12] {
        let mut all = [0; 12];
        let rows = [self.rgb_to_y, self.rgb_to_u, self.rgb_to_v];
        for (all, row) in all.chunks_exact_mut(4).zip(rows) {
            all.copy_from_slice(&row);
        }
        all
    }
}

/// The values Y, U and V can take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Range {
    /// 0 to 255, for 8 bits.
    Full,
    /// Y in 16 to 235, U and V in 16 to 240, for 8 bits.
    Limited,
}

/// A YUV colour space, where Y is `kr * r + (1 - kr - kb) * g + kb * b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ColorSpace {
    pub(crate) kr: f32,
    pub(crate) kb: f32,
    /// 8, 10 or 12.
    pub(crate) bit_depth: u32,
    pub(crate) range: Range,
}

fn to_fixed_16(f: f32) -> i32 {
    (f * 65536.0 + 0.5).floor() as i32
}

impl ColorSpace {
    /// The matrix from RGB to this colour space.
    pub(crate) fn conversion_matrix(&self) -> ConversionMatrix {
        let (kr, kb) = (self.kr, self.kb);
        let kg = 1.0 - kr - kb;
        let cb = 0.5 / (1.0 - kb);
        let cr = 0.5 / (1.0 - kr);

        debug_assert!(self.bit_depth >= 8);
        let shift = self.bit_depth - 8;
        let denom = ((1 << self.bit_depth) - 1) as f32;
        let mut scale_y = 1.0;
        let mut add_y = 0.0;
        let mut scale_u = cb;
        let mut scale_v = cr;
        let add_uv = (128 << shift) as f32;
        if self.range == Range::Limited {
            scale_y *= (219 << shift) as f32 / denom;
            scale_u *= (224 << shift) as f32 / denom;
            scale_v *= (224 << shift) as f32 / denom;
            add_y = (16 << shift) as f32;
        }

        ConversionMatrix {
            rgb_to_y: [kr * scale_y, kg * scale_y, kb * scale_y, add_y].map(to_fixed_16),
            rgb_to_u: [-kr * scale_u, -kg * scale_u, (1.0 - kb) * scale_u, add_uv].map(to_fixed_16),
            rgb_to_v: [(1.0 - kr) * scale_v, -kg * scale_v, -kb * scale_v, add_uv].map(to_fixed_16),
        }
    }
}

/// The predefined matrices, for 8 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MatrixType {
    /// WebP's own, close to `Rec601Limited` but not the same.
    WebP,
    Rec601Limited,
    Rec601Full,
    Rec709Limited,
    Rec709Full,
}

// WebP's matrix, from
// Y = 0.2569 * R + 0.5044 * G + 0.0979 * B + 16
// U = -0.1483 * R - 0.2911 * G + 0.4394 * B + 128
// V = 0.4394 * R - 0.3679 * G - 0.0715 * B + 128
static WEBP_MATRIX: ConversionMatrix = ConversionMatrix {
    rgb_to_y: [16839, 33059, 6420, 16 << 16],
    rgb_to_u: [-9719, -19081, 28800, 128 << 16],
    rgb_to_v: [28800, -24116, -4684, 128 << 16],
};

static REC601_LIMITED_MATRIX: ConversionMatrix = ConversionMatrix {
    rgb_to_y: [16829, 33039, 6416, 16 << 16],
    rgb_to_u: [-9714, -19071, 28784, 128 << 16],
    rgb_to_v: [28784, -24103, -4681, 128 << 16],
};

static REC601_FULL_MATRIX: ConversionMatrix = ConversionMatrix {
    rgb_to_y: [19595, 38470, 7471, 0],
    rgb_to_u: [-11058, -21710, 32768, 128 << 16],
    rgb_to_v: [32768, -27439, -5329, 128 << 16],
};

static REC709_LIMITED_MATRIX: ConversionMatrix = ConversionMatrix {
    rgb_to_y: [11966, 40254, 4064, 16 << 16],
    rgb_to_u: [-6596, -22189, 28784, 128 << 16],
    rgb_to_v: [28784, -26145, -2639, 128 << 16],
};

static REC709_FULL_MATRIX: ConversionMatrix = ConversionMatrix {
    rgb_to_y: [13933, 46871, 4732, 0],
    rgb_to_u: [-7509, -25259, 32768, 128 << 16],
    rgb_to_v: [32768, -29763, -3005, 128 << 16],
};

impl MatrixType {
    pub(crate) const ALL: [MatrixType; 5] = [
        MatrixType::WebP,
        MatrixType::Rec601Limited,
        MatrixType::Rec601Full,
        MatrixType::Rec709Limited,
        MatrixType::Rec709Full,
    ];

    pub(crate) fn matrix(self) -> &'static ConversionMatrix {
        match self {
            MatrixType::WebP => &WEBP_MATRIX,
            MatrixType::Rec601Limited => &REC601_LIMITED_MATRIX,
            MatrixType::Rec601Full => &REC601_FULL_MATRIX,
            MatrixType::Rec709Limited => &REC709_LIMITED_MATRIX,
            MatrixType::Rec709Full => &REC709_FULL_MATRIX,
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::picture as oracle;

    use super::*;

    #[test]
    fn matrices_match_libwebp() {
        for (index, matrix_type) in MatrixType::ALL.into_iter().enumerate() {
            let expected = oracle::sharp_yuv_matrix(index as i32);
            assert_eq!(matrix_type.matrix().coefficients(), expected);
        }
        for (kr, kb) in [(0.2990, 0.1140), (0.2126, 0.0722), (0.2627, 0.0593)] {
            for bit_depth in [8, 10, 12] {
                for range in [Range::Full, Range::Limited] {
                    let space = ColorSpace {
                        kr,
                        kb,
                        bit_depth,
                        range,
                    };
                    let expected = oracle::sharp_yuv_compute_matrix(
                        kr,
                        kb,
                        bit_depth as i32,
                        range == Range::Limited,
                    );
                    assert_eq!(
                        space.conversion_matrix().coefficients(),
                        expected,
                        "{space:?}"
                    );
                }
            }
        }
    }
}
