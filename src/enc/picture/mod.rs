//! Operations on a [`Picture`](super::Picture): import from RGB, colourspace
//! conversion, rescaling, cropping, transparent-area cleanup and distortion
//! metrics. Ported from libwebp's `src/enc/picture*.c`.

mod alloc;
mod csp;
mod distortion;
mod random;
mod rescale;
mod tools;

pub(super) use alloc::zeroed;
pub(crate) use csp::{PixelLayout, RowImport, YuvConversion};
pub(crate) use distortion::{Distortion, Metric, plane_distortion};
pub(crate) use tools::replace_transparent_pixels;

#[cfg(all(test, not(target_family = "wasm")))]
mod test_util {
    use libwebp_oracle::{Yuva, picture::Pixels};

    use crate::{dsp::picture::test_util::Random, enc::Picture};

    /// Sizes around every block and odd-edge case of the conversions.
    pub(super) const SIZES: &[(usize, usize)] = &[
        (1, 1),
        (1, 5),
        (2, 2),
        (5, 1),
        (3, 4),
        (4, 3),
        (4, 4),
        (7, 9),
        (8, 8),
        (16, 17),
        (19, 6),
        (33, 24),
        (63, 5),
        (67, 13),
    ];

    /// The picture's pixels without its strides, to compare with libwebp's.
    pub(super) fn pixels(picture: &Picture<'_>) -> Pixels {
        fn packed<T: Copy>(plane: &[T], stride: usize, width: usize, height: usize) -> Vec<T> {
            let rows = plane.chunks(stride).take(height);
            rows.flat_map(|row| row[..width].iter().copied()).collect()
        }
        let (width, height) = (picture.width, picture.height);
        let (uv_width, uv_height) = (picture.uv_width(), picture.uv_height());
        if picture.use_argb {
            return Pixels::Argb {
                width,
                height,
                argb: packed(&picture.argb, picture.argb_stride, width, height),
            };
        }
        Pixels::Yuva(Yuva {
            width: width as u32,
            height: height as u32,
            y: packed(&picture.y, picture.y_stride, width, height),
            u: packed(&picture.u, picture.uv_stride, uv_width, uv_height),
            v: packed(&picture.v, picture.uv_stride, uv_width, uv_height),
            a: picture
                .has_alpha_plane()
                .then(|| packed(&picture.a, picture.a_stride, width, height)),
        })
    }

    /// Noise in ARGB, with rows wider than the picture. Blocks of it are
    /// fully transparent or fully opaque.
    pub(super) fn argb(random: &mut Random, width: usize, height: usize) -> Picture<'static> {
        let stride = width + 3;
        let mut argb = random.argb(stride * height);
        for y in (0..height).step_by(8) {
            for x in (0..width).step_by(8) {
                let kind = random.below(4);
                for row in argb.chunks_mut(stride).skip(y).take(8) {
                    for pixel in &mut row[x..(x + 8).min(width)] {
                        match kind {
                            0 => *pixel &= 0x00FF_FFFF,
                            1 => *pixel |= 0xFF00_0000,
                            _ => {}
                        }
                    }
                }
            }
        }
        Picture {
            use_argb: true,
            width,
            height,
            argb,
            argb_stride: stride,
            ..Picture::default()
        }
    }

    /// Noise in YUV, with rows wider than the picture.
    pub(super) fn yuva(
        random: &mut Random,
        width: usize,
        height: usize,
        alpha: bool,
    ) -> Picture<'static> {
        let source = argb(random, width, height);
        let (y_stride, uv_stride, a_stride) = (width + 2, width.div_ceil(2) + 1, width + 5);
        let uv_len = uv_stride * height.div_ceil(2);
        let a = if alpha {
            let mut a = vec![0; a_stride * height];
            let rows = a
                .chunks_mut(a_stride)
                .zip(source.argb.chunks(source.argb_stride));
            for (a, argb) in rows {
                for (a, argb) in a.iter_mut().zip(&argb[..width]) {
                    *a = (argb >> 24) as u8;
                }
            }
            a
        } else {
            Vec::new()
        };
        Picture {
            use_argb: false,
            width,
            height,
            y: random.bytes(y_stride * height).into(),
            u: random.bytes(uv_len).into(),
            v: random.bytes(uv_len).into(),
            y_stride,
            uv_stride,
            a_stride: if alpha { a_stride } else { 0 },
            a: a.into(),
            ..Picture::default()
        }
    }
}
