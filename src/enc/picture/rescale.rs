// Ported from libwebp 1.6.0 (4fa2191): src/enc/picture_rescale_enc.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; a
// view is a copy, and a failed rescale leaves the picture as it was.

//! Copying, cropping and rescaling.

use crate::{
    dsp::picture::{
        alpha::{mult_argb_rows, mult_rows},
        argb_as_bytes, argb_as_bytes_mut,
        rescaler::{Rescaler, scaled_dimensions},
    },
    enc::{EncodeError, Picture},
};

/// `WebPCopyPlane`, from a position in `src`.
fn copy_plane<T: Copy>(
    src: &[T],
    src_stride: usize,
    (left, top): (usize, usize),
    dst: &mut [T],
    dst_stride: usize,
    width: usize,
) {
    if dst.is_empty() {
        return;
    }
    let rows = src[top * src_stride..].chunks(src_stride);
    for (src, dst) in rows.zip(dst.chunks_mut(dst_stride)) {
        dst[..width].copy_from_slice(&src[left..left + width]);
    }
}

fn new_rescaler(
    src: (usize, usize),
    dst: (usize, usize),
    num_channels: usize,
) -> Result<Rescaler, EncodeError> {
    // The sizes have been checked, so what is left to fail is the allocation.
    Rescaler::new(src, dst, num_channels).ok_or(EncodeError::OutOfMemory)
}

/// `RescalePlane`.
fn rescale_plane(
    mut rescaler: Rescaler,
    src: &[u8],
    src_height: usize,
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    let mut y = 0;
    while y < src_height {
        y += rescaler.import(src_height - y, &src[y * src_stride..], src_stride);
        rescaler.export(dst, dst_stride);
    }
}

impl Picture<'_> {
    /// `WebPPictureView` followed by `WebPPictureCopy`: a copy of a
    /// rectangle. In a YUV picture its left and top are rounded down to an
    /// even position, where a chroma sample starts.
    pub(crate) fn copy_rectangle(
        &self,
        mut left: usize,
        mut top: usize,
        width: usize,
        height: usize,
    ) -> Result<Picture<'static>, EncodeError> {
        self.validate()?;
        if !self.use_argb {
            left &= !1;
            top &= !1;
        }
        let inside = |start: usize, len: usize, end: usize| {
            len > 0 && start.checked_add(len).is_some_and(|sum| sum <= end)
        };
        if !inside(left, width, self.width) || !inside(top, height, self.height) {
            return Err(EncodeError::BadDimension);
        }

        let mut copy = self.alloc_like(width, height)?;
        if self.use_argb {
            let argb = &mut copy.argb;
            copy_plane(
                &self.argb,
                self.argb_stride,
                (left, top),
                argb,
                width,
                width,
            );
        } else {
            copy_plane(
                &self.y,
                self.y_stride,
                (left, top),
                copy.y.to_mut(),
                width,
                width,
            );
            let (uv_width, uv_stride) = (width.div_ceil(2), self.uv_stride);
            let position = (left / 2, top / 2);
            let (u, v) = (copy.u.to_mut(), copy.v.to_mut());
            copy_plane(&self.u, uv_stride, position, u, uv_width, uv_width);
            copy_plane(&self.v, uv_stride, position, v, uv_width, uv_width);
            copy_plane(
                &self.a,
                self.a_stride,
                (left, top),
                copy.a.to_mut(),
                width,
                width,
            );
        }
        Ok(copy)
    }

    /// `WebPPictureCrop`. The picture is unchanged on error.
    pub(crate) fn crop(
        &mut self,
        left: usize,
        top: usize,
        width: usize,
        height: usize,
    ) -> Result<(), EncodeError> {
        *self = self.copy_rectangle(left, top, width, height)?;
        Ok(())
    }

    /// `WebPPictureRescale`. A width or height of zero is computed from the
    /// other one, to keep the proportions. The picture is unchanged on error.
    pub(crate) fn rescale(&mut self, width: usize, height: usize) -> Result<(), EncodeError> {
        self.validate()?;
        let src_size = (self.width, self.height);
        let (width, height) =
            scaled_dimensions(src_size, (width, height)).ok_or(EncodeError::BadDimension)?;
        let size = (width, height);
        let mut scaled = self.alloc_like(width, height)?;

        // To mix colours correctly they are weighted by alpha first, and
        // divided by the new alpha afterwards. Nothing can fail once this
        // picture is changed.
        if self.use_argb {
            let rescaler = new_rescaler(src_size, size, 4)?;
            let stride = self.argb_stride;
            mult_argb_rows(&mut self.argb, stride, self.width, self.height, false);
            rescale_plane(
                rescaler,
                argb_as_bytes(&self.argb),
                self.height,
                4 * stride,
                argb_as_bytes_mut(&mut scaled.argb),
                4 * width,
            );
            mult_argb_rows(&mut scaled.argb, width, width, height, true);
        } else {
            let uv_src_size = (self.uv_width(), self.uv_height());
            let uv_size = (scaled.uv_width(), scaled.uv_height());
            let y_rescaler = new_rescaler(src_size, size, 1)?;
            let u_rescaler = new_rescaler(uv_src_size, uv_size, 1)?;
            let v_rescaler = new_rescaler(uv_src_size, uv_size, 1)?;
            // Alpha is taken into account for luma only. That is not exact,
            // but a good approximation.
            if self.has_alpha_plane() {
                rescale_plane(
                    new_rescaler(src_size, size, 1)?,
                    &self.a,
                    self.height,
                    self.a_stride,
                    scaled.a.to_mut(),
                    width,
                );
                mult_rows(
                    self.y.to_mut(),
                    self.y_stride,
                    &self.a,
                    self.a_stride,
                    self.width,
                    self.height,
                    false,
                );
            }
            let luma = scaled.y.to_mut();
            rescale_plane(y_rescaler, &self.y, self.height, self.y_stride, luma, width);
            for (rescaler, src, dst) in [
                (u_rescaler, &self.u, scaled.u.to_mut()),
                (v_rescaler, &self.v, scaled.v.to_mut()),
            ] {
                rescale_plane(rescaler, src, uv_src_size.1, self.uv_stride, dst, uv_size.0);
            }
            if scaled.has_alpha_plane() {
                mult_rows(
                    scaled.y.to_mut(),
                    width,
                    &scaled.a,
                    width,
                    width,
                    height,
                    true,
                );
            }
        }
        *self = scaled;
        Ok(())
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::picture as oracle;

    use super::*;
    use crate::{
        dsp::picture::test_util::Random,
        enc::picture::test_util::{argb, pixels, yuva},
    };

    fn pictures(random: &mut Random, width: usize, height: usize) -> [Picture<'static>; 3] {
        [
            argb(random, width, height),
            yuva(random, width, height, true),
            yuva(random, width, height, false),
        ]
    }

    #[test]
    fn rescaling_matches_libwebp() {
        let mut random = Random::new(8);
        let sizes = [
            ((1, 1), (1, 1)),
            ((1, 1), (5, 4)),
            ((33, 21), (33, 21)),
            ((33, 21), (16, 10)),
            ((33, 21), (0, 7)),
            ((33, 21), (50, 0)),
            ((20, 30), (41, 13)),
            ((20, 30), (7, 64)),
            ((64, 9), (1, 1)),
            ((3, 2), (100, 75)),
        ];
        for ((src_width, src_height), (width, height)) in sizes {
            for mut picture in pictures(&mut random, src_width, src_height) {
                let expected = oracle::picture_rescale(&pixels(&picture), width, height).unwrap();
                picture.rescale(width, height).unwrap();
                assert!(
                    pixels(&picture) == expected,
                    "{src_width}x{src_height} to {width}x{height}, ARGB {}, alpha {}",
                    picture.use_argb,
                    picture.has_alpha_plane()
                );
            }
        }
    }

    #[test]
    fn cropping_matches_libwebp() {
        let mut random = Random::new(9);
        let rectangles = [
            (0, 0, 21, 15),
            (1, 1, 5, 6),
            (4, 3, 7, 7),
            (20, 14, 1, 1),
            (13, 2, 8, 13),
            (2, 3, 20, 5),
            (0, 0, 0, 5),
            (0, 0, 5, 0),
            (0, 15, 5, 1),
        ];
        for (left, top, width, height) in rectangles {
            for mut picture in pictures(&mut random, 21, 15) {
                let expected = oracle::crop(&pixels(&picture), left, top, width, height);
                let cropped = picture.crop(left, top, width, height);
                assert_eq!(cropped.is_ok(), expected.is_some());
                if let Some(expected) = expected {
                    assert!(
                        pixels(&picture) == expected,
                        "{width}x{height} at {left}, {top}, ARGB {}",
                        picture.use_argb
                    );
                }
            }
        }
    }

    #[test]
    fn a_size_of_zero_is_refused() {
        let mut picture = argb(&mut Random::new(10), 4, 4);
        let before = picture.clone();
        assert_eq!(picture.rescale(0, 0), Err(EncodeError::BadDimension));
        assert_eq!(picture, before);
    }
}
