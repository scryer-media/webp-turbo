// Ported from libwebp 1.6.0 (4fa2191): src/enc/picture_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the
// planes are separate allocations, and a picture's buffers are checked against
// its size where libwebp trusts them.

//! Allocating a picture's buffers.

use crate::dsp::picture::{self, Zeroable};
use std::borrow::Cow;

use crate::enc::{EncodeError, Picture};

/// A buffer of `len` zeros. `None` stands for a length that overflowed.
pub(in crate::enc) fn zeroed<T: Zeroable>(len: Option<usize>) -> Result<Vec<T>, EncodeError> {
    len.and_then(picture::zeroed)
        .ok_or(EncodeError::OutOfMemory)
}

/// Whether `len` values hold `height` rows of `width`, `stride` apart.
pub(super) fn plane_fits(len: usize, width: usize, height: usize, stride: usize) -> bool {
    let end = height
        .checked_sub(1)
        .and_then(|rows| rows.checked_mul(stride)?.checked_add(width));
    stride >= width && end.is_some_and(|end| end <= len)
}

/// `WebPValidatePicture`, for the size.
pub(super) fn validate_size(width: usize, height: usize) -> Result<(), EncodeError> {
    let valid = |size: usize| size > 0 && size / 4 <= i32::MAX as usize / 4;
    if valid(width) && valid(height) {
        Ok(())
    } else {
        Err(EncodeError::BadDimension)
    }
}

impl Picture<'_> {
    /// `WebPPictureAllocARGB`: a picture of transparent black pixels.
    pub(crate) fn alloc_argb(width: usize, height: usize) -> Result<Picture<'static>, EncodeError> {
        validate_size(width, height)?;
        Ok(Picture {
            use_argb: true,
            width,
            height,
            argb: zeroed(width.checked_mul(height))?,
            argb_stride: width,
            ..Picture::default()
        })
    }

    /// `WebPPictureAllocYUVA`: a picture of zeroed planes, with one for alpha
    /// if `has_alpha`.
    pub(crate) fn alloc_yuva(
        width: usize,
        height: usize,
        has_alpha: bool,
    ) -> Result<Picture<'static>, EncodeError> {
        validate_size(width, height)?;
        let uv_stride = width.div_ceil(2);
        let uv_len = uv_stride.checked_mul(height.div_ceil(2));
        let a_stride = if has_alpha { width } else { 0 };
        Ok(Picture {
            use_argb: false,
            width,
            height,
            y: zeroed(width.checked_mul(height))?.into(),
            u: zeroed(uv_len)?.into(),
            v: zeroed(uv_len)?.into(),
            y_stride: width,
            uv_stride,
            a: zeroed(a_stride.checked_mul(height))?.into(),
            a_stride,
            ..Picture::default()
        })
    }

    /// `WebPPictureAlloc`: a picture in the same form as this one.
    pub(super) fn alloc_like(
        &self,
        width: usize,
        height: usize,
    ) -> Result<Picture<'static>, EncodeError> {
        if self.use_argb {
            Picture::alloc_argb(width, height)
        } else {
            Picture::alloc_yuva(width, height, self.has_alpha_plane())
        }
    }

    /// Copies the luma and chroma of a caller, so that they can be changed.
    pub(crate) fn own_colors(&mut self) -> Result<(), EncodeError> {
        for plane in [&mut self.y, &mut self.u, &mut self.v] {
            if let Cow::Borrowed(samples) = plane {
                let mut copy = Vec::new();
                copy.try_reserve_exact(samples.len())
                    .map_err(|_| EncodeError::OutOfMemory)?;
                copy.extend_from_slice(samples);
                *plane = Cow::Owned(copy);
            }
        }
        Ok(())
    }

    /// Checks that the buffers hold what the size and strides say.
    pub(crate) fn validate(&self) -> Result<(), EncodeError> {
        validate_size(self.width, self.height)?;
        let (width, height) = (self.width, self.height);
        let (uv_width, uv_height) = (self.uv_width(), self.uv_height());
        let fits = if self.use_argb {
            plane_fits(self.argb.len(), width, height, self.argb_stride)
        } else {
            plane_fits(self.y.len(), width, height, self.y_stride)
                && plane_fits(self.u.len(), uv_width, uv_height, self.uv_stride)
                && plane_fits(self.v.len(), uv_width, uv_height, self.uv_stride)
                && (self.a.is_empty() || plane_fits(self.a.len(), width, height, self.a_stride))
        };
        if fits {
            Ok(())
        } else {
            Err(EncodeError::InvalidConfiguration)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_buffers_are_checked() {
        for (width, height) in [(0, 1), (1, 0), (1 << 31, 1)] {
            let argb = Picture::alloc_argb(width, height);
            assert_eq!(argb, Err(EncodeError::BadDimension));
            let yuva = Picture::alloc_yuva(width, height, true);
            assert_eq!(yuva, Err(EncodeError::BadDimension));
        }
        for mut picture in [
            Picture::alloc_argb(5, 3).unwrap(),
            Picture::alloc_yuva(5, 3, true).unwrap(),
        ] {
            assert_eq!(picture.validate(), Ok(()));
            picture.argb.pop();
            picture.a.to_mut().pop();
            assert_eq!(picture.validate(), Err(EncodeError::InvalidConfiguration));
        }
    }
}
