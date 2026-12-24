//! Planes to encode.

use super::error::EncodeError;
use crate::enc::Picture;
use crate::pixel::Channel;

/// One plane of a [`PlanarImage`], a byte for each sample.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct InputPlane<'a> {
    samples: &'a [u8],
    stride: usize,
}

impl<'a> InputPlane<'a> {
    /// `stride` is the distance between the starts of two rows, in samples.
    /// Samples between the end of a row and the start of the next are not read, and
    /// the last row may end with its last sample.
    pub const fn new(samples: &'a [u8], stride: usize) -> Self {
        Self { samples, stride }
    }

    /// `height` rows of `width` samples without anything between them.
    fn packed(&self, plane: Channel, width: usize, height: usize) -> Result<Vec<u8>, EncodeError> {
        if self.stride < width {
            return Err(EncodeError::PlaneStride {
                plane,
                expected: width,
                actual: self.stride,
            });
        }
        let expected = (height - 1)
            .checked_mul(self.stride)
            .and_then(|len| len.checked_add(width));
        let expected = expected.unwrap_or(usize::MAX);
        if self.samples.len() < expected {
            return Err(EncodeError::PlaneLength {
                plane,
                expected,
                actual: self.samples.len(),
            });
        }
        let mut packed = Vec::new();
        packed
            .try_reserve_exact(width * height)
            .map_err(|_| EncodeError::OutOfMemory)?;
        for row in self.samples.chunks(self.stride).take(height) {
            packed.extend_from_slice(&row[..width]);
        }
        Ok(packed)
    }
}

/// A picture to encode as the lossy format stores it: luma, and Cb and Cr for each
/// two by two pixels.
///
/// The samples are those of BT.601 in limited range, where luma goes from 16 to
/// 235. WebP has no other, and does not say otherwise in the file, so planes of
/// another matrix or range have to be converted first, or they are shown with the
/// wrong colours.
///
/// Nothing is checked until [`encode_planes`](crate::encode_planes) takes it.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct PlanarImage<'a> {
    width: u32,
    height: u32,
    planes: [InputPlane<'a>; 3],
    alpha: Option<InputPlane<'a>>,
}

impl<'a> PlanarImage<'a> {
    /// `width` and `height` are those of the picture and of its luma. `planes` are
    /// luma, Cb and Cr. The last two have half the width and height, rounded up.
    pub const fn new(width: u32, height: u32, planes: [InputPlane<'a>; 3]) -> Self {
        Self {
            width,
            height,
            planes,
            alpha: None,
        }
    }

    /// Adds an alpha plane of the width and height of the picture, from 0,
    /// transparent, to 255, opaque. The colours are not multiplied by it.
    pub const fn with_alpha(mut self, alpha: InputPlane<'a>) -> Self {
        self.alpha = Some(alpha);
        self
    }

    pub(super) const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The encoder's copy of the planes. The size is checked.
    pub(super) fn import(&self) -> Result<Picture, EncodeError> {
        let (width, height) = (self.width as usize, self.height as usize);
        let (uv_width, uv_height) = (width.div_ceil(2), height.div_ceil(2));
        let [y, u, v] = &self.planes;
        let alpha = match &self.alpha {
            Some(alpha) => alpha.packed(Channel::Alpha, width, height)?,
            None => Vec::new(),
        };
        Ok(Picture {
            use_argb: false,
            width,
            height,
            y: y.packed(Channel::Luma, width, height)?,
            u: u.packed(Channel::Cb, uv_width, uv_height)?,
            v: v.packed(Channel::Cr, uv_width, uv_height)?,
            y_stride: width,
            uv_stride: uv_width,
            a_stride: if alpha.is_empty() { 0 } else { width },
            a: alpha,
            ..Picture::default()
        })
    }
}
