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

    /// The plane without what follows its last sample, if it is large enough.
    fn check(&self, plane: Channel, width: usize, height: usize) -> Result<Self, EncodeError> {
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
        let samples = self.samples.get(..expected);
        let samples = samples.ok_or(EncodeError::PlaneLength {
            plane,
            expected,
            actual: self.samples.len(),
        })?;
        Ok(Self::new(samples, self.stride))
    }

    /// Rows of `width` samples without anything between them.
    fn packed(&self, width: usize, height: usize) -> Result<Vec<u8>, EncodeError> {
        let mut packed = Vec::new();
        packed
            .try_reserve_exact(width * height)
            .map_err(|_| EncodeError::OutOfMemory)?;
        for row in self.samples.chunks(self.stride) {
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

    /// The planes for the encoder. The size is checked. They are the caller's, unless
    /// the strides of Cb and Cr differ, which the encoder cannot do with.
    pub(super) fn import(&self) -> Result<Picture<'a>, EncodeError> {
        let (width, height) = (self.width as usize, self.height as usize);
        let (uv_width, uv_height) = (width.div_ceil(2), height.div_ceil(2));
        let [y, u, v] = &self.planes;
        let alpha = match &self.alpha {
            Some(alpha) => alpha.check(Channel::Alpha, width, height)?,
            None => InputPlane::new(&[], 0),
        };
        let y = y.check(Channel::Luma, width, height)?;
        let u = u.check(Channel::Cb, uv_width, uv_height)?;
        let v = v.check(Channel::Cr, uv_width, uv_height)?;
        let (uv_stride, u, v) = if u.stride == v.stride {
            (u.stride, u.samples.into(), v.samples.into())
        } else {
            let u = u.packed(uv_width, uv_height)?;
            let v = v.packed(uv_width, uv_height)?;
            (uv_width, u.into(), v.into())
        };
        Ok(Picture {
            use_argb: false,
            width,
            height,
            y: y.samples.into(),
            u,
            v,
            y_stride: y.stride,
            uv_stride,
            a: alpha.samples.into(),
            a_stride: alpha.stride,
            ..Picture::default()
        })
    }
}
