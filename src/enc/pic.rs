//! The image an encoder reads: libwebp's `WebPPicture`.

use std::borrow::Cow;

/// An image in one of the two forms the encoders take: YUV 4:2:0 planes with
/// an optional alpha plane (lossy), or packed ARGB (lossless). Exactly one
/// form is populated, as `use_argb` says; converting between them is in
/// [`picture`](super::picture).
///
/// Every plane is `stride * rows` bytes with `stride >= width`; rows beyond
/// the image and bytes beyond the width are not part of the image. The YUV planes
/// can be the caller's. The encoder reuses the memory of those that are its own.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Picture<'a> {
    /// True when `argb` holds the image, false when the YUV planes do.
    pub(crate) use_argb: bool,
    /// Width in pixels, 1..=16383.
    pub(crate) width: usize,
    /// Height in pixels, 1..=16383.
    pub(crate) height: usize,

    /// Luma: `height` rows of `y_stride` bytes.
    pub(crate) y: Cow<'a, [u8]>,
    /// Chroma U: `(height + 1) / 2` rows of `uv_stride` bytes.
    pub(crate) u: Cow<'a, [u8]>,
    /// Chroma V, laid out as `u`.
    pub(crate) v: Cow<'a, [u8]>,
    /// Bytes from one luma row to the next.
    pub(crate) y_stride: usize,
    /// Bytes from one chroma row to the next.
    pub(crate) uv_stride: usize,
    /// Alpha: `height` rows of `a_stride` bytes. Empty when the image is
    /// opaque (libwebp's `WEBP_YUV420` as against `WEBP_YUV420A`).
    pub(crate) a: Cow<'a, [u8]>,
    /// Bytes from one alpha row to the next.
    pub(crate) a_stride: usize,

    /// Pixels as `0xAARRGGBB`: `height` rows of `argb_stride` values.
    pub(crate) argb: Vec<u32>,
    /// Values from one ARGB row to the next.
    pub(crate) argb_stride: usize,
}

impl Picture<'_> {
    /// Whether the YUV form carries an alpha plane.
    pub(crate) fn has_alpha_plane(&self) -> bool {
        !self.a.is_empty()
    }

    /// Width of the chroma planes: `(width + 1) / 2`.
    pub(crate) fn uv_width(&self) -> usize {
        self.width.div_ceil(2)
    }

    /// Height of the chroma planes: `(height + 1) / 2`.
    pub(crate) fn uv_height(&self) -> usize {
        self.height.div_ceil(2)
    }
}
