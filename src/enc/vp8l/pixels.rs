//! The pixels of an image, as whole colours or as a byte each.
//!
//! An image of at most 256 colours, as an alpha plane and the indices of a
//! palette are, takes a byte for each pixel and a table of the colours. What
//! looks for references and codes them is written for both.

use std::ops::{Deref, Not, Range};

use crate::dsp::lossless_enc::vector_mismatch;

/// What an image has for each pixel. Two are the same if their colours are.
pub(super) trait Pixel: Copy + Eq + Into<u32> + Not<Output = Self> {
    /// What tells the colours.
    type Colors;

    fn color(self, colors: &Self::Colors) -> u32;

    /// The length of the common prefix of two slices, which have the same
    /// length.
    fn mismatch(pixels1: &[Self], pixels2: &[Self]) -> usize;

    /// The pixels as bytes, if they are.
    fn bytes(pixels: &[Self]) -> Option<&[u8]>;
}

impl Pixel for u32 {
    type Colors = ();

    #[inline(always)]
    fn color(self, (): &()) -> u32 {
        self
    }

    #[inline(always)]
    fn mismatch(pixels1: &[u32], pixels2: &[u32]) -> usize {
        vector_mismatch(pixels1, pixels2)
    }

    #[inline(always)]
    fn bytes(_: &[u32]) -> Option<&[u8]> {
        None
    }
}

/// The colours of an image that has a byte for each pixel. No two of the bytes
/// that it uses have the same colour.
pub(super) type ColorTable = [u32; 256];

impl Pixel for u8 {
    type Colors = ColorTable;

    #[inline(always)]
    fn color(self, colors: &ColorTable) -> u32 {
        colors[usize::from(self)]
    }

    #[inline]
    fn mismatch(pixels1: &[u8], pixels2: &[u8]) -> usize {
        let pixels2 = &pixels2[..pixels1.len()];
        let ((chunks1, rest1), (chunks2, rest2)) =
            (pixels1.as_chunks::<8>(), pixels2.as_chunks::<8>());
        for (i, (&chunk1, &chunk2)) in chunks1.iter().zip(chunks2).enumerate() {
            let different = u64::from_le_bytes(chunk1) ^ u64::from_le_bytes(chunk2);
            if different != 0 {
                return 8 * i + different.trailing_zeros() as usize / 8;
            }
        }
        let rest = rest1.iter().zip(rest2);
        8 * chunks1.len() + rest.take_while(|(a, b)| a == b).count()
    }

    #[inline(always)]
    fn bytes(pixels: &[u8]) -> Option<&[u8]> {
        Some(pixels)
    }
}

/// The pixels of an image and what tells their colours.
pub(super) struct Pixels<'a, P: Pixel> {
    stored: &'a [P],
    colors: &'a P::Colors,
}

impl<P: Pixel> Clone for Pixels<'_, P> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: Pixel> Copy for Pixels<'_, P> {}

impl<P: Pixel> Deref for Pixels<'_, P> {
    type Target = [P];

    #[inline(always)]
    fn deref(&self) -> &[P] {
        self.stored
    }
}

impl<'a> Pixels<'a, u32> {
    /// Pixels that are colours.
    #[inline]
    pub(super) fn argb(argb: &'a [u32]) -> Pixels<'a, u32> {
        Pixels {
            stored: argb,
            colors: &(),
        }
    }
}

impl<'a> Pixels<'a, u8> {
    pub(super) fn bytes(bytes: &'a [u8], colors: &'a ColorTable) -> Pixels<'a, u8> {
        Pixels {
            stored: bytes,
            colors,
        }
    }
}

impl<'a, P: Pixel> Pixels<'a, P> {
    /// Those of a part of the image.
    #[inline]
    pub(super) fn part(self, range: Range<usize>) -> Pixels<'a, P> {
        Pixels {
            stored: &self.stored[range],
            colors: self.colors,
        }
    }

    /// The colour of one of the pixels.
    #[inline(always)]
    pub(super) fn color(self, pixel: P) -> u32 {
        pixel.color(self.colors)
    }

    /// The pixels for as long as the image is there.
    #[inline(always)]
    pub(super) fn stored(self) -> &'a [P] {
        self.stored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_differ_where_the_first_one_does() {
        let bytes: Vec<u8> = (0..40u8).map(|i| i.wrapping_mul(7)).collect();
        for len in 0..bytes.len() {
            for different in 0..=len {
                let mut other = bytes[..len].to_vec();
                for byte in other.iter_mut().skip(different).step_by(3) {
                    *byte ^= 0x81;
                }
                assert_eq!(u8::mismatch(&bytes[..len], &other), different);
            }
        }
    }
}
