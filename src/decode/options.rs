//! What a caller asks for.

/// The part of a picture to decode.
///
/// It has to be inside the picture and must not be empty. As in libwebp, `left`
/// and `top` are rounded down to even numbers for a lossy picture, whose colours
/// are stored for two by two pixels. The size stays the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Crop {
    /// The first column.
    pub left: u32,
    /// The first row.
    pub top: u32,
    /// The number of columns.
    pub width: u32,
    /// The number of rows.
    pub height: u32,
}

impl Crop {
    /// A rectangle of `width` by `height` pixels, the first of which is `left`
    /// pixels from the left of the picture and `top` from its top.
    #[must_use]
    pub const fn new(left: u32, top: u32, width: u32, height: u32) -> Self {
        Self {
            left,
            top,
            width,
            height,
        }
    }
}
