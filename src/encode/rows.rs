//! Encoding a picture whose rows come a few at a time.

use std::fmt;

use super::{EncodeError, EncodeOptions, Metadata, check_size, encode_picture};
use crate::dsp::picture::zeroed;
use crate::enc::Config;
use crate::enc::picture::{PixelLayout, RowImport};

/// Encodes a picture whose rows come a few at a time, from the top down, so that its
/// pixels need not be in memory together.
///
/// The file is the one [`encode_rgba8`](crate::encode_rgba8) writes of the same pixels,
/// however many rows come at a time.
///
/// Rows are converted as they are pushed, and encoding starts in
/// [`finish`](Self::finish). It cannot start before: how a lossy picture is quantized
/// and filtered depends on all of it. Until then the encoder holds
///
/// - for a lossy file the YUV 4:2:0 planes, a byte and a half a pixel, and another one
///   for alpha from the first pixel on that is not opaque. A picture without such a
///   pixel gets no alpha in the file;
/// - with [`Lossy::with_sharp_yuv`](crate::Lossy::with_sharp_yuv) three sets of these
///   planes, as only the last row tells which one is the result, and one from there on;
/// - for a lossless file four bytes a pixel.
///
/// ```
/// use webp_turbo::{EncodeOptions, RowEncoder, encode_rgba8};
///
/// let options = EncodeOptions::lossy(80.0);
/// let mut encoder = RowEncoder::rgba8(40, 100, &options)?;
/// for y in 0..100 {
///     encoder.push_rows(&[y, 80, 80, 255].repeat(40))?;
/// }
/// let file = encoder.finish()?;
///
/// let whole: Vec<u8> = (0..100).flat_map(|y| [y, 80, 80, 255].repeat(40)).collect();
/// assert_eq!(file, encode_rgba8(whole, 40, 100, &options)?);
/// # Ok::<(), webp_turbo::EncodeError>(())
/// ```
#[must_use = "`finish` makes the file"]
pub struct RowEncoder<'a> {
    config: Config,
    metadata: Metadata<'a>,
    size: (u32, u32),
    /// The bytes in a row.
    row_len: usize,
    /// How many rows were pushed.
    rows: usize,
    import: RowImport,
    /// Room for two rows. The first of a pair waits here for the second.
    pair: Vec<u8>,
    /// Why no more rows can be taken.
    failed: Option<EncodeError>,
}

impl<'a> RowEncoder<'a> {
    /// For a picture of RGBA8 rows, whose colour is not multiplied by alpha.
    ///
    /// # Errors
    ///
    /// Refuses the dimensions and settings that [`encode_rgba8`](crate::encode_rgba8)
    /// refuses.
    pub fn rgba8(
        width: u32,
        height: u32,
        options: &EncodeOptions<'a>,
    ) -> Result<Self, EncodeError> {
        Self::new(width, height, PixelLayout::Rgba, options)
    }

    /// For a picture of RGB8 rows, three bytes a pixel. It has no alpha.
    ///
    /// # Errors
    ///
    /// Those of [`rgba8`](Self::rgba8).
    pub fn rgb8(width: u32, height: u32, options: &EncodeOptions<'a>) -> Result<Self, EncodeError> {
        Self::new(width, height, PixelLayout::Rgb, options)
    }

    fn new(
        width: u32,
        height: u32,
        layout: PixelLayout,
        options: &EncodeOptions<'a>,
    ) -> Result<Self, EncodeError> {
        check_size((width, height))?;
        let config = options.coding.config(options.threads)?;
        let conversion = (!config.lossless).then(|| config.yuv_conversion());
        let row_len = width as usize * layout.step();
        Ok(Self {
            config,
            metadata: options.metadata,
            size: (width, height),
            row_len,
            rows: 0,
            import: RowImport::new(width as usize, height as usize, layout, conversion)?,
            pair: zeroed(2 * row_len).ok_or(EncodeError::OutOfMemory)?,
            failed: None,
        })
    }

    /// Takes the next rows: any number of whole ones, with no padding.
    ///
    /// # Errors
    ///
    /// [`RowLength`](EncodeError::RowLength) if the last row is not whole and
    /// [`RowCount`](EncodeError::RowCount) if there are more than the picture has. None
    /// of them is taken then, and the encoder goes on as if they had not been pushed.
    ///
    /// After [`OutOfMemory`](EncodeError::OutOfMemory) the picture cannot be finished.
    pub fn push_rows(&mut self, rows: &[u8]) -> Result<(), EncodeError> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        if !rows.len().is_multiple_of(self.row_len) {
            return Err(EncodeError::RowLength {
                expected: self.row_len,
                actual: rows.len(),
            });
        }
        let before = self.rows;
        let after = before.saturating_add(rows.len() / self.row_len);
        if after > self.size.1 as usize {
            return Err(EncodeError::RowCount {
                expected: self.size.1,
                actual: after as u64,
            });
        }
        self.rows = after;
        let imported = self.import(rows, before);
        self.failed = imported.err();
        imported
    }

    /// Hands rows on two at a time, as they share their chroma.
    fn import(&mut self, mut rows: &[u8], before: usize) -> Result<(), EncodeError> {
        let row_len = self.row_len;
        let ends = self.rows == self.size.1 as usize;
        if !before.is_multiple_of(2)
            && let Some((second, rest)) = rows.split_at_checked(row_len)
            && !second.is_empty()
        {
            self.pair[row_len..].copy_from_slice(second);
            self.import.push(&self.pair)?;
            rows = rest;
        }
        // The last row of an odd height has no other.
        let odd = !(rows.len() / row_len).is_multiple_of(2) && !ends;
        let (pairs, first) = rows.split_at(rows.len() - if odd { row_len } else { 0 });
        if !pairs.is_empty() {
            self.import.push(pairs)?;
        }
        self.pair[..first.len()].copy_from_slice(first);
        Ok(())
    }

    /// Encodes the picture and returns the file.
    ///
    /// # Errors
    ///
    /// [`RowCount`](EncodeError::RowCount) if there are rows missing. The rest is about a
    /// picture that does not fit the format; see [`EncodeError`].
    pub fn finish(self) -> Result<Vec<u8>, EncodeError> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        if self.rows != self.size.1 as usize {
            return Err(EncodeError::RowCount {
                expected: self.size.1,
                actual: self.rows as u64,
            });
        }
        drop(self.pair);
        let picture = self.import.finish()?;
        encode_picture(&self.config, picture, self.size, &self.metadata)
    }
}

impl fmt::Debug for RowEncoder<'_> {
    /// The settings, and how many rows there are.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowEncoder")
            .field("width", &self.size.0)
            .field("height", &self.size.1)
            .field("rows_taken", &self.rows)
            .field("metadata", &self.metadata)
            .finish_non_exhaustive()
    }
}
