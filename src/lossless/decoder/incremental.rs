//! Lossless images whose data arrives a piece at a time.

use super::*;

/// An image that is decoded as far as there is data.
pub(crate) struct LosslessImage {
    dec: Decoder,
    rows: PixelRows,
    position: BitPosition,
    width: usize,
    output: Output,
}

impl LosslessImage {
    /// Reads everything before the pixels from the start of a chunk, for an image
    /// of `width` by `height` pixels.
    ///
    /// `None` if there may not be enough data yet, which can only be if it is not
    /// complete. It has to have 8 bytes then.
    pub(crate) fn new(
        data: &[u8],
        is_complete: bool,
        width: u32,
        height: u32,
        output: Output,
        memory: Budget,
    ) -> Result<Option<Self>, DecodingError> {
        num_pixels(width, height)?;
        let (width, height) = (width as usize, height as usize);
        let decoder = LosslessDecoder::new(data, memory);
        // What is read past the end is wrong, and so can any error be.
        let (br, mut dec) = match decoder.read_headers(width, height) {
            Ok((br, _)) if !is_complete && br.is_end_of_stream() => return Ok(None),
            Err(_) if !is_complete => return Ok(None),
            result => result?,
        };
        let rows = dec.start_rows(width, height, output.window.bottom())?;
        Ok(Some(Self {
            dec,
            rows,
            position: BitPosition::of(&br, &ChunkData::whole(data)),
            width,
            output,
        }))
    }

    /// Decodes what there is in `data`, which starts at
    /// [`first_byte`](Self::first_byte) of the chunk or before. `is_complete` says
    /// that there will not be more. `pixels` are those of the output.
    pub(crate) fn decode(
        &mut self,
        data: &ChunkData<'_>,
        is_complete: bool,
        pixels: &mut [u8],
    ) -> Result<(), DecodingError> {
        let mut br = self.position.reader(data);
        let (output, width) = (&self.output, self.width);
        self.dec.decode_rows(
            &mut br,
            &mut self.rows,
            output.window.bottom(),
            !is_complete,
            &mut |first_row, rows| put_rows(output, width, first_row, rows, pixels),
        )?;
        self.position = BitPosition::of(&br, data);
        Ok(())
    }

    /// The first byte of the chunk that is still needed.
    pub(crate) const fn first_byte(&self) -> usize {
        self.position.first_byte()
    }

    /// How many rows of the output are there.
    pub(crate) fn num_rows(&self) -> usize {
        let window = &self.output.window;
        let end = self.rows.progress.first_row.min(window.bottom());
        end.saturating_sub(window.top)
    }

    /// What is left of the memory it was given.
    pub(crate) const fn memory_left(&self) -> Budget {
        self.dec.memory
    }
}
