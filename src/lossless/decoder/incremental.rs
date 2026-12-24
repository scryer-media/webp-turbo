//! Lossless images whose data arrives a piece at a time.

use super::*;

/// An image that is decoded as far as there is data.
pub(crate) struct LosslessImage {
    dec: Decoder,
    /// Once it has [started](Self::start).
    rows: Option<ImageRows>,
    position: BitPosition,
    width: usize,
    height: usize,
    output: Output,
}

enum ImageRows {
    Window(PixelRows),
    InPlace(InPlaceRows),
}

/// Where the pixels go.
pub(crate) enum LosslessOutput<'a, 'b> {
    /// To a buffer for all of the output, the same each time.
    Whole(&'a mut [u8]),
    /// A few rows at a time to `take`, as [`LosslessDecoder::decode_bands`] does it with
    /// the same room.
    Bands(&'a mut [u8], &'a mut TakeBand<'b>),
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
    ) -> Result<Option<Self>, DecodeError> {
        num_pixels(width, height)?;
        let (width, height) = (width as usize, height as usize);
        let decoder = LosslessDecoder::new(data, memory);
        // What is read past the end is wrong, and so can any error be.
        let (br, dec) = match decoder.read_headers(width, height) {
            Ok((br, _)) if !is_complete && br.is_end_of_stream() => return Ok(None),
            Err(_) if !is_complete => return Ok(None),
            result => result?,
        };
        Ok(Some(Self {
            dec,
            rows: None,
            position: BitPosition::of(&br, &ChunkData::whole(data)),
            width,
            height,
            output,
        }))
    }

    /// Prepares for [`decode`](Self::decode).
    ///
    /// `unseen` are all the pixels of the output, if nobody looks at them before the image
    /// is complete and they stay where they are. They are used for what is decoded then,
    /// if they are large enough, and no other memory is needed for that.
    pub(crate) fn start(&mut self, unseen: Option<&mut [u8]>) -> Result<(), DecodeError> {
        let (width, height, output) = (self.width, self.height, &self.output);
        let is_whole = (output.window.width, output.window.height) == (width, height);
        let can_be_in_place = is_whole
            && output.is_contiguous()
            && output.layout.bytes() == 4
            && self.dec.can_be_in_place(width, height)
            && unseen.is_some_and(|pixels| dsp::as_pixels(pixels).is_some());
        self.rows = Some(if can_be_in_place {
            ImageRows::InPlace(self.dec.start_in_place(width, height)?)
        } else {
            let bottom = output.window.bottom();
            ImageRows::Window(self.dec.start_rows(width, height, bottom)?)
        });
        Ok(())
    }

    /// Decodes what there is in `data`, which starts at
    /// [`first_byte`](Self::first_byte) of the chunk or before. `is_complete` says
    /// that there will not be more.
    pub(crate) fn decode(
        &mut self,
        data: &ChunkData<'_>,
        is_complete: bool,
        out: LosslessOutput<'_, '_>,
    ) -> Result<(), DecodeError> {
        let mut br = self.position.reader(data);
        let (output, width) = (&self.output, self.width);
        match (&mut self.rows, out) {
            (Some(ImageRows::Window(rows)), out) => {
                let mut out = out;
                self.dec.decode_rows(
                    &mut br,
                    rows,
                    output.window.bottom(),
                    !is_complete,
                    &mut |first_row, rows| match &mut out {
                        LosslessOutput::Whole(pixels) => {
                            put_rows(output, width, first_row, rows, Band::whole(pixels));
                            Ok(())
                        }
                        LosslessOutput::Bands(room, take) => {
                            put_band(output, width, first_row, rows, room, *take)
                        }
                    },
                )?;
            }
            (Some(ImageRows::InPlace(rows)), LosslessOutput::Whole(pixels)) => {
                // They were found good when it started.
                let pixels = dsp::as_pixels(pixels).ok_or(DecodeError::OutOfMemory)?;
                let layout = output.layout;
                self.dec
                    .decode_in_place(&mut br, rows, !is_complete, layout, pixels)?;
            }
            // It has not started, or was to have all pixels.
            _ => return Err(DecodeError::InputMode),
        }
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
        let first_row = match &self.rows {
            Some(ImageRows::Window(rows)) => rows.progress.first_row,
            Some(ImageRows::InPlace(rows)) => rows.progress.first_row,
            None => 0,
        };
        first_row.min(window.bottom()).saturating_sub(window.top)
    }

    /// What is left of the memory it was given.
    pub(crate) const fn memory_left(&self) -> Budget {
        self.dec.memory
    }
}
