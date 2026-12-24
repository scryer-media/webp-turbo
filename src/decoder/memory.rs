//! The memory that decoding an image takes, in bytes asked of the allocator at
//! the same time. The buffer that the caller provides is not counted.
//!
//! What is known beforehand is worked out from the headers. What lossless data
//! takes depends on what is in it, and is counted with a [`Budget`] as it is
//! allocated. `tests/memory_limit.rs` holds both against what is measured: a new
//! allocation in `lossy` needs a term here, and one in `lossless` or for alpha
//! has to come out of the budget.

use crate::decoder::DecodingError;

/// The memory that can still be allocated.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Budget(usize);

impl Budget {
    /// More than there is.
    pub(crate) const UNLIMITED: Self = Self(usize::MAX);

    /// How many bytes are left.
    pub(crate) const fn left(self) -> usize {
        self.0
    }

    /// Counts room for `len` values, which is to be allocated next. Fails if it
    /// is too much.
    pub(crate) fn take<T>(&mut self, len: usize) -> Result<(), DecodingError> {
        let left = len
            .checked_mul(size_of::<T>())
            .and_then(|size| self.0.checked_sub(size));
        let Some(left) = left else {
            return Err(DecodingError::MemoryLimitExceeded);
        };
        self.0 = left;
        Ok(())
    }

    /// Takes back what [`Self::take`] counted, once it is freed.
    pub(crate) fn give_back<T>(&mut self, len: usize) {
        self.0 += len * size_of::<T>();
    }

    /// `len` zeros.
    pub(crate) fn zeros<T: Clone + From<u8>>(
        &mut self,
        len: usize,
    ) -> Result<Vec<T>, DecodingError> {
        self.take::<T>(len)?;
        Ok(vec![T::from(0); len])
    }

    /// Makes room for `additional` values more. As in [`Vec::reserve`], the room
    /// at least doubles, so that adding a few at a time stays cheap.
    pub(crate) fn reserve<T>(
        &mut self,
        values: &mut Vec<T>,
        additional: usize,
    ) -> Result<(), DecodingError> {
        let room = values.capacity().saturating_mul(2).max(4);
        self.reserve_with_room(values, additional, room)
    }

    /// Makes room for `additional` values more. If there is not enough, there
    /// is for `room` in all then, or for more if that is not enough either.
    pub(crate) fn reserve_with_room<T>(
        &mut self,
        values: &mut Vec<T>,
        additional: usize,
        room: usize,
    ) -> Result<(), DecodingError> {
        let (len, capacity) = (values.len(), values.capacity());
        if additional > capacity - len {
            let new = len.saturating_add(additional).max(room);
            self.take::<T>(new - capacity)?;
            values.reserve_exact(new - len);
        }
        Ok(())
    }
}

/// What is left of `limit` for decoding if `used` is taken by other things and
/// it takes `least` or more.
pub(super) fn budget(limit: usize, used: u64, least: u64) -> Result<Budget, DecodingError> {
    match (limit as u64).checked_sub(used) {
        Some(left) if left >= least => Ok(Budget(left as usize)),
        _ => Err(DecodingError::MemoryLimitExceeded),
    }
}

/// The most memory for a chunk of which `len` bytes have to be copied out of the
/// reader.
pub(super) fn copied_chunk(len: u64) -> u64 {
    // The buffer grows with what is read, by doubling and by 32 bytes at least.
    2 * len + 64
}

/// The most memory to decode a VP8 chunk, of `width` pixels in a row, to
/// `output_width` of them.
pub(super) fn lossy(width: u32, output_width: u32) -> u64 {
    // Everything is a row or a few of them, whatever the height.
    let macroblocks = u64::from(width).div_ceil(16);
    let per_macroblock = 4 // prediction modes above, `intra_t`
        + 2 // `Mb`
        + 28 // `MbData`
        + 4 // `FInfo`
        + 32 // `TopSamples`
        + (8 + 16) * 16 // luma: 8 rows kept for the strong filter, and 16
        + 2 * (4 + 8) * 8; // chroma: two planes with half of that
    // `Unfinished`: a row of luma and of each chroma plane for the upsampling.
    let unfinished = u64::from(output_width) + 2 * u64::from(output_width).div_ceil(2);
    macroblocks * per_macroblock + unfinished
}

/// The least memory to decode the first `height` rows of a VP8L chunk, so that an
/// image that is far too large is refused before anything is done for it.
pub(super) fn lossless(width: u32, height: u32) -> u64 {
    // Up to eight pixels are packed in one byte, and those are where the pixels
    // go in the end, but for 16 rows.
    u64::from(width.div_ceil(8)) * u64::from(height.min(16))
}

/// The least memory to decode the first `height` rows of an ALPH chunk that
/// starts with `info`.
pub(super) fn alpha(width: u32, height: u32, info: u8) -> u64 {
    // Some rows at a time.
    let rows = u64::from(width) * u64::from(height.min(16));
    if info & 0b11 == 0 {
        rows
    } else {
        // Twice as many are kept while decoding, with up to eight pixels packed
        // in one. Copies from further back need more.
        rows + u64::from(width.div_ceil(8)) * u64::from(height.min(32))
    }
}
