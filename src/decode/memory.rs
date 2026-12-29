//! The memory that decoding an image takes, in bytes asked of the allocator at
//! the same time. The buffer that the caller provides is not counted.
//!
//! What is known beforehand is worked out from the headers. What lossless data
//! takes depends on what is in it, and is counted with a [`Budget`] as it is
//! allocated. `tests/memory_limit.rs` holds both against what is measured: a new
//! allocation in `lossy` needs a term here, and one in `lossless` or for alpha
//! has to come out of the budget.

use crate::decode::DecodeLimits;
use crate::dsp::alloc::{Zeroable, zeroed};
use crate::error::DecodeError;

/// The memory that can still be allocated.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Budget {
    left: usize,
    /// Where that comes from.
    limits: DecodeLimits,
}

impl Budget {
    /// More than there is.
    #[cfg(test)]
    pub(crate) const UNLIMITED: Self = Self {
        left: usize::MAX,
        limits: DecodeLimits::new(u64::MAX),
    };

    /// How many bytes are left.
    pub(crate) const fn left(self) -> usize {
        self.left
    }

    /// Counts room for `len` values, which is to be allocated next. Fails if it
    /// is too much.
    pub(crate) fn take<T>(&mut self, len: usize) -> Result<(), DecodeError> {
        let size = len
            .checked_mul(size_of::<T>())
            .ok_or(DecodeError::OutOfMemory)?;
        let Some(left) = self.left.checked_sub(size) else {
            return Err(self.exceeded_by(size));
        };
        self.left = left;
        Ok(())
    }

    /// The error for `size` bytes that there is no room for.
    fn exceeded_by(&self, size: usize) -> DecodeError {
        if self.limits.max_memory() == u64::MAX {
            return DecodeError::OutOfMemory;
        }
        let used = self.limits.max_memory().saturating_sub(self.left as u64);
        DecodeError::TooMuchMemory {
            estimate: used.saturating_add(size as u64),
            limits: self.limits,
        }
    }

    /// Takes back what [`Self::take`] counted, once it is freed.
    pub(crate) fn give_back<T>(&mut self, len: usize) {
        self.left += len * size_of::<T>();
    }

    /// `len` zeros.
    pub(crate) fn zeros<T: Zeroable>(&mut self, len: usize) -> Result<Vec<T>, DecodeError> {
        self.take::<T>(len)?;
        zeroed(len).ok_or(DecodeError::OutOfMemory)
    }

    /// A copy of a slice.
    pub(crate) fn copied<T: Copy>(&mut self, values: &[T]) -> Result<Vec<T>, DecodeError> {
        self.take::<T>(values.len())?;
        copied(values)
    }

    /// Makes room for `additional` values more. As in [`Vec::reserve`], the room
    /// at least doubles, so that adding a few at a time stays cheap.
    pub(crate) fn reserve<T>(
        &mut self,
        values: &mut Vec<T>,
        additional: usize,
    ) -> Result<(), DecodeError> {
        let room = values.capacity().saturating_mul(2).max(4);
        self.reserve_with_room(values, additional, room)
    }

    /// Makes room for `additional` values more. If there is not enough, there
    /// is for `room` in all then, or for more if that is not enough either.
    ///
    /// A buffer that grows may be moved, and then the old one is there as well
    /// until the new one has its contents. Both count while it grows.
    pub(crate) fn reserve_with_room<T>(
        &mut self,
        values: &mut Vec<T>,
        additional: usize,
        room: usize,
    ) -> Result<(), DecodeError> {
        let (len, capacity) = (values.len(), values.capacity());
        if additional > capacity - len {
            let new = len.saturating_add(additional).max(room);
            self.take::<T>(new)?;
            let result = values.try_reserve_exact(new - len);
            self.give_back::<T>(if result.is_ok() { capacity } else { new });
            result.map_err(|_| DecodeError::OutOfMemory)?;
        }
        Ok(())
    }
}

/// What `limits` leave for decoding if `used` is taken by other things and it
/// takes `least` or more.
pub(crate) fn budget(limits: DecodeLimits, used: u64, least: u64) -> Result<Budget, DecodeError> {
    match limits.max_memory().checked_sub(used) {
        Some(left) if left >= least => Ok(Budget {
            left: usize::try_from(left).unwrap_or(usize::MAX),
            limits,
        }),
        _ => Err(DecodeError::TooMuchMemory {
            estimate: used.saturating_add(least),
            limits,
        }),
    }
}

/// `len` copies of a value.
pub(crate) fn filled<T: Clone>(value: T, len: usize) -> Result<Vec<T>, DecodeError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| DecodeError::OutOfMemory)?;
    values.resize(len, value);
    Ok(values)
}

/// `len` zeros, which are not counted.
pub(crate) fn zeros<T: Zeroable>(len: usize) -> Result<Vec<T>, DecodeError> {
    zeroed(len).ok_or(DecodeError::OutOfMemory)
}

/// A copy of a slice, which is not counted.
pub(crate) fn copied<T: Copy>(values: &[T]) -> Result<Vec<T>, DecodeError> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(values.len())
        .map_err(|_| DecodeError::OutOfMemory)?;
    copy.extend_from_slice(values);
    Ok(copy)
}

/// Makes room for `len` values in an empty buffer, which are not counted.
pub(crate) fn reserve<T>(values: &mut Vec<T>, len: usize) -> Result<(), DecodeError> {
    let result = values.try_reserve_exact(len);
    result.map_err(|_| DecodeError::OutOfMemory)
}

/// Sets the length of a buffer whose contents do not matter.
pub(crate) fn set_len(buf: &mut Vec<u8>, len: usize) -> Result<(), DecodeError> {
    if buf.capacity() < len {
        // Frees the old one first. Zeros come cheaper from the allocator.
        *buf = Vec::new();
        *buf = zeros(len)?;
    } else {
        buf.resize(len, 0);
    }
    Ok(())
}

/// The most memory to decode a VP8 chunk, of `width` pixels in a row, to
/// `output_width` of them.
pub(crate) fn lossy(width: u32, output_width: u32) -> u64 {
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
pub(crate) fn lossless(width: u32, height: u32) -> u64 {
    // Up to eight pixels are packed in one byte, and those are where the pixels
    // go in the end, but for 16 rows.
    u64::from(width.div_ceil(8)) * u64::from(height.min(16))
}

/// The least memory to decode the first `height` rows of an ALPH chunk that
/// starts with `info`.
pub(crate) fn alpha(width: u32, height: u32, info: u8) -> u64 {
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

/// About the most memory to decode the first `height` rows of a VP8L chunk from a
/// common encoder. The codes can take more.
pub(crate) fn lossless_estimate(width: u32, height: u32) -> u64 {
    let (width, pixels) = (u64::from(width), u64::from(width) * u64::from(height));
    // As many pixels as a copy can reach back, as many again so that they are
    // moved rarely, and the rows that the transforms are undone in.
    let window = pixels.min(2 * (width * 16).max(1 << 20) + width + (1 << 12));
    let rows = 17 * width;
    // The data of transforms, a value for four by four pixels or fewer.
    let tiles = pixels / 8;
    // A few codes at least, and more of them the larger the image is.
    let codes = (64 << 10) + pixels / 2;
    4 * (window + rows + tiles) + codes
}

/// The same for an ALPH chunk that starts with `info`.
pub(crate) fn alpha_estimate(width: u32, height: u32, info: u8) -> u64 {
    if info & 0b11 == 0 {
        // [`Budget::reserve`] makes room for four values or more.
        return alpha(width, height, info).max(4) + u64::from(width).max(4);
    }
    lossless_estimate(width, height) + 17 * u64::from(width)
}
