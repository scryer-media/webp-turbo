//! The levels of macroblocks, kept from the statistics pass for the coding one.
//!
//! libwebp decides and quantises every macroblock again when it codes the
//! picture. Without rate-distortion optimisation the decisions do not depend on
//! the probabilities that the statistics are for, so the second pass has the
//! same levels as the first, and this keeps them instead. They take up to twice
//! the memory of the file, which is that of the samples already coded if the
//! encoder owns the picture. Further statistics passes count the events of these
//! levels again.

use super::bit_writer::Run;
use super::cost::Levels;
use super::frame::{BLOCKS, LevelSource, put_coeffs, put_levels, put_no_levels};
use super::types::StatsArray;
use crate::dsp::enc::{NUM_TYPES, ProbaArray};

const MIN_PAGE_SIZE: usize = 8192;
/// How often the size of the next page doubles.
const PAGE_DOUBLINGS: usize = 3;
/// More than what one macroblock takes: four bytes, 25 blocks of one byte and 16
/// levels of two, and what is written after the end of the last block.
const MAX_MB_SIZE: usize = 1024;
/// The size of the mask that says which blocks of a macroblock have levels.
const MASK_SIZE: usize = 4;

// A block with levels starts with a byte that has the index of the last one that
// is not zero, and the size of the levels up to it.
const LAST: u8 = 0x0f;
const SIZE: u8 = 0x30;
/// Two levels in a byte, the first in the low bits.
const HALF_BYTE: u8 = 0x00;
const ONE_BYTE: u8 = 0x10;
const TWO_BYTES: u8 = 0x20;

/// The number of bytes that the levels of a block take.
#[inline(always)]
fn levels_size(head: u8) -> usize {
    let num = usize::from(head & LAST) + 1;
    match head & SIZE {
        HALF_BYTE => num.div_ceil(2),
        ONE_BYTE => num,
        _ => 2 * num,
    }
}

/// The levels of some macroblocks, one after the other.
struct Page {
    place: Place,
    len: usize,
    /// The number of macroblocks.
    count: usize,
}

enum Place {
    /// In memory of its own.
    Own(Vec<u8>),
    /// In the spare memory, from this byte on.
    Spare(usize),
}

/// The levels of the first macroblocks of the picture.
#[derive(Default)]
pub(super) struct Recording {
    pages: Vec<Page>,
    /// How much of the spare memory has levels.
    spare_used: usize,
}

/// Writes the levels of one macroblock.
pub(super) struct Recorder<'a> {
    bytes: &'a mut [u8; MAX_MB_SIZE],
    len: usize,
    /// Which blocks have levels, the last one in the lowest bit.
    mask: u32,
}

/// Reads the levels of macroblocks.
pub(super) struct Reader<'a> {
    bytes: &'a [u8],
}

/// Which blocks above and to the left have levels.
pub(super) type Contexts = [u8; 9];

impl Recording {
    /// Adds a macroblock, whose blocks `record` adds in coding order.
    ///
    /// The levels go to `spare` as far as there is room. It is the same memory
    /// each time, of which more may be free than before, and only this may write
    /// to it.
    #[inline(always)]
    pub(super) fn add(&mut self, spare: &mut [u8], record: impl FnOnce(&mut Recorder)) {
        let has_room = |page: &Page| match &page.place {
            Place::Own(bytes) => bytes.len() - page.len >= MAX_MB_SIZE,
            Place::Spare(start) => spare.len() - (start + page.len) >= MAX_MB_SIZE,
        };
        if !self.pages.last().is_some_and(has_room) {
            self.start_page(spare.len());
        }
        let Some(page) = self.pages.last_mut() else {
            return;
        };
        let bytes = match &mut page.place {
            Place::Own(bytes) => &mut bytes[page.len..],
            Place::Spare(start) => &mut spare[*start + page.len..],
        };
        if let Some(bytes) = bytes.first_chunk_mut() {
            let mut recorder = Recorder {
                bytes,
                len: MASK_SIZE,
                mask: 0,
            };
            record(&mut recorder);
            recorder.bytes[..MASK_SIZE].copy_from_slice(&recorder.mask.to_le_bytes());
            page.len += recorder.len;
            page.count += 1;
        }
    }

    #[cold]
    fn start_page(&mut self, spare_size: usize) {
        if let Some(Page {
            place: Place::Spare(start),
            len,
            ..
        }) = self.pages.last()
        {
            self.spare_used = start + len;
        }
        // Not for less than a page, so that there are few of them.
        let place = if spare_size - self.spare_used >= MIN_PAGE_SIZE {
            Place::Spare(self.spare_used)
        } else {
            let doublings = self.pages.len().min(PAGE_DOUBLINGS);
            Place::Own(vec![0; MIN_PAGE_SIZE << doublings])
        };
        self.pages.push(Page {
            place,
            len: 0,
            count: 0,
        });
    }

    /// Hands a reader to `code` for every macroblock, in the order they were
    /// added, and frees the levels on the way.
    pub(super) fn replay(self, spare: &[u8], mut code: impl FnMut(&mut Reader)) {
        for page in self.pages {
            page.read(spare, &mut code);
        }
    }

    /// The same as [`Recording::replay`], but keeps the levels.
    pub(super) fn read(&self, spare: &[u8], mut visit: impl FnMut(&mut Reader)) {
        for page in &self.pages {
            page.read(spare, &mut visit);
        }
    }
}

impl Page {
    #[inline(always)]
    fn read(&self, spare: &[u8], visit: &mut impl FnMut(&mut Reader)) {
        let bytes = match &self.place {
            Place::Own(bytes) => &bytes[..],
            Place::Spare(start) => &spare[*start..],
        };
        let mut reader = Reader { bytes };
        for _ in 0..self.count {
            visit(&mut reader);
        }
    }
}

impl Recorder<'_> {
    /// Adds a block.
    #[inline(always)]
    pub(super) fn add_block(&mut self, res: &Levels) {
        self.mask = self.mask << 1 | u32::from(res.last >= 0);
        if res.last < 0 {
            return;
        }
        // Always in bounds: a block takes at most 33 bytes.
        let Some([head, bytes @ ..]) = self.bytes[self.len..].first_chunk_mut::<33>() else {
            return;
        };
        let coeffs = res.coeffs;
        // The bits that are not all like the sign.
        let bits = coeffs.iter().fold(0, |bits, &v| bits | (v ^ (v >> 15)));
        let size = if bits < 8 {
            for (byte, v) in bytes.iter_mut().zip(coeffs.as_chunks::<2>().0) {
                *byte = (v[0] & 15 | v[1] << 4) as u8;
            }
            HALF_BYTE
        } else if bits < 128 {
            for (byte, &v) in bytes.iter_mut().zip(coeffs) {
                *byte = v as u8;
            }
            ONE_BYTE
        } else {
            for (bytes, &v) in bytes.as_chunks_mut().0.iter_mut().zip(coeffs) {
                *bytes = v.to_le_bytes();
            }
            TWO_BYTES
        };
        *head = res.last as u8 & LAST | size;
        self.len += 1 + levels_size(*head);
    }
}

/// The levels of a block. Those after the last one can be anything.
#[inline(always)]
fn unpack(head: u8, bytes: &[u8; 32]) -> [i16; 16] {
    let mut coeffs = [0; 16];
    match head & SIZE {
        HALF_BYTE => {
            for (v, &byte) in coeffs.as_chunks_mut::<2>().0.iter_mut().zip(bytes) {
                *v = [
                    i16::from((byte << 4) as i8 >> 4),
                    i16::from(byte as i8 >> 4),
                ];
            }
        }
        ONE_BYTE => {
            for (v, &byte) in coeffs.iter_mut().zip(bytes) {
                *v = i16::from(byte as i8);
            }
        }
        _ => {
            for (v, &bytes) in coeffs.iter_mut().zip(bytes.as_chunks().0) {
                *v = i16::from_le_bytes(bytes);
            }
        }
    }
    coeffs
}

/// The levels of a block, half a byte each, the next one in the low bits.
struct HalfByteLevels(u64);

impl LevelSource for HalfByteLevels {
    const MAX: i32 = 8;

    #[inline(always)]
    fn next(&mut self) -> i32 {
        let level = (self.0 as i32) << 28 >> 28;
        self.0 >>= 4;
        level
    }

    #[inline(always)]
    fn is_done(&self) -> bool {
        self.0 == 0
    }
}

impl Reader<'_> {
    /// Goes past the mask of a macroblock and returns it.
    #[inline(always)]
    fn mask(&mut self) -> u32 {
        let Some((&mask, bytes)) = self.bytes.split_first_chunk::<MASK_SIZE>() else {
            return 0;
        };
        self.bytes = bytes;
        u32::from_le_bytes(mask)
    }

    /// Goes past a macroblock whose blocks have no levels.
    pub(super) fn skip(&mut self) {
        let mask = self.mask();
        debug_assert_eq!(mask, 0);
    }

    /// Hands the levels of each block of a macroblock and their context to `record`,
    /// which returns whether the block has any.
    #[inline(always)]
    pub(super) fn record(
        &mut self,
        is_i16: bool,
        [top, left]: [&mut Contexts; 2],
        stats: &mut [StatsArray; NUM_TYPES],
        record: impl Fn(u32, &Levels, &mut StatsArray) -> bool,
    ) {
        let blocks = &BLOCKS[usize::from(!is_i16)..];
        // The first block in the highest bit.
        let mut mask = self.mask() << (32 - blocks.len());
        for block in blocks {
            let has_levels = mask >> 31 != 0;
            mask <<= 1;
            let (first, coeff_type) = block.kind(is_i16);
            let ctx = u32::from(top[block.top] + left[block.left]);
            let (mut last, mut coeffs) = (-1, [0; 16]);
            if has_levels && let Some([head, bytes @ ..]) = self.bytes.first_chunk::<33>() {
                self.bytes = &self.bytes[1 + levels_size(*head)..];
                last = i32::from(head & LAST);
                coeffs = unpack(*head, bytes);
            }
            let res = Levels {
                first,
                last,
                coeffs: &coeffs,
                coeff_type,
            };
            let has_levels = record(ctx, &res, &mut stats[coeff_type]);
            top[block.top] = has_levels.into();
            left[block.left] = has_levels.into();
        }
    }

    /// Codes the blocks of a macroblock.
    #[inline(always)]
    pub(super) fn code(
        &mut self,
        is_i16: bool,
        [top, left]: [&mut Contexts; 2],
        probas: &[ProbaArray; NUM_TYPES],
        bw: &mut Run,
    ) {
        let blocks = &BLOCKS[usize::from(!is_i16)..];
        // The first block in the highest bit.
        let mut mask = self.mask() << (32 - blocks.len());
        let mut at = self.bytes;
        for block in blocks {
            let has_levels = mask >> 31 != 0;
            mask <<= 1;
            let (first, coeff_type) = block.kind(is_i16);
            let ctx = u32::from(top[block.top] + left[block.left]);
            let prob = &probas[coeff_type];
            top[block.top] = has_levels.into();
            left[block.left] = has_levels.into();
            // There is room for all levels of a block after every block.
            if has_levels && let Some([head, bytes @ ..]) = at.first_chunk::<33>() {
                at = &at[1 + levels_size(*head)..];
                let last = i32::from(head & LAST);
                if head & SIZE == HALF_BYTE {
                    let levels = bytes.first_chunk().map_or(0, |&b| u64::from_le_bytes(b));
                    // What follows the last level is not of this block.
                    let levels = levels << (60 - 4 * last) >> (60 - 4 * last);
                    put_levels(bw, ctx, first, HalfByteLevels(levels >> (4 * first)), prob);
                    continue;
                }
                let coeffs = unpack(*head, bytes);
                let res = Levels {
                    first,
                    last,
                    coeffs: &coeffs,
                    coeff_type,
                };
                put_coeffs(bw, ctx, &res, prob);
            } else {
                put_no_levels(bw, ctx, first, prob);
            }
        }
        self.bytes = at;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::enc::PORTABLE;
    use crate::enc::vp8::bit_writer::BitWriter;
    use crate::enc::vp8::tables::COEFFS_PROBA0;

    #[test]
    fn recorded_levels_are_coded_like_those_of_an_array() {
        let mut state = 1u32;
        let mut below = |limit: u32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state % limit
        };
        // Sizes on both sides of what fits in half a byte and in one.
        const SIZES: [i32; 7] = [1, 2, 7, 8, 127, 128, 2047];
        let macroblocks: Vec<_> = (0..200)
            .map(|n| {
                let (is_i16, density) = (n % 2 == 0, below(9));
                let blocks: Vec<_> = BLOCKS[usize::from(!is_i16)..]
                    .iter()
                    .map(|block| {
                        let size = SIZES[below(7) as usize];
                        let mut levels = [0i16; 16];
                        for level in &mut levels[block.kind(is_i16).0..] {
                            if below(8) < density {
                                // -8 is the lowest that fits in half a byte.
                                let low = size + i32::from(size % 8 == 7 && size < 2047);
                                *level = (below((size + low) as u32 + 1) as i32 - low) as i16;
                            }
                        }
                        levels
                    })
                    .collect();
                (is_i16, blocks)
            })
            .collect();

        let mut recording = Recording::default();
        let mut expected = BitWriter::new(0);
        let (mut top, mut left) = (Contexts::default(), Contexts::default());
        for (is_i16, levels) in &macroblocks {
            recording.add(&mut [], |recorder| {
                for (block, levels) in BLOCKS[usize::from(!is_i16)..].iter().zip(levels) {
                    let (first, coeff_type) = block.kind(*is_i16);
                    let res = Levels::new(&PORTABLE, first, coeff_type, levels);
                    recorder.add_block(&res);
                    let ctx = u32::from(top[block.top] + left[block.left]);
                    let coded =
                        expected.run(|bw| put_coeffs(bw, ctx, &res, &COEFFS_PROBA0[coeff_type]));
                    top[block.top] = coded.into();
                    left[block.left] = coded.into();
                }
            });
        }
        let mut written = BitWriter::new(0);
        let (mut top, mut left) = (Contexts::default(), Contexts::default());
        let mut kinds = macroblocks.iter().map(|(is_i16, _)| *is_i16);
        recording.replay(&[], |reader| {
            let is_i16 = kinds.next().unwrap_or(false);
            written.run(|bw| reader.code(is_i16, [&mut top, &mut left], &COEFFS_PROBA0, bw));
        });
        written.finish();
        expected.finish();
        assert!(written.as_bytes() == expected.as_bytes());
        assert!(written.len() > 10_000);
    }
}
