//! Kernels that reconstruct all the blocks of a macroblock in one call.
//!
//! How each 4x4 block is predicted and what coefficients it has is close to
//! random, so a call for each, chosen by its mode and its coefficients, is a
//! branch the processor often guesses wrong. These kernels do the same work for
//! every block. All the modes are worked out from the same few registers, and
//! the mode picks bytes from them through a table.
//!
//! They hold only for coefficients a transform in 16 bits is exact for. For
//! others, which only damaged files have, and on a CPU without them, the caller
//! uses the kernels for single blocks.

use super::{BPS, DecDsp, MAX_COEFF_16, check_span};

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) mod neon;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod sse41;

#[cfg(test)]
mod tests;

/// The coefficients these kernels take are in `-LIMIT..LIMIT`.
///
/// The transforms would be exact up to [`MAX_COEFF_16`], but a power of two takes
/// less work to check, and a block of pixels gives coefficients below it.
const LIMIT: u16 = 2048;
const _: () = assert!(LIMIT <= MAX_COEFF_16);

/// What the coefficients of several blocks have in common.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Residual {
    /// None is to be added. They can be those of another macroblock.
    Zero,
    /// All but the first of each block are zero.
    Dc,
    /// Any can be other than zero.
    Full,
}

/// Predicts the sixteen 4x4 luma blocks at the offset by their modes, and adds
/// the inverse transforms of their coefficients.
///
/// # Safety
///
/// The CPU has the instructions the kernel was compiled for. A row of [`BPS`]
/// bytes and one more byte precede the offset; fifteen rows and sixteen bytes
/// follow it. (The coefficients are in `-LIMIT..LIMIT` and are what the
/// [`Residual`] says, or the pixels are wrong.)
type Luma4Fn = unsafe fn(&[u8; 16], &[i16; 256], Residual, &mut [u8], usize);

/// Adds the inverse transforms of sixteen luma blocks to the prediction at the
/// offset.
///
/// # Safety
///
/// As for [`Luma4Fn`]. Nothing before the offset is read.
type AddLumaFn = unsafe fn(&[i16; 256], Residual, &mut [u8], usize);

/// Adds the inverse transforms of the four blocks of U to the prediction at the
/// offset, and those of V to the one sixteen bytes after it.
///
/// # Safety
///
/// The CPU has the instructions the kernel was compiled for. Seven rows and 24
/// bytes follow the offset. The coefficients are as for [`Luma4Fn`].
type AddChromaFn = unsafe fn(&[[i16; 64]; 2], Residual, &mut [u8], usize);

/// The kernels of one instruction set.
#[derive(Clone, Copy)]
pub(super) struct Kernels {
    luma4: Luma4Fn,
    add_luma: AddLumaFn,
    add_chroma: AddChromaFn,
}

/// The kernels for the luma blocks of a macroblock they are exact for.
pub(crate) struct LumaBlocks<'a> {
    kernels: &'a Kernels,
    coeffs: &'a [i16; 256],
    residual: Residual,
}

/// The kernel for the chroma blocks of a macroblock it is exact for.
pub(crate) struct ChromaBlocks<'a> {
    kernels: &'a Kernels,
    coeffs: &'a [[i16; 64]; 2],
    residual: Residual,
}

/// Whether all the coefficients are in `-LIMIT..LIMIT`.
fn all_small(coeffs: &[i16]) -> bool {
    // Moved to start at zero, they have no bits above those of the last one.
    let moved = |c: i16| (c as u16).wrapping_add(LIMIT);
    coeffs.iter().fold(0, |acc, &c| acc | moved(c)) < 2 * LIMIT
}

impl DecDsp {
    /// The kernels for a macroblock with these luma coefficients, if there are
    /// any for this CPU and they are exact for it.
    #[inline]
    pub(crate) fn luma_blocks<'a>(
        &'a self,
        coeffs: &'a [i16; 256],
        residual: Residual,
    ) -> Option<LumaBlocks<'a>> {
        let kernels = self.blocks.as_ref()?;
        debug_assert!(describes(residual, coeffs));
        (residual == Residual::Zero || all_small(coeffs)).then_some(LumaBlocks {
            kernels,
            coeffs,
            residual,
        })
    }

    /// As [`DecDsp::luma_blocks`], for the coefficients of U and of V.
    #[inline]
    pub(crate) fn chroma_blocks<'a>(
        &'a self,
        coeffs: &'a [[i16; 64]; 2],
        residual: Residual,
    ) -> Option<ChromaBlocks<'a>> {
        let kernels = self.blocks.as_ref()?;
        debug_assert!(describes(residual, coeffs.as_flattened()));
        (residual == Residual::Zero || all_small(coeffs.as_flattened())).then_some(ChromaBlocks {
            kernels,
            coeffs,
            residual,
        })
    }
}

impl LumaBlocks<'_> {
    /// Predicts the sixteen 4x4 luma blocks at `off` by `modes` and adds their
    /// inverse transforms. The four pixels after the row above the macroblock are
    /// those above and to the right of its last column, for all four rows of
    /// blocks.
    ///
    /// # Panics
    ///
    /// If the row above, the column to the left or the macroblock is outside
    /// `buf`.
    #[inline]
    pub(crate) fn predict_and_add(&self, modes: &[u8; 16], buf: &mut [u8], off: usize) {
        check_span(buf, off, BPS + 1, 15 * BPS + 16);
        // SAFETY: the table was built for this CPU's features, the check above is
        // the space the kernel asks for, and `DecDsp::luma_blocks` looked at the
        // coefficients. The kernel uses four bits of a mode.
        unsafe { (self.kernels.luma4)(modes, self.coeffs, self.residual, buf, off) }
    }

    /// Adds the inverse transforms of the luma blocks to the prediction at `off`.
    ///
    /// # Panics
    ///
    /// If the macroblock is not inside `buf`.
    #[inline]
    pub(crate) fn add(&self, buf: &mut [u8], off: usize) {
        check_span(buf, off, 0, 15 * BPS + 16);
        // SAFETY: as in `predict_and_add`.
        unsafe { (self.kernels.add_luma)(self.coeffs, self.residual, buf, off) }
    }
}

impl ChromaBlocks<'_> {
    /// Adds the inverse transforms of the chroma blocks to the predictions: U at
    /// `off`, and V sixteen bytes after it.
    ///
    /// # Panics
    ///
    /// If both are not inside `buf`.
    #[inline]
    pub(crate) fn add(&self, buf: &mut [u8], off: usize) {
        check_span(buf, off, 0, 7 * BPS + 24);
        // SAFETY: as in `LumaBlocks::predict_and_add`, with
        // `DecDsp::chroma_blocks`.
        unsafe { (self.kernels.add_chroma)(self.coeffs, self.residual, buf, off) }
    }
}

/// Whether the coefficients of the blocks are what `residual` says.
fn describes(residual: Residual, coeffs: &[i16]) -> bool {
    match residual {
        Residual::Zero | Residual::Full => true,
        Residual::Dc => coeffs
            .as_chunks::<16>()
            .0
            .iter()
            .all(|block| block[1..].iter().all(|&c| c == 0)),
    }
}

//------------------------------------------------------------------------------
// The modes as tables
//
// The pixels around a block, from the bottom of the column on its left, up, and
// along the row above it, are put in a register, the edge:
//
//   0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
//   L3 L2 L1 L0 X  T0 T1 T2 T3 T4 T5 T6 T7 T7 L3 L3
//
// `AVG3 + i` is the rounded average of i - 1, i twice and i + 1, where L3 comes
// before 0, and `AVG2 + i` that of i and i + 1. Every directional mode is made of
// these. `DC` is the average of the eight pixels next to the block, and
// `TRUE_MOTION + i` is pixel i of that mode.

const AVG3: u8 = 0;
const AVG2: u8 = 16;
const DC: u8 = 32;
const TRUE_MOTION: u8 = 48;

/// Which byte of the edge each byte of the register for it comes from. The first
/// 16 are the block to the left, the next 16 the one above that, then the one
/// above and the one above and to the right. All that counts of these blocks is
/// the last column and the last row.
const EDGE: [u8; 16] = [15, 11, 7, 3, 31, 44, 45, 46, 47, 60, 61, 62, 63, 63, 15, 15];

/// A table, padded so that four bits find a mode.
#[repr(align(64))]
struct Modes<T>([T; 16]);

/// For each mode, where each pixel comes from, row by row.
const PICKS: [[u8; 16]; 16] = {
    let mut picks = [[DC; 16]; 16];
    let mut i = 0;
    while i < 16 {
        let (x, y) = (i as u8 % 4, i as u8 / 4);
        // 0 is DC.
        picks[1][i] = TRUE_MOTION + i as u8;
        // VE and HE, smoothed along the edge.
        picks[2][i] = AVG3 + 5 + x;
        picks[3][i] = AVG3 + 3 - y;
        // RD: down and to the right.
        picks[4][i] = AVG3 + 4 + x - y;
        // VR: two columns of steps down for one to the right.
        picks[5][i] = match (x, y) {
            (0, 2) => AVG3 + 3,
            (0, 3) => AVG3 + 2,
            _ if y % 2 == 0 => AVG2 + 4 + x - y / 2,
            _ => AVG3 + 4 + x - y / 2,
        };
        // LD: down and to the left.
        picks[6][i] = AVG3 + 6 + x + y;
        // VL. The last two pixels of the last column do not follow the others.
        picks[7][i] = match (x, y) {
            (3, 2) => AVG3 + 10,
            (3, 3) => AVG3 + 11,
            _ if y % 2 == 0 => AVG2 + 5 + x + y / 2,
            _ => AVG3 + 6 + x + y / 2,
        };
        // HD: as VR, across.
        picks[8][i] = match (x, y) {
            (2, 0) => AVG3 + 5,
            (3, 0) => AVG3 + 6,
            _ if x % 2 == 0 => AVG2 + 3 + x / 2 - y,
            _ => AVG3 + 4 + x / 2 - y,
        };
        // HU: up and to the right, until only L3 is left.
        let steps = x + 2 * y;
        picks[9][i] = if steps > 5 {
            AVG2 + 14
        } else if steps % 2 == 0 {
            AVG2 + 2 - steps / 2
        } else {
            AVG3 + 2 - steps / 2
        };
        i += 1;
    }
    picks
};
