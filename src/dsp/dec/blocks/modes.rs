//! The prediction modes of 4x4 blocks as tables.
//!
//! The pixels around a block, from the bottom of the column on its left, up, and
//! along the row above it, are put in a register, the edge:
//!
//!   0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
//!   L3 L2 L1 L0 X  T0 T1 T2 T3 T4 T5 T6 T7 T7 L3 L3
//!
//! `AVG3 + i` is the rounded average of i - 1, i twice and i + 1, where L3 comes
//! before 0, and `AVG2 + i` that of i and i + 1. Every directional mode is made of
//! these. `DC` is the average of the eight pixels next to the block, and
//! `TRUE_MOTION + i` is pixel i of that mode.

pub(super) const AVG3: u8 = 0;
pub(super) const AVG2: u8 = 16;
pub(super) const DC: u8 = 32;
pub(super) const TRUE_MOTION: u8 = 48;

/// Which byte of the edge each byte of the register for it comes from. The first
/// 16 are the block to the left, the next 16 the one above that, then the one
/// above and the one above and to the right. All that counts of these blocks is
/// the last column and the last row.
pub(super) const EDGE: [u8; 16] = [15, 11, 7, 3, 31, 44, 45, 46, 47, 60, 61, 62, 63, 63, 15, 15];

/// A table, padded so that four bits find a mode.
#[repr(align(64))]
pub(super) struct Modes<T>(pub(super) [T; 16]);

/// For each mode, where each pixel comes from, row by row.
pub(super) const PICKS: [[u8; 16]; 16] = {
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
