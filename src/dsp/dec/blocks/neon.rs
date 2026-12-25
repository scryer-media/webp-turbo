//! The kernels for whole macroblocks for AArch64 NEON.

use std::arch::aarch64::*;

use super::super::BPS;
use super::modes::{EDGE, Modes, PICKS};
use super::{Kernels, Residual};

pub(in super::super) const KERNELS: Kernels = Kernels {
    luma4,
    add_luma,
    add_chroma,
};

static PICK: Modes<[u8; 16]> = Modes(PICKS);

/// What to add to the pixels of a block and what to subtract from them, both
/// clipped to a byte. For each pixel one of them is zero, so that two saturating
/// operations clip as one in more bits would.
#[derive(Clone, Copy)]
struct Delta {
    more: uint8x16_t,
    less: uint8x16_t,
}

impl Delta {
    #[inline]
    #[target_feature(enable = "neon")]
    fn zero() -> Delta {
        Delta {
            more: vdupq_n_u8(0),
            less: vdupq_n_u8(0),
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn add_to(self, pixels: uint8x16_t) -> uint8x16_t {
        vqsubq_u8(vqaddq_u8(pixels, self.more), self.less)
    }
}

/// The constants of `transform_pass` in `../neon.rs`.
const C1: i16 = 20091;
const C2: i16 = (35468 / 2) as i16;

/// One pass of the transform on two blocks side by side, without the transpose.
#[inline]
#[target_feature(enable = "neon")]
fn transform_pass(rows: [int16x8_t; 4]) -> [int16x8_t; 4] {
    let [in0, in1, in2, in3] = rows;
    let mul1 = |v| vsraq_n_s16::<1>(v, vqdmulhq_n_s16(v, C1));
    let mul2 = |v| vqdmulhq_n_s16(v, C2);
    let a = vaddq_s16(in0, in2);
    let b = vsubq_s16(in0, in2);
    let c = vsubq_s16(mul2(in1), mul1(in3));
    let d = vaddq_s16(mul1(in1), mul2(in3));
    [
        vaddq_s16(a, d),
        vaddq_s16(b, c),
        vsubq_s16(b, c),
        vsubq_s16(a, d),
    ]
}

/// Transposes two 4x4 blocks, side by side.
#[inline]
#[target_feature(enable = "neon")]
fn transpose(rows: [int16x8_t; 4]) -> [int16x8_t; 4] {
    let [r0, r1, r2, r3] = rows;
    let a = vreinterpretq_s32_s16(vtrn1q_s16(r0, r1));
    let b = vreinterpretq_s32_s16(vtrn2q_s16(r0, r1));
    let c = vreinterpretq_s32_s16(vtrn1q_s16(r2, r3));
    let d = vreinterpretq_s32_s16(vtrn2q_s16(r2, r3));
    [
        vreinterpretq_s16_s32(vtrn1q_s32(a, c)),
        vreinterpretq_s16_s32(vtrn1q_s32(b, d)),
        vreinterpretq_s16_s32(vtrn2q_s32(a, c)),
        vreinterpretq_s16_s32(vtrn2q_s32(b, d)),
    ]
}

/// The inverse transforms of two blocks.
#[inline]
#[target_feature(enable = "neon")]
fn transform(coeffs: &[i16; 32]) -> [Delta; 2] {
    let p = coeffs.as_ptr();
    // SAFETY: the four loads cover the 32 coefficients.
    let (a01, a23, b01, b23) = unsafe {
        (
            vreinterpretq_s64_s16(vld1q_s16(p)),
            vreinterpretq_s64_s16(vld1q_s16(p.add(8))),
            vreinterpretq_s64_s16(vld1q_s16(p.add(16))),
            vreinterpretq_s64_s16(vld1q_s16(p.add(24))),
        )
    };
    let rows = [
        vreinterpretq_s16_s64(vzip1q_s64(a01, b01)),
        vreinterpretq_s16_s64(vzip2q_s64(a01, b01)),
        vreinterpretq_s16_s64(vzip1q_s64(a23, b23)),
        vreinterpretq_s16_s64(vzip2q_s64(a23, b23)),
    ];
    // These are columns: the four pixels of the first block's, then the
    // second's.
    let columns = transform_pass(transpose(transform_pass(rows)));
    let [c0, c1, c2, c3] = columns.map(|v| vrshrq_n_s16::<3>(v));
    // The pixels of a block, row by row, among the columns of both.
    const FIRST: [u8; 16] = [0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27];
    // SAFETY: sixteen bytes are loaded from an array of sixteen.
    let first = unsafe { vld1q_u8(FIRST.as_ptr()) };
    let second = vaddq_u8(first, vdupq_n_u8(4));
    let pack = |v0, v1, v2, v3| {
        uint8x16x2_t(
            vqmovun_high_s16(vqmovun_s16(v0), v1),
            vqmovun_high_s16(vqmovun_s16(v2), v3),
        )
    };
    let more = pack(c0, c1, c2, c3);
    let less = pack(vnegq_s16(c0), vnegq_s16(c1), vnegq_s16(c2), vnegq_s16(c3));
    [first, second].map(|picks| Delta {
        more: vqtbl2q_u8(more, picks),
        less: vqtbl2q_u8(less, picks),
    })
}

/// The inverse transform of a block with only a first coefficient.
#[inline]
#[target_feature(enable = "neon")]
fn transform_dc(dc: i16) -> Delta {
    let dc = vrshrq_n_s16::<3>(vdupq_n_s16(dc));
    let (more, less) = (vqmovun_s16(dc), vqmovun_s16(vnegq_s16(dc)));
    Delta {
        more: vcombine_u8(more, more),
        less: vcombine_u8(less, less),
    }
}

/// The inverse transforms of `BLOCKS` blocks, an even number of them.
#[inline]
#[target_feature(enable = "neon")]
fn deltas<const BLOCKS: usize>(coeffs: &[i16], residual: Residual) -> [Delta; BLOCKS] {
    let mut deltas = [Delta::zero(); BLOCKS];
    match residual {
        Residual::Zero => {}
        Residual::Dc => {
            for (delta, block) in deltas.iter_mut().zip(coeffs.as_chunks::<16>().0) {
                *delta = transform_dc(block[0]);
            }
        }
        Residual::Full => {
            let pairs = deltas.as_chunks_mut::<2>().0.iter_mut();
            for (pair, blocks) in pairs.zip(coeffs.as_chunks::<32>().0) {
                *pair = transform(blocks);
            }
        }
    }
    deltas
}

/// The four rows of four blocks next to each other.
#[inline]
#[target_feature(enable = "neon")]
fn rows(blocks: [uint8x16_t; 4]) -> [uint8x16_t; 4] {
    let [a, b, c, d] = blocks.map(|v| vreinterpretq_u32_u8(v));
    let (ac01, bd01) = (vzip1q_u32(a, c), vzip1q_u32(b, d));
    let (ac23, bd23) = (vzip2q_u32(a, c), vzip2q_u32(b, d));
    [
        vreinterpretq_u8_u32(vzip1q_u32(ac01, bd01)),
        vreinterpretq_u8_u32(vzip2q_u32(ac01, bd01)),
        vreinterpretq_u8_u32(vzip1q_u32(ac23, bd23)),
        vreinterpretq_u8_u32(vzip2q_u32(ac23, bd23)),
    ]
}

/// Predicts a block by a mode, from the blocks around it in the order of
/// [`EDGE`].
#[inline]
#[target_feature(enable = "neon")]
fn predict(mode: u8, around: [uint8x16_t; 4]) -> uint8x16_t {
    const TOP: [u8; 16] = [5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8];
    const LEFT: [u8; 16] = [3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0];
    const BESIDE: [u8; 8] = [0, 1, 2, 3, 5, 6, 7, 8];
    // SAFETY: each load is of a whole array, and four bits are an index into the
    // sixteen of `PICK`.
    let (edge_picks, top_picks, left_picks, beside, picks) = unsafe {
        (
            vld1q_u8(EDGE.as_ptr()),
            vld1q_u8(TOP.as_ptr()),
            vld1q_u8(LEFT.as_ptr()),
            vld1_u8(BESIDE.as_ptr()),
            vld1q_u8(PICK.0.as_ptr().add(usize::from(mode & 15)).cast()),
        )
    };
    let edge = vqtbl4q_u8(
        uint8x16x4_t(around[0], around[1], around[2], around[3]),
        edge_picks,
    );
    let before = vextq_u8::<15>(edge, edge);
    let after = vextq_u8::<1>(edge, edge);
    let avg2 = vrhaddq_u8(edge, after);
    // Rounding down first makes this (a + 2 * b + c + 2) >> 2.
    let avg3 = vrhaddq_u8(vhaddq_u8(before, after), edge);

    let sum = vpaddl_u32(vpaddl_u16(vpaddl_u8(vqtbl1_u8(edge, beside))));
    let dc = vreinterpret_u8_u64(vrshr_n_u64::<3>(sum));

    // top + left - corner. Either `more` or `less` is zero, so clipping after
    // each step is clipping the sum.
    let (top, left) = (vqtbl1q_u8(edge, top_picks), vqtbl1q_u8(edge, left_picks));
    let corner = vdupq_laneq_u8::<4>(edge);
    let (more, less) = (vqsubq_u8(left, corner), vqsubq_u8(corner, left));
    let true_motion = vqsubq_u8(vqaddq_u8(top, more), less);

    vqtbl4q_u8(
        uint8x16x4_t(avg3, avg2, vcombine_u8(dc, dc), true_motion),
        picks,
    )
}

#[target_feature(enable = "neon")]
unsafe fn luma4(
    modes: &[u8; 16],
    coeffs: &[i16; 256],
    residual: Residual,
    buf: &mut [u8],
    off: usize,
) {
    let deltas = deltas::<16>(coeffs, residual);
    // SAFETY: `Luma4Fn` promises the bytes from a row and a byte before `off` to
    // the end of the macroblock. Everything loaded is in between: a byte and five
    // times four bytes in the row above, and four before each of the rows. What
    // is stored are the sixteen rows of sixteen bytes.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        let four = |p: *const u8| vreinterpretq_u8_u32(vld1q_dup_u32(p.cast()));
        // The row above is taken for the last row of blocks. A block waits for
        // those around it only, so the end of one row of blocks and the start of
        // the next can be worked on together.
        let top = dst.sub(BPS);
        let mut corner = vld1q_dup_u8(top.sub(1));
        let mut above = [
            four(top),
            four(top.add(4)),
            four(top.add(8)),
            four(top.add(12)),
        ];
        // These are above and to the right for all four rows of blocks.
        let right = four(top.add(16));
        let fours = modes.as_chunks::<4>().0.iter();
        for (y, (modes, deltas)) in fours.zip(deltas.as_chunks::<4>().0).enumerate() {
            let dst = dst.add(4 * y * BPS);
            let row = |i: usize| dst.add(i * BPS);
            let word = |i: usize| row(i).sub(4).cast::<u32>().read_unaligned();
            let mut left = vdupq_n_u32(word(0));
            left = vsetq_lane_u32::<1>(word(1), left);
            left = vsetq_lane_u32::<2>(word(2), left);
            left = vsetq_lane_u32::<3>(word(3), left);
            let left = vreinterpretq_u8_u32(left);

            let [a0, a1, a2, a3] = above;
            let b0 = deltas[0].add_to(predict(modes[0], [left, corner, a0, a1]));
            let b1 = deltas[1].add_to(predict(modes[1], [b0, a0, a1, a2]));
            let b2 = deltas[2].add_to(predict(modes[2], [b1, a1, a2, a3]));
            let b3 = deltas[3].add_to(predict(modes[3], [b2, a2, a3, right]));
            above = [b0, b1, b2, b3];
            corner = left;

            for (i, pixels) in rows(above).into_iter().enumerate() {
                vst1q_u8(row(i), pixels);
            }
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn add_luma(coeffs: &[i16; 256], residual: Residual, buf: &mut [u8], off: usize) {
    let deltas = deltas::<16>(coeffs, residual);
    for (y, four) in deltas.as_chunks::<4>().0.iter().enumerate() {
        let (more, less) = (rows(four.map(|d| d.more)), rows(four.map(|d| d.less)));
        for (i, (more, less)) in more.into_iter().zip(less).enumerate() {
            // SAFETY: `AddLumaFn` promises sixteen bytes in each of the sixteen
            // rows from `off`.
            unsafe {
                let dst = buf.as_mut_ptr().add(off + (4 * y + i) * BPS);
                vst1q_u8(dst, Delta { more, less }.add_to(vld1q_u8(dst)));
            }
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn add_chroma(coeffs: &[[i16; 64]; 2], residual: Residual, buf: &mut [u8], off: usize) {
    let deltas = deltas::<8>(coeffs.as_flattened(), residual);
    let (d, _) = deltas.as_chunks::<2>();
    // A row of blocks of both planes at a time.
    for (y, four) in [[d[0], d[2]], [d[1], d[3]]].into_iter().enumerate() {
        let [[a, b], [c, d]] = four;
        let more = rows([a.more, b.more, c.more, d.more]);
        let less = rows([a.less, b.less, c.less, d.less]);
        for (i, (more, less)) in more.into_iter().zip(less).enumerate() {
            // SAFETY: `AddChromaFn` promises eight bytes at `off` and sixteen
            // after it, in each of eight rows.
            unsafe {
                let u = buf.as_mut_ptr().add(off + (4 * y + i) * BPS);
                let v = u.add(16);
                let pixels = Delta { more, less }.add_to(vcombine_u8(vld1_u8(u), vld1_u8(v)));
                vst1_u8(u, vget_low_u8(pixels));
                vst1_u8(v, vget_high_u8(pixels));
            }
        }
    }
}
