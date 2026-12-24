//! The kernels for whole macroblocks for WebAssembly's `simd128`.
//!
//! They have the shape of those in `sse41.rs`, but for the residuals, which stay in 16
//! bits: the transforms of two blocks side by side end with half a row of a
//! macroblock in a register, which can be added as it is.

use std::arch::wasm32::*;

use super::super::BPS;
use super::modes::{AVG2, AVG3, DC, EDGE, Modes, PICKS, TRUE_MOTION};
use super::{Kernels, Residual};

pub(in super::super) const KERNELS: Kernels = Kernels {
    luma4,
    add_luma,
    add_chroma,
};

//------------------------------------------------------------------------------
// Transforms

/// The high halves of the products.
#[inline(always)]
fn mul_high(a: v128, factor: i16) -> v128 {
    let k = i16x8_splat(factor);
    i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(
        i32x4_extmul_low_i16x8(a, k),
        i32x4_extmul_high_i16x8(a, k),
    )
}

/// One pass of the transform on two blocks side by side, without the transpose.
#[inline(always)]
fn transform_pass(rows: [v128; 4]) -> [v128; 4] {
    // 20091 / 65536 stands for that and one more, and 35468, which is negative as a
    // signed number, for one less.
    let k1 = |v| i16x8_add(mul_high(v, 20091), v);
    let k2 = |v| i16x8_add(mul_high(v, -30068), v);
    let [in0, in1, in2, in3] = rows;
    let a = i16x8_add(in0, in2);
    let b = i16x8_sub(in0, in2);
    let c = i16x8_sub(k2(in1), k1(in3));
    let d = i16x8_add(k1(in1), k2(in3));
    [
        i16x8_add(a, d),
        i16x8_add(b, c),
        i16x8_sub(b, c),
        i16x8_sub(a, d),
    ]
}

/// Transposes two 4x4 blocks, side by side.
#[inline(always)]
fn transpose(rows: [v128; 4]) -> [v128; 4] {
    let [r0, r1, r2, r3] = rows;
    let even = |a, b| i16x8_shuffle::<0, 8, 2, 10, 4, 12, 6, 14>(a, b);
    let odd = |a, b| i16x8_shuffle::<1, 9, 3, 11, 5, 13, 7, 15>(a, b);
    let (a0, a1, a2, a3) = (even(r0, r1), odd(r0, r1), even(r2, r3), odd(r2, r3));
    let even = |a, b| i32x4_shuffle::<0, 4, 2, 6>(a, b);
    let odd = |a, b| i32x4_shuffle::<1, 5, 3, 7>(a, b);
    [even(a0, a2), even(a1, a3), odd(a0, a2), odd(a1, a3)]
}

/// Transposes two 4x4 blocks, side by side. Gives rows 0 and 1 of the first, its rows 2
/// and 3, and the same of the second.
#[inline(always)]
fn transpose_apart(rows: [v128; 4]) -> [v128; 4] {
    let [r0, r1, r2, r3] = rows;
    let low = |a, b| i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b);
    let high = |a, b| i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b);
    let (a01, a23, b01, b23) = (low(r0, r1), low(r2, r3), high(r0, r1), high(r2, r3));
    let low = |a, b| i32x4_shuffle::<0, 4, 1, 5>(a, b);
    let high = |a, b| i32x4_shuffle::<2, 6, 3, 7>(a, b);
    [low(a01, a23), high(a01, a23), low(b01, b23), high(b01, b23)]
}

/// The inverse transforms of two blocks side by side, times eight and with the columns
/// for rows.
#[inline(always)]
fn transform(coeffs: &[i16; 32]) -> [v128; 4] {
    let p: *const v128 = coeffs.as_ptr().cast();
    // SAFETY: the four loads cover the 32 coefficients, and take any alignment.
    let [a01, a23, b01, b23] = unsafe {
        [
            v128_load(p),
            v128_load(p.add(1)),
            v128_load(p.add(2)),
            v128_load(p.add(3)),
        ]
    };
    let low = |a, b| i64x2_shuffle::<0, 2>(a, b);
    let high = |a, b| i64x2_shuffle::<1, 3>(a, b);
    let rows = [low(a01, b01), high(a01, b01), low(a23, b23), high(a23, b23)];
    let [c0, c1, c2, c3] = transpose(transform_pass(rows));
    // Every output has the first column once, so this rounds all of them.
    transform_pass([i16x8_add(c0, i16x8_splat(4)), c1, c2, c3])
}

/// What to add to the pixels of two blocks side by side, row by row.
#[inline(always)]
fn residual_rows(coeffs: &[i16; 32], residual: Residual) -> [v128; 4] {
    match residual {
        Residual::Zero => [i16x8_splat(0); 4],
        Residual::Dc => {
            let (a, b) = (i16x8_splat(coeffs[0]), i16x8_splat(coeffs[16]));
            let dc = i16x8_add(i64x2_shuffle::<0, 2>(a, b), i16x8_splat(4));
            [i16x8_shr(dc, 3); 4]
        }
        Residual::Full => transpose(transform(coeffs)).map(|row| i16x8_shr(row, 3)),
    }
}

/// What to add to the pixels of two blocks, for each the first eight and the last.
#[inline(always)]
fn residual_blocks(coeffs: &[i16; 32], residual: Residual) -> [[v128; 2]; 2] {
    let [a01, a23, b01, b23] = match residual {
        Residual::Zero => [i16x8_splat(0); 4],
        Residual::Dc => {
            let dc = |c| i16x8_shr(i16x8_add(i16x8_splat(c), i16x8_splat(4)), 3);
            let (a, b) = (dc(coeffs[0]), dc(coeffs[16]));
            [a, a, b, b]
        }
        Residual::Full => transpose_apart(transform(coeffs)).map(|row| i16x8_shr(row, 3)),
    };
    [[a01, a23], [b01, b23]]
}

#[inline(always)]
fn add(pixels: v128, residuals: [v128; 2]) -> v128 {
    let [first, last] = residuals;
    u8x16_narrow_i16x8(
        i16x8_add(u16x8_extend_low_u8x16(pixels), first),
        i16x8_add(u16x8_extend_high_u8x16(pixels), last),
    )
}

/// What to add to the pixels of a block and what to subtract from them, both clipped
/// to a byte. For each pixel one of them is zero, so that two saturating operations clip
/// as one in more bits would.
///
/// It is more work than [`add`], but most of it is done before the prediction is known.
#[derive(Clone, Copy)]
struct Delta {
    more: v128,
    less: v128,
}

impl Delta {
    #[inline(always)]
    fn new(residuals: [v128; 2]) -> Delta {
        let [first, last] = residuals;
        Delta {
            more: u8x16_narrow_i16x8(first, last),
            less: u8x16_narrow_i16x8(i16x8_neg(first), i16x8_neg(last)),
        }
    }

    #[inline(always)]
    fn add_to(self, pixels: v128) -> v128 {
        u8x16_sub_sat(u8x16_add_sat(pixels, self.more), self.less)
    }
}

//------------------------------------------------------------------------------
// Predictions of 4x4 pixels

/// The average of the eight pixels next to the block goes to the last byte of the
/// averages of two, which no mode uses.
const DC_LANE: u8 = 15;

/// Where the pixels of a mode come from: a shuffle for each register.
#[repr(align(16))]
#[derive(Clone, Copy)]
struct Picks {
    avg3: [u8; 16],
    avg2: [u8; 16],
    true_motion: [u8; 16],
}

static PICK: Modes<Picks> = {
    // What a byte shuffle makes zero.
    let none = [0x80; 16];
    let mut modes = [Picks {
        avg3: none,
        avg2: none,
        true_motion: none,
    }; 16];
    let mut i = 0;
    while i < 16 * 16 {
        let (mode, pixel) = (i / 16, i % 16);
        let pick = PICKS[mode][pixel];
        let lane = pick % 16;
        match pick - lane {
            AVG3 => modes[mode].avg3[pixel] = lane,
            AVG2 => {
                assert!(lane != DC_LANE);
                modes[mode].avg2[pixel] = lane;
            }
            DC => modes[mode].avg2[pixel] = DC_LANE,
            TRUE_MOTION => modes[mode].true_motion[pixel] = lane,
            _ => panic!(),
        }
        i += 1;
    }
    Modes(modes)
};

/// The bytes of `source` that `picks` names, and zero for those it does not.
#[inline(always)]
fn pick(source: v128, picks: &[u8; 16]) -> v128 {
    // SAFETY: `picks` is sixteen bytes, and the load takes any alignment.
    u8x16_swizzle(source, unsafe { v128_load(picks.as_ptr().cast()) })
}

/// Predicts a block by a mode, from the blocks around it in the order of [`EDGE`].
#[inline(always)]
fn predict(mode: u8, around: [v128; 4]) -> v128 {
    let [left, corner, above, right] = around;
    // The first and the last bytes of the edge, those between, and all.
    let beside = i8x16_shuffle::<
        { EDGE[0] as usize },
        { EDGE[1] as usize },
        { EDGE[2] as usize },
        { EDGE[3] as usize },
        { EDGE[4] as usize },
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        { EDGE[14] as usize },
        { EDGE[15] as usize },
    >(left, corner);
    let over = i32x4_shuffle::<3, 7, 3, 7>(above, right);
    let edge =
        i8x16_shuffle::<0, 1, 2, 3, 4, 16, 17, 18, 19, 20, 21, 22, 23, 23, 14, 15>(beside, over);
    let before = i8x16_shuffle::<15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>(edge, edge);
    let after = i8x16_shuffle::<1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0>(edge, edge);
    let avg2 = u8x16_avgr(edge, after);
    // The average rounds up. Rounded down, it makes the other average
    // (a + 2 * b + c + 2) >> 2.
    let odd = v128_and(v128_xor(before, after), u8x16_splat(1));
    let avg3 = u8x16_avgr(u8x16_sub(u8x16_avgr(before, after), odd), edge);

    // From the first registers, as this is the longest way to the result, and the next
    // block waits for it. Only the first eight bytes count.
    let next_to_block =
        i8x16_shuffle::<3, 7, 11, 15, 28, 29, 30, 31, 0, 0, 0, 0, 0, 0, 0, 0>(left, above);
    let sums = u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(next_to_block));
    let sum = u32x4_add(
        u32x4_add(sums, u32x4_splat(4)),
        i32x4_shuffle::<1, 1, 1, 1>(sums, sums),
    );
    let dc = u32x4_shr(sum, 3);
    let avg2 = i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16>(avg2, dc);

    // top + left - corner. Either `more` or `less` is zero, so clipping after each step
    // is clipping the sum.
    let top = i32x4_shuffle::<3, 3, 3, 3>(above, above);
    let left = i8x16_shuffle::<3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15>(left, left);
    let corner = i8x16_shuffle::<15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15>(
        corner, corner,
    );
    let more = u8x16_sub_sat(left, corner);
    let less = u8x16_sub_sat(corner, left);
    let true_motion = u8x16_sub_sat(u8x16_add_sat(top, more), less);

    let picks = &PICK.0[usize::from(mode & 15)];
    v128_or(
        v128_or(
            pick(avg3, &picks.avg3),
            pick(true_motion, &picks.true_motion),
        ),
        pick(avg2, &picks.avg2),
    )
}

/// The four rows of four blocks next to each other.
#[inline(always)]
fn rows(blocks: [v128; 4]) -> [v128; 4] {
    let [a, b, c, d] = blocks;
    let low = |a, b| i32x4_shuffle::<0, 4, 1, 5>(a, b);
    let high = |a, b| i32x4_shuffle::<2, 6, 3, 7>(a, b);
    let (ab01, ab23, cd01, cd23) = (low(a, b), high(a, b), low(c, d), high(c, d));
    let low = |a, b| i64x2_shuffle::<0, 2>(a, b);
    let high = |a, b| i64x2_shuffle::<1, 3>(a, b);
    [
        low(ab01, cd01),
        high(ab01, cd01),
        low(ab23, cd23),
        high(ab23, cd23),
    ]
}

//------------------------------------------------------------------------------
// Macroblocks

unsafe fn luma4(
    modes: &[u8; 16],
    coeffs: &[i16; 256],
    residual: Residual,
    buf: &mut [u8],
    off: usize,
) {
    // SAFETY: `Luma4Fn` promises the bytes from a row and a byte before `off` to the
    // end of the macroblock. Everything loaded is in between: a byte and five times
    // four bytes in the row above, and four before each of the rows. What is stored are
    // the sixteen rows of sixteen bytes.
    unsafe {
        let dst = buf.as_mut_ptr().add(off);
        // The row above is taken for the last row of blocks.
        let top = dst.sub(BPS);
        let mut corner = v128_load8_splat(top.sub(1));
        let line = v128_load(top.cast());
        let mut above = [
            i32x4_shuffle::<0, 0, 0, 0>(line, line),
            i32x4_shuffle::<1, 1, 1, 1>(line, line),
            i32x4_shuffle::<2, 2, 2, 2>(line, line),
            line,
        ];
        // These are above and to the right for all four rows of blocks.
        let right = v128_load32_splat(top.add(16).cast());
        let fours = modes.as_chunks::<4>().0.iter();
        for (y, (modes, pairs)) in fours.zip(coeffs.as_chunks::<64>().0).enumerate() {
            let [first, second] = pairs.as_chunks::<32>().0 else {
                unreachable!()
            };
            let [d0, d1] = residual_blocks(first, residual).map(Delta::new);
            let [d2, d3] = residual_blocks(second, residual).map(Delta::new);

            let dst = dst.add(4 * y * BPS);
            let left = v128_load32_zero(dst.sub(4).cast());
            let left = v128_load32_lane::<1>(left, dst.add(BPS).sub(4).cast());
            let left = v128_load32_lane::<2>(left, dst.add(2 * BPS).sub(4).cast());
            let left = v128_load32_lane::<3>(left, dst.add(3 * BPS).sub(4).cast());

            let [a0, a1, a2, a3] = above;
            let b0 = d0.add_to(predict(modes[0], [left, corner, a0, a1]));
            let b1 = d1.add_to(predict(modes[1], [b0, a0, a1, a2]));
            let b2 = d2.add_to(predict(modes[2], [b1, a1, a2, a3]));
            let b3 = d3.add_to(predict(modes[3], [b2, a2, a3, right]));
            above = [b0, b1, b2, b3];
            corner = left;

            for (i, row) in rows(above).into_iter().enumerate() {
                v128_store(dst.add(i * BPS).cast(), row);
            }
        }
    }
}

unsafe fn add_luma(coeffs: &[i16; 256], residual: Residual, buf: &mut [u8], off: usize) {
    for (y, pairs) in coeffs.as_chunks::<64>().0.iter().enumerate() {
        let [first, second] = pairs.as_chunks::<32>().0 else {
            unreachable!()
        };
        let first = residual_rows(first, residual);
        let second = residual_rows(second, residual);
        for (i, residuals) in first.into_iter().zip(second).enumerate() {
            // SAFETY: `AddLumaFn` promises sixteen bytes in each of the sixteen rows
            // from `off`.
            unsafe {
                let dst = buf.as_mut_ptr().add(off + (4 * y + i) * BPS).cast();
                v128_store(dst, add(v128_load(dst), residuals.into()));
            }
        }
    }
}

unsafe fn add_chroma(coeffs: &[[i16; 64]; 2], residual: Residual, buf: &mut [u8], off: usize) {
    let [u, v] = coeffs.each_ref().map(|plane| plane.as_chunks::<32>().0);
    // A row of blocks of both planes at a time.
    for (y, (u, v)) in u.iter().zip(v).enumerate() {
        let (u, v) = (residual_rows(u, residual), residual_rows(v, residual));
        for (i, (u, v)) in u.into_iter().zip(v).enumerate() {
            // SAFETY: `AddChromaFn` promises eight bytes at `off` and sixteen after it,
            // in each of eight rows.
            unsafe {
                let u_dst = buf.as_mut_ptr().add(off + (4 * y + i) * BPS);
                let v_dst = u_dst.add(16);
                let pixels = u8x16_narrow_i16x8(
                    i16x8_add(u16x8_load_extend_u8x8(u_dst), u),
                    i16x8_add(u16x8_load_extend_u8x8(v_dst), v),
                );
                v128_store64_lane::<0>(pixels, u_dst.cast());
                v128_store64_lane::<1>(pixels, v_dst.cast());
            }
        }
    }
}
