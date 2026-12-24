//! The lossy encoder's kernels for AArch64 SVE2, which libwebp has none for.
//!
//! Only two instructions are taken from SVE2: `UDOT`, which sums four byte
//! products into 32 bits, and `HISTSEG`, which counts equal bytes. They go in
//! blocks of assembly between NEON intrinsics. Both work within each 128-bit
//! segment, so that the low 128 bits of their results, the only ones read,
//! depend on nothing but the low 128 bits of their operands: a kernel gives the
//! same result for every vector length.
//!
//! The blocks name their registers, because an operand can only be printed as
//! `v0` or `q0` and not as `z0`. `v0` is the low part of `z0`, and clobbering
//! it clobbers all of `z0`.

use std::arch::aarch64::*;
use std::arch::asm;

use super::*;

//------------------------------------------------------------------------------
// Loads

#[inline]
#[target_feature(enable = "sve2")]
fn load16(src: &[u8]) -> uint8x16_t {
    let src = &src[..16];
    // SAFETY: `src` is 16 bytes.
    unsafe { vld1q_u8(src.as_ptr()) }
}

#[inline]
#[target_feature(enable = "sve2")]
fn load_s16(src: &[i16; 8]) -> int16x8_t {
    // SAFETY: the array holds the 16 bytes read.
    unsafe { vld1q_s16(src.as_ptr()) }
}

/// The four rows of a 4x4 block.
#[inline]
#[target_feature(enable = "sve2")]
fn load4x4(src: &[u8]) -> uint8x16_t {
    let src = &src[..3 * BPS + 4];
    let row = |y: usize| {
        let row = &src[y * BPS..][..4];
        u32::from_ne_bytes([row[0], row[1], row[2], row[3]])
    };
    let out = vdupq_n_u32(row(0));
    let out = vsetq_lane_u32::<1>(row(1), out);
    let out = vsetq_lane_u32::<2>(row(2), out);
    let out = vsetq_lane_u32::<3>(row(3), out);
    vreinterpretq_u8_u32(out)
}

//------------------------------------------------------------------------------
// Metrics

/// Adds the squares of the bytes of `a` to `sums[0]` and those of `b` to
/// `sums[1]`, four neighbours to a lane.
#[inline]
#[target_feature(enable = "sve2")]
fn add_squares(sums: &mut [uint32x4_t; 2], a: uint8x16_t, b: uint8x16_t) {
    // SAFETY: the caller has SVE2, as the target feature says. The block only
    // changes the registers it names as outputs.
    unsafe {
        asm!(
            "udot z0.s, z2.b, z2.b",
            "udot z1.s, z3.b, z3.b",
            inout("v0") sums[0],
            inout("v1") sums[1],
            in("v2") a,
            in("v3") b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
}

#[inline]
#[target_feature(enable = "sve2")]
fn sse16(a: &[u8], b: &[u8], height: usize) -> i32 {
    let (a, b) = (&a[..(height - 1) * BPS + 16], &b[..(height - 1) * BPS + 16]);
    let diff = |y: usize| vabdq_u8(load16(&a[y * BPS..]), load16(&b[y * BPS..]));
    let mut sums = [vdupq_n_u32(0); 2];
    for y in (0..height).step_by(2) {
        add_squares(&mut sums, diff(y), diff(y + 1));
    }
    vaddvq_u32(vaddq_u32(sums[0], sums[1])) as i32
}

#[target_feature(enable = "sve2")]
fn sse16x16(a: &[u8], b: &[u8]) -> i32 {
    sse16(a, b, 16)
}

#[target_feature(enable = "sve2")]
fn sse16x8(a: &[u8], b: &[u8]) -> i32 {
    sse16(a, b, 8)
}

#[target_feature(enable = "sve2")]
fn sse4x4(a: &[u8], b: &[u8]) -> i32 {
    let diff = vabdq_u8(load4x4(a), load4x4(b));
    let mut sum = vdupq_n_u32(0);
    // SAFETY: the CPU has SVE2, as the target feature says. The block only
    // changes the register it names as an output.
    unsafe {
        asm!(
            "udot z0.s, z1.b, z1.b",
            inout("v0") sum,
            in("v1") diff,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    vaddvq_u32(sum) as i32
}

#[target_feature(enable = "sve2")]
fn mean16x4(reference: &[u8], dc: &mut [u32; 4]) {
    let reference = &reference[..3 * BPS + 16];
    let mut sums = vdupq_n_u32(0);
    // SAFETY: the CPU has SVE2, as the target feature says. The block only
    // changes the register it names as an output.
    unsafe {
        asm!(
            "udot z0.s, z1.b, z5.b",
            "udot z0.s, z2.b, z5.b",
            "udot z0.s, z3.b, z5.b",
            "udot z0.s, z4.b, z5.b",
            inout("v0") sums,
            in("v1") load16(reference),
            in("v2") load16(&reference[BPS..]),
            in("v3") load16(&reference[2 * BPS..]),
            in("v4") load16(&reference[3 * BPS..]),
            in("v5") vdupq_n_u8(1),
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    // SAFETY: the array holds the 16 bytes written.
    unsafe { vst1q_u32(dc.as_mut_ptr(), sums) }
}

//------------------------------------------------------------------------------
// Coefficient histogram

const FTRANSFORM: FTransformFn = neon::TABLE.ftransform;
const FTRANSFORM2: FTransformFn = neon::TABLE.ftransform2;

/// How many of 16 bins, all below 32, are 0 to 15 and how many are 16 to 31,
/// one lane for each.
#[inline]
#[target_feature(enable = "sve2")]
fn count_bins(bins: uint8x16_t, numbers: [uint8x16_t; 2]) -> [uint8x16_t; 2] {
    let (low, high);
    // SAFETY: the caller has SVE2, as the target feature says. The block only
    // changes the registers it names as outputs.
    unsafe {
        asm!(
            "histseg z0.b, z2.b, z4.b",
            "histseg z1.b, z3.b, z4.b",
            out("v0") low,
            out("v1") high,
            in("v2") numbers[0],
            in("v3") numbers[1],
            in("v4") bins,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    [low, high]
}

#[target_feature(enable = "sve2")]
fn collect_histogram(
    reference: &[u8],
    pred: &[u8],
    start_block: usize,
    end_block: usize,
) -> Vp8Histogram {
    const { assert!(MAX_COEFF_THRESH == 31) };
    const NUMBERS: [u8; 32] = {
        let mut numbers = [0; 32];
        let mut i = 0;
        while i < 32 {
            numbers[i] = i as u8;
            i += 1;
        }
        numbers
    };
    /// A block adds up to 16 to a count, which is a byte until they are done.
    const BLOCKS: usize = 8;

    let numbers = [load16(&NUMBERS), load16(&NUMBERS[16..])];
    let mut distribution = [vdupq_n_u16(0); 4];
    for mut blocks in DSP_SCAN[start_block..end_block].chunks(BLOCKS) {
        let mut counts = [vdupq_n_u8(0); 2];
        let mut count = |out: &[i16; 16]| {
            let [low, high] = [0, 1].map(|i| {
                let out = load_s16(&out.as_chunks::<8>().0[i]);
                vreinterpretq_u16_s16(vabsq_s16(out))
            });
            // Convert coefficients to bin.
            let bins = vqshrn_high_n_u16::<3>(vqshrn_n_u16::<3>(low), high);
            let bins = vminq_u8(bins, vdupq_n_u8(MAX_COEFF_THRESH as u8));
            let [low, high] = count_bins(bins, numbers);
            counts = [vaddq_u8(counts[0], low), vaddq_u8(counts[1], high)];
        };
        while let [scan, rest @ ..] = blocks {
            blocks = rest;
            let (reference, pred) = (&reference[*scan..], &pred[*scan..]);
            if let [next, rest @ ..] = blocks
                && *next == scan + 4
            {
                blocks = rest;
                let mut out = [0i16; 32];
                FTRANSFORM2(reference, pred, &mut out);
                out.as_chunks().0.iter().for_each(&mut count);
            } else {
                let mut out = [0i16; 16];
                FTRANSFORM(reference, pred, &mut out);
                count(&out);
            }
        }
        let [low, high] = counts;
        distribution = [
            vaddw_u8(distribution[0], vget_low_u8(low)),
            vaddw_high_u8(distribution[1], low),
            vaddw_u8(distribution[2], vget_low_u8(high)),
            vaddw_high_u8(distribution[3], high),
        ];
    }

    // What `set_histogram_data` finds.
    let [a, b, c, d] = distribution;
    let max_value = vmaxvq_u16(vmaxq_u16(vmaxq_u16(a, b), vmaxq_u16(c, d)));
    if max_value == 0 {
        // No blocks.
        return set_histogram_data(&[0; MAX_COEFF_THRESH + 1]);
    }
    // The numbers of the bins that are not empty.
    let low = vqmovn_high_u16(vqmovn_u16(a), b);
    let high = vqmovn_high_u16(vqmovn_u16(c), d);
    let low = vandq_u8(vtstq_u8(low, low), numbers[0]);
    let high = vandq_u8(vtstq_u8(high, high), numbers[1]);
    Vp8Histogram {
        max_value: max_value.into(),
        last_non_zero: vmaxvq_u8(vmaxq_u8(low, high)).into(),
    }
}

//------------------------------------------------------------------------------

/// The kernels. They need SVE2.
pub(super) const TABLE: EncDsp = EncDsp {
    sse16x16: kernel!(sse16x16(a: &[u8], b: &[u8]) -> i32),
    sse16x8: kernel!(sse16x8(a: &[u8], b: &[u8]) -> i32),
    sse4x4: kernel!(sse4x4(a: &[u8], b: &[u8]) -> i32),
    mean16x4: kernel!(mean16x4(r: &[u8], d: &mut [u32; 4])),
    collect_histogram: kernel!(collect_histogram(r: &[u8], p: &[u8], s: usize, e: usize) -> Vp8Histogram),
    ..neon::TABLE
};
