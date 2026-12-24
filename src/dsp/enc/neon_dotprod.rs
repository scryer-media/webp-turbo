//! The lossy encoder's kernels for AArch64 CPUs with the dot product
//! extension, which libwebp has none for.
//!
//! `UDOT` sums four neighbouring byte products into 32 bits, which NEON takes
//! two widening products and as many pairwise sums for. The compiler's
//! intrinsic for it is not stable yet, hence the assembly.

use std::arch::aarch64::*;
use std::arch::asm;

use super::*;

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn load16(src: &[u8]) -> uint8x16_t {
    let src = &src[..16];
    // SAFETY: `src` is 16 bytes.
    unsafe { vld1q_u8(src.as_ptr()) }
}

/// The four rows of a 4x4 block.
#[inline]
#[target_feature(enable = "neon,dotprod")]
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

/// `sums` plus the products of the bytes of `a` and `b`, four neighbours to a
/// lane: `vdotq_u32`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn dot(sums: uint32x4_t, a: uint8x16_t, b: uint8x16_t) -> uint32x4_t {
    let mut out = sums;
    // SAFETY: the caller has the instruction, as the target feature says. It
    // only changes the register named as its output.
    unsafe {
        asm!(
            "udot {out:v}.4s, {a:v}.16b, {b:v}.16b",
            out = inout(vreg) out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

//------------------------------------------------------------------------------
// Metrics

/// For a height that is a multiple of 4.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn sse16(a: &[u8], b: &[u8], height: usize) -> i32 {
    let (a, b) = (&a[..(height - 1) * BPS + 16], &b[..(height - 1) * BPS + 16]);
    // Several sums, so that a row does not wait for the one before it.
    let mut sums = [vdupq_n_u32(0); 4];
    for y in (0..height).step_by(4) {
        for (i, sum) in sums.iter_mut().enumerate() {
            let at = (y + i) * BPS;
            let diff = vabdq_u8(load16(&a[at..]), load16(&b[at..]));
            *sum = dot(*sum, diff, diff);
        }
    }
    let [s0, s1, s2, s3] = sums;
    vaddvq_u32(vaddq_u32(vaddq_u32(s0, s1), vaddq_u32(s2, s3))) as i32
}

#[target_feature(enable = "neon,dotprod")]
fn sse16x16(a: &[u8], b: &[u8]) -> i32 {
    sse16(a, b, 16)
}

#[target_feature(enable = "neon,dotprod")]
fn sse16x8(a: &[u8], b: &[u8]) -> i32 {
    sse16(a, b, 8)
}

#[target_feature(enable = "neon,dotprod")]
fn sse4x4(a: &[u8], b: &[u8]) -> i32 {
    let diff = vabdq_u8(load4x4(a), load4x4(b));
    vaddvq_u32(dot(vdupq_n_u32(0), diff, diff)) as i32
}

#[target_feature(enable = "neon,dotprod")]
fn mean16x4(reference: &[u8], dc: &mut [u32; 4]) {
    let reference = &reference[..3 * BPS + 16];
    let mut sums = vdupq_n_u32(0);
    for y in 0..4 {
        sums = dot(sums, load16(&reference[y * BPS..]), vdupq_n_u8(1));
    }
    // SAFETY: the array holds the 16 bytes written.
    unsafe { vst1q_u32(dc.as_mut_ptr(), sums) }
}

//------------------------------------------------------------------------------

/// The kernels. They need NEON and the dot product extension.
pub(super) const TABLE: EncDsp = EncDsp {
    sse16x16: kernel!(sse16x16(a: &[u8], b: &[u8]) -> i32),
    sse16x8: kernel!(sse16x8(a: &[u8], b: &[u8]) -> i32),
    sse4x4: kernel!(sse4x4(a: &[u8], b: &[u8]) -> i32),
    mean16x4: kernel!(mean16x4(r: &[u8], d: &mut [u32; 4])),
    ..neon::TABLE
};
