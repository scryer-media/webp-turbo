//! The kernels for whole macroblocks for x86 SSE4.1, and the same compiled for
//! AVX2, where they get the three-operand instructions.

use crate::dsp::sse::*;

use super::super::BPS;
use super::modes::{AVG2, AVG3, DC, EDGE, Modes, PICKS, TRUE_MOTION};
use super::{Kernels, Residual};

/// The kernels at the end of this file, compiled for an instruction set.
macro_rules! compile_for {
    ($feature:literal) => {{
        #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = $feature))]
        unsafe fn luma4(
            modes: &[u8; 16],
            coeffs: &[i16; 256],
            residual: Residual,
            buf: &mut [u8],
            off: usize,
        ) {
            // SAFETY: the contract is the same, and both sets have SSE4.1.
            unsafe { self::luma4(modes, coeffs, residual, buf, off) }
        }

        #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = $feature))]
        unsafe fn add_luma(coeffs: &[i16; 256], residual: Residual, buf: &mut [u8], off: usize) {
            // SAFETY: as in `luma4`.
            unsafe { self::add_luma(coeffs, residual, buf, off) }
        }

        #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = $feature))]
        unsafe fn add_chroma(
            coeffs: &[[i16; 64]; 2],
            residual: Residual,
            buf: &mut [u8],
            off: usize,
        ) {
            // SAFETY: as in `luma4`.
            unsafe { self::add_chroma(coeffs, residual, buf, off) }
        }

        Kernels {
            luma4,
            add_luma,
            add_chroma,
        }
    }};
}

pub(in super::super) const KERNELS: Kernels = compile_for!("sse4.1");
#[cfg(not(target_arch = "wasm32"))]
pub(in super::super) const KERNELS_AVX2: Kernels = compile_for!("avx2");

/// What a byte shuffle makes zero.
const NONE: u8 = 0x80;

/// `picks`, less `first`, where they are in the register of which `first` is the
/// first byte. The others are [`NONE`].
const fn within(picks: [u8; 16], first: u8) -> [u8; 16] {
    let mut result = [NONE; 16];
    let mut i = 0;
    while i < 16 {
        if picks[i] >= first && picks[i] < first + 16 {
            result[i] = picks[i] - first;
        }
        i += 1;
    }
    result
}

/// Where the pixels of a mode come from: a shuffle for each register.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct Picks {
    avg3: [u8; 16],
    avg2: [u8; 16],
    dc: [u8; 16],
    true_motion: [u8; 16],
}

static PICK: Modes<Picks> = {
    let empty = [NONE; 16];
    let mut modes = [Picks {
        avg3: empty,
        avg2: empty,
        dc: empty,
        true_motion: empty,
    }; 16];
    let mut mode = 0;
    while mode < 16 {
        modes[mode] = Picks {
            avg3: within(PICKS[mode], AVG3),
            avg2: within(PICKS[mode], AVG2),
            dc: within(PICKS[mode], DC),
            true_motion: within(PICKS[mode], TRUE_MOTION),
        };
        mode += 1;
    }
    Modes(modes)
};

#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn load(bytes: &[u8; 16]) -> __m128i {
    // SAFETY: sixteen bytes are loaded from an array of sixteen.
    unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

/// What to add to the pixels of a block and what to subtract from them, both
/// clipped to a byte. For each pixel one of them is zero, so that two saturating
/// operations clip as one in more bits would.
#[derive(Clone, Copy)]
struct Delta {
    more: __m128i,
    less: __m128i,
}

impl Delta {
    /// From the first eight pixels and the last eight.
    #[inline]
    #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
    fn new(first: __m128i, last: __m128i) -> Delta {
        let zero = _mm_setzero_si128();
        Delta {
            more: _mm_packus_epi16(first, last),
            less: _mm_packus_epi16(_mm_sub_epi16(zero, first), _mm_sub_epi16(zero, last)),
        }
    }

    #[inline]
    #[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
    fn add_to(self, pixels: __m128i) -> __m128i {
        _mm_subs_epu8(_mm_adds_epu8(pixels, self.more), self.less)
    }
}

/// One pass of the transform on two blocks side by side, without the transpose.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn transform_pass(rows: [__m128i; 4]) -> [__m128i; 4] {
    // The products are high halves. 20091 / 65536 stands for that and one more,
    // and 35468, which is negative as a signed number, for one less.
    let k1 = _mm_set1_epi16(20091);
    let k2 = _mm_set1_epi16(-30068);
    let [in0, in1, in2, in3] = rows;
    let a = _mm_add_epi16(in0, in2);
    let b = _mm_sub_epi16(in0, in2);
    let c = _mm_sub_epi16(
        _mm_add_epi16(_mm_mulhi_epi16(in1, k2), in1),
        _mm_add_epi16(_mm_mulhi_epi16(in3, k1), in3),
    );
    let d = _mm_add_epi16(
        _mm_add_epi16(_mm_mulhi_epi16(in1, k1), in1),
        _mm_add_epi16(_mm_mulhi_epi16(in3, k2), in3),
    );
    [
        _mm_add_epi16(a, d),
        _mm_add_epi16(b, c),
        _mm_sub_epi16(b, c),
        _mm_sub_epi16(a, d),
    ]
}

/// Transposes two 4x4 blocks, side by side. Gives rows 0 and 1 of the first, its
/// rows 2 and 3, and the same of the second.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn transpose(rows: [__m128i; 4]) -> [__m128i; 4] {
    let [r0, r1, r2, r3] = rows;
    let a01 = _mm_unpacklo_epi16(r0, r1);
    let a23 = _mm_unpacklo_epi16(r2, r3);
    let b01 = _mm_unpackhi_epi16(r0, r1);
    let b23 = _mm_unpackhi_epi16(r2, r3);
    [
        _mm_unpacklo_epi32(a01, a23),
        _mm_unpackhi_epi32(a01, a23),
        _mm_unpacklo_epi32(b01, b23),
        _mm_unpackhi_epi32(b01, b23),
    ]
}

/// Two blocks side by side, from what [`transpose`] gives or coefficients.
#[inline]
#[cfg_attr(not(target_arch = "wasm32"), target_feature(enable = "sse4.1"))]
fn side_by_side(blocks: [__m128i; 4]) -> [__m128i; 4] {
    let [a01, a23, b01, b23] = blocks;
    [
        _mm_unpacklo_epi64(a01, b01),
        _mm_unpackhi_epi64(a01, b01),
        _mm_unpacklo_epi64(a23, b23),
        _mm_unpackhi_epi64(a23, b23),
    ]
}

/// The inverse transforms of two blocks.
#[inline(always)]
unsafe fn transform(coeffs: &[i16; 32]) -> [Delta; 2] {
    // SAFETY: the caller has SSE4.1, and the four loads cover the 32 coefficients.
    unsafe {
        let p = coeffs.as_ptr();
        let blocks = [
            _mm_loadu_si128(p.cast()),
            _mm_loadu_si128(p.add(8).cast()),
            _mm_loadu_si128(p.add(16).cast()),
            _mm_loadu_si128(p.add(24).cast()),
        ];
        let columns = side_by_side(transpose(transform_pass(side_by_side(blocks))));
        let [c0, c1, c2, c3] = columns;
        // Every output has the first column once, so this rounds all of them.
        let c0 = _mm_add_epi16(c0, _mm_set1_epi16(4));
        let [a01, a23, b01, b23] = transpose(transform_pass([c0, c1, c2, c3]));
        [
            Delta::new(_mm_srai_epi16::<3>(a01), _mm_srai_epi16::<3>(a23)),
            Delta::new(_mm_srai_epi16::<3>(b01), _mm_srai_epi16::<3>(b23)),
        ]
    }
}

/// The inverse transforms of `BLOCKS` blocks, an even number of them.
#[inline(always)]
unsafe fn deltas<const BLOCKS: usize>(coeffs: &[i16], residual: Residual) -> [Delta; BLOCKS] {
    // SAFETY: the caller has SSE4.1.
    unsafe {
        let zero = _mm_setzero_si128();
        let mut deltas = [Delta {
            more: zero,
            less: zero,
        }; BLOCKS];
        match residual {
            Residual::Zero => {}
            Residual::Dc => {
                for (delta, block) in deltas.iter_mut().zip(coeffs.as_chunks::<16>().0) {
                    let dc = _mm_set1_epi16((block[0] + 4) >> 3);
                    *delta = Delta::new(dc, dc);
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
}

/// The four rows of four blocks next to each other.
#[inline(always)]
unsafe fn rows(blocks: [__m128i; 4]) -> [__m128i; 4] {
    // SAFETY: the caller has SSE4.1.
    unsafe {
        let [a, b, c, d] = blocks;
        let ab01 = _mm_unpacklo_epi32(a, b);
        let ab23 = _mm_unpackhi_epi32(a, b);
        let cd01 = _mm_unpacklo_epi32(c, d);
        let cd23 = _mm_unpackhi_epi32(c, d);
        [
            _mm_unpacklo_epi64(ab01, cd01),
            _mm_unpackhi_epi64(ab01, cd01),
            _mm_unpacklo_epi64(ab23, cd23),
            _mm_unpackhi_epi64(ab23, cd23),
        ]
    }
}

/// Predicts a block by a mode, from the blocks around it in the order of
/// [`EDGE`].
#[inline(always)]
unsafe fn predict(mode: u8, around: [__m128i; 4]) -> __m128i {
    // SAFETY: the caller has SSE4.1.
    unsafe {
        const FROM_LEFT: [u8; 16] = within(EDGE, 0);
        // The last four bytes of the other three are put in one register, those of
        // the corner twice.
        const FROM_ABOVE: [u8; 16] = {
            let mut picks = [NONE; 16];
            let mut i = 0;
            while i < 16 {
                if EDGE[i] >= 16 {
                    picks[i] = EDGE[i] % 16 - 12 + EDGE[i] / 16 * 4;
                }
                i += 1;
            }
            picks
        };
        const TOP: [u8; 16] = [5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8];
        const LEFT: [u8; 16] = [3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0];
        const BESIDE: [u8; 16] = [
            0, 1, 2, 3, 5, 6, 7, 8, NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE,
        ];
        let [left, corner, above, right] = around;
        let above = _mm_unpackhi_epi32(above, right);
        let above = _mm_unpackhi_epi64(_mm_shuffle_epi32::<0xff>(corner), above);
        let edge = _mm_or_si128(
            _mm_shuffle_epi8(above, load(&FROM_ABOVE)),
            _mm_shuffle_epi8(left, load(&FROM_LEFT)),
        );
        let before = _mm_alignr_epi8::<15>(edge, edge);
        let after = _mm_alignr_epi8::<1>(edge, edge);
        let avg2 = _mm_avg_epu8(edge, after);
        // The average rounds up. Rounded down, it makes the other average
        // (a + 2 * b + c + 2) >> 2.
        let odd = _mm_and_si128(_mm_xor_si128(before, after), _mm_set1_epi8(1));
        let avg3 = _mm_avg_epu8(_mm_sub_epi8(_mm_avg_epu8(before, after), odd), edge);

        let zero = _mm_setzero_si128();
        let sum = _mm_sad_epu8(_mm_shuffle_epi8(edge, load(&BESIDE)), zero);
        let dc = _mm_srli_epi16::<3>(_mm_add_epi16(sum, _mm_set1_epi16(4)));

        // top + left - corner. Either `more` or `less` is zero, so clipping after
        // each step is clipping the sum.
        let top = _mm_shuffle_epi8(edge, load(&TOP));
        let left = _mm_shuffle_epi8(edge, load(&LEFT));
        let corner = _mm_shuffle_epi8(edge, _mm_set1_epi8(4));
        let more = _mm_subs_epu8(left, corner);
        let less = _mm_subs_epu8(corner, left);
        let true_motion = _mm_subs_epu8(_mm_adds_epu8(top, more), less);

        let picks = &PICK.0[usize::from(mode & 15)];
        _mm_or_si128(
            _mm_or_si128(
                _mm_shuffle_epi8(avg3, load(&picks.avg3)),
                _mm_shuffle_epi8(avg2, load(&picks.avg2)),
            ),
            _mm_or_si128(
                // Only the first byte is picked.
                _mm_shuffle_epi8(dc, load(&picks.dc)),
                _mm_shuffle_epi8(true_motion, load(&picks.true_motion)),
            ),
        )
    }
}

// These, like the larger functions above, have no instruction set of their own, and
// get that of the kernel in `compile_for` they are part of. With one, the compiler would be free to compile
// them once and make the AVX2 kernel a jump to that.

#[inline(always)]
unsafe fn luma4(
    modes: &[u8; 16],
    coeffs: &[i16; 256],
    residual: Residual,
    buf: &mut [u8],
    off: usize,
) {
    // SAFETY: the CPU has SSE4.1. `Luma4Fn` promises the bytes from a row and a
    // byte before `off` to the end of the macroblock. Everything loaded is in
    // between: a byte and five times four bytes in the row above, and four before
    // each of the rows. What is stored are the sixteen rows of sixteen bytes.
    unsafe {
        let deltas = deltas::<16>(coeffs, residual);
        let dst = buf.as_mut_ptr().add(off);
        // The row above is taken for the last row of blocks. A block waits for
        // those around it only, so the end of one row of blocks and the start of
        // the next can be worked on together.
        let top = dst.sub(BPS);
        let mut corner = _mm_set1_epi8(top.sub(1).read() as i8);
        let line = _mm_loadu_si128(top.cast());
        let mut above = [
            _mm_shuffle_epi32::<0x00>(line),
            _mm_shuffle_epi32::<0x55>(line),
            _mm_shuffle_epi32::<0xaa>(line),
            line,
        ];
        // These are above and to the right for all four rows of blocks.
        let right = _mm_set1_epi32(top.add(16).cast::<i32>().read_unaligned());
        let fours = modes.as_chunks::<4>().0.iter();
        for (y, (modes, deltas)) in fours.zip(deltas.as_chunks::<4>().0).enumerate() {
            let dst = dst.add(4 * y * BPS);
            let left = _mm_set_epi32(
                dst.add(3 * BPS).sub(4).cast::<i32>().read_unaligned(),
                dst.add(2 * BPS).sub(4).cast::<i32>().read_unaligned(),
                dst.add(BPS).sub(4).cast::<i32>().read_unaligned(),
                dst.sub(4).cast::<i32>().read_unaligned(),
            );

            let [a0, a1, a2, a3] = above;
            let b0 = deltas[0].add_to(predict(modes[0], [left, corner, a0, a1]));
            let b1 = deltas[1].add_to(predict(modes[1], [b0, a0, a1, a2]));
            let b2 = deltas[2].add_to(predict(modes[2], [b1, a1, a2, a3]));
            let b3 = deltas[3].add_to(predict(modes[3], [b2, a2, a3, right]));
            above = [b0, b1, b2, b3];
            corner = left;

            let [r0, r1, r2, r3] = rows(above);
            _mm_storeu_si128(dst.cast(), r0);
            _mm_storeu_si128(dst.add(BPS).cast(), r1);
            _mm_storeu_si128(dst.add(2 * BPS).cast(), r2);
            _mm_storeu_si128(dst.add(3 * BPS).cast(), r3);
        }
    }
}

#[inline(always)]
unsafe fn add_luma(coeffs: &[i16; 256], residual: Residual, buf: &mut [u8], off: usize) {
    // SAFETY: the CPU has SSE4.1, and `AddLumaFn` promises sixteen bytes in each
    // of the sixteen rows from `off`.
    unsafe {
        let deltas = deltas::<16>(coeffs, residual);
        for (y, [a, b, c, d]) in deltas.as_chunks::<4>().0.iter().enumerate() {
            let more = rows([a.more, b.more, c.more, d.more]);
            let less = rows([a.less, b.less, c.less, d.less]);
            for (i, (more, less)) in more.into_iter().zip(less).enumerate() {
                let dst = buf.as_mut_ptr().add(off + (4 * y + i) * BPS);
                let pixels = _mm_loadu_si128(dst.cast());
                _mm_storeu_si128(dst.cast(), Delta { more, less }.add_to(pixels));
            }
        }
    }
}

#[inline(always)]
unsafe fn add_chroma(coeffs: &[[i16; 64]; 2], residual: Residual, buf: &mut [u8], off: usize) {
    // SAFETY: the CPU has SSE4.1, and `AddChromaFn` promises eight bytes at `off`
    // and sixteen after it, in each of eight rows.
    unsafe {
        let deltas = deltas::<8>(coeffs.as_flattened(), residual);
        let (d, _) = deltas.as_chunks::<2>();
        // A row of blocks of both planes at a time.
        for (y, [[a, b], [c, d]]) in [[d[0], d[2]], [d[1], d[3]]].into_iter().enumerate() {
            let more = rows([a.more, b.more, c.more, d.more]);
            let less = rows([a.less, b.less, c.less, d.less]);
            for (i, (more, less)) in more.into_iter().zip(less).enumerate() {
                let u = buf.as_mut_ptr().add(off + (4 * y + i) * BPS);
                let v = u.add(16);
                let pixels =
                    _mm_unpacklo_epi64(_mm_loadl_epi64(u.cast()), _mm_loadl_epi64(v.cast()));
                let pixels = Delta { more, less }.add_to(pixels);
                _mm_storel_epi64(u.cast(), pixels);
                _mm_storel_epi64(v.cast(), _mm_unpackhi_epi64(pixels, pixels));
            }
        }
    }
}
