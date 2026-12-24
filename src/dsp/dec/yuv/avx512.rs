//! The upsampler and the sampler for x86 AVX-512 (F, BW, DQ and VL), 64 pixels
//! a step.
//!
//! The arithmetic is that of the SSE2 kernels. Interpolation does U in the low
//! half of a register and V in the high one, and conversion does the 64 pixels
//! of a register. Unpacking bytes to words and packing them back both work
//! within a 128-bit lane, so one undoes the other and no pixel moves until the
//! output is stored. The end of a row is the same step with masked loads and
//! stores, which do not touch the bytes that are masked off.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::avx2::rgb_places;
use super::portable::{self, Format};
use super::sse2::first_pixels;
use super::{ChromaRows, RowPair, YuvDsp};

/// Puts every kernel of this file into `dsp`.
pub(super) fn init(dsp: &mut YuvDsp) {
    dsp.upsample_rgb = upsample_rgb;
    dsp.upsample_rgba = upsample_rgba;
    dsp.upsample_bgra = upsample_bgra;
    dsp.sample_rgb = sample_rgb;
    dsp.sample_rgba = sample_rgba;
    dsp.sample_bgra = sample_bgra;
}

/// A mask of the first `n` bytes of a register, all of them from 64 on.
#[inline(always)]
fn first_bytes(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1 << n) - 1 }
}

/// Loads the first `n` bytes at `src`, or 64 if there are more. The others are
/// zero.
///
/// # Safety
///
/// `n.min(64)` bytes are readable at `src`.
#[inline]
#[target_feature(enable = "avx512bw")]
unsafe fn load_first(src: *const u8, n: usize) -> __m512i {
    // SAFETY: the mask keeps the load inside the bytes the caller guarantees.
    unsafe { _mm512_maskz_loadu_epi8(first_bytes(n), src.cast()) }
}

/// Stores the first `n` bytes of registers that follow each other.
///
/// # Safety
///
/// `n` bytes are writable at `dst`.
#[inline]
#[target_feature(enable = "avx512bw")]
unsafe fn store_first<const N: usize>(registers: [__m512i; N], dst: *mut u8, n: usize) {
    for (i, v) in registers.into_iter().enumerate() {
        let start = 64 * i;
        // SAFETY: a whole register is stored only where `n` reaches its end,
        // and the mask cuts the last one at `n`.
        unsafe {
            if start + 64 <= n {
                _mm512_storeu_si512(dst.add(start).cast(), v);
            } else if start < n {
                _mm512_mask_storeu_epi8(dst.add(start).cast(), first_bytes(n - start), v);
            }
        }
    }
}

//------------------------------------------------------------------------------
// Pixel layouts

/// Stores pixels in a layout.
trait Store: Format {
    /// Stores the first `count` of 64 pixels, given as a byte per channel in
    /// order.
    ///
    /// # Safety
    ///
    /// The CPU has AVX-512 F and BW, `count` is at most 64, and
    /// `count * STEP` bytes are writable at `dst`.
    unsafe fn store_64(r: __m512i, g: __m512i, b: __m512i, dst: *mut u8, count: usize);
}

impl Store for portable::Rgb {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn store_64(r: __m512i, g: __m512i, b: __m512i, dst: *mut u8, count: usize) {
        // SAFETY: the caller guarantees the bytes.
        unsafe { store_first(pack_rgb(r, g, b), dst, 3 * count) }
    }
}

impl Store for portable::Rgba {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn store_64(r: __m512i, g: __m512i, b: __m512i, dst: *mut u8, count: usize) {
        // SAFETY: the caller guarantees the bytes.
        unsafe { store_first(pack_4(r, g, b), dst, 4 * count) }
    }
}

impl Store for portable::Bgra {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn store_64(r: __m512i, g: __m512i, b: __m512i, dst: *mut u8, count: usize) {
        // SAFETY: the caller guarantees the bytes.
        unsafe { store_first(pack_4(b, g, r), dst, 4 * count) }
    }
}

/// Interleaves three channels in this order with an alpha of 255.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn pack_4(c0: __m512i, c1: __m512i, c2: __m512i) -> [__m512i; 4] {
    // Four pixels of each channel are a dword. An unpack takes its dwords from
    // the same place in each lane, and the four lanes of an output register are
    // to be four dwords that follow each other. So dword `4 * k + lane` goes to
    // place `k` of its lane.
    let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let c0 = _mm512_permutexvar_epi32(order, c0);
    let c1 = _mm512_permutexvar_epi32(order, c1);
    let c2 = _mm512_permutexvar_epi32(order, c2);
    let alpha = _mm512_set1_epi8(-1);
    let c01_lo = _mm512_unpacklo_epi8(c0, c1);
    let c01_hi = _mm512_unpackhi_epi8(c0, c1);
    let c23_lo = _mm512_unpacklo_epi8(c2, alpha);
    let c23_hi = _mm512_unpackhi_epi8(c2, alpha);
    [
        _mm512_unpacklo_epi16(c01_lo, c23_lo), // pixels  0 to 15
        _mm512_unpackhi_epi16(c01_lo, c23_lo), // pixels 16 to 31
        _mm512_unpacklo_epi16(c01_hi, c23_hi), // pixels 32 to 47
        _mm512_unpackhi_epi16(c01_hi, c23_hi), // pixels 48 to 63
    ]
}

/// Interleaves three channels.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn pack_rgb(r: __m512i, g: __m512i, b: __m512i) -> [__m512i; 3] {
    // As in `store_rgb` of `avx2.rs`: the places `p` of a lane with
    // `p % 3 == 1` and those with `p % 3 == 2`, for each of the four lanes.
    const EVERY_1: u64 = 0x2492_2492_2492_2492;
    const EVERY_2: u64 = 0x4924_4924_4924_4924;
    const PLACES: [[i8; 16]; 3] = [rgb_places(0), rgb_places(1), rgb_places(2)];
    // SAFETY: each array is the sixteen bytes loaded.
    let [r_places, g_places, b_places] = PLACES
        .each_ref()
        .map(|p| _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(p.as_ptr().cast()) }));
    let r = _mm512_shuffle_epi8(r, r_places);
    let g = _mm512_shuffle_epi8(g, g_places);
    let b = _mm512_shuffle_epi8(b, b_places);

    let merge = |c0: __m512i, c1: __m512i, c2: __m512i| {
        _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(c0, EVERY_1, c1), EVERY_2, c2)
    };
    // Lane `l` of register `n` has bytes `16 * (3 * l + n)` onwards.
    let n0 = merge(r, g, b); // lanes 0 3 6  9 of the twelve to store
    let n1 = merge(g, b, r); // lanes 1 4 7 10
    let n2 = merge(b, r, g); // lanes 2 5 8 11

    // Two qwords make a lane. Those from 8 on are of the second register.
    let two = |x: __m512i, order: __m512i, y: __m512i| _mm512_permutex2var_epi64(x, order, y);
    // Each output register takes lanes of all three: two registers give three of
    // them, and the masked permutation fills the lane that is left.
    let lanes_0123 = _mm512_mask_permutexvar_epi64(
        two(n0, _mm512_setr_epi64(0, 1, 8, 9, 0, 1, 2, 3), n1), // 0 1 . 3
        0b0011_0000,
        _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 0, 0),
        n2, // 2
    );
    let lanes_4567 = _mm512_mask_permutexvar_epi64(
        two(n1, _mm512_setr_epi64(2, 3, 0, 0, 12, 13, 4, 5), n0), // 4 . 6 7
        0b0000_1100,
        _mm512_setr_epi64(0, 0, 2, 3, 0, 0, 0, 0),
        n2, // 5
    );
    let lanes_89ab = _mm512_mask_permutexvar_epi64(
        two(n2, _mm512_setr_epi64(4, 5, 14, 15, 0, 0, 6, 7), n0), // 8 9 . 11
        0b0011_0000,
        _mm512_setr_epi64(0, 0, 0, 0, 6, 7, 0, 0),
        n1, // 10
    );
    [lanes_0123, lanes_4567, lanes_89ab]
}

//------------------------------------------------------------------------------
// Colour conversion

/// Converts 32 pixels, given in the upper half of 16-bit words. See
/// `convert_yuv444_to_rgb` in `sse2.rs` for the formulas and the ranges.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn convert_32(y: __m512i, u: __m512i, v: __m512i) -> [__m512i; 3] {
    // 33050 doesn't fit in a signed short, and all products are unsigned.
    let mul = |x: __m512i, k: u16| _mm512_mulhi_epu16(x, _mm512_set1_epi16(k as i16));
    let y = mul(y, 19077);

    let r = _mm512_sub_epi16(y, _mm512_set1_epi16(14234));
    let r = _mm512_add_epi16(r, mul(v, 26149));

    let g = _mm512_add_epi16(y, _mm512_set1_epi16(8708));
    let g = _mm512_sub_epi16(g, _mm512_add_epi16(mul(u, 6419), mul(v, 13320)));

    // The sum can pass 32767, so this one saturates as unsigned, and shifts in
    // zeros.
    let b = _mm512_adds_epu16(mul(u, 33050), y);
    let b = _mm512_subs_epu16(b, _mm512_set1_epi16(17685));
    [
        _mm512_srai_epi16::<6>(r),
        _mm512_srai_epi16::<6>(g),
        _mm512_srli_epi16::<6>(b),
    ]
}

/// Converts 64 pixels with as many samples of U and V, and stores the first
/// `count`.
///
/// # Safety
///
/// `count` is at most 64, and as many pixels are writable at `dst`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn convert_64<F: Store>(y: __m512i, u: __m512i, v: __m512i, dst: *mut u8, count: usize) {
    let zero = _mm512_setzero_si512();
    // Unpacked after a zero, a byte is the upper half of its word.
    let [r_lo, g_lo, b_lo] = convert_32(
        _mm512_unpacklo_epi8(zero, y),
        _mm512_unpacklo_epi8(zero, u),
        _mm512_unpacklo_epi8(zero, v),
    );
    let [r_hi, g_hi, b_hi] = convert_32(
        _mm512_unpackhi_epi8(zero, y),
        _mm512_unpackhi_epi8(zero, u),
        _mm512_unpackhi_epi8(zero, v),
    );
    let r = _mm512_packus_epi16(r_lo, r_hi);
    let g = _mm512_packus_epi16(g_lo, g_hi);
    let b = _mm512_packus_epi16(b_lo, b_hi);
    // SAFETY: the caller guarantees the pixels, and this function has the
    // instructions.
    unsafe { F::store_64(r, g, b, dst, count) }
}

//------------------------------------------------------------------------------
// Fancy upsampler

/// `(k + in + 1) / 2 - ((ij & (s^t)) | (k^in)) & 1`, which `sse2.rs` derives.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn get_m(k: __m512i, st: __m512i, ij: __m512i, input: __m512i) -> __m512i {
    let average = _mm512_avg_epu8(k, input);
    let odd = _mm512_or_si512(_mm512_and_si512(ij, st), _mm512_xor_si512(k, input));
    _mm512_sub_epi8(average, _mm512_and_si512(odd, _mm512_set1_epi8(1)))
}

/// Loads samples `at` to `at + 31` of the U and V rows, U in the low half. Past
/// the end of a row, its last sample is repeated.
///
/// # Safety
///
/// Both rows have `half` samples, `half` is at least 1, and `at <= half`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_chroma(u: &[u8], v: &[u8], at: usize, half: usize) -> __m512i {
    let mask = first_bytes(half - at) as u32;
    let load = |row: &[u8]| {
        // SAFETY: the last sample is in the row, and the mask keeps the load
        // inside samples `at` to `half - 1`.
        unsafe {
            let last = _mm256_set1_epi8(*row.as_ptr().add(half - 1) as i8);
            _mm256_mask_loadu_epi8(last, mask, row.as_ptr().add(at).cast())
        }
    };
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load(u)), load(v))
}

/// 64 samples of U and 64 of V.
type Chroma = (__m512i, __m512i);

/// Makes 64 samples of U and V for the row near the top chroma, and 64 for the
/// one near the current, from samples `at` to `at + 32`.
///
/// # Safety
///
/// All four rows have `half` samples, and `at < half`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn upsample_64(uv: ChromaRows<'_>, at: usize, half: usize) -> (Chroma, Chroma) {
    // SAFETY: the caller guarantees the rows, and `at + 1 <= half`.
    let (a, b, c, d) = unsafe {
        (
            load_chroma(uv.top_u, uv.top_v, at, half),
            load_chroma(uv.top_u, uv.top_v, at + 1, half),
            load_chroma(uv.cur_u, uv.cur_v, at, half),
            load_chroma(uv.cur_u, uv.cur_v, at + 1, half),
        )
    };

    let s = _mm512_avg_epu8(a, d);
    let t = _mm512_avg_epu8(b, c);
    let st = _mm512_xor_si512(s, t);
    let ad = _mm512_xor_si512(a, d);
    let bc = _mm512_xor_si512(b, c);

    // k = (a + b + c + d) / 4
    let odd = _mm512_or_si512(_mm512_or_si512(ad, bc), st);
    let k = _mm512_sub_epi8(
        _mm512_avg_epu8(s, t),
        _mm512_and_si512(odd, _mm512_set1_epi8(1)),
    );
    let diag1 = get_m(k, st, bc, t); // (a + 3b + 3c + d) / 8
    let diag2 = get_m(k, st, ad, s); // (3a + b + c + 3d) / 8

    // Averages and interleaves the two alternating pixels of a row. The first
    // two lanes hold U, the others V. Interleaved, `first` has the pixels
    // 0 to 15 and 32 to 47 of U, then of V, and `second` 16 to 31 and 48 to 63.
    // Two qwords make a lane, and those from 8 on are of the second register.
    let u_order = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    let v_order = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    let pack = |even: __m512i, odd: __m512i| {
        let first = _mm512_unpacklo_epi8(even, odd);
        let second = _mm512_unpackhi_epi8(even, odd);
        (
            _mm512_permutex2var_epi64(first, u_order, second),
            _mm512_permutex2var_epi64(first, v_order, second),
        )
    };
    (
        pack(_mm512_avg_epu8(a, diag1), _mm512_avg_epu8(b, diag2)),
        pack(_mm512_avg_epu8(c, diag2), _mm512_avg_epu8(d, diag1)),
    )
}

/// # Safety
///
/// As [`super::UpsampleFn`].
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn upsample_line_pair<F: Store>(
    mut top: RowPair<'_>,
    mut bottom: Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
    len: usize,
) {
    first_pixels::<F>(&mut top, &mut bottom, uv);

    let half = len.div_ceil(2);
    let (mut pos, mut uv_pos) = (1, 0);
    while pos < len {
        let count = (len - pos).min(64);
        // SAFETY: `pos` is `2 * uv_pos + 1` and less than `len`, so `uv_pos` is
        // less than `half`, the length of the chroma rows. The luma and output
        // rows hold pixels `pos` to `pos + count - 1`.
        unsafe {
            let ((top_u, top_v), (cur_u, cur_v)) = upsample_64(uv, uv_pos, half);
            convert_64::<F>(
                load_first(top.y.as_ptr().add(pos), count),
                top_u,
                top_v,
                top.dst.as_mut_ptr().add(pos * F::STEP),
                count,
            );
            if let Some(bottom) = &mut bottom {
                convert_64::<F>(
                    load_first(bottom.y.as_ptr().add(pos), count),
                    cur_u,
                    cur_v,
                    bottom.dst.as_mut_ptr().add(pos * F::STEP),
                    count,
                );
            }
        }
        pos += 64;
        uv_pos += 32;
    }
}

//------------------------------------------------------------------------------
// Point sampler

/// Repeats each of 32 samples.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn repeat_32(samples: __m256i) -> __m512i {
    let words = _mm512_cvtepu8_epi16(samples);
    _mm512_or_si512(words, _mm512_slli_epi16::<8>(words))
}

/// # Safety
///
/// As [`super::SampleFn`].
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn sample_row<F: Store>(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], len: usize) {
    let (mut pos, mut uv_pos) = (0, 0);
    while pos < len {
        let count = (len - pos).min(64);
        let uv_mask = first_bytes(count.div_ceil(2)) as u32;
        // SAFETY: `pos` is `2 * uv_pos`, the luma and output rows hold pixels
        // `pos` to `pos + count - 1`, and the chroma rows the
        // `count.div_ceil(2)` samples from `uv_pos` that the mask lets in.
        unsafe {
            convert_64::<F>(
                load_first(y.as_ptr().add(pos), count),
                repeat_32(_mm256_maskz_loadu_epi8(
                    uv_mask,
                    u.as_ptr().add(uv_pos).cast(),
                )),
                repeat_32(_mm256_maskz_loadu_epi8(
                    uv_mask,
                    v.as_ptr().add(uv_pos).cast(),
                )),
                dst.as_mut_ptr().add(pos * F::STEP),
                count,
            );
        }
        pos += 64;
        uv_pos += 32;
    }
}

macro_rules! kernels {
    ($($upsample:ident, $sample:ident: $format:ty;)*) => {$(
        #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
        unsafe fn $upsample(
            top: RowPair<'_>,
            bottom: Option<RowPair<'_>>,
            uv: ChromaRows<'_>,
            len: usize,
        ) {
            // SAFETY: the promise of `UpsampleFn`.
            unsafe { upsample_line_pair::<$format>(top, bottom, uv, len) }
        }

        #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
        unsafe fn $sample(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], len: usize) {
            // SAFETY: the promise of `SampleFn`.
            unsafe { sample_row::<$format>(y, u, v, dst, len) }
        }
    )*};
}

kernels! {
    upsample_rgb, sample_rgb: portable::Rgb;
    upsample_rgba, sample_rgba: portable::Rgba;
    upsample_bgra, sample_bgra: portable::Bgra;
}
