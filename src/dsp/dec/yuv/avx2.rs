//! The upsampler and the sampler for x86 AVX2, 32 pixels a step.
//!
//! The arithmetic is that of the SSE2 kernels. Interpolation does U in the low
//! lane and V in the high one, and conversion does the 32 pixels of a register.
//! Unpacking bytes to words and packing them back both work within a lane, so
//! one undoes the other and no pixel moves until the output is stored.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::portable::{self, Format};
use super::sse2::{first_pixels, last_block};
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

//------------------------------------------------------------------------------
// Pixel layouts

/// Stores 32 pixels in a layout.
trait Store: Format {
    /// Stores 32 pixels, given as a byte per channel in order.
    ///
    /// # Safety
    ///
    /// The CPU has AVX2, and `32 * STEP` bytes are writable at `dst`.
    unsafe fn store_32(r: __m256i, g: __m256i, b: __m256i, dst: *mut u8);
}

impl Store for portable::Rgb {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_32(r: __m256i, g: __m256i, b: __m256i, dst: *mut u8) {
        // SAFETY: the caller guarantees the 96 bytes.
        unsafe { store_rgb(r, g, b, dst) }
    }
}

impl Store for portable::Rgba {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_32(r: __m256i, g: __m256i, b: __m256i, dst: *mut u8) {
        // SAFETY: the caller guarantees the 128 bytes.
        unsafe { store_4(r, g, b, dst) }
    }
}

impl Store for portable::Bgra {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_32(r: __m256i, g: __m256i, b: __m256i, dst: *mut u8) {
        // SAFETY: the caller guarantees the 128 bytes.
        unsafe { store_4(b, g, r, dst) }
    }
}

/// Stores 32 pixels of three channels in this order, followed by an alpha of
/// 255.
///
/// # Safety
///
/// 128 bytes are writable at `dst`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_4(c0: __m256i, c1: __m256i, c2: __m256i, dst: *mut u8) {
    // Four pixels of each channel are a dword. An unpack takes its dwords from
    // the same place in both lanes, so what goes to the low lane is put in the
    // even dwords and what goes to the high lane in the odd ones:
    // 0 2 4 6 | 1 3 5 7.
    let order = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    let c0 = _mm256_permutevar8x32_epi32(c0, order);
    let c1 = _mm256_permutevar8x32_epi32(c1, order);
    let c2 = _mm256_permutevar8x32_epi32(c2, order);
    let alpha = _mm256_set1_epi8(-1);
    let c01_lo = _mm256_unpacklo_epi8(c0, c1); // dwords 0 2 | 1 3
    let c01_hi = _mm256_unpackhi_epi8(c0, c1); // dwords 4 6 | 5 7
    let c23_lo = _mm256_unpacklo_epi8(c2, alpha);
    let c23_hi = _mm256_unpackhi_epi8(c2, alpha);
    let pixels = [
        _mm256_unpacklo_epi16(c01_lo, c23_lo), // dwords 0 | 1
        _mm256_unpackhi_epi16(c01_lo, c23_lo), // dwords 2 | 3
        _mm256_unpacklo_epi16(c01_hi, c23_hi), // dwords 4 | 5
        _mm256_unpackhi_epi16(c01_hi, c23_hi), // dwords 6 | 7
    ];
    for (n, v) in pixels.into_iter().enumerate() {
        // SAFETY: the caller guarantees four times 32 bytes.
        unsafe { _mm256_storeu_si256(dst.add(32 * n).cast(), v) }
    }
}

/// Where each byte of a channel goes in packed RGB: the shuffle that puts
/// sample `i` of channel `c` at `(3 * i + c) % 16`.
///
/// Sixteen pixels are three registers, and the byte wanted at place `p` of
/// register `n` is number `k = 16 * n + p`: sample `k / 3` of channel `k % 3`.
/// As 3 has an inverse modulo 16, the places of a channel's sixteen samples are
/// all different, and one shuffle serves the three registers.
pub(super) const fn rgb_places(c: usize) -> [i8; 16] {
    let mut shuffle = [0; 16];
    let mut i = 0;
    while i < 16 {
        shuffle[(3 * i + c) % 16] = i as i8;
        i += 1;
    }
    shuffle
}

/// The shuffle that puts the samples of channel `c` at their places in register
/// `n` of the three, and zeros at the others.
const fn rgb_places_in(n: usize, c: usize) -> [i8; 16] {
    let mut shuffle = rgb_places(c);
    let mut p = 0;
    while p < 16 {
        if (16 * n + p) % 3 != c {
            shuffle[p] = -1;
        }
        p += 1;
    }
    shuffle
}

/// Stores 32 packed RGB pixels.
///
/// Nine shuffles that leave zeros are cheaper than three shuffles and six
/// blends: `vpblendvb` is several operations on the CPUs that have it.
///
/// # Safety
///
/// 96 bytes are writable at `dst`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_rgb(r: __m256i, g: __m256i, b: __m256i, dst: *mut u8) {
    const fn places(n: usize) -> [[i8; 16]; 3] {
        [
            rgb_places_in(n, 0),
            rgb_places_in(n, 1),
            rgb_places_in(n, 2),
        ]
    }
    const PLACES: [[[i8; 16]; 3]; 3] = [places(0), places(1), places(2)];
    let shuffle = |v: __m256i, places: &[i8; 16]| {
        // SAFETY: the array is the sixteen bytes loaded.
        let places = unsafe { _mm_loadu_si128(places.as_ptr().cast()) };
        _mm256_shuffle_epi8(v, _mm256_broadcastsi128_si256(places))
    };
    let merge = |[r_places, g_places, b_places]: &[[i8; 16]; 3]| {
        let rg = _mm256_or_si256(shuffle(r, r_places), shuffle(g, g_places));
        _mm256_or_si256(rg, shuffle(b, b_places))
    };
    // The low lanes have pixels 0 to 15, bytes 0 to 47 of the output; the high
    // ones pixels 16 to 31, bytes 48 to 95.
    let n0 = merge(&PLACES[0]); // bytes  0 to 15 | 48 to 63
    let n1 = merge(&PLACES[1]); // bytes 16 to 31 | 64 to 79
    let n2 = merge(&PLACES[2]); // bytes 32 to 47 | 80 to 95
    // SAFETY: the caller guarantees three times 32 bytes.
    unsafe {
        _mm256_storeu_si256(dst.cast(), _mm256_permute2x128_si256::<0x20>(n0, n1));
        // The low lane of the first and the high lane of the second.
        _mm256_storeu_si256(
            dst.add(32).cast(),
            _mm256_permute2x128_si256::<0x30>(n2, n0),
        );
        _mm256_storeu_si256(
            dst.add(64).cast(),
            _mm256_permute2x128_si256::<0x31>(n1, n2),
        );
    }
}

//------------------------------------------------------------------------------
// Colour conversion

/// Converts sixteen pixels, given in the upper half of 16-bit words. See
/// `convert_yuv444_to_rgb` in `sse2.rs` for the formulas and the ranges.
#[inline]
#[target_feature(enable = "avx2")]
fn convert_16(y: __m256i, u: __m256i, v: __m256i) -> [__m256i; 3] {
    // 33050 doesn't fit in a signed short, and all products are unsigned.
    let mul = |x: __m256i, k: u16| _mm256_mulhi_epu16(x, _mm256_set1_epi16(k as i16));
    let y = mul(y, 19077);

    let r = _mm256_sub_epi16(y, _mm256_set1_epi16(14234));
    let r = _mm256_add_epi16(r, mul(v, 26149));

    let g = _mm256_add_epi16(y, _mm256_set1_epi16(8708));
    let g = _mm256_sub_epi16(g, _mm256_add_epi16(mul(u, 6419), mul(v, 13320)));

    // The sum can pass 32767, so this one saturates as unsigned, and shifts in
    // zeros.
    let b = _mm256_adds_epu16(mul(u, 33050), y);
    let b = _mm256_subs_epu16(b, _mm256_set1_epi16(17685));
    [
        _mm256_srai_epi16::<6>(r),
        _mm256_srai_epi16::<6>(g),
        _mm256_srli_epi16::<6>(b),
    ]
}

/// Converts and stores 32 pixels with as many samples of U and V.
///
/// # Safety
///
/// 32 pixels are writable at `dst`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn convert_32<F: Store>(y: __m256i, u: __m256i, v: __m256i, dst: *mut u8) {
    let zero = _mm256_setzero_si256();
    // Unpacked after a zero, a byte is the upper half of its word.
    let [r_lo, g_lo, b_lo] = convert_16(
        _mm256_unpacklo_epi8(zero, y),
        _mm256_unpacklo_epi8(zero, u),
        _mm256_unpacklo_epi8(zero, v),
    );
    let [r_hi, g_hi, b_hi] = convert_16(
        _mm256_unpackhi_epi8(zero, y),
        _mm256_unpackhi_epi8(zero, u),
        _mm256_unpackhi_epi8(zero, v),
    );
    let r = _mm256_packus_epi16(r_lo, r_hi);
    let g = _mm256_packus_epi16(g_lo, g_hi);
    let b = _mm256_packus_epi16(b_lo, b_hi);
    // SAFETY: the caller guarantees the 32 pixels, and this function has AVX2.
    unsafe { F::store_32(r, g, b, dst) }
}

/// Converts pixels `start` to `len` of a row, at most 32, by way of a whole
/// block.
#[inline]
#[target_feature(enable = "avx2")]
fn convert_rest<F: Store>(row: RowPair<'_>, u: __m256i, v: __m256i, start: usize, len: usize) {
    let (mut y, mut dst) = ([0u8; 32], [0u8; 4 * 32]);
    let count = len - start;
    y[..count].copy_from_slice(&row.y[start..len]);
    // SAFETY: the luma array is the 32 bytes loaded, and the output array has
    // room for 32 pixels of up to four bytes.
    unsafe {
        let y = _mm256_loadu_si256(y.as_ptr().cast());
        convert_32::<F>(y, u, v, dst.as_mut_ptr());
    }
    row.dst[start * F::STEP..len * F::STEP].copy_from_slice(&dst[..count * F::STEP]);
}

//------------------------------------------------------------------------------
// Fancy upsampler

/// `(k + in + 1) / 2 - ((ij & (s^t)) | (k^in)) & 1`, which `sse2.rs` derives.
#[inline]
#[target_feature(enable = "avx2")]
fn get_m(k: __m256i, st: __m256i, ij: __m256i, input: __m256i) -> __m256i {
    let average = _mm256_avg_epu8(k, input);
    let odd = _mm256_or_si256(_mm256_and_si256(ij, st), _mm256_xor_si256(k, input));
    _mm256_sub_epi8(average, _mm256_and_si256(odd, _mm256_set1_epi8(1)))
}

/// 32 samples of U and 32 of V.
type Chroma = (__m256i, __m256i);

/// Makes 32 samples of U and V for the row near `top`, and 32 for the one near
/// `cur`, from seventeen samples of each.
///
/// # Safety
///
/// Seventeen bytes are readable at each pointer. The first of a pair is U, the
/// second V.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn upsample_32(top: [*const u8; 2], cur: [*const u8; 2]) -> (Chroma, Chroma) {
    // SAFETY: with `at` 0 or 1, bytes 0 to 16 are read, which the caller
    // guarantees.
    let load = |[u, v]: [*const u8; 2], at: usize| unsafe {
        _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(u.add(at).cast())),
            _mm_loadu_si128(v.add(at).cast()),
        )
    };
    let (a, b) = (load(top, 0), load(top, 1));
    let (c, d) = (load(cur, 0), load(cur, 1));

    let s = _mm256_avg_epu8(a, d);
    let t = _mm256_avg_epu8(b, c);
    let st = _mm256_xor_si256(s, t);
    let ad = _mm256_xor_si256(a, d);
    let bc = _mm256_xor_si256(b, c);

    // k = (a + b + c + d) / 4
    let odd = _mm256_or_si256(_mm256_or_si256(ad, bc), st);
    let k = _mm256_sub_epi8(
        _mm256_avg_epu8(s, t),
        _mm256_and_si256(odd, _mm256_set1_epi8(1)),
    );
    let diag1 = get_m(k, st, bc, t); // (a + 3b + 3c + d) / 8
    let diag2 = get_m(k, st, ad, s); // (3a + b + c + 3d) / 8

    // Averages and interleaves the two alternating pixels of a row. The low
    // lanes hold U, the high ones V.
    let pack = |even: __m256i, odd: __m256i| {
        let first = _mm256_unpacklo_epi8(even, odd);
        let second = _mm256_unpackhi_epi8(even, odd);
        (
            _mm256_permute2x128_si256::<0x20>(first, second),
            _mm256_permute2x128_si256::<0x31>(first, second),
        )
    };
    (
        pack(_mm256_avg_epu8(a, diag1), _mm256_avg_epu8(b, diag2)),
        pack(_mm256_avg_epu8(c, diag2), _mm256_avg_epu8(d, diag1)),
    )
}

/// # Safety
///
/// As [`super::UpsampleFn`].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn upsample_line_pair<F: Store>(
    mut top: RowPair<'_>,
    mut bottom: Option<RowPair<'_>>,
    uv: ChromaRows<'_>,
    len: usize,
) {
    first_pixels::<F>(&mut top, &mut bottom, uv);

    let (mut pos, mut uv_pos) = (1, 0);
    while pos + 32 < len {
        // SAFETY: `pos` is `2 * uv_pos + 1` and `pos + 33 <= len`, so the
        // chroma rows have `uv_pos + 17` samples or more and the luma and
        // output rows hold pixels `pos` to `pos + 31`.
        unsafe {
            let ((top_u, top_v), (cur_u, cur_v)) = upsample_32(
                [uv.top_u.as_ptr().add(uv_pos), uv.top_v.as_ptr().add(uv_pos)],
                [uv.cur_u.as_ptr().add(uv_pos), uv.cur_v.as_ptr().add(uv_pos)],
            );
            convert_32::<F>(
                _mm256_loadu_si256(top.y.as_ptr().add(pos).cast()),
                top_u,
                top_v,
                top.dst.as_mut_ptr().add(pos * F::STEP),
            );
            if let Some(bottom) = &mut bottom {
                convert_32::<F>(
                    _mm256_loadu_si256(bottom.y.as_ptr().add(pos).cast()),
                    cur_u,
                    cur_v,
                    bottom.dst.as_mut_ptr().add(pos * F::STEP),
                );
            }
        }
        pos += 32;
        uv_pos += 16;
    }

    if len > 1 {
        let rest = uv_pos..len.div_ceil(2);
        let (top_u, top_v) = (
            last_block(&uv.top_u[rest.clone()]),
            last_block(&uv.top_v[rest.clone()]),
        );
        let (cur_u, cur_v) = (
            last_block(&uv.cur_u[rest.clone()]),
            last_block(&uv.cur_v[rest]),
        );
        // SAFETY: the four arrays have seventeen samples.
        let ((top_u, top_v), (cur_u, cur_v)) = unsafe {
            upsample_32(
                [top_u.as_ptr(), top_v.as_ptr()],
                [cur_u.as_ptr(), cur_v.as_ptr()],
            )
        };
        convert_rest::<F>(top, top_u, top_v, pos, len);
        if let Some(bottom) = bottom {
            convert_rest::<F>(bottom, cur_u, cur_v, pos, len);
        }
    }
}

//------------------------------------------------------------------------------
// Point sampler

/// Repeats each of sixteen samples.
#[inline]
#[target_feature(enable = "avx2")]
fn repeat_16(samples: __m128i) -> __m256i {
    let words = _mm256_cvtepu8_epi16(samples);
    _mm256_or_si256(words, _mm256_slli_epi16::<8>(words))
}

/// # Safety
///
/// As [`super::SampleFn`].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sample_row<F: Store>(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], len: usize) {
    let (mut pos, mut uv_pos) = (0, 0);
    while pos + 32 <= len {
        // SAFETY: `pos` is `2 * uv_pos` and `pos + 32 <= len`, so the luma and
        // output rows hold pixels `pos` to `pos + 31` and the chroma rows
        // samples `uv_pos` to `uv_pos + 15`.
        unsafe {
            convert_32::<F>(
                _mm256_loadu_si256(y.as_ptr().add(pos).cast()),
                repeat_16(_mm_loadu_si128(u.as_ptr().add(uv_pos).cast())),
                repeat_16(_mm_loadu_si128(v.as_ptr().add(uv_pos).cast())),
                dst.as_mut_ptr().add(pos * F::STEP),
            );
        }
        pos += 32;
        uv_pos += 16;
    }
    if pos < len {
        let rest = uv_pos..len.div_ceil(2);
        let (u, v) = (last_block(&u[rest.clone()]), last_block(&v[rest]));
        // SAFETY: both arrays have seventeen samples, and sixteen are read.
        let (u, v) = unsafe {
            (
                _mm_loadu_si128(u.as_ptr().cast()),
                _mm_loadu_si128(v.as_ptr().cast()),
            )
        };
        convert_rest::<F>(RowPair { y, dst }, repeat_16(u), repeat_16(v), pos, len);
    }
}

macro_rules! kernels {
    ($($upsample:ident, $sample:ident: $format:ty;)*) => {$(
        #[target_feature(enable = "avx2")]
        unsafe fn $upsample(
            top: RowPair<'_>,
            bottom: Option<RowPair<'_>>,
            uv: ChromaRows<'_>,
            len: usize,
        ) {
            // SAFETY: the promise of `UpsampleFn`.
            unsafe { upsample_line_pair::<$format>(top, bottom, uv, len) }
        }

        #[target_feature(enable = "avx2")]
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
