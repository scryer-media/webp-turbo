//! The portable kernels against libwebp's, and the vector kernels against the
//! portable ones.

#[cfg(not(target_family = "wasm"))]
use libwebp_oracle::lossy_dec as oracle;

use super::*;

/// A fixed sequence of numbers, the same in every run.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u32 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        ((u64::from(self.next()) * u64::from(n)) >> 32) as u32
    }

    /// Pixels of several kinds: noise, extremes, and nearly flat ones, which
    /// are the ones the loop filters act on.
    fn pixels<const N: usize>(&mut self) -> [u8; N] {
        let kind = self.below(4);
        let base = self.below(256) as i32;
        std::array::from_fn(|i| match kind {
            0 => self.next() as u8,
            1 => [0, 255][self.below(2) as usize],
            2 => (base + self.below(9) as i32 - 4).clamp(0, 255) as u8,
            _ => {
                let step = if i % 16 < 8 { 0 } else { 12 };
                (base + step + self.below(5) as i32).clamp(0, 255) as u8
            }
        })
    }

    /// Coefficients in the range a valid stream can hold.
    fn coeffs<const N: usize>(&mut self) -> [i16; N] {
        let kind = self.below(4);
        std::array::from_fn(|_| match kind {
            0 => self.below(4096) as i16 - 2048,
            1 => self.below(64) as i16 - 32,
            2 => [-2048, 2047, 0][self.below(3) as usize],
            _ if self.below(4) == 0 => self.below(1024) as i16 - 512,
            _ => 0,
        })
    }

    /// Coefficients from all of 16 bits, which a damaged stream can hold: in
    /// one block of four all of them, in the others about one in eight among
    /// small ones.
    fn wide_coeffs<const N: usize>(&mut self, round: usize) -> [i16; N] {
        std::array::from_fn(|_| {
            let value = self.next();
            if !round.is_multiple_of(4) && (value >> 16) & 7 != 0 {
                (value & 63) as i16 - 32
            } else {
                value as i16
            }
        })
    }
}

const ROUNDS: usize = 400;
const AREA: usize = BPS * 22;
/// A block's first pixel, with room for the row above and the filters.
const OFF: usize = BPS * 4 + 8;

/// A table of kernels.
type Table = (&'static str, DecDsp);

/// The tables this CPU can run besides the portable one.
fn vector_tables() -> Vec<Table> {
    let all = cpu::features();
    let mut tables = Vec::new();
    if all.neon {
        tables.push(("neon", DecDsp::for_features(all)));
    }
    if all.simd128 {
        tables.push(("simd128", DecDsp::for_features(all)));
    }
    if all.sse2 {
        let sse2 = CpuFeatures {
            sse2: true,
            ..CpuFeatures::default()
        };
        tables.push(("sse2", DecDsp::for_features(sse2)));
    }
    if all.sse41 {
        let sse41 = CpuFeatures {
            avx2: false,
            avx512: false,
            ..all
        };
        tables.push(("sse41", DecDsp::for_features(sse41)));
    }
    if all.avx2 {
        tables.push(("avx2", DecDsp::for_features(all)));
    }
    tables
}

fn portable_table() -> DecDsp {
    DecDsp::for_features(CpuFeatures::default())
}

/// The tables this CPU can run, with both kinds of portable loop filters.
fn all_tables() -> Vec<Table> {
    let mut tables = vec![
        ("portable", DecDsp::portable(true)),
        ("portable without vectors", DecDsp::portable(false)),
    ];
    tables.extend(vector_tables());
    tables
}

/// Runs `check` with every table, and the closure that computes what it should
/// give: libwebp's kernels for all of them.
fn for_all_tables(check: impl Fn(&str, &DecDsp)) {
    for (name, dsp) in all_tables() {
        check(name, &dsp);
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn transforms_match_libwebp() {
    for_all_tables(|name, dsp| {
        let mut numbers = Numbers(0x5eed_0001);
        for round in 0..ROUNDS {
            let area = numbers.pixels::<AREA>();
            let coeffs = numbers.coeffs::<64>();
            let (blocks, _) = coeffs.as_chunks::<16>();
            let block = &blocks[0];

            let (mut ours, mut theirs) = (area, area);
            dsp.transform_one(block, &mut ours, OFF);
            oracle::transform_one(block, &mut theirs, OFF);
            assert_eq!(ours, theirs, "{name} one, round {round}");

            let (mut ours, mut theirs) = (area, area);
            dsp.transform_ac3(block, &mut ours, OFF);
            oracle::transform_ac3(block, &mut theirs, OFF);
            assert_eq!(ours, theirs, "{name} ac3, round {round}");

            let (mut ours, mut theirs) = (area, area);
            dsp.transform_dc(block, &mut ours, OFF);
            oracle::transform_dc(block, &mut theirs, OFF);
            assert_eq!(ours, theirs, "{name} dc, round {round}");

            let (mut ours, mut theirs) = (area, area);
            dsp.transform_uv(&coeffs, &mut ours, OFF);
            oracle::transform_uv(&coeffs, &mut theirs, OFF);
            assert_eq!(ours, theirs, "{name} uv, round {round}");

            let (mut ours, mut theirs) = (area, area);
            dsp.transform_dc_uv(&coeffs, &mut ours, OFF);
            oracle::transform_dc_uv(&coeffs, &mut theirs, OFF);
            assert_eq!(ours, theirs, "{name} dc uv, round {round}");

            let (mut ours, mut theirs) = ([7i16; 256], [7i16; 256]);
            dsp.transform_wht(block, &mut ours);
            oracle::transform_wht(block, &mut theirs);
            assert_eq!(ours, theirs, "{name} wht, round {round}");
        }
    });
}

/// Every transform of `dsp` gives what the portable one gives. Beyond 16 bits
/// libwebp's own vector kernels do not agree with its C code, so they are not
/// what this compares with.
fn check_transforms(name: &str, dsp: &DecDsp, coeffs: &[i16; 64], area: &[u8; AREA]) {
    type Call = (&'static str, fn(&DecDsp, &[i16; 64], &mut [u8]));
    fn first(coeffs: &[i16; 64]) -> &[i16; 16] {
        &coeffs.as_chunks::<16>().0[0]
    }
    let calls: [Call; 5] = [
        ("one", |d, c, b| d.transform_one(first(c), b, OFF)),
        ("ac3", |d, c, b| d.transform_ac3(first(c), b, OFF)),
        ("dc", |d, c, b| d.transform_dc(first(c), b, OFF)),
        ("uv", |d, c, b| d.transform_uv(c, b, OFF)),
        ("dc uv", |d, c, b| d.transform_dc_uv(c, b, OFF)),
    ];
    let portable = portable_table();
    for (kernel, call) in calls {
        let (mut ours, mut expected) = (*area, *area);
        call(dsp, coeffs, &mut ours);
        call(&portable, coeffs, &mut expected);
        assert_eq!(ours, expected, "{name} {kernel}, {coeffs:?}");
    }
    let (mut ours, mut expected) = ([7; 256], [7; 256]);
    dsp.transform_wht(first(coeffs), &mut ours);
    portable.transform_wht(first(coeffs), &mut expected);
    assert_eq!(ours, expected, "{name} wht, {coeffs:?}");
}

#[test]
fn transforms_agree_for_any_coefficients() {
    let extremes = [i16::MIN, i16::MAX, -1, 1];
    for_all_tables(|name, dsp| {
        let mut numbers = Numbers(0x5eed_0002);
        for round in 0..4 * ROUNDS {
            let area = numbers.pixels::<AREA>();
            check_transforms(name, dsp, &numbers.wide_coeffs(round), &area);
            let coeffs = std::array::from_fn(|_| extremes[numbers.below(4) as usize]);
            check_transforms(name, dsp, &coeffs, &area);
        }
    });
}

/// The blocks whose sums come closest to the limits of 16 bits, on both sides
/// of the largest coefficient the vector kernels are given.
#[test]
fn transforms_agree_at_the_limit_of_16_bits() {
    let limit = MAX_COEFF_16 as i16;
    for_all_tables(|name, dsp| {
        let mut numbers = Numbers(0x5eed_0008);
        for size in [limit - 1, limit, limit + 1] {
            // Every choice of signs for a block; the other three are noise.
            for signs in 0..1u32 << 16 {
                // Debug builds take a fixed part of them, and the uniform ones.
                if cfg!(debug_assertions) && !signs.is_multiple_of(97) {
                    continue;
                }
                let noise = numbers.next();
                let coeffs = std::array::from_fn(|i| {
                    let negative = match i / 16 {
                        0 => signs >> i & 1,
                        _ => noise.rotate_left(i as u32) & 1,
                    };
                    if negative == 1 { -size } else { size }
                });
                check_transforms(name, dsp, &coeffs, &[128; AREA]);
            }
        }
    });
}

/// Digests of what the functions of libwebp's `src/dsp/dec.c` give for
/// coefficients from all of 16 bits. A build of libwebp for AArch64 leaves
/// these functions out, so that they cannot be called here.
#[test]
fn transforms_of_any_coefficients_are_those_of_libwebps_c_code() {
    let expected = [
        ("TransformOne_C", 0x3343_8c54_99f4_3357),
        ("TransformAC3_C", 0x6691_d0a8_f3dd_2d97),
        ("TransformDC_C", 0xdf68_3756_0bfb_51c5),
        ("TransformWHT_C", 0x2a5b_f40f_1a0b_4644),
    ];
    for_all_tables(|name, dsp| {
        // FNV-1a.
        let mut digests = [0xcbf2_9ce4_8422_2325_u64; 4];
        let mut add = |kernel: usize, byte: u8| {
            let digest = &mut digests[kernel];
            *digest = (*digest ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        };
        let mut numbers = Numbers(0x5eed_0007);
        for round in 0..2000 {
            let coeffs = numbers.wide_coeffs::<16>(round);
            let mut areas = [[round as u8; AREA]; 3];
            dsp.transform_one(&coeffs, &mut areas[0], OFF);
            dsp.transform_ac3(&coeffs, &mut areas[1], OFF);
            dsp.transform_dc(&coeffs, &mut areas[2], OFF);
            for (kernel, area) in areas.iter().enumerate() {
                for row in area[OFF..].chunks(BPS).take(4) {
                    row[..4].iter().for_each(|&p| add(kernel, p));
                }
            }
            let mut out = [0; 256];
            dsp.transform_wht(&coeffs, &mut out);
            for value in out.iter().step_by(16) {
                value.to_le_bytes().into_iter().for_each(|b| add(3, b));
            }
        }
        for ((function, expected), digest) in expected.into_iter().zip(digests) {
            assert_eq!(digest, expected, "{name}, {function}");
        }
    });
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn predictors_match_libwebp() {
    for_all_tables(|name, dsp| {
        let mut numbers = Numbers(0x5eed_0003);
        for round in 0..ROUNDS {
            let area = numbers.pixels::<AREA>();
            for mode in 0..10 {
                let (mut ours, mut theirs) = (area, area);
                dsp.pred_luma4(mode, &mut ours, OFF);
                oracle::pred_luma4(mode, &mut theirs, OFF);
                assert_eq!(ours, theirs, "{name} 4x4 mode {mode}, round {round}");
            }
            for mode in 0..7 {
                let (mut ours, mut theirs) = (area, area);
                dsp.pred_luma16(mode, &mut ours, OFF);
                oracle::pred_luma16(mode, &mut theirs, OFF);
                assert_eq!(ours, theirs, "{name} 16x16 mode {mode}, round {round}");

                let (mut ours, mut theirs) = (area, area);
                dsp.pred_chroma8(mode, &mut ours, OFF);
                oracle::pred_chroma8(mode, &mut theirs, OFF);
                assert_eq!(ours, theirs, "{name} 8x8 mode {mode}, round {round}");
            }
        }
    });
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn loop_filters_match_libwebp() {
    use oracle::{ChromaFilter as C, LumaFilter as L, SimpleFilter as S};
    for_all_tables(|name, dsp| {
        let mut numbers = Numbers(0x5eed_0004);
        for round in 0..2 * ROUNDS {
            let y = numbers.pixels::<AREA>();
            let u = numbers.pixels::<AREA>();
            let v = numbers.pixels::<AREA>();
            // As `VP8InitFrame` and `DoFilter` derive them.
            let level = 1 + numbers.below(63) as i32;
            let ithresh = 1 + numbers.below(level as u32) as i32;
            let thresh = 2 * level + ithresh + [0, 4][numbers.below(2) as usize];
            let hev = numbers.below(3) as i32;
            let case = format!("{name}, round {round}: {thresh} {ithresh} {hev}");

            macro_rules! luma {
                ($($kernel:ident $theirs:expr,)*) => {$(
                    let (mut ours, mut theirs) = (y, y);
                    dsp.$kernel(&mut ours, OFF, BPS, thresh, ithresh, hev);
                    oracle::luma_filter($theirs, &mut theirs, OFF, BPS, thresh, ithresh, hev);
                    assert_eq!(ours, theirs, "{} {case}", stringify!($kernel));
                )*};
            }
            luma!(v_filter16 L::V16, h_filter16 L::H16, v_filter16i L::V16i, h_filter16i L::H16i,);

            macro_rules! chroma {
                ($($kernel:ident $theirs:expr,)*) => {$(
                    let (mut ours, mut theirs) = ((u, v), (u, v));
                    dsp.$kernel(&mut ours.0, &mut ours.1, OFF, BPS, thresh, ithresh, hev);
                    oracle::chroma_filter(
                        $theirs, &mut theirs.0, &mut theirs.1, OFF, BPS, thresh, ithresh, hev,
                    );
                    assert_eq!(ours, theirs, "{} {case}", stringify!($kernel));
                )*};
            }
            chroma!(v_filter8 C::V8, h_filter8 C::H8, v_filter8i C::V8i, h_filter8i C::H8i,);

            macro_rules! simple {
                ($($kernel:ident $theirs:expr,)*) => {$(
                    let (mut ours, mut theirs) = (y, y);
                    dsp.$kernel(&mut ours, OFF, BPS, thresh);
                    oracle::simple_filter($theirs, &mut theirs, OFF, BPS, thresh);
                    assert_eq!(ours, theirs, "{} {case}", stringify!($kernel));
                )*};
            }
            simple!(
                simple_v_filter16 S::V16,
                simple_h_filter16 S::H16,
                simple_v_filter16i S::V16i,
                simple_h_filter16i S::H16i,
            );
        }
    });
}

#[test]
fn vector_kernels_match_the_portable_ones() {
    let portable = portable_table();
    for (name, dsp) in vector_tables() {
        let mut numbers = Numbers(0x5eed_0005);
        for round in 0..ROUNDS {
            let area = numbers.pixels::<AREA>();
            let coeffs = numbers.coeffs::<64>();
            let (blocks, _) = coeffs.as_chunks::<16>();
            let thresh = numbers.below(194) as i32;
            let ithresh = numbers.below(64) as i32;
            let hev = numbers.below(3) as i32;
            let run = |dsp: &DecDsp| {
                let mut out = Vec::new();
                let mut keep = |kernel: &dyn Fn(&mut [u8])| {
                    let mut area = area;
                    kernel(&mut area);
                    out.push(area);
                };
                keep(&|b| dsp.transform_one(&blocks[0], b, OFF));
                keep(&|b| dsp.transform_ac3(&blocks[0], b, OFF));
                keep(&|b| dsp.transform_dc(&blocks[0], b, OFF));
                keep(&|b| dsp.transform_uv(&coeffs, b, OFF));
                keep(&|b| dsp.transform_dc_uv(&coeffs, b, OFF));
                for mode in 0..10 {
                    keep(&|b| dsp.pred_luma4(mode, b, OFF));
                }
                for mode in 0..7 {
                    keep(&|b| dsp.pred_luma16(mode, b, OFF));
                    keep(&|b| dsp.pred_chroma8(mode, b, OFF));
                }
                keep(&|b| dsp.v_filter16(b, OFF, BPS, thresh, ithresh, hev));
                keep(&|b| dsp.h_filter16(b, OFF, BPS, thresh, ithresh, hev));
                keep(&|b| dsp.v_filter16i(b, OFF, BPS, thresh, ithresh, hev));
                keep(&|b| dsp.h_filter16i(b, OFF, BPS, thresh, ithresh, hev));
                keep(&|b| dsp.v_filter8(b, &mut area.clone(), OFF, BPS, thresh, ithresh, hev));
                keep(&|b| dsp.h_filter8(&mut area.clone(), b, OFF, BPS, thresh, ithresh, hev));
                keep(&|b| dsp.v_filter8i(&mut area.clone(), b, OFF, BPS, thresh, ithresh, hev));
                keep(&|b| dsp.h_filter8i(b, &mut area.clone(), OFF, BPS, thresh, ithresh, hev));
                keep(&|b| dsp.simple_v_filter16(b, OFF, BPS, thresh));
                keep(&|b| dsp.simple_h_filter16(b, OFF, BPS, thresh));
                keep(&|b| dsp.simple_v_filter16i(b, OFF, BPS, thresh));
                keep(&|b| dsp.simple_h_filter16i(b, OFF, BPS, thresh));
                let mut wht = [0; 256];
                dsp.transform_wht(&blocks[1], &mut wht);
                (out, wht)
            };
            let (ours, expected) = (run(&dsp), run(&portable));
            assert_eq!(ours.1, expected.1, "{name} wht, round {round}");
            for (kernel, (ours, expected)) in ours.0.iter().zip(&expected.0).enumerate() {
                assert_eq!(ours, expected, "{name} kernel {kernel}, round {round}");
            }
        }
    }
}

/// On buffers of just the bytes the methods ask for, so that AddressSanitizer
/// sees an access past them.
#[test]
fn kernels_stay_within_the_smallest_buffers() {
    /// The bytes from the first to the last of a block.
    const fn span(width: usize, height: usize) -> usize {
        (height - 1) * BPS + width
    }
    let portable = portable_table();
    for (name, dsp) in all_tables() {
        let mut numbers = Numbers(0x5eed_0006);
        for round in 0..ROUNDS {
            let area = numbers.pixels::<AREA>();
            let coeffs = numbers.coeffs::<64>();
            let block = &coeffs.as_chunks::<16>().0[0];
            let thresh = numbers.below(194) as i32;
            let ithresh = numbers.below(64) as i32;
            let hev = numbers.below(3) as i32;
            // `before` bytes precede the block and `after` are from it on.
            let same = |before: usize, after: usize, kernel: &dyn Fn(&DecDsp, &mut [u8])| {
                let mut ours = area[OFF - before..OFF + after].to_vec();
                let mut expected = ours.clone();
                kernel(&dsp, &mut ours);
                kernel(&portable, &mut expected);
                assert_eq!(
                    ours, expected,
                    "{name}, {before} and {after}, round {round}"
                );
            };
            same(0, span(4, 4), &|d, b| d.transform_one(block, b, 0));
            same(0, span(4, 4), &|d, b| d.transform_ac3(block, b, 0));
            same(0, span(4, 4), &|d, b| d.transform_dc(block, b, 0));
            same(0, span(8, 8), &|d, b| d.transform_uv(&coeffs, b, 0));
            same(0, span(8, 8), &|d, b| d.transform_dc_uv(&coeffs, b, 0));
            let above = BPS + 1;
            for mode in 0..10 {
                same(above, span(8, 4), &|d, b| d.pred_luma4(mode, b, above));
            }
            for mode in 0..7 {
                same(above, span(16, 16), &|d, b| d.pred_luma16(mode, b, above));
                same(above, span(8, 8), &|d, b| d.pred_chroma8(mode, b, above));
            }
            macro_rules! luma {
                ($($kernel:ident $simple:ident $before:expr, $rows:expr;)*) => {$(
                    same($before, span(16, $rows), &|d, b| {
                        d.$kernel(b, $before, BPS, thresh, ithresh, hev);
                    });
                    same($before, span(16, $rows), &|d, b| d.$simple(b, $before, BPS, thresh));
                )*};
            }
            luma! {
                v_filter16 simple_v_filter16 4 * BPS, 4;
                h_filter16 simple_h_filter16 4, 16;
                v_filter16i simple_v_filter16i 0, 16;
                h_filter16i simple_h_filter16i 0, 16;
            }
            macro_rules! chroma {
                ($($kernel:ident $before:expr;)*) => {$(
                    same($before, span(8, 8), &|d, u| {
                        let mut v: Vec<u8> = u.iter().rev().copied().collect();
                        d.$kernel(u, &mut v, $before, BPS, thresh, ithresh, hev);
                        // Puts both planes into what is compared.
                        for (u, v) in u.iter_mut().zip(v) {
                            *u = u.wrapping_mul(3) ^ v;
                        }
                    });
                )*};
            }
            chroma! { v_filter8 4 * BPS; h_filter8 4; v_filter8i 0; h_filter8i 0; }
        }
    }
}

/// The filters of all vertical edges in one against those for each, on buffers of
/// just the bytes they ask for.
#[test]
fn filters_of_all_vertical_edges_match_those_of_each() {
    const LUMA: usize = 4 + 15 * BPS + 16;
    const CHROMA: usize = 4 + 7 * BPS + 8;
    let portable = portable_table();
    for (name, dsp) in vector_tables() {
        let mut numbers = Numbers(0x5eed_0007);
        for round in 0..2 * ROUNDS {
            let y = numbers.pixels::<AREA>()[..LUMA].to_vec();
            let u = numbers.pixels::<AREA>()[..CHROMA].to_vec();
            let v = numbers.pixels::<AREA>()[..CHROMA].to_vec();
            let thresh = numbers.below(190) as i32;
            let ithresh = numbers.below(64) as i32;
            let hev = numbers.below(3) as i32;

            let (mut ours, mut expected) = (y.clone(), y);
            dsp.h_filters16(&mut ours, 4, BPS, thresh, ithresh, hev);
            portable.h_filter16(&mut expected, 4, BPS, thresh + 4, ithresh, hev);
            portable.h_filter16i(&mut expected, 4, BPS, thresh, ithresh, hev);
            assert_eq!(ours, expected, "{name} luma, round {round}");

            let (mut ours, mut expected) = ((u.clone(), v.clone()), (u, v));
            let (a, b) = (&mut ours.0, &mut ours.1);
            dsp.h_filters8(a, b, 4, BPS, thresh, ithresh, hev);
            let (a, b) = (&mut expected.0, &mut expected.1);
            portable.h_filter8(a, b, 4, BPS, thresh + 4, ithresh, hev);
            portable.h_filter8i(a, b, 4, BPS, thresh, ithresh, hev);
            assert_eq!(ours, expected, "{name} chroma, round {round}");
        }
    }
}

/// The two kinds of portable loop filters, without libwebp.
#[test]
fn both_kinds_of_portable_filters_agree() {
    let tables = [true, false].map(DecDsp::portable);
    let mut numbers = Numbers(0x5eed_0009);
    for round in 0..if cfg!(miri) { 12 } else { ROUNDS } {
        let area = numbers.pixels::<AREA>();
        let thresh = numbers.below(194) as i32;
        let ithresh = numbers.below(64) as i32;
        let hev = numbers.below(3) as i32;
        let [vectors, places] = tables.map(|dsp| {
            let mut areas = [area; 8];
            let [a, b, c, d, u, v, e, f] = &mut areas;
            dsp.v_filter16(a, OFF, BPS, thresh, ithresh, hev);
            dsp.h_filter16(b, OFF, BPS, thresh, ithresh, hev);
            dsp.v_filter16i(c, OFF, BPS, thresh, ithresh, hev);
            dsp.h_filter16i(d, OFF, BPS, thresh, ithresh, hev);
            v[OFF..].reverse();
            dsp.h_filter8(u, v, OFF, BPS, thresh, ithresh, hev);
            dsp.h_filter8i(u, v, OFF, BPS, thresh, ithresh, hev);
            dsp.v_filter8(u, v, OFF, BPS, thresh, ithresh, hev);
            dsp.v_filter8i(u, v, OFF, BPS, thresh, ithresh, hev);
            dsp.simple_v_filter16(e, OFF, BPS, thresh);
            dsp.simple_v_filter16i(e, OFF, BPS, thresh);
            dsp.simple_h_filter16(f, OFF, BPS, thresh);
            dsp.simple_h_filter16i(f, OFF, BPS, thresh);
            areas
        });
        assert_eq!(vectors, places, "round {round}");
    }
}

#[test]
#[should_panic(expected = "assertion failed")]
fn a_filter_needs_the_rows_it_reads() {
    let mut area = [0; AREA];
    DecDsp::get().v_filter16(&mut area, 3 * BPS, BPS, 10, 10, 1);
}

#[test]
#[should_panic(expected = "assertion failed")]
fn a_predictor_needs_the_row_above() {
    let mut area = [0; AREA];
    DecDsp::get().pred_luma16(0, &mut area, BPS);
}

/// Values worked out by hand, so that this runs without libwebp.
#[test]
fn the_portable_kernels_give_known_values() {
    let dsp = portable_table();
    let flat = [100u8; AREA];
    // `flat`, with a block of `width` by `height` pixels set to `value`.
    let with_block = |width: usize, height: usize, value: u8| {
        let mut area = flat;
        for row in area[OFF..].chunks_mut(BPS).take(height) {
            row[..width].fill(value);
        }
        area
    };

    // A first coefficient of 80 adds (80 + 4) >> 3 to every pixel.
    let coeffs: [i16; 64] = std::array::from_fn(|i| if i % 16 == 0 { 80 } else { 0 });
    let block = &coeffs.as_chunks::<16>().0[0];
    #[allow(
        clippy::type_complexity,
        reason = "each entry is a size and the transform to call"
    )]
    let transforms: [(usize, &dyn Fn(&mut [u8])); 5] = [
        (4, &|b| dsp.transform_one(block, b, OFF)),
        (4, &|b| dsp.transform_ac3(block, b, OFF)),
        (4, &|b| dsp.transform_dc(block, b, OFF)),
        (8, &|b| dsp.transform_uv(&coeffs, b, OFF)),
        (8, &|b| dsp.transform_dc_uv(&coeffs, b, OFF)),
    ];
    for (index, (size, transform)) in transforms.into_iter().enumerate() {
        let mut area = flat;
        transform(&mut area);
        assert_eq!(area, with_block(size, size, 110), "transform {index}");
    }
    let mut out = [7; 256];
    let mut dc = [0; 16];
    dc[0] = 8;
    dsp.transform_wht(&dc, &mut out);
    for (i, &value) in out.iter().enumerate() {
        assert_eq!(value, if i % 16 == 0 { 1 } else { 7 }, "wht {i}");
    }

    // Every prediction from flat edges is flat, and without edges it is 128.
    for mode in 0..10 {
        let mut area = with_block(4, 4, 7);
        dsp.pred_luma4(mode, &mut area, OFF);
        assert_eq!(area, flat, "4x4 mode {mode}");
    }
    for mode in 0..7 {
        let value = if mode == 6 { 128 } else { 100 };
        let mut area = with_block(16, 16, 7);
        dsp.pred_luma16(mode, &mut area, OFF);
        assert_eq!(area, with_block(16, 16, value), "16x16 mode {mode}");
        let mut area = with_block(8, 8, 7);
        dsp.pred_chroma8(mode, &mut area, OFF);
        assert_eq!(area, with_block(8, 8, value), "8x8 mode {mode}");
    }

    // The loop filters leave a flat area as it is.
    let (mut a, mut b) = (flat, flat);
    dsp.v_filter16(&mut a, OFF, BPS, 40, 20, 1);
    dsp.h_filter16(&mut a, OFF, BPS, 40, 20, 1);
    dsp.v_filter16i(&mut a, OFF, BPS, 40, 20, 1);
    dsp.h_filter16i(&mut a, OFF, BPS, 40, 20, 1);
    dsp.v_filter8(&mut a, &mut b, OFF, BPS, 40, 20, 1);
    dsp.h_filter8(&mut a, &mut b, OFF, BPS, 40, 20, 1);
    dsp.v_filter8i(&mut a, &mut b, OFF, BPS, 40, 20, 1);
    dsp.h_filter8i(&mut a, &mut b, OFF, BPS, 40, 20, 1);
    dsp.simple_v_filter16i(&mut a, OFF, BPS, 40);
    dsp.simple_h_filter16i(&mut a, OFF, BPS, 40);
    assert_eq!((a, b), (flat, flat));

    // The simple filter turns a step from 100 to 104 into 100 101 103 104.
    let step = with_block(16, 16, 104);
    let (mut vertical, mut horizontal) = (step, step);
    dsp.simple_v_filter16(&mut vertical, OFF, BPS, 40);
    dsp.simple_h_filter16(&mut horizontal, OFF, BPS, 40);
    for i in 0..16 {
        let down = [-2, -1, 0, 1].map(|k| vertical[(OFF + i).strict_add_signed(k * BPS as isize)]);
        assert_eq!(down, [100, 101, 103, 104], "column {i}");
        let across = &horizontal[OFF + i * BPS - 2..][..4];
        assert_eq!(across, [100, 101, 103, 104], "row {i}");
    }
}
