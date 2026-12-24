//! Calls into libwebp for comparing the lossless encoder and its kernels.
//!
//! These functions are internal to libwebp, so `libwebp-sys` has no bindings
//! for them; the declarations here follow `src/dsp/lossless.h` and
//! `src/dsp/lossless_common.h` of libwebp 1.6.0.

use std::ffi::c_int;

use libwebp_sys as sys;

/// `VP8LBitEntropy`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitEntropy {
    pub entropy: u64,
    pub sum: u32,
    pub nonzeros: i32,
    pub max_val: u32,
    pub nonzero_code: u32,
}

/// `VP8LStreaks`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Streaks {
    pub counts: [i32; 2],
    pub streaks: [[i32; 2]; 2],
}

/// `VP8LMultipliers`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Multipliers {
    pub green_to_red: u8,
    pub green_to_blue: u8,
    pub red_to_blue: u8,
}

/// `VP8LPrefixCode`.
#[repr(C)]
#[derive(Clone, Copy)]
struct PrefixCode {
    code: i8,
    extra_bits: i8,
}

type CollectBlue = unsafe extern "C" fn(*const u32, c_int, c_int, c_int, c_int, c_int, *mut u32);
type CollectRed = unsafe extern "C" fn(*const u32, c_int, c_int, c_int, c_int, *mut u32);
type CombinedUnrefined =
    unsafe extern "C" fn(*const u32, *const u32, c_int, *mut BitEntropy, *mut Streaks);
type Unrefined = unsafe extern "C" fn(*const u32, c_int, *mut BitEntropy, *mut Streaks);
type PredictorSub = unsafe extern "C" fn(*const u32, *const u32, c_int, *mut u32);

#[allow(non_upper_case_globals)]
unsafe extern "C" {
    fn VP8LEncDspInit();
    fn VP8LDspInit();
    fn VP8LBitsEntropyUnrefined(array: *const u32, n: c_int, entropy: *mut BitEntropy);

    static kLog2Table: [u32; 256];
    static kSLog2Table: [u64; 256];
    static kPrefixEncodeCode: [PrefixCode; 512];
    static kPrefixEncodeExtraBitsValue: [u8; 512];

    static VP8LFastLog2Slow: Option<unsafe extern "C" fn(u32) -> u32>;
    static VP8LFastSLog2Slow: Option<unsafe extern "C" fn(u32) -> u64>;
    static VP8LSubtractGreenFromBlueAndRed: Option<unsafe extern "C" fn(*mut u32, c_int)>;
    static VP8LTransformColor: Option<unsafe extern "C" fn(*const Multipliers, *mut u32, c_int)>;
    static VP8LCollectColorBlueTransforms: Option<CollectBlue>;
    static VP8LCollectColorRedTransforms: Option<CollectRed>;
    static VP8LExtraCost: Option<unsafe extern "C" fn(*const u32, c_int) -> u32>;
    static VP8LCombinedShannonEntropy: Option<unsafe extern "C" fn(*const u32, *const u32) -> u64>;
    static VP8LShannonEntropy: Option<unsafe extern "C" fn(*const u32, c_int) -> u64>;
    static VP8LGetEntropyUnrefined: Option<Unrefined>;
    static VP8LGetCombinedEntropyUnrefined: Option<CombinedUnrefined>;
    static VP8LVectorMismatch: Option<unsafe extern "C" fn(*const u32, *const u32, c_int) -> c_int>;
    static VP8LBundleColorMap: Option<unsafe extern "C" fn(*const u8, c_int, c_int, *mut u32)>;
    static VP8LPredictorsSub: [Option<PredictorSub>; 16];
}

/// Reads one of libwebp's kernel pointers, having filled them in. For use in
/// an `unsafe` block.
///
/// That much is always sound: `VP8LEncDspInit` takes no arguments, may be
/// called any number of times and from any thread (it holds a lock while it
/// writes the pointers), and leaves every one of them set. The type of each
/// static above is that of its declaration in `lossless.h`, where a null
/// function pointer is `None`.
macro_rules! kernel {
    ($name:expr) => {{
        VP8LEncDspInit();
        $name.expect("VP8LEncDspInit sets every kernel")
    }};
}

fn int(value: usize) -> c_int {
    c_int::try_from(value).expect("a length that fits a C int")
}

/// `VP8LFastLog2`.
pub fn fast_log2(v: u32) -> u32 {
    if v < 256 {
        // SAFETY: the table is a constant of 256 entries.
        unsafe { kLog2Table[v as usize] }
    } else {
        // SAFETY: the function takes a number of 256 or more, and `v` is.
        unsafe { kernel!(VP8LFastLog2Slow)(v) }
    }
}

/// `VP8LFastSLog2`.
pub fn fast_slog2(v: u32) -> u64 {
    if v < 256 {
        // SAFETY: the table is a constant of 256 entries.
        unsafe { kSLog2Table[v as usize] }
    } else {
        // SAFETY: the function takes a number of 256 or more, and `v` is.
        unsafe { kernel!(VP8LFastSLog2Slow)(v) }
    }
}

/// The entries of `kPrefixEncodeCode` and `kPrefixEncodeExtraBitsValue` for a
/// distance below 512: the code, the number of extra bits, and their value.
pub fn prefix_encode_entry(distance: usize) -> (i8, i8, u8) {
    // SAFETY: the tables are constants of 512 entries, and the index is
    // checked against that length.
    unsafe {
        let code = kPrefixEncodeCode[distance];
        (
            code.code,
            code.extra_bits,
            kPrefixEncodeExtraBitsValue[distance],
        )
    }
}

/// `VP8LSubtractGreenFromBlueAndRed`.
pub fn subtract_green(argb: &mut [u32]) {
    // SAFETY: the function reads and writes as many pixels as it is told, the
    // length of the slice.
    unsafe { kernel!(VP8LSubtractGreenFromBlueAndRed)(argb.as_mut_ptr(), int(argb.len())) }
}

/// `VP8LTransformColor`.
pub fn transform_color(m: Multipliers, argb: &mut [u32]) {
    // SAFETY: the function reads the multipliers, and reads and writes as many
    // pixels as it is told, the length of the slice.
    unsafe { kernel!(VP8LTransformColor)(&m, argb.as_mut_ptr(), int(argb.len())) }
}

/// Panics unless a tile lies inside a slice of pixels.
fn check_tile(argb: &[u32], stride: usize, width: usize, height: usize) {
    assert!(width <= stride && height > 0);
    assert!(argb.len() >= (height - 1) * stride + width);
}

/// `VP8LCollectColorBlueTransforms`.
pub fn collect_color_blue(
    argb: &[u32],
    stride: usize,
    width: usize,
    height: usize,
    green_to_blue: i32,
    red_to_blue: i32,
    histo: &mut [u32; 256],
) {
    check_tile(argb, stride, width, height);
    // SAFETY: the function reads `height` rows of `width` pixels, `stride`
    // apart, which `check_tile` found to be inside the slice, and counts bytes
    // in a histogram of 256 entries.
    unsafe {
        kernel!(VP8LCollectColorBlueTransforms)(
            argb.as_ptr(),
            int(stride),
            int(width),
            int(height),
            green_to_blue,
            red_to_blue,
            histo.as_mut_ptr(),
        );
    }
}

/// `VP8LCollectColorRedTransforms`.
pub fn collect_color_red(
    argb: &[u32],
    stride: usize,
    width: usize,
    height: usize,
    green_to_red: i32,
    histo: &mut [u32; 256],
) {
    check_tile(argb, stride, width, height);
    // SAFETY: as for `collect_color_blue`.
    unsafe {
        kernel!(VP8LCollectColorRedTransforms)(
            argb.as_ptr(),
            int(stride),
            int(width),
            int(height),
            green_to_red,
            histo.as_mut_ptr(),
        );
    }
}

/// `VP8LExtraCost`, for a histogram of a multiple of eight entries.
pub fn extra_cost(population: &[u32]) -> u32 {
    assert!(population.len() >= 8 && population.len().is_multiple_of(8));
    // SAFETY: the function reads as many values as it is told, the length of
    // the slice, which is one that all its versions accept.
    unsafe { kernel!(VP8LExtraCost)(population.as_ptr(), int(population.len())) }
}

/// `VP8LCombinedShannonEntropy`.
pub fn combined_shannon_entropy(x: &[u32; 256], y: &[u32; 256]) -> u64 {
    // SAFETY: the function reads 256 values from each pointer.
    unsafe { kernel!(VP8LCombinedShannonEntropy)(x.as_ptr(), y.as_ptr()) }
}

/// `VP8LShannonEntropy`.
pub fn shannon_entropy(x: &[u32]) -> u64 {
    // SAFETY: the function reads as many values as it is told, the length of
    // the slice.
    unsafe { kernel!(VP8LShannonEntropy)(x.as_ptr(), int(x.len())) }
}

/// `VP8LBitsEntropyUnrefined`.
pub fn bits_entropy_unrefined(x: &[u32]) -> BitEntropy {
    let mut entropy = BitEntropy::default();
    // SAFETY: the function reads as many values as it is told, the length of
    // the slice, and writes a structure laid out as the C one. The kernels it
    // calls through pointers are set first.
    unsafe {
        VP8LEncDspInit();
        VP8LBitsEntropyUnrefined(x.as_ptr(), int(x.len()), &mut entropy);
    }
    entropy
}

/// `VP8LGetEntropyUnrefined`.
pub fn get_entropy_unrefined(x: &[u32]) -> (BitEntropy, Streaks) {
    assert!(!x.is_empty());
    let mut entropy = BitEntropy::default();
    let mut streaks = Streaks::default();
    // SAFETY: the function reads as many values as it is told, the length of
    // the slice, and at least one; it writes two structures laid out as the C
    // ones.
    unsafe {
        kernel!(VP8LGetEntropyUnrefined)(x.as_ptr(), int(x.len()), &mut entropy, &mut streaks);
    }
    (entropy, streaks)
}

/// `VP8LGetCombinedEntropyUnrefined`.
pub fn get_combined_entropy_unrefined(x: &[u32], y: &[u32]) -> (BitEntropy, Streaks) {
    assert!(!x.is_empty() && x.len() == y.len());
    let mut entropy = BitEntropy::default();
    let mut streaks = Streaks::default();
    // SAFETY: the function reads as many values from each pointer as it is
    // told, the length of both slices, and at least one; it writes two
    // structures laid out as the C ones.
    unsafe {
        kernel!(VP8LGetCombinedEntropyUnrefined)(
            x.as_ptr(),
            y.as_ptr(),
            int(x.len()),
            &mut entropy,
            &mut streaks,
        );
    }
    (entropy, streaks)
}

/// `VP8LVectorMismatch`.
pub fn vector_mismatch(a: &[u32], b: &[u32]) -> usize {
    assert_eq!(a.len(), b.len());
    // SAFETY: the function reads at most as many values from each pointer as
    // it is told, the length of both slices.
    let length = unsafe { kernel!(VP8LVectorMismatch)(a.as_ptr(), b.as_ptr(), int(a.len())) };
    usize::try_from(length).expect("a length")
}

/// `VP8LBundleColorMap`.
pub fn bundle_color_map(row: &[u8], xbits: u32) -> Vec<u32> {
    assert!(xbits <= 3);
    let mut dst = vec![0; row.len().div_ceil(1 << xbits)];
    // SAFETY: the function reads as many bytes as it is told, the length of
    // the slice, and writes one pixel for each `1 << xbits` of them, rounded
    // up, which is the length of the buffer.
    unsafe {
        kernel!(VP8LBundleColorMap)(
            row.as_ptr(),
            int(row.len()),
            xbits as c_int,
            dst.as_mut_ptr(),
        );
    }
    dst
}

/// One of `VP8LPredictorsSub`. `input` holds the pixel before the run and the
/// run; `upper` the row above from the pixel before the run to the one after
/// it.
pub fn predictor_sub(mode: usize, input: &[u32], upper: &[u32]) -> Vec<u32> {
    let num_pixels = input.len() - 1;
    assert_eq!(upper.len(), num_pixels + 2);
    let mut out = vec![0; num_pixels];
    // SAFETY: the kernels read the run and the pixel before it, and the row
    // above from one pixel before the run to one after it. The pointers are to
    // the second value of slices that hold exactly those. They write the run's
    // length of pixels, the length of the buffer.
    unsafe {
        kernel!(VP8LPredictorsSub[mode])(
            input.as_ptr().add(1),
            upper.as_ptr().add(1),
            int(num_pixels),
            out.as_mut_ptr(),
        );
    }
    out
}

unsafe extern "C" {
    fn VP8LResidualImage(
        width: c_int,
        height: c_int,
        min_bits: c_int,
        max_bits: c_int,
        low_effort: c_int,
        argb: *mut u32,
        argb_scratch: *mut u32,
        image: *mut u32,
        near_lossless: c_int,
        exact: c_int,
        used_subtract_green: c_int,
        pic: *const sys::WebPPicture,
        percent_range: c_int,
        percent: *mut c_int,
        best_bits: *mut c_int,
    ) -> c_int;
    fn VP8LColorSpaceTransform(
        width: c_int,
        height: c_int,
        bits: c_int,
        quality: c_int,
        argb: *mut u32,
        image: *mut u32,
        pic: *const sys::WebPPicture,
        percent_range: c_int,
        percent: *mut c_int,
        best_bits: *mut c_int,
    ) -> c_int;
}

/// A picture without pixels, which the functions above use only to report
/// errors and progress.
fn empty_picture() -> sys::WebPPicture {
    sys::WebPPicture::new().expect("the version of libwebp is that of the bindings")
}

/// The number of tiles of `1 << bits` pixels that cover an image.
fn tiles(width: usize, height: usize, bits: u32) -> usize {
    assert!((2..=9).contains(&bits));
    width.div_ceil(1 << bits) * height.div_ceil(1 << bits)
}

/// `VP8LResidualImage`: turns an image into residuals, and returns the image
/// of the predictors and its sampling.
#[allow(clippy::too_many_arguments)]
pub fn residual_image(
    width: usize,
    height: usize,
    min_bits: u32,
    max_bits: u32,
    low_effort: bool,
    argb: &mut [u32],
    near_lossless_quality: u8,
    exact: bool,
    used_subtract_green: bool,
) -> (Vec<u32>, u32) {
    assert!(width > 0 && height > 0 && min_bits <= max_bits);
    assert!(near_lossless_quality <= 100);
    assert_eq!(argb.len(), width * height);
    let mut image = vec![0; tiles(width, height, min_bits)];
    // Two rows of one more pixel than the image, and two of a byte per pixel.
    let mut scratch = vec![0; (width + 1) * 2 + (width * 2).div_ceil(4)];
    let (mut percent, mut best_bits) = (0, 0);
    // SAFETY: the image has the size that is passed, the scratch buffer the
    // one that `AllocateTransformBuffer` gives it, and the result at most as
    // many tiles as the smallest sampling. The kernels are set, those of the
    // decoder included, since the function calls the predictors of both.
    let ok = unsafe {
        VP8LEncDspInit();
        VP8LDspInit();
        VP8LResidualImage(
            int(width),
            int(height),
            min_bits as c_int,
            max_bits as c_int,
            low_effort.into(),
            argb.as_mut_ptr(),
            scratch.as_mut_ptr(),
            image.as_mut_ptr(),
            near_lossless_quality.into(),
            exact.into(),
            used_subtract_green.into(),
            &empty_picture(),
            0,
            &mut percent,
            &mut best_bits,
        )
    };
    assert_ne!(ok, 0, "libwebp is out of memory");
    let best_bits = best_bits as u32;
    image.truncate(tiles(width, height, best_bits));
    (image, best_bits)
}

/// `VP8LColorSpaceTransform`: applies the cross-colour transform to an image,
/// and returns the image of the multipliers and its sampling.
pub fn color_space_transform(
    width: usize,
    height: usize,
    bits: u32,
    quality: i32,
    argb: &mut [u32],
) -> (Vec<u32>, u32) {
    assert!(width > 0 && height > 0 && (0..=100).contains(&quality));
    assert_eq!(argb.len(), width * height);
    let mut image = vec![0; tiles(width, height, bits)];
    let (mut percent, mut best_bits) = (0, 0);
    // SAFETY: the image has the size that is passed and the result one element
    // for each of its tiles. The kernels are set.
    let ok = unsafe {
        VP8LEncDspInit();
        VP8LColorSpaceTransform(
            int(width),
            int(height),
            bits as c_int,
            quality,
            argb.as_mut_ptr(),
            image.as_mut_ptr(),
            &empty_picture(),
            0,
            &mut percent,
            &mut best_bits,
        )
    };
    assert_ne!(ok, 0, "libwebp has no progress hook to stop it");
    let best_bits = best_bits as u32;
    image.truncate(tiles(width, height, best_bits));
    (image, best_bits)
}
