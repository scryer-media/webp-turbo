//! Calls into libwebp for comparing the lossy encoder and its kernels.
//!
//! The kernels are the ones libwebp picks for this CPU. Buffers have the
//! encoder's stride of 32 bytes unless stated otherwise, and every function
//! checks that the slices it is given cover what libwebp may touch.

use std::ffi::{c_double, c_int};
use std::ptr::{null, null_mut};

/// The stride of libwebp's work buffers.
pub const BPS: usize = 32;

/// `VP8Matrix`: the quantiser of one plane type.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct Matrix {
    /// Quantiser steps.
    pub q: [u16; 16],
    /// Reciprocals.
    pub iq: [u16; 16],
    /// Rounding bias.
    pub bias: [u32; 16],
    /// Dead zones.
    pub zthresh: [u32; 16],
    /// Sharpening offsets.
    pub sharpen: [u16; 16],
}

#[repr(C)]
#[derive(Default)]
struct Histogram {
    max_value: c_int,
    last_non_zero: c_int,
}

#[repr(C)]
struct Residual {
    first: c_int,
    last: c_int,
    coeffs: *const i16,
    coeff_type: c_int,
    prob: *const [[u8; 11]; 3],
    stats: *mut u32,
    costs: *const [*const u16; 3],
}

type Metric = unsafe extern "C" fn(*const u8, *const u8) -> c_int;
type WMetric = unsafe extern "C" fn(*const u8, *const u8, *const u16) -> c_int;
type Fdct = unsafe extern "C" fn(*const u8, *const u8, *mut i16);
type Wht = unsafe extern "C" fn(*const i16, *mut i16);
type IntraPreds = unsafe extern "C" fn(*mut u8, *const u8, *const u8);
type Quantize = unsafe extern "C" fn(*mut i16, *mut i16, *const Matrix) -> c_int;
type LumaFilter = unsafe extern "C" fn(*mut u8, c_int, c_int, c_int, c_int);
type ChromaFilter = unsafe extern "C" fn(*mut u8, *mut u8, c_int, c_int, c_int, c_int);
type SimpleFilter = unsafe extern "C" fn(*mut u8, c_int, c_int);
type SsimGet = unsafe extern "C" fn(*const u8, c_int, *const u8, c_int) -> c_double;
type SsimGetClipped = unsafe extern "C" fn(
    *const u8,
    c_int,
    *const u8,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
) -> c_double;

unsafe extern "C" {
    fn VP8DspInit();
    fn VP8EncDspInit();
    fn VP8EncDspCostInit();
    fn VP8SSIMDspInit();

    static mut VP8ITransform: Option<unsafe extern "C" fn(*const u8, *const i16, *mut u8, c_int)>;
    static mut VP8FTransform: Option<Fdct>;
    static mut VP8FTransform2: Option<Fdct>;
    static mut VP8FTransformWHT: Option<Wht>;
    static mut VP8TransformWHT: Option<Wht>;
    static mut VP8EncPredLuma4: Option<unsafe extern "C" fn(*mut u8, *const u8)>;
    static mut VP8EncPredLuma16: Option<IntraPreds>;
    static mut VP8EncPredChroma8: Option<IntraPreds>;
    static mut VP8SSE16x16: Option<Metric>;
    static mut VP8SSE16x8: Option<Metric>;
    static mut VP8SSE8x8: Option<Metric>;
    static mut VP8SSE4x4: Option<Metric>;
    static mut VP8TDisto4x4: Option<WMetric>;
    static mut VP8TDisto16x16: Option<WMetric>;
    static mut VP8Mean16x4: Option<unsafe extern "C" fn(*const u8, *mut u32)>;
    static mut VP8EncQuantizeBlock: Option<Quantize>;
    static mut VP8EncQuantize2Blocks: Option<Quantize>;
    static mut VP8EncQuantizeBlockWHT: Option<Quantize>;
    static mut VP8CollectHistogram:
        Option<unsafe extern "C" fn(*const u8, *const u8, c_int, c_int, *mut Histogram)>;
    static mut VP8GetResidualCost: Option<unsafe extern "C" fn(c_int, *const Residual) -> c_int>;
    static mut VP8SetResidualCoeffs: Option<unsafe extern "C" fn(*const i16, *mut Residual)>;
    static mut VP8SSIMGet: Option<SsimGet>;
    static mut VP8SSIMGetClipped: Option<SsimGetClipped>;
    static mut VP8AccumulateSSE: Option<unsafe extern "C" fn(*const u8, *const u8, c_int) -> u32>;
    static mut VP8SimpleVFilter16i: Option<SimpleFilter>;
    static mut VP8SimpleHFilter16i: Option<SimpleFilter>;
    static mut VP8VFilter16i: Option<LumaFilter>;
    static mut VP8HFilter16i: Option<LumaFilter>;
    static mut VP8VFilter8i: Option<ChromaFilter>;
    static mut VP8HFilter8i: Option<ChromaFilter>;
}

fn init() {
    // SAFETY: the init functions take no arguments and synchronise themselves;
    // after the first call they do not write the pointers again.
    unsafe {
        VP8DspInit();
        VP8EncDspInit();
        VP8EncDspCostInit();
        VP8SSIMDspInit();
    }
}

/// Reads one of libwebp's function pointers.
macro_rules! kernel {
    ($name:ident) => {{
        init();
        // SAFETY: `init` has filled the pointer and nothing writes it again.
        unsafe { (&raw const $name).read() }.expect(stringify!($name))
    }};
}

/// The number of bytes a `w` by `h` block spans in a work buffer.
fn span(w: usize, h: usize) -> usize {
    (h - 1) * BPS + w
}

/// `VP8ITransform`.
pub fn itransform(reference: &[u8], input: &[i16], dst: &mut [u8], do_two: bool) {
    // The vector versions load and store 8 bytes a row.
    assert!(reference.len() >= span(8, 4) && dst.len() >= span(8, 4));
    assert!(input.len() >= if do_two { 32 } else { 16 });
    let f = kernel!(VP8ITransform);
    // SAFETY: the lengths were checked above.
    unsafe {
        f(
            reference.as_ptr(),
            input.as_ptr(),
            dst.as_mut_ptr(),
            do_two.into(),
        );
    }
}

/// `VP8FTransform`, or `VP8FTransform2` for two blocks.
pub fn ftransform(src: &[u8], reference: &[u8], out: &mut [i16], two: bool) {
    assert!(src.len() >= span(16, 4) && reference.len() >= span(16, 4));
    assert!(out.len() >= if two { 32 } else { 16 });
    let f = if two {
        kernel!(VP8FTransform2)
    } else {
        kernel!(VP8FTransform)
    };
    // SAFETY: the lengths were checked above.
    unsafe { f(src.as_ptr(), reference.as_ptr(), out.as_mut_ptr()) }
}

/// `VP8FTransformWHT`.
pub fn ftransform_wht(input: &[i16; 256], out: &mut [i16; 16]) {
    let f = kernel!(VP8FTransformWHT);
    // SAFETY: the arrays have the sizes libwebp documents.
    unsafe { f(input.as_ptr(), out.as_mut_ptr()) }
}

/// `VP8TransformWHT`.
pub fn transform_wht(input: &[i16; 16], out: &mut [i16; 256]) {
    let f = kernel!(VP8TransformWHT);
    // SAFETY: the arrays have the sizes libwebp documents.
    unsafe { f(input.as_ptr(), out.as_mut_ptr()) }
}

/// The size of libwebp's prediction buffer.
pub const PRED_SIZE: usize = 56 * BPS;

/// `VP8EncPredLuma4`. The four left samples from the bottom up, the top-left
/// one and eight top samples, followed by three spare bytes.
pub fn pred_luma4(dst: &mut [u8; PRED_SIZE], edge: &[u8; 16]) {
    let f = kernel!(VP8EncPredLuma4);
    // SAFETY: the predictions stay inside the prediction buffer; libwebp reads
    // from `top[-5]` to at most `top[10]`.
    unsafe { f(dst.as_mut_ptr(), edge.as_ptr().add(5)) }
}

fn intra(
    f: IntraPreds,
    dst: &mut [u8; PRED_SIZE],
    left: Option<&[u8; 32]>,
    top: Option<&[u8; 32]>,
) {
    // SAFETY: the predictions stay inside the prediction buffer; `left[-1]` is
    // the first byte, and at most 16 samples of `top` and 25 of `left` are read.
    unsafe {
        f(
            dst.as_mut_ptr(),
            left.map_or(null(), |l| l.as_ptr().add(1)),
            top.map_or(null(), |t| t.as_ptr()),
        );
    }
}

/// `VP8EncPredLuma16`. `left[0]` is the top-left sample.
pub fn pred_luma16(dst: &mut [u8; PRED_SIZE], left: Option<&[u8; 32]>, top: Option<&[u8; 32]>) {
    intra(kernel!(VP8EncPredLuma16), dst, left, top);
}

/// `VP8EncPredChroma8`. `left[0]` is U's top-left sample and `left[16]` V's.
pub fn pred_chroma8(dst: &mut [u8; PRED_SIZE], left: Option<&[u8; 32]>, top: Option<&[u8; 32]>) {
    intra(kernel!(VP8EncPredChroma8), dst, left, top);
}

/// `VP8SSE16x16`, `VP8SSE16x8`, `VP8SSE8x8` or `VP8SSE4x4`.
pub fn sse(a: &[u8], b: &[u8], w: usize, h: usize) -> i32 {
    assert!(a.len() >= span(16, h) && b.len() >= span(16, h));
    let f = match (w, h) {
        (16, 16) => kernel!(VP8SSE16x16),
        (16, 8) => kernel!(VP8SSE16x8),
        (8, 8) => kernel!(VP8SSE8x8),
        (4, 4) => kernel!(VP8SSE4x4),
        _ => panic!("no metric for {w}x{h}"),
    };
    // SAFETY: the lengths were checked above.
    unsafe { f(a.as_ptr(), b.as_ptr()) }
}

/// `VP8TDisto16x16` or `VP8TDisto4x4`.
pub fn tdisto(a: &[u8], b: &[u8], w: &[u16; 16], whole: bool) -> i32 {
    assert!(a.len() >= span(16, 16) && b.len() >= span(16, 16));
    let f = if whole {
        kernel!(VP8TDisto16x16)
    } else {
        kernel!(VP8TDisto4x4)
    };
    // SAFETY: the lengths were checked above.
    unsafe { f(a.as_ptr(), b.as_ptr(), w.as_ptr()) }
}

/// `VP8Mean16x4`.
pub fn mean16x4(reference: &[u8]) -> [u32; 4] {
    assert!(reference.len() >= span(16, 4));
    let mut dc = [0; 4];
    let f = kernel!(VP8Mean16x4);
    // SAFETY: the length was checked above and `dc` has four elements.
    unsafe { f(reference.as_ptr(), dc.as_mut_ptr()) };
    dc
}

/// `VP8EncQuantizeBlock`, or `VP8EncQuantizeBlockWHT`.
pub fn quantize_block(input: &mut [i16; 16], out: &mut [i16; 16], m: &Matrix, wht: bool) -> bool {
    let f = if wht {
        kernel!(VP8EncQuantizeBlockWHT)
    } else {
        kernel!(VP8EncQuantizeBlock)
    };
    // SAFETY: the arrays have the sizes libwebp documents.
    unsafe { f(input.as_mut_ptr(), out.as_mut_ptr(), m) != 0 }
}

/// `VP8EncQuantize2Blocks`.
pub fn quantize2_blocks(input: &mut [i16; 32], out: &mut [i16; 32], m: &Matrix) -> u32 {
    let f = kernel!(VP8EncQuantize2Blocks);
    // SAFETY: the arrays have the sizes libwebp documents.
    unsafe { f(input.as_mut_ptr(), out.as_mut_ptr(), m) as u32 }
}

/// `VP8CollectHistogram`: the largest bin and the last bin that is not empty.
pub fn collect_histogram(reference: &[u8], pred: &[u8], start: usize, end: usize) -> (i32, i32) {
    assert!(reference.len() >= BPS * 16 && pred.len() >= BPS * 16);
    assert!(start <= end && end <= 24);
    let mut histogram = Histogram::default();
    let f = kernel!(VP8CollectHistogram);
    // SAFETY: the 16 luma blocks lie in the first 16 rows and the 8 chroma
    // blocks in the first 8, checked above.
    unsafe {
        f(
            reference.as_ptr(),
            pred.as_ptr(),
            start as c_int,
            end as c_int,
            &mut histogram,
        );
    }
    (histogram.max_value, histogram.last_non_zero)
}

/// `VP8SetResidualCoeffs` followed by `VP8GetResidualCost`: the index of the
/// last non-zero coefficient and the cost. `costs` is indexed by band.
pub fn residual_cost(
    ctx0: usize,
    first: usize,
    coeffs: &[i16; 16],
    prob: &[[[u8; 11]; 3]; 8],
    costs: &[[[u16; 68]; 3]; 8],
) -> (i32, i32) {
    const BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];
    assert!(ctx0 < 3 && first < 2 && (first == 0 || coeffs[0] == 0));
    assert!(coeffs.iter().all(|c| c.unsigned_abs() < 2048));
    let remapped = BANDS.map(|b| [0, 1, 2].map(|ctx| costs[b][ctx].as_ptr()));
    let mut residual = Residual {
        first: first as c_int,
        last: -1,
        coeffs: null(),
        coeff_type: 0,
        prob: prob.as_ptr(),
        stats: null_mut(),
        costs: remapped.as_ptr(),
    };
    let set = kernel!(VP8SetResidualCoeffs);
    let get = kernel!(VP8GetResidualCost);
    // SAFETY: the tables outlive the calls and have libwebp's dimensions, the
    // levels are in range, and neither function touches `stats`.
    unsafe {
        set(coeffs.as_ptr(), &mut residual);
        let cost = get(ctx0 as c_int, &residual);
        (residual.last, cost)
    }
}

/// `VP8SSIMGet`.
pub fn ssim_get(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> f64 {
    assert!(src1.len() >= 6 * stride1 + 8 && src2.len() >= 6 * stride2 + 8);
    let f = kernel!(VP8SSIMGet);
    // SAFETY: the 7x7 windows, read 8 bytes at a time, were checked above.
    unsafe {
        f(
            src1.as_ptr(),
            stride1 as c_int,
            src2.as_ptr(),
            stride2 as c_int,
        )
    }
}

/// `VP8SSIMGetClipped` for two `w` by `h` pictures without padding.
pub fn ssim_get_clipped(src1: &[u8], src2: &[u8], xo: usize, yo: usize, w: usize, h: usize) -> f64 {
    assert!(src1.len() >= w * h && src2.len() >= w * h && xo < w && yo < h);
    let f = kernel!(VP8SSIMGetClipped);
    // SAFETY: the window is clipped to the pictures, whose sizes were checked.
    unsafe {
        f(
            src1.as_ptr(),
            w as c_int,
            src2.as_ptr(),
            w as c_int,
            xo as c_int,
            yo as c_int,
            w as c_int,
            h as c_int,
        )
    }
}

/// `VP8AccumulateSSE`.
pub fn accumulate_sse(src1: &[u8], src2: &[u8]) -> u32 {
    assert!(src1.len() == src2.len() && src1.len() <= 65535);
    let f = kernel!(VP8AccumulateSSE);
    // SAFETY: both slices have the length that is passed.
    unsafe { f(src1.as_ptr(), src2.as_ptr(), src1.len() as c_int) }
}

/// The loop filters over inner edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InnerFilter {
    /// `VP8SimpleVFilter16i`.
    SimpleV16,
    /// `VP8SimpleHFilter16i`.
    SimpleH16,
    /// `VP8VFilter16i`.
    V16,
    /// `VP8HFilter16i`.
    H16,
    /// `VP8VFilter8i`, on U at offset 0 and V at offset 8.
    V8,
    /// `VP8HFilter8i`, on U at offset 0 and V at offset 8.
    H8,
}

/// Applies `filter` to the macroblock at the start of `p`. The simple filters
/// use `thresh` only.
pub fn inner_filter(filter: InnerFilter, p: &mut [u8], thresh: i32, ithresh: i32, hev: i32) {
    assert!(p.len() >= 16 * BPS);
    let stride = BPS as c_int;
    let p = p.as_mut_ptr();
    let simple = |f: SimpleFilter| {
        // SAFETY: the filters stay inside the 16 rows checked above, because
        // they reach at most four samples to either side of an inner edge.
        unsafe { f(p, stride, thresh) }
    };
    let luma = |f: LumaFilter| {
        // SAFETY: as above.
        unsafe { f(p, stride, thresh, ithresh, hev) }
    };
    let chroma = |f: ChromaFilter| {
        // SAFETY: as above; V lies in the same rows as U, 8 bytes on.
        unsafe { f(p, p.add(8), stride, thresh, ithresh, hev) }
    };
    match filter {
        InnerFilter::SimpleV16 => simple(kernel!(VP8SimpleVFilter16i)),
        InnerFilter::SimpleH16 => simple(kernel!(VP8SimpleHFilter16i)),
        InnerFilter::V16 => luma(kernel!(VP8VFilter16i)),
        InnerFilter::H16 => luma(kernel!(VP8HFilter16i)),
        InnerFilter::V8 => chroma(kernel!(VP8VFilter8i)),
        InnerFilter::H8 => chroma(kernel!(VP8HFilter8i)),
    }
}
