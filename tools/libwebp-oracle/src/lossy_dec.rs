//! Calls into libwebp for comparing the lossy decoder and its kernels.
//!
//! The kernels are the ones libwebp picks for the running CPU. The buffers
//! given to them must leave a margin around what a kernel touches; the calls
//! panic when they do not.

use std::ffi::c_int;
use std::sync::Once;
use std::sync::atomic::{AtomicPtr, Ordering};

type Idct2 = unsafe extern "C" fn(*const i16, *mut u8, c_int);
type Idct = unsafe extern "C" fn(*const i16, *mut u8);
type Wht = unsafe extern "C" fn(*const i16, *mut i16);
type Pred = unsafe extern "C" fn(*mut u8);
type Simple = unsafe extern "C" fn(*mut u8, c_int, c_int);
type Luma = unsafe extern "C" fn(*mut u8, c_int, c_int, c_int, c_int);
type Chroma = unsafe extern "C" fn(*mut u8, *mut u8, c_int, c_int, c_int, c_int);
type Upsample = unsafe extern "C" fn(
    *const u8,
    *const u8,
    *const u8,
    *const u8,
    *const u8,
    *const u8,
    *mut u8,
    *mut u8,
    c_int,
);
type Sample = unsafe extern "C" fn(*const u8, *const u8, *const u8, *mut u8, c_int);

// The declarations of libwebp's src/dsp/dsp.h.
unsafe extern "C" {
    fn VP8DspInit();
    fn WebPInitUpsamplers();
    fn WebPInitSamplers();

    static mut VP8Transform: Option<Idct2>;
    static mut VP8TransformAC3: Option<Idct>;
    static mut VP8TransformUV: Option<Idct>;
    static mut VP8TransformDC: Option<Idct>;
    static mut VP8TransformDCUV: Option<Idct>;
    static mut VP8TransformWHT: Option<Wht>;

    static mut VP8PredLuma16: [Option<Pred>; 7];
    static mut VP8PredChroma8: [Option<Pred>; 7];
    static mut VP8PredLuma4: [Option<Pred>; 10];

    static mut VP8SimpleVFilter16: Option<Simple>;
    static mut VP8SimpleHFilter16: Option<Simple>;
    static mut VP8SimpleVFilter16i: Option<Simple>;
    static mut VP8SimpleHFilter16i: Option<Simple>;
    static mut VP8VFilter16: Option<Luma>;
    static mut VP8HFilter16: Option<Luma>;
    static mut VP8VFilter16i: Option<Luma>;
    static mut VP8HFilter16i: Option<Luma>;
    static mut VP8VFilter8: Option<Chroma>;
    static mut VP8HFilter8: Option<Chroma>;
    static mut VP8VFilter8i: Option<Chroma>;
    static mut VP8HFilter8i: Option<Chroma>;

    static mut WebPUpsamplers: [Option<Upsample>; 13];
    static mut WebPSamplers: [Option<Sample>; 13];
}

fn init() {
    static INIT: Once = Once::new();
    // SAFETY: the initialisers take no arguments and may be called from any
    // thread.
    INIT.call_once(|| unsafe {
        VP8DspInit();
        WebPInitUpsamplers();
        WebPInitSamplers();
    });
}

/// Reads one of libwebp's function pointers.
macro_rules! kernel {
    ($($place:tt)+) => {{
        init();
        // SAFETY: `init` has set the pointer, and nothing changes it after.
        unsafe { (&raw const $($place)+).read() }.expect("libwebp sets every kernel")
    }};
}

/// The bytes no libwebp kernel reads beyond, on either side of its block, and
/// more than any of them does.
const MARGIN: usize = 32 + 1;

/// The first pixel of a block of `rows` rows of up to 16 pixels.
fn block(buf: &mut [u8], off: usize, stride: usize, rows: usize) -> *mut u8 {
    assert!(off >= MARGIN && off + rows * stride + MARGIN <= buf.len());
    buf[off..].as_mut_ptr()
}

/// The first pixel after an edge the filters may read four rows or columns
/// ahead of.
fn edge(buf: &mut [u8], off: usize, stride: usize) -> *mut u8 {
    assert!(off >= 4 * stride);
    block(buf, off, stride, 16)
}

/// `VP8Transform`, on one block.
pub fn transform_one(coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
    let dst = block(dst, off, 32, 4);
    let kernel = kernel!(VP8Transform);
    // SAFETY: `block` checked the space, and one block of coefficients is
    // read.
    unsafe { kernel(coeffs.as_ptr(), dst, 0) }
}

/// `VP8TransformAC3`.
pub fn transform_ac3(coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
    let dst = block(dst, off, 32, 4);
    let kernel = kernel!(VP8TransformAC3);
    // SAFETY: as in `transform_one`.
    unsafe { kernel(coeffs.as_ptr(), dst) }
}

/// `VP8TransformDC`.
pub fn transform_dc(coeffs: &[i16; 16], dst: &mut [u8], off: usize) {
    let dst = block(dst, off, 32, 4);
    let kernel = kernel!(VP8TransformDC);
    // SAFETY: as in `transform_one`.
    unsafe { kernel(coeffs.as_ptr(), dst) }
}

/// `VP8TransformUV`.
pub fn transform_uv(coeffs: &[i16; 64], dst: &mut [u8], off: usize) {
    let dst = block(dst, off, 32, 8);
    let kernel = kernel!(VP8TransformUV);
    // SAFETY: `block` checked the space, and four blocks of coefficients are
    // read.
    unsafe { kernel(coeffs.as_ptr(), dst) }
}

/// `VP8TransformDCUV`.
pub fn transform_dc_uv(coeffs: &[i16; 64], dst: &mut [u8], off: usize) {
    let dst = block(dst, off, 32, 8);
    let kernel = kernel!(VP8TransformDCUV);
    // SAFETY: as in `transform_uv`.
    unsafe { kernel(coeffs.as_ptr(), dst) }
}

/// `VP8TransformWHT`.
pub fn transform_wht(coeffs: &[i16; 16], out: &mut [i16; 256]) {
    let kernel = kernel!(VP8TransformWHT);
    // SAFETY: sixteen coefficients are read and every sixteenth of 256
    // written.
    unsafe { kernel(coeffs.as_ptr(), out.as_mut_ptr()) }
}

/// `VP8PredLuma4[mode]`.
pub fn pred_luma4(mode: usize, buf: &mut [u8], off: usize) {
    let dst = block(buf, off, 32, 4);
    let kernel = kernel!(VP8PredLuma4[mode]);
    // SAFETY: `block` checked the block, the row above and the left column.
    unsafe { kernel(dst) }
}

/// `VP8PredLuma16[mode]`.
pub fn pred_luma16(mode: usize, buf: &mut [u8], off: usize) {
    let dst = block(buf, off, 32, 16);
    let kernel = kernel!(VP8PredLuma16[mode]);
    // SAFETY: as in `pred_luma4`.
    unsafe { kernel(dst) }
}

/// `VP8PredChroma8[mode]`.
pub fn pred_chroma8(mode: usize, buf: &mut [u8], off: usize) {
    let dst = block(buf, off, 32, 8);
    let kernel = kernel!(VP8PredChroma8[mode]);
    // SAFETY: as in `pred_luma4`.
    unsafe { kernel(dst) }
}

/// The simple loop filters.
#[derive(Clone, Copy, Debug)]
pub enum SimpleFilter {
    /// `VP8SimpleVFilter16`.
    V16,
    /// `VP8SimpleHFilter16`.
    H16,
    /// `VP8SimpleVFilter16i`.
    V16i,
    /// `VP8SimpleHFilter16i`.
    H16i,
}

/// Runs a simple loop filter on the macroblock at `off`.
pub fn simple_filter(filter: SimpleFilter, buf: &mut [u8], off: usize, stride: usize, thresh: i32) {
    let kernel = match filter {
        SimpleFilter::V16 => kernel!(VP8SimpleVFilter16),
        SimpleFilter::H16 => kernel!(VP8SimpleHFilter16),
        SimpleFilter::V16i => kernel!(VP8SimpleVFilter16i),
        SimpleFilter::H16i => kernel!(VP8SimpleHFilter16i),
    };
    let p = edge(buf, off, stride);
    // SAFETY: `edge` checked the macroblock and the pixels ahead of it.
    unsafe { kernel(p, stride as c_int, thresh) }
}

/// The complex luma loop filters.
#[derive(Clone, Copy, Debug)]
pub enum LumaFilter {
    /// `VP8VFilter16`.
    V16,
    /// `VP8HFilter16`.
    H16,
    /// `VP8VFilter16i`.
    V16i,
    /// `VP8HFilter16i`.
    H16i,
}

/// Runs a complex loop filter on the luma macroblock at `off`.
pub fn luma_filter(
    filter: LumaFilter,
    buf: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let kernel = match filter {
        LumaFilter::V16 => kernel!(VP8VFilter16),
        LumaFilter::H16 => kernel!(VP8HFilter16),
        LumaFilter::V16i => kernel!(VP8VFilter16i),
        LumaFilter::H16i => kernel!(VP8HFilter16i),
    };
    let p = edge(buf, off, stride);
    // SAFETY: `edge` checked the macroblock and the pixels ahead of it.
    unsafe { kernel(p, stride as c_int, thresh, ithresh, hev_thresh) }
}

/// The complex chroma loop filters.
#[derive(Clone, Copy, Debug)]
pub enum ChromaFilter {
    /// `VP8VFilter8`.
    V8,
    /// `VP8HFilter8`.
    H8,
    /// `VP8VFilter8i`.
    V8i,
    /// `VP8HFilter8i`.
    H8i,
}

/// Runs a complex loop filter on the chroma blocks at `off` of both planes.
#[allow(clippy::too_many_arguments)]
pub fn chroma_filter(
    filter: ChromaFilter,
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let kernel = match filter {
        ChromaFilter::V8 => kernel!(VP8VFilter8),
        ChromaFilter::H8 => kernel!(VP8HFilter8),
        ChromaFilter::V8i => kernel!(VP8VFilter8i),
        ChromaFilter::H8i => kernel!(VP8HFilter8i),
    };
    let (u, v) = (edge(u, off, stride), edge(v, off, stride));
    // SAFETY: `edge` checked the blocks and the pixels ahead of them.
    unsafe { kernel(u, v, stride as c_int, thresh, ithresh, hev_thresh) }
}

/// A layout of output pixels.
#[derive(Clone, Copy, Debug)]
pub enum Layout {
    /// `MODE_RGB`.
    Rgb = 0,
    /// `MODE_RGBA`.
    Rgba = 1,
    /// `MODE_BGR`.
    Bgr = 2,
    /// `MODE_BGRA`.
    Bgra = 3,
    /// `MODE_ARGB`.
    Argb = 4,
}

impl Layout {
    fn bytes(self) -> usize {
        match self {
            Layout::Rgb | Layout::Bgr => 3,
            Layout::Rgba | Layout::Bgra | Layout::Argb => 4,
        }
    }
}

/// `WebPUpsamplers[layout]`: the pixels of the top row, and of the bottom one
/// when there is one.
pub fn upsample_line_pair(
    layout: Layout,
    top_y: &[u8],
    bottom_y: Option<&[u8]>,
    top_u: &[u8],
    top_v: &[u8],
    cur_u: &[u8],
    cur_v: &[u8],
) -> (Vec<u8>, Vec<u8>) {
    let len = top_y.len();
    assert!(len > 0 && bottom_y.is_none_or(|y| y.len() == len));
    for chroma in [top_u, top_v, cur_u, cur_v] {
        assert!(chroma.len() >= len.div_ceil(2));
    }
    let mut top = vec![0; len * layout.bytes()];
    let mut bottom = vec![0; if bottom_y.is_some() { top.len() } else { 0 }];
    let kernel = kernel!(WebPUpsamplers[layout as usize]);
    // SAFETY: the rows have the lengths `len` asks for, checked above, and a
    // null bottom row means there is none.
    unsafe {
        kernel(
            top_y.as_ptr(),
            bottom_y.map_or(std::ptr::null(), <[u8]>::as_ptr),
            top_u.as_ptr(),
            top_v.as_ptr(),
            cur_u.as_ptr(),
            cur_v.as_ptr(),
            top.as_mut_ptr(),
            if bottom_y.is_some() {
                bottom.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            },
            len as c_int,
        );
    }
    (top, bottom)
}

/// `WebPSamplers[layout]`.
pub fn sample_row(layout: Layout, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
    let len = y.len();
    assert!(u.len() >= len.div_ceil(2) && v.len() >= len.div_ceil(2));
    let mut dst = vec![0; len * layout.bytes()];
    let kernel = kernel!(WebPSamplers[layout as usize]);
    // SAFETY: the rows have the lengths `len` asks for, checked above.
    unsafe {
        kernel(
            y.as_ptr(),
            u.as_ptr(),
            v.as_ptr(),
            dst.as_mut_ptr(),
            len as c_int,
        );
    }
    dst
}

/// `WEBP_TRANSFORM_AC3_MUL1` of libwebp's src/dsp/dsp.h.
fn mul1(a: i32) -> i32 {
    (a.wrapping_mul(20091) >> 16) + a
}

/// `WEBP_TRANSFORM_AC3_MUL2` of libwebp's src/dsp/dsp.h.
fn mul2(a: i32) -> i32 {
    a.wrapping_mul(35468) >> 16
}

/// `TransformOne_C` of libwebp's src/dsp/dec.c.
///
/// # Safety
///
/// Sixteen coefficients are readable at `input`, and four rows of four bytes,
/// 32 apart, are readable and writable at `dst`.
unsafe fn transform_one_c(input: *const i16, dst: *mut u8) {
    // SAFETY: the caller guarantees the coefficients, and arrays of them are
    // aligned as one is.
    let input = unsafe { *input.cast::<[i16; 16]>() }.map(i32::from);
    let pass = |[i0, i4, i8, i12]: [i32; 4]| {
        let (a, b) = (i0 + i8, i0 - i8);
        let (c, d) = (mul2(i4) - mul1(i12), mul1(i4) + mul2(i12));
        [a + d, b + c, b - c, a - d]
    };
    let columns: [[i32; 4]; 4] =
        std::array::from_fn(|i| pass([input[i], input[4 + i], input[8 + i], input[12 + i]]));
    for y in 0..4 {
        let row = columns.map(|column| column[y]);
        let row = pass([row[0] + 4, row[1], row[2], row[3]]);
        for (x, value) in row.into_iter().enumerate() {
            // SAFETY: `x` and `y` are below 4; the caller guarantees the rows.
            unsafe {
                let p = dst.add(32 * y + x);
                *p = (i32::from(*p) + (value >> 3)).clamp(0, 255) as u8;
            }
        }
    }
}

/// `TransformTwo_C` of libwebp's src/dsp/dec.c.
unsafe extern "C" fn transform_two_c(input: *const i16, dst: *mut u8, do_two: c_int) {
    // SAFETY: libwebp gives one block, and a second beside it if `do_two`.
    unsafe {
        transform_one_c(input, dst);
        if do_two != 0 {
            transform_one_c(input.add(16), dst.add(4));
        }
    }
}

/// `TransformAC3_C` of libwebp's src/dsp/dec.c. It gives what the full
/// transform gives when only coefficients 0, 1 and 4 are read.
unsafe extern "C" fn transform_ac3_c(input: *const i16, dst: *mut u8) {
    let mut coeffs = [0; 16];
    for i in [0, 1, 4] {
        // SAFETY: libwebp gives sixteen coefficients.
        coeffs[i] = unsafe { *input.add(i) };
    }
    // SAFETY: `coeffs` is sixteen values, and libwebp gives the block.
    unsafe { transform_one_c(coeffs.as_ptr(), dst) }
}

/// Makes libwebp decode with the inverse transforms of its C code from here on,
/// in the whole process.
///
/// Coefficients outside the range of a valid stream make libwebp's own vector
/// transforms saturate (NEON) or wrap (SSE2) where the C code does not, so that
/// what it decodes a damaged file to depends on the CPU. With these it does
/// not. For other files they change nothing.
pub fn use_c_transforms() {
    static INSTALL: Once = Once::new();
    init();
    INSTALL.call_once(|| {
        let two: Idct2 = transform_two_c;
        let ac3: Idct = transform_ac3_c;
        // SAFETY: both are aligned, live function pointers of libwebp's, set
        // by `init`, which does not set them again. Another thread may be
        // decoding: the stores are atomic, and it calls the old kernel or the
        // new one.
        unsafe {
            AtomicPtr::from_ptr((&raw mut VP8Transform).cast::<*mut ()>())
                .store(two as *mut (), Ordering::Release);
            AtomicPtr::from_ptr((&raw mut VP8TransformAC3).cast::<*mut ()>())
                .store(ac3 as *mut (), Ordering::Release);
        }
    });
}

/// Makes libwebp use none of its vector code from here on, in the whole process,
/// and says whether it can: on 64-bit Arm the C code is only there in a build with
/// `CFLAGS=-DWEBP_DSP_OMIT_C_CODE=0`. To be called before anything else of
/// libwebp's.
pub fn use_c_code() -> bool {
    type CpuInfo = Option<unsafe extern "C" fn(c_int) -> c_int>;
    unsafe extern "C" {
        static mut VP8GetCPUInfo: CpuInfo;
    }
    unsafe extern "C" fn no_features(_: c_int) -> c_int {
        0
    }
    // SAFETY: the declaration is that of libwebp's src/dsp/cpu.h. The pointers are
    // aligned and live, and are read and changed while nothing else of libwebp
    // runs. The initialisers choose the kernels again when `VP8GetCPUInfo` is
    // another function than before.
    unsafe {
        let transform = (&raw const VP8Transform).cast::<*const ()>();
        VP8DspInit();
        let vector = transform.read();
        (&raw mut VP8GetCPUInfo).write(Some(no_features));
        VP8DspInit();
        transform.read() != vector
    }
}

/// Decodes a file to RGBA with `no_fancy_upsampling` set: `WebPDecode`.
pub fn decode_rgba_point_sampled(file: &[u8]) -> Option<crate::Rgba> {
    let mut config = crate::sys::WebPDecoderConfig::new().ok()?;
    config.options.no_fancy_upsampling = 1;
    config.output.colorspace = crate::sys::WEBP_CSP_MODE::MODE_RGBA;
    // SAFETY: the pointer and length describe `file`, and `config` was
    // initialized above.
    let status = unsafe { crate::sys::WebPDecode(file.as_ptr(), file.len(), &mut config) };
    let decoded = (status == crate::sys::VP8StatusCode::VP8_STATUS_OK).then(|| {
        let (width, height) = (config.output.width as usize, config.output.height as usize);
        // SAFETY: the colour space is an RGB one, so this is the union's field
        // in use.
        let rgba = unsafe { config.output.u.RGBA };
        let mut data = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            // SAFETY: on success the buffer holds `height` rows of `width`
            // pixels, `stride` bytes apart.
            data.extend_from_slice(unsafe {
                std::slice::from_raw_parts(rgba.rgba.add(y * rgba.stride as usize), width * 4)
            });
        }
        crate::Rgba {
            width: width as u32,
            height: height as u32,
            data,
        }
    });
    // SAFETY: the buffer is libwebp's own, and nothing refers to it any more.
    unsafe { crate::sys::WebPFreeDecBuffer(&mut config.output) };
    decoded
}
