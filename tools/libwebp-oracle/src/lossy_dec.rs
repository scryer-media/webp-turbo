//! Calls into libwebp for comparing the lossy decoder and its kernels.
//!
//! The kernels are the ones libwebp picks for the running CPU. The buffers
//! given to them must leave a margin around what a kernel touches; the calls
//! panic when they do not.

use std::ffi::c_int;
use std::sync::Once;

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
}

impl Layout {
    fn bytes(self) -> usize {
        match self {
            Layout::Rgb => 3,
            Layout::Rgba => 4,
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
