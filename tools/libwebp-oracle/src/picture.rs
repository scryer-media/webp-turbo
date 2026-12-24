//! libwebp's picture operations and the kernels under them.
//!
//! The kernels are reached through libwebp's own function pointers, so each
//! call runs the version libwebp picks for this CPU. The one exception is the
//! output side of the rescaler, where the plain C versions are used: the NEON
//! ones drop the lowest bit of the scaling factor and can differ from them.

#![allow(non_upper_case_globals, reason = "names of libwebp's symbols")]

use std::{
    ffi::{c_int, c_void},
    ptr, slice,
    sync::Once,
};

use super::{Picture, Source, Yuva, sys};

#[repr(C)]
struct WebPRescaler {
    x_expand: c_int,
    y_expand: c_int,
    num_channels: c_int,
    fx_scale: u32,
    fy_scale: u32,
    fxy_scale: u32,
    y_accum: c_int,
    y_add: c_int,
    y_sub: c_int,
    x_add: c_int,
    x_sub: c_int,
    src_width: c_int,
    src_height: c_int,
    dst_width: c_int,
    dst_height: c_int,
    src_y: c_int,
    dst_y: c_int,
    dst: *mut u8,
    dst_stride: c_int,
    irow: *mut u32,
    frow: *mut u32,
}

type CpuInfo = Option<unsafe extern "C" fn(c_int) -> c_int>;
type Rgb24ToY = Option<unsafe extern "C" fn(*const u8, *mut u8, c_int)>;
type FilterFn = Option<unsafe extern "C" fn(*const u8, c_int, c_int, c_int, *mut u8)>;
type UnfilterFn = Option<unsafe extern "C" fn(*const u8, *const u8, *mut u8, c_int)>;
type ExportRow = Option<unsafe extern "C" fn(*mut WebPRescaler)>;

// SAFETY: these repeat the declarations in libwebp's src/dsp/dsp.h,
// src/utils/rescaler_utils.h and sharpyuv/sharpyuv_dsp.h. The pointers are
// written by the `Init` functions and only read afterwards.
unsafe extern "C" {
    static VP8GetCPUInfo: CpuInfo;

    fn WebPInitConvertARGBToYUV();
    static WebPConvertRGB24ToY: Rgb24ToY;
    static WebPConvertBGR24ToY: Rgb24ToY;
    static WebPConvertARGBToY: Option<unsafe extern "C" fn(*const u32, *mut u8, c_int)>;
    static WebPConvertARGBToUV:
        Option<unsafe extern "C" fn(*const u32, *mut u8, *mut u8, c_int, c_int)>;
    static WebPConvertRGBA32ToUV: Option<unsafe extern "C" fn(*const u16, *mut u8, *mut u8, c_int)>;

    fn WebPInitAlphaProcessing();
    static WebPMultARGBRow: Option<unsafe extern "C" fn(*mut u32, c_int, c_int)>;
    static WebPMultRow: Option<unsafe extern "C" fn(*mut u8, *const u8, c_int, c_int)>;
    static WebPApplyAlphaMultiply:
        Option<unsafe extern "C" fn(*mut u8, c_int, c_int, c_int, c_int)>;
    static WebPApplyAlphaMultiply4444: Option<unsafe extern "C" fn(*mut u8, c_int, c_int, c_int)>;
    static WebPDispatchAlpha:
        Option<unsafe extern "C" fn(*const u8, c_int, c_int, c_int, *mut u8, c_int) -> c_int>;
    static WebPDispatchAlphaToGreen:
        Option<unsafe extern "C" fn(*const u8, c_int, c_int, c_int, *mut u32, c_int)>;
    static WebPAlphaReplace: Option<unsafe extern "C" fn(*mut u32, c_int, u32)>;

    fn VP8FiltersInit();
    static WebPFilters: [FilterFn; 4];
    static WebPUnfilters: [UnfilterFn; 4];

    fn WebPRescalerDspInit();
    static mut WebPRescalerExportRowExpand: ExportRow;
    static mut WebPRescalerExportRowShrink: ExportRow;
    fn WebPRescalerExportRowExpand_C(rescaler: *mut WebPRescaler);
    fn WebPRescalerExportRowShrink_C(rescaler: *mut WebPRescaler);
    fn WebPRescalerInit(
        rescaler: *mut WebPRescaler,
        src_width: c_int,
        src_height: c_int,
        dst: *mut u8,
        dst_width: c_int,
        dst_height: c_int,
        dst_stride: c_int,
        num_channels: c_int,
        work: *mut u32,
    ) -> c_int;
    fn WebPRescalerGetScaledDimensions(
        src_width: c_int,
        src_height: c_int,
        scaled_width: *mut c_int,
        scaled_height: *mut c_int,
    ) -> c_int;
    fn WebPRescalerImport(
        rescaler: *mut WebPRescaler,
        num_rows: c_int,
        src: *const u8,
        src_stride: c_int,
    ) -> c_int;
    fn WebPRescalerExport(rescaler: *mut WebPRescaler) -> c_int;

    fn SharpYuvInit(cpu_info: CpuInfo);
    static SharpYuvUpdateY:
        Option<unsafe extern "C" fn(*const u16, *const u16, *mut u16, c_int, c_int) -> u64>;
    static SharpYuvUpdateRGB: Option<unsafe extern "C" fn(*const i16, *const i16, *mut i16, c_int)>;
    static SharpYuvFilterRow:
        Option<unsafe extern "C" fn(*const i16, *const i16, c_int, *const u16, *mut u16, c_int)>;
}

/// Sets libwebp's function pointers.
fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        // SAFETY: the init functions take no arguments and lock against each
        // other. Each sets its pointers on its first call only, so the two
        // changed here keep their new values, and `Once` makes every reader
        // in this module wait for the change.
        unsafe {
            WebPInitConvertARGBToYUV();
            WebPInitAlphaProcessing();
            VP8FiltersInit();
            WebPRescalerDspInit();
            WebPRescalerExportRowExpand = Some(WebPRescalerExportRowExpand_C);
            WebPRescalerExportRowShrink = Some(WebPRescalerExportRowShrink_C);
            SharpYuvInit(VP8GetCPUInfo);
        }
    });
}

/// Encodes with `WebPEncode` and returns the size of the file, which is freed
/// without a copy, so that only libwebp's own memory is used. The pixels are
/// imported as ARGB if `use_argb`, and as YUV otherwise.
pub fn encode_in_place(
    config: &sys::WebPConfig,
    width: u32,
    height: u32,
    source: Source<'_>,
    use_argb: bool,
) -> Result<usize, sys::WebPEncodingError> {
    let mut picture = Picture::import(width, height, source, use_argb)
        .ok_or(sys::WebPEncodingError::VP8_ENC_ERROR_OUT_OF_MEMORY)?;
    // SAFETY: zero is the state `WebPMemoryWriterInit` then sets up.
    let mut writer: sys::WebPMemoryWriter = unsafe { std::mem::zeroed() };
    // SAFETY: `writer` outlives the encode and is cleared below.
    unsafe { sys::WebPMemoryWriterInit(&mut writer) };
    picture.0.writer = Some(sys::WebPMemoryWrite);
    picture.0.custom_ptr = (&raw mut writer).cast();
    // SAFETY: `config` and the picture are valid; the writer is installed.
    let ok = unsafe { sys::WebPEncode(config, &mut picture.0) };
    let result = if ok != 0 {
        Ok(writer.size)
    } else {
        Err(picture.0.error_code)
    };
    // SAFETY: the writer was initialised above and is not used again.
    unsafe { sys::WebPMemoryWriterClear(&mut writer) };
    result
}

/// Calls through one of the pointers `init` sets.
macro_rules! call {
    ($pointer:expr, $($argument:expr),* $(,)?) => {{
        init();
        // SAFETY: `init` has set the pointer, and each caller has checked that
        // its slices hold what the arguments say.
        unsafe { ($pointer.expect("set by its init function"))($($argument),*) }
    }};
}

/// `WebPConvertRGB24ToY`.
pub fn rgb24_to_y(rgb: &[u8], width: usize) -> Vec<u8> {
    assert!(rgb.len() >= 3 * width);
    let mut y = vec![0; width];
    call!(
        WebPConvertRGB24ToY,
        rgb.as_ptr(),
        y.as_mut_ptr(),
        width as c_int
    );
    y
}

/// `WebPConvertBGR24ToY`.
pub fn bgr24_to_y(bgr: &[u8], width: usize) -> Vec<u8> {
    assert!(bgr.len() >= 3 * width);
    let mut y = vec![0; width];
    call!(
        WebPConvertBGR24ToY,
        bgr.as_ptr(),
        y.as_mut_ptr(),
        width as c_int
    );
    y
}

/// `WebPConvertARGBToY`.
pub fn argb_to_y(argb: &[u32]) -> Vec<u8> {
    let mut y = vec![0; argb.len()];
    call!(
        WebPConvertARGBToY,
        argb.as_ptr(),
        y.as_mut_ptr(),
        argb.len() as c_int
    );
    y
}

/// `WebPConvertARGBToUV`: stores into the planes, or averages with them.
pub fn argb_to_uv(argb: &[u32], u: &mut [u8], v: &mut [u8], do_store: bool) {
    let uv_width = argb.len().div_ceil(2);
    assert!(u.len() >= uv_width && v.len() >= uv_width);
    call!(
        WebPConvertARGBToUV,
        argb.as_ptr(),
        u.as_mut_ptr(),
        v.as_mut_ptr(),
        argb.len() as c_int,
        do_store.into(),
    );
}

/// `WebPConvertRGBA32ToUV`.
pub fn rgba32_to_uv(rgba: &[u16], width: usize) -> (Vec<u8>, Vec<u8>) {
    assert!(rgba.len() >= 4 * width);
    let (mut u, mut v) = (vec![0; width], vec![0; width]);
    call!(
        WebPConvertRGBA32ToUV,
        rgba.as_ptr(),
        u.as_mut_ptr(),
        v.as_mut_ptr(),
        width as c_int,
    );
    (u, v)
}

/// `WebPMultARGBRow`.
pub fn mult_argb_row(argb: &[u32], inverse: bool) -> Vec<u32> {
    let mut out = argb.to_vec();
    call!(
        WebPMultARGBRow,
        out.as_mut_ptr(),
        out.len() as c_int,
        inverse.into()
    );
    out
}

/// `WebPMultRow`.
pub fn mult_row(row: &[u8], alpha: &[u8], inverse: bool) -> Vec<u8> {
    assert!(alpha.len() >= row.len());
    let mut out = row.to_vec();
    call!(
        WebPMultRow,
        out.as_mut_ptr(),
        alpha.as_ptr(),
        out.len() as c_int,
        inverse.into(),
    );
    out
}

/// `WebPApplyAlphaMultiply`.
pub fn apply_alpha_multiply(
    rgba: &[u8],
    alpha_first: bool,
    width: usize,
    height: usize,
    stride: usize,
) -> Vec<u8> {
    assert!(stride >= 4 * width && rgba.len() >= stride * height);
    let mut out = rgba.to_vec();
    call!(
        WebPApplyAlphaMultiply,
        out.as_mut_ptr(),
        alpha_first.into(),
        width as c_int,
        height as c_int,
        stride as c_int,
    );
    out
}

/// `WebPApplyAlphaMultiply4444`.
pub fn apply_alpha_multiply_4444(
    rgba4444: &[u8],
    width: usize,
    height: usize,
    stride: usize,
) -> Vec<u8> {
    assert!(stride >= 2 * width && rgba4444.len() >= stride * height);
    let mut out = rgba4444.to_vec();
    call!(
        WebPApplyAlphaMultiply4444,
        out.as_mut_ptr(),
        width as c_int,
        height as c_int,
        stride as c_int,
    );
    out
}

/// `WebPDispatchAlpha` into a copy of `dst`, whose rows are `4 * width` bytes
/// and may lack the last three.
pub fn dispatch_alpha(alpha: &[u8], width: usize, height: usize, dst: &[u8]) -> (Vec<u8>, bool) {
    assert!(alpha.len() >= width * height && dst.len() + 3 >= 4 * width * height);
    let mut out = dst.to_vec();
    let mask = call!(
        WebPDispatchAlpha,
        alpha.as_ptr(),
        width as c_int,
        width as c_int,
        height as c_int,
        out.as_mut_ptr(),
        4 * width as c_int,
    );
    (out, mask != 0)
}

/// `WebPDispatchAlphaToGreen`.
pub fn dispatch_alpha_to_green(alpha: &[u8], width: usize, height: usize) -> Vec<u32> {
    assert!(alpha.len() >= width * height);
    let mut out = vec![0; width * height];
    call!(
        WebPDispatchAlphaToGreen,
        alpha.as_ptr(),
        width as c_int,
        width as c_int,
        height as c_int,
        out.as_mut_ptr(),
        width as c_int,
    );
    out
}

/// `WebPAlphaReplace`.
pub fn alpha_replace(argb: &[u32], color: u32) -> Vec<u32> {
    let mut out = argb.to_vec();
    call!(
        WebPAlphaReplace,
        out.as_mut_ptr(),
        out.len() as c_int,
        color
    );
    out
}

/// One of `WebPFilters`, by its stored number, from 1 to 3.
pub fn filter(filter: usize, data: &[u8], width: usize, height: usize, stride: usize) -> Vec<u8> {
    assert!(stride >= width && data.len() >= stride * height);
    let mut out = vec![0; stride * height];
    call!(
        WebPFilters[filter],
        data.as_ptr(),
        width as c_int,
        height as c_int,
        stride as c_int,
        out.as_mut_ptr(),
    );
    out
}

/// One of `WebPUnfilters`, by its stored number, from 1 to 3.
pub fn unfilter(filter: usize, prev: Option<&[u8]>, row: &[u8]) -> Vec<u8> {
    assert!(prev.is_none_or(|prev| prev.len() >= row.len()));
    let mut out = vec![0; row.len()];
    call!(
        WebPUnfilters[filter],
        prev.map_or(ptr::null(), <[u8]>::as_ptr),
        row.as_ptr(),
        out.as_mut_ptr(),
        row.len() as c_int,
    );
    out
}

/// Rescales a packed image with a `WebPRescaler`.
pub fn rescale(
    src: &[u8],
    (src_width, src_height): (usize, usize),
    (dst_width, dst_height): (usize, usize),
    num_channels: usize,
) -> Vec<u8> {
    let src_stride = src_width * num_channels;
    let dst_stride = dst_width * num_channels;
    assert!(src.len() >= src_stride * src_height);
    let mut dst = vec![0; dst_stride * dst_height];
    let mut work = vec![0_u32; 2 * dst_stride];
    init();
    // SAFETY: all-zero is a valid value of this plain struct; `Init` fills it.
    let mut rescaler: WebPRescaler = unsafe { std::mem::zeroed() };
    // SAFETY: `dst` holds `dst_height` rows of `dst_stride` bytes and `work`
    // two rows of accumulators; both outlive every use of `rescaler`.
    let ok = unsafe {
        WebPRescalerInit(
            &mut rescaler,
            src_width as c_int,
            src_height as c_int,
            dst.as_mut_ptr(),
            dst_width as c_int,
            dst_height as c_int,
            dst_stride as c_int,
            num_channels as c_int,
            work.as_mut_ptr(),
        )
    };
    assert!(ok != 0);
    let mut y = 0;
    while y < src_height {
        let rows = &src[y * src_stride..];
        // SAFETY: `rows` holds the `src_height - y` rows that are left, and
        // the rescaler writes at most the rows of `dst` it was given.
        unsafe {
            y += WebPRescalerImport(
                &mut rescaler,
                (src_height - y) as c_int,
                rows.as_ptr(),
                src_stride as c_int,
            ) as usize;
            WebPRescalerExport(&mut rescaler);
        }
    }
    dst
}

/// `WebPRescalerGetScaledDimensions`.
pub fn scaled_dimensions(
    (src_width, src_height): (usize, usize),
    (width, height): (usize, usize),
) -> Option<(usize, usize)> {
    let (mut width, mut height) = (width as c_int, height as c_int);
    // SAFETY: the out-pointers are valid for the call.
    let ok = unsafe {
        WebPRescalerGetScaledDimensions(
            src_width as c_int,
            src_height as c_int,
            &mut width,
            &mut height,
        )
    };
    (ok != 0).then_some((width as usize, height as usize))
}

/// `SharpYuvUpdateY`: the new values and the sum of the differences.
pub fn sharp_yuv_update_y(
    reference: &[u16],
    src: &[u16],
    dst: &[u16],
    bit_depth: u32,
) -> (Vec<u16>, u64) {
    assert!(reference.len() >= dst.len() && src.len() >= dst.len());
    let mut out = dst.to_vec();
    let diff = call!(
        SharpYuvUpdateY,
        reference.as_ptr(),
        src.as_ptr(),
        out.as_mut_ptr(),
        out.len() as c_int,
        bit_depth as c_int,
    );
    (out, diff)
}

/// `SharpYuvUpdateRGB`.
pub fn sharp_yuv_update_rgb(reference: &[i16], src: &[i16], dst: &[i16]) -> Vec<i16> {
    assert!(reference.len() >= dst.len() && src.len() >= dst.len());
    let mut out = dst.to_vec();
    call!(
        SharpYuvUpdateRGB,
        reference.as_ptr(),
        src.as_ptr(),
        out.as_mut_ptr(),
        out.len() as c_int,
    );
    out
}

/// `SharpYuvFilterRow`: two values for each of `best_y`'s pairs.
pub fn sharp_yuv_filter_row(a: &[i16], b: &[i16], best_y: &[u16], bit_depth: u32) -> Vec<u16> {
    let len = best_y.len() / 2;
    assert!(a.len() > len && b.len() > len);
    let mut out = vec![0; 2 * len];
    call!(
        SharpYuvFilterRow,
        a.as_ptr(),
        b.as_ptr(),
        len as c_int,
        best_y.as_ptr(),
        out.as_mut_ptr(),
        bit_depth as c_int,
    );
    out
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SharpYuvConversionMatrix([c_int; 12]);

#[repr(C)]
struct SharpYuvOptions {
    yuv_matrix: *const SharpYuvConversionMatrix,
    transfer_type: c_int,
}

#[repr(C)]
struct SharpYuvColorSpace {
    kr: f32,
    kb: f32,
    bit_depth: c_int,
    range: c_int,
}

// SAFETY: these repeat the declarations in libwebp's sharpyuv/ headers,
// src/enc/vp8i_enc.h, src/utils/filters_utils.h and
// src/utils/quant_levels_utils.h.
unsafe extern "C" {
    fn SharpYuvConvertWithOptions(
        r: *const c_void,
        g: *const c_void,
        b: *const c_void,
        rgb_step: c_int,
        rgb_stride: c_int,
        rgb_bit_depth: c_int,
        y: *mut c_void,
        y_stride: c_int,
        u: *mut c_void,
        u_stride: c_int,
        v: *mut c_void,
        v_stride: c_int,
        yuv_bit_depth: c_int,
        width: c_int,
        height: c_int,
        options: *const SharpYuvOptions,
    ) -> c_int;
    fn SharpYuvGetConversionMatrix(matrix_type: c_int) -> *const SharpYuvConversionMatrix;
    fn SharpYuvComputeConversionMatrix(
        color_space: *const SharpYuvColorSpace,
        matrix: *mut SharpYuvConversionMatrix,
    );
    fn SharpYuvGammaToLinear(v: u16, bit_depth: c_int, transfer: c_int) -> u32;
    fn SharpYuvLinearToGamma(v: u32, bit_depth: c_int, transfer: c_int) -> u16;

    fn WebPReplaceTransparentPixels(picture: *mut sys::WebPPicture, color: u32);
    fn WebPEstimateBestFilter(data: *const u8, width: c_int, height: c_int, stride: c_int)
    -> c_int;
    fn QuantizeLevels(
        data: *mut u8,
        width: c_int,
        height: c_int,
        num_levels: c_int,
        sse: *mut u64,
    ) -> c_int;
}

/// `SharpYuvConvertWithOptions` from packed R, G, B samples of type `S` to
/// planes of type `D`.
fn sharp_yuv_convert<S, D: Clone + Default>(
    rgb: &[S],
    width: usize,
    height: usize,
    (rgb_bit_depth, yuv_bit_depth): (u32, u32),
    matrix: &[i32; 12],
    transfer: i32,
) -> [Vec<D>; 3] {
    assert!(width > 0 && height > 0 && rgb.len() >= 3 * width * height);
    init();
    let (uv_width, uv_height) = (width.div_ceil(2), height.div_ceil(2));
    let mut y = vec![D::default(); width * height];
    let mut u = vec![D::default(); uv_width * uv_height];
    let mut v = u.clone();
    let matrix = SharpYuvConversionMatrix(*matrix);
    let options = SharpYuvOptions {
        yuv_matrix: &matrix,
        transfer_type: transfer,
    };
    let (src_size, dst_size) = (size_of::<S>(), size_of::<D>());
    // SAFETY: the strides and steps, in bytes, describe `rgb` and the three
    // planes, whose sample types the callers match to the bit depths.
    let ok = unsafe {
        SharpYuvConvertWithOptions(
            rgb.as_ptr().cast(),
            rgb[1..].as_ptr().cast(),
            rgb[2..].as_ptr().cast(),
            (3 * src_size) as c_int,
            (3 * width * src_size) as c_int,
            rgb_bit_depth as c_int,
            y.as_mut_ptr().cast(),
            (width * dst_size) as c_int,
            u.as_mut_ptr().cast(),
            (uv_width * dst_size) as c_int,
            v.as_mut_ptr().cast(),
            (uv_width * dst_size) as c_int,
            yuv_bit_depth as c_int,
            width as c_int,
            height as c_int,
            &options,
        )
    };
    assert!(ok != 0);
    [y, u, v]
}

/// `SharpYuvConvert` with 8 bits everywhere: the Y, U and V planes.
pub fn sharp_yuv_convert_8(
    rgb: &[u8],
    width: usize,
    height: usize,
    matrix: &[i32; 12],
) -> [Vec<u8>; 3] {
    const SRGB: i32 = 13;
    sharp_yuv_convert(rgb, width, height, (8, 8), matrix, SRGB)
}

/// `SharpYuvConvertWithOptions` with more than 8 bits on both sides.
pub fn sharp_yuv_convert_16(
    rgb: &[u16],
    width: usize,
    height: usize,
    bit_depths: (u32, u32),
    matrix: &[i32; 12],
    transfer: i32,
) -> [Vec<u16>; 3] {
    assert!(bit_depths.0 > 8 && bit_depths.1 > 8);
    sharp_yuv_convert(rgb, width, height, bit_depths, matrix, transfer)
}

/// `SharpYuvGetConversionMatrix`, by number from 0 to 4.
pub fn sharp_yuv_matrix(matrix_type: i32) -> [i32; 12] {
    assert!((0..5).contains(&matrix_type));
    // SAFETY: for these numbers it returns a pointer to a static matrix.
    unsafe { (*SharpYuvGetConversionMatrix(matrix_type)).0 }
}

/// `SharpYuvComputeConversionMatrix`.
pub fn sharp_yuv_compute_matrix(kr: f32, kb: f32, bit_depth: i32, limited: bool) -> [i32; 12] {
    let color_space = SharpYuvColorSpace {
        kr,
        kb,
        bit_depth,
        range: limited.into(),
    };
    let mut matrix = SharpYuvConversionMatrix([0; 12]);
    // SAFETY: both pointers are valid for the call.
    unsafe { SharpYuvComputeConversionMatrix(&color_space, &mut matrix) };
    matrix.0
}

/// `SharpYuvGammaToLinear`.
pub fn sharp_yuv_gamma_to_linear(v: u16, bit_depth: u32, transfer: i32) -> u32 {
    assert!((10..=14).contains(&bit_depth) && v >> bit_depth == 0);
    init();
    // SAFETY: `init` has filled the tables, and the value is inside them.
    unsafe { SharpYuvGammaToLinear(v, bit_depth as c_int, transfer) }
}

/// `SharpYuvLinearToGamma`.
pub fn sharp_yuv_linear_to_gamma(v: u32, bit_depth: u32, transfer: i32) -> u16 {
    assert!((10..=14).contains(&bit_depth) && v <= 1 << 16);
    init();
    // SAFETY: as above.
    unsafe { SharpYuvLinearToGamma(v, bit_depth as c_int, transfer) }
}

/// `WebPEstimateBestFilter`: the number of the filter.
pub fn estimate_best_filter(data: &[u8], width: usize, height: usize) -> i32 {
    assert!(data.len() >= width * height);
    // SAFETY: `data` holds `height` rows of `width` bytes.
    unsafe {
        WebPEstimateBestFilter(
            data.as_ptr(),
            width as c_int,
            height as c_int,
            width as c_int,
        )
    }
}

/// `QuantizeLevels`: the new values and the sum of the squared errors.
pub fn quantize_levels(data: &[u8], num_levels: usize) -> (Vec<u8>, u64) {
    let mut out = data.to_vec();
    let mut sse = 0;
    let (width, height) = (out.len() as c_int, 1);
    // SAFETY: `out` holds `width * height` bytes, and `sse` is valid.
    let ok = unsafe {
        QuantizeLevels(
            out.as_mut_ptr(),
            width,
            height,
            num_levels as c_int,
            &mut sse,
        )
    };
    assert!(ok != 0);
    (out, sse)
}

/// The byte order of imported pixels.
#[derive(Clone, Copy, Debug)]
pub enum Layout {
    Rgb,
    Rgba,
    Rgbx,
    Bgr,
    Bgra,
    Bgrx,
}

/// The pixels of a picture in either form, with no padding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pixels {
    Argb {
        width: usize,
        height: usize,
        argb: Vec<u32>,
    },
    Yuva(Yuva),
}

/// A libwebp picture with these pixels.
fn load(pixels: &Pixels) -> Picture {
    init();
    match pixels {
        Pixels::Yuva(yuva) => {
            Picture::import(yuva.width, yuva.height, Source::Yuva(yuva), false).unwrap()
        }
        Pixels::Argb {
            width,
            height,
            argb,
        } => {
            assert_eq!(argb.len(), width * height);
            let mut picture = Picture::new(*width as u32, *height as u32);
            picture.0.use_argb = 1;
            // SAFETY: the picture has its size set, and `argb_stride` is then
            // the width, so the pixels fill it.
            unsafe {
                assert!(sys::WebPPictureAlloc(&mut picture.0) != 0);
                assert_eq!(picture.0.argb_stride as usize, *width);
                ptr::copy_nonoverlapping(argb.as_ptr(), picture.0.argb, argb.len());
            }
            picture
        }
    }
}

fn store(picture: &Picture) -> Pixels {
    if picture.0.use_argb == 0 {
        return Pixels::Yuva(picture.yuva());
    }
    let (width, height) = (picture.0.width as usize, picture.0.height as usize);
    let stride = picture.0.argb_stride as usize;
    let argb = (0..height)
        .flat_map(|y| {
            // SAFETY: an ARGB picture owns `height` rows of `stride` values,
            // and the slice is copied before the picture is freed.
            unsafe { slice::from_raw_parts(picture.0.argb.add(y * stride), width) }
        })
        .copied()
        .collect();
    Pixels::Argb {
        width,
        height,
        argb,
    }
}

/// Runs a libwebp function on a picture. `None` if it returns zero.
fn operate(
    pixels: &Pixels,
    operation: impl FnOnce(&mut sys::WebPPicture) -> c_int,
) -> Option<Pixels> {
    let mut picture = load(pixels);
    (operation(&mut picture.0) != 0).then(|| store(&picture))
}

/// `WebPPictureImportRGB` and its relatives.
pub fn import(
    layout: Layout,
    width: usize,
    height: usize,
    pixels: &[u8],
    stride: usize,
    use_argb: bool,
) -> Option<Pixels> {
    let row_len = width
        * match layout {
            Layout::Rgb | Layout::Bgr => 3,
            _ => 4,
        };
    assert!(stride >= row_len && pixels.len() >= (height - 1) * stride + row_len);
    let import = match layout {
        Layout::Rgb => sys::WebPPictureImportRGB,
        Layout::Rgba => sys::WebPPictureImportRGBA,
        Layout::Rgbx => sys::WebPPictureImportRGBX,
        Layout::Bgr => sys::WebPPictureImportBGR,
        Layout::Bgra => sys::WebPPictureImportBGRA,
        Layout::Bgrx => sys::WebPPictureImportBGRX,
    };
    let mut picture = Picture::new(width as u32, height as u32);
    picture.0.use_argb = use_argb.into();
    // SAFETY: `pixels` holds `height` rows as checked above.
    let ok = unsafe { import(&mut picture.0, pixels.as_ptr(), stride as c_int) };
    (ok != 0).then(|| store(&picture))
}

/// `WebPPictureYUVAToARGB`.
pub fn yuva_to_argb(pixels: &Pixels) -> Option<Pixels> {
    // SAFETY: the picture is valid.
    operate(pixels, |picture| unsafe {
        sys::WebPPictureYUVAToARGB(picture)
    })
}

/// `WebPPictureHasTransparency`.
pub fn has_transparency(pixels: &Pixels) -> bool {
    let picture = load(pixels);
    // SAFETY: the picture is valid.
    unsafe { sys::WebPPictureHasTransparency(&picture.0) != 0 }
}

/// `WebPReplaceTransparentPixels`.
pub fn replace_transparent_pixels(pixels: &Pixels, color: u32) -> Pixels {
    let mut picture = load(pixels);
    // SAFETY: the picture is valid.
    unsafe { WebPReplaceTransparentPixels(&mut picture.0, color) };
    store(&picture)
}

/// `WebPCleanupTransparentArea`.
pub fn cleanup_transparent_area(pixels: &Pixels) -> Pixels {
    let mut picture = load(pixels);
    // SAFETY: the picture is valid.
    unsafe { sys::WebPCleanupTransparentArea(&mut picture.0) };
    store(&picture)
}

/// `WebPBlendAlpha`.
pub fn blend_alpha(pixels: &Pixels, background_rgb: u32) -> Pixels {
    let mut picture = load(pixels);
    // SAFETY: the picture is valid.
    unsafe { sys::WebPBlendAlpha(&mut picture.0, background_rgb) };
    store(&picture)
}

/// `WebPPictureCrop`.
pub fn crop(
    pixels: &Pixels,
    left: usize,
    top: usize,
    width: usize,
    height: usize,
) -> Option<Pixels> {
    // SAFETY: the picture is valid, and libwebp checks the rectangle.
    operate(pixels, |picture| unsafe {
        sys::WebPPictureCrop(
            picture,
            left as c_int,
            top as c_int,
            width as c_int,
            height as c_int,
        )
    })
}

/// `WebPPictureRescale`.
pub fn picture_rescale(pixels: &Pixels, width: usize, height: usize) -> Option<Pixels> {
    // SAFETY: the picture is valid, and libwebp checks the size.
    operate(pixels, |picture| unsafe {
        sys::WebPPictureRescale(picture, width as c_int, height as c_int)
    })
}

/// `WebPPictureDistortion`: B, G, R, A and all. The metric is 0 for PSNR, 1
/// for SSIM and 2 for LSIM.
pub fn distortion(pixels: &Pixels, reference: &Pixels, metric: i32) -> Option<[f32; 5]> {
    let (picture, reference) = (load(pixels), load(reference));
    let mut result = [0.; 5];
    // SAFETY: the pictures are valid and `result` has room for five values.
    let ok = unsafe {
        sys::WebPPictureDistortion(&picture.0, &reference.0, metric, result.as_mut_ptr())
    };
    (ok != 0).then_some(result)
}
