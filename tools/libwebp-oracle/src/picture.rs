//! libwebp's picture operations and the kernels under them.
//!
//! The kernels are reached through libwebp's own function pointers, so each
//! call runs the version libwebp picks for this CPU. The one exception is the
//! output side of the rescaler, where the plain C versions are used: the NEON
//! ones drop the lowest bit of the scaling factor and can differ from them.

#![allow(non_upper_case_globals, reason = "names of libwebp's symbols")]

use std::{ffi::c_int, ptr, sync::Once};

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
