//! libwebp, built from C by `libwebp-sys`, behind safe calls.
//!
//! This is the reference the tests compare against. It is a dev-dependency
//! only and is never part of the published crate. [`sys`] is the raw binding
//! for anything not wrapped here; libwebp's internal symbols (the `VP8*` and
//! `VP8L*` kernels) are in the same static library and can be declared with
//! `extern "C"` by a test that wants to compare one kernel.

use std::{ffi::c_int, ptr, slice};

pub use libwebp_sys as sys;

// One module per port lane, for calls into libwebp that only that lane's
// tests need. Each is that lane's to fill.
pub mod alloc;
pub mod decode;
pub mod lossless_dec;
pub mod lossless_enc;
pub mod lossy_dec;
pub mod lossy_enc;
pub mod mux;
pub mod picture;
use sys::{WebPConfig, WebPMemoryWriter, WebPPicture};

/// The libwebp version this crate links, as (major, minor, revision).
pub fn version() -> (u8, u8, u8) {
    // SAFETY: no arguments, no state.
    let v = unsafe { sys::WebPGetEncoderVersion() };
    ((v >> 16) as u8, (v >> 8) as u8, v as u8)
}

/// libwebp's default configuration: `WebPConfigInit`.
pub fn config() -> WebPConfig {
    WebPConfig::new().expect("libwebp accepts its own ABI version")
}

/// `WebPConfigPreset`.
pub fn config_preset(preset: sys::WebPPreset, quality: f32) -> WebPConfig {
    WebPConfig::new_with_preset(preset, quality).expect("a preset with a quality in 0..=100")
}

/// `WebPConfigLosslessPreset`. False when libwebp refuses the level.
pub fn lossless_preset(config: &mut WebPConfig, level: i32) -> bool {
    // SAFETY: a valid reference for the duration of the call.
    unsafe { sys::WebPConfigLosslessPreset(config, level) != 0 }
}

/// Whether libwebp accepts the configuration: `WebPValidateConfig`.
pub fn validate(config: &WebPConfig) -> bool {
    // SAFETY: a valid reference for the duration of the call.
    unsafe { sys::WebPValidateConfig(config) != 0 }
}

/// A decoded image, 8 bits per channel, rows packed with no padding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgba {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Planes of a YUV 4:2:0 image, with an optional alpha plane. Strides equal
/// the plane widths: `width` for Y and A, `(width + 1) / 2` for U and V.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Yuva {
    pub width: u32,
    pub height: u32,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub a: Option<Vec<u8>>,
}

/// Decodes a WebP file to RGBA with libwebp's defaults: `WebPDecodeRGBA`.
pub fn decode_rgba(file: &[u8]) -> Option<Rgba> {
    let (mut w, mut h): (c_int, c_int) = (0, 0);
    // SAFETY: the pointer and length describe `file`; the out-pointers are
    // valid; the result is copied and freed below.
    let out = unsafe { sys::WebPDecodeRGBA(file.as_ptr(), file.len(), &mut w, &mut h) };
    if out.is_null() {
        return None;
    }
    let len = w as usize * h as usize * 4;
    // SAFETY: libwebp returned `w * h * 4` bytes at `out`.
    let data = unsafe { slice::from_raw_parts(out, len) }.to_vec();
    // SAFETY: `out` came from libwebp's allocator and is not used again.
    unsafe { sys::WebPFree(out.cast()) };
    Some(Rgba {
        width: w as u32,
        height: h as u32,
        data,
    })
}

/// Decodes a lossy WebP file to its YUV planes, with no upsampling and no
/// colour conversion: `WebPDecodeYUV`. Alpha is not returned.
pub fn decode_yuv(file: &[u8]) -> Option<Yuva> {
    let (mut w, mut h, mut stride, mut uv_stride): (c_int, c_int, c_int, c_int) = (0, 0, 0, 0);
    let (mut u, mut v): (*mut u8, *mut u8) = (ptr::null_mut(), ptr::null_mut());
    // SAFETY: as in `decode_rgba`; `u` and `v` point into the returned block.
    let y = unsafe {
        sys::WebPDecodeYUV(
            file.as_ptr(),
            file.len(),
            &mut w,
            &mut h,
            &mut u,
            &mut v,
            &mut stride,
            &mut uv_stride,
        )
    };
    if y.is_null() {
        return None;
    }
    let (w, h) = (w as usize, h as usize);
    let (uv_w, uv_h) = (w.div_ceil(2), h.div_ceil(2));
    // SAFETY: each plane has `rows` rows of `stride` bytes, of which the
    // first `width` are pixels.
    let plane = |p: *const u8, stride: c_int, width: usize, rows: usize| unsafe {
        (0..rows)
            .flat_map(|row| {
                slice::from_raw_parts(p.add(row * stride as usize), width)
                    .iter()
                    .copied()
            })
            .collect::<Vec<u8>>()
    };
    let out = Yuva {
        width: w as u32,
        height: h as u32,
        y: plane(y, stride, w, h),
        u: plane(u, uv_stride, uv_w, uv_h),
        v: plane(v, uv_stride, uv_w, uv_h),
        a: None,
    };
    // SAFETY: `y` is the start of the single block libwebp allocated.
    unsafe { sys::WebPFree(y.cast()) };
    Some(out)
}

/// Pixels handed to the encoder.
#[derive(Clone, Copy, Debug)]
pub enum Source<'a> {
    /// `width * height * 3` bytes. Imported with `WebPPictureImportRGB`.
    Rgb(&'a [u8]),
    /// `width * height * 4` bytes. Imported with `WebPPictureImportRGBA`.
    Rgba(&'a [u8]),
    /// Planes used as they are, with no colour conversion.
    Yuva(&'a Yuva),
}

/// A `WebPPicture` that is freed on drop.
struct Picture(WebPPicture);

impl Picture {
    fn new(width: u32, height: u32) -> Self {
        let mut pic = WebPPicture::new().expect("libwebp accepts its own ABI version");
        pic.width = width as c_int;
        pic.height = height as c_int;
        Picture(pic)
    }

    /// Imports `source`. Returns `None` when libwebp refuses it.
    fn import(width: u32, height: u32, source: Source<'_>, use_argb: bool) -> Option<Self> {
        let mut pic = Picture::new(width, height);
        pic.0.use_argb = use_argb as c_int;
        let (w, h) = (width as usize, height as usize);
        let ok = match source {
            Source::Rgb(data) => {
                assert_eq!(data.len(), w * h * 3);
                // SAFETY: `data` holds `h` rows of `w * 3` bytes.
                unsafe { sys::WebPPictureImportRGB(&mut pic.0, data.as_ptr(), (w * 3) as c_int) }
            }
            Source::Rgba(data) => {
                assert_eq!(data.len(), w * h * 4);
                // SAFETY: `data` holds `h` rows of `w * 4` bytes.
                unsafe { sys::WebPPictureImportRGBA(&mut pic.0, data.as_ptr(), (w * 4) as c_int) }
            }
            Source::Yuva(yuva) => {
                let (uv_w, uv_h) = (w.div_ceil(2), h.div_ceil(2));
                assert_eq!((yuva.width, yuva.height), (width, height));
                assert_eq!(
                    (yuva.y.len(), yuva.u.len(), yuva.v.len()),
                    (w * h, uv_w * uv_h, uv_w * uv_h)
                );
                pic.0.use_argb = 0;
                pic.0.colorspace = if yuva.a.is_some() {
                    sys::WebPEncCSP::WEBP_YUV420A
                } else {
                    sys::WebPEncCSP::WEBP_YUV420
                };
                // SAFETY: the picture has its dimensions and colourspace set.
                let ok = unsafe { sys::WebPPictureAlloc(&mut pic.0) };
                if ok != 0 {
                    // SAFETY: `WebPPictureAlloc` sized every plane for these
                    // dimensions; each row copy stays inside its plane.
                    unsafe {
                        copy_plane(&yuva.y, w, h, pic.0.y, pic.0.y_stride);
                        copy_plane(&yuva.u, uv_w, uv_h, pic.0.u, pic.0.uv_stride);
                        copy_plane(&yuva.v, uv_w, uv_h, pic.0.v, pic.0.uv_stride);
                        if let Some(a) = &yuva.a {
                            assert_eq!(a.len(), w * h);
                            copy_plane(a, w, h, pic.0.a, pic.0.a_stride);
                        }
                    }
                }
                ok
            }
        };
        (ok != 0).then_some(pic)
    }

    fn yuva(&self) -> Yuva {
        let pic = &self.0;
        let (w, h) = (pic.width as usize, pic.height as usize);
        let (uv_w, uv_h) = (w.div_ceil(2), h.div_ceil(2));
        // SAFETY: a YUV picture owns `rows` rows of `stride` bytes per plane.
        let plane = |p: *const u8, stride: c_int, width: usize, rows: usize| unsafe {
            (0..rows)
                .flat_map(|row| {
                    slice::from_raw_parts(p.add(row * stride as usize), width)
                        .iter()
                        .copied()
                })
                .collect::<Vec<u8>>()
        };
        Yuva {
            width: w as u32,
            height: h as u32,
            y: plane(pic.y, pic.y_stride, w, h),
            u: plane(pic.u, pic.uv_stride, uv_w, uv_h),
            v: plane(pic.v, pic.uv_stride, uv_w, uv_h),
            a: (!pic.a.is_null()).then(|| plane(pic.a, pic.a_stride, w, h)),
        }
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        // SAFETY: the picture was initialised by libwebp and is not used again.
        unsafe { sys::WebPPictureFree(&mut self.0) };
    }
}

/// Copies `rows` packed rows of `width` bytes into a plane with `stride`.
///
/// # Safety
/// `dst` must be valid for `rows` rows of `stride` bytes, `stride >= width`.
unsafe fn copy_plane(src: &[u8], width: usize, rows: usize, dst: *mut u8, stride: c_int) {
    for row in 0..rows {
        // SAFETY: guaranteed by the caller.
        unsafe {
            ptr::copy_nonoverlapping(
                src.as_ptr().add(row * width),
                dst.add(row * stride as usize),
                width,
            )
        };
    }
}

/// How libwebp turns RGB into YUV 4:2:0 before a lossy encode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ToYuv {
    /// `WebPPictureARGBToYUVA`.
    Plain,
    /// `WebPPictureSharpARGBToYUVA`.
    Sharp,
    /// `WebPPictureSmartARGBToYUVA`.
    Smart,
    /// `WebPPictureARGBToYUVADithered` with this strength, in 0.0..=1.0.
    Dithered(f32),
}

/// Converts RGB or RGBA pixels to libwebp's YUV(A) planes.
pub fn to_yuva(width: u32, height: u32, source: Source<'_>, how: ToYuv) -> Option<Yuva> {
    let mut pic = Picture::import(width, height, source, true)?;
    // SAFETY: the picture holds an ARGB image.
    let ok = unsafe {
        match how {
            ToYuv::Plain => sys::WebPPictureARGBToYUVA(&mut pic.0, sys::WebPEncCSP::WEBP_YUV420),
            ToYuv::Sharp => sys::WebPPictureSharpARGBToYUVA(&mut pic.0),
            ToYuv::Smart => sys::WebPPictureSmartARGBToYUVA(&mut pic.0),
            ToYuv::Dithered(d) => {
                sys::WebPPictureARGBToYUVADithered(&mut pic.0, sys::WebPEncCSP::WEBP_YUV420, d)
            }
        }
    };
    (ok != 0).then(|| pic.yuva())
}

/// Encodes with `WebPEncode`, exactly as `cwebp` would with this
/// configuration, and returns the complete file. RGB sources are imported as
/// ARGB when the configuration is lossless and as YUV otherwise, which is
/// what `cwebp` does. `Err` carries libwebp's error code.
pub fn encode(
    config: &WebPConfig,
    width: u32,
    height: u32,
    source: Source<'_>,
) -> Result<Vec<u8>, sys::WebPEncodingError> {
    let mut pic = Picture::import(width, height, source, config.lossless != 0)
        .ok_or(sys::WebPEncodingError::VP8_ENC_ERROR_OUT_OF_MEMORY)?;
    // SAFETY: zero is the state `WebPMemoryWriterInit` then sets up.
    let mut writer: WebPMemoryWriter = unsafe { std::mem::zeroed() };
    // SAFETY: `writer` outlives the encode and is cleared below.
    unsafe { sys::WebPMemoryWriterInit(&mut writer) };
    pic.0.writer = Some(sys::WebPMemoryWrite);
    pic.0.custom_ptr = (&raw mut writer).cast();
    // SAFETY: `config` and the picture are valid; the writer is installed.
    let ok = unsafe { sys::WebPEncode(config, &mut pic.0) };
    let result = if ok != 0 {
        // SAFETY: the writer holds `size` bytes at `mem`.
        Ok(unsafe { slice::from_raw_parts(writer.mem, writer.size) }.to_vec())
    } else {
        Err(pic.0.error_code)
    };
    // SAFETY: the writer was initialised above and is not used again.
    unsafe { sys::WebPMemoryWriterClear(&mut writer) };
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links_the_pinned_version() {
        assert_eq!(version(), (1, 6, 0));
    }

    #[test]
    fn a_lossless_encode_decodes_to_its_input() {
        let (w, h) = (17, 9);
        let rgba: Vec<u8> = (0..w * h * 4)
            .map(|i| (i * 7 % 251) as u8 | if i % 4 == 3 { 0x80 } else { 0 })
            .collect();
        let mut config = config();
        config.lossless = 1;
        config.exact = 1;
        let file = encode(&config, w, h, Source::Rgba(&rgba)).unwrap();
        assert_eq!(decode_rgba(&file).unwrap().data, rgba);
    }

    #[test]
    fn a_lossy_encode_of_planes_keeps_its_size() {
        let (w, h) = (33, 21);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 13 % 255) as u8).collect();
        let yuva = to_yuva(w, h, Source::Rgb(&rgb), ToYuv::Plain).unwrap();
        let file = encode(&config(), w, h, Source::Yuva(&yuva)).unwrap();
        let back = decode_yuv(&file).unwrap();
        assert_eq!((back.width, back.height), (w, h));
    }
}
