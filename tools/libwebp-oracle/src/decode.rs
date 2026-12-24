//! libwebp's decoder with its options, and its incremental decoder.

use std::ffi::c_int;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::{ptr, slice};

use crate::sys::{self, VP8StatusCode, WEBP_CSP_MODE};

/// The layouts of pixels that the decoder of this crate has too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// `MODE_RGB`.
    Rgb,
    /// `MODE_RGBA`.
    Rgba,
    /// `MODE_BGR`.
    Bgr,
    /// `MODE_BGRA`.
    Bgra,
    /// `MODE_ARGB`.
    Argb,
    /// `MODE_rgbA`.
    RgbaPremultiplied,
    /// `MODE_bgrA`.
    BgraPremultiplied,
    /// `MODE_Argb`.
    ArgbPremultiplied,
}

impl Mode {
    pub const ALL: [Mode; 8] = [
        Mode::Rgb,
        Mode::Rgba,
        Mode::Bgr,
        Mode::Bgra,
        Mode::Argb,
        Mode::RgbaPremultiplied,
        Mode::BgraPremultiplied,
        Mode::ArgbPremultiplied,
    ];

    /// Bytes per pixel.
    pub fn bytes(self) -> usize {
        match self {
            Mode::Rgb | Mode::Bgr => 3,
            _ => 4,
        }
    }

    pub(crate) fn csp(self) -> WEBP_CSP_MODE {
        match self {
            Mode::Rgb => WEBP_CSP_MODE::MODE_RGB,
            Mode::Rgba => WEBP_CSP_MODE::MODE_RGBA,
            Mode::Bgr => WEBP_CSP_MODE::MODE_BGR,
            Mode::Bgra => WEBP_CSP_MODE::MODE_BGRA,
            Mode::Argb => WEBP_CSP_MODE::MODE_ARGB,
            Mode::RgbaPremultiplied => WEBP_CSP_MODE::MODE_rgbA,
            Mode::BgraPremultiplied => WEBP_CSP_MODE::MODE_bgrA,
            Mode::ArgbPremultiplied => WEBP_CSP_MODE::MODE_Argb,
        }
    }
}

/// What to decode.
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub mode: Mode,
    /// `crop_left`, `crop_top`, `crop_width` and `crop_height`.
    pub crop: Option<(u32, u32, u32, u32)>,
    pub no_fancy_upsampling: bool,
}

impl Request {
    /// The whole image, with the default options.
    pub fn new(mode: Mode) -> Self {
        Request {
            mode,
            crop: None,
            no_fancy_upsampling: false,
        }
    }

    fn config(&self) -> sys::WebPDecoderConfig {
        let mut config = MaybeUninit::uninit();
        // SAFETY: libwebp fills the structure if it knows the version.
        let mut config = unsafe {
            let ok = sys::WebPInitDecoderConfigInternal(
                config.as_mut_ptr(),
                sys::WEBP_DECODER_ABI_VERSION as c_int,
            );
            assert_ne!(ok, 0, "libwebp accepts its own ABI version");
            config.assume_init()
        };
        config.output.colorspace = self.mode.csp();
        config.options.no_fancy_upsampling = c_int::from(self.no_fancy_upsampling);
        if let Some((left, top, width, height)) = self.crop {
            // What does not fit is out of any image too.
            let int = |n: u32| c_int::try_from(n).unwrap_or(c_int::MAX);
            config.options.use_cropping = 1;
            config.options.crop_left = int(left);
            config.options.crop_top = int(top);
            config.options.crop_width = int(width);
            config.options.crop_height = int(height);
        }
        config
    }
}

/// A decoded image, rows packed with no padding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// `WebPDecode`.
pub fn decode(file: &[u8], request: &Request) -> Result<Image, VP8StatusCode> {
    let mut config = request.config();
    // SAFETY: the pointer and length describe `file`, and the configuration
    // was initialised.
    let status = unsafe { sys::WebPDecode(file.as_ptr(), file.len(), &mut config) };
    let output = &mut config.output;
    let image = (status == VP8StatusCode::VP8_STATUS_OK).then(|| {
        // SAFETY: the layout is one of bytes, for which this is the member.
        let buffer = unsafe { output.u.RGBA };
        let row = output.width as usize * request.mode.bytes();
        let data = (0..output.height as usize)
            // SAFETY: the buffer has `height` rows of `stride` bytes, at least
            // `row` of which are pixels.
            .flat_map(|y| unsafe {
                slice::from_raw_parts(buffer.rgba.add(y * buffer.stride as usize), row)
            })
            .copied()
            .collect();
        Image {
            width: output.width as u32,
            height: output.height as u32,
            data,
        }
    });
    // SAFETY: libwebp set the buffer up, and it is not used again.
    unsafe { sys::WebPFreeDecBuffer(output) };
    image.ok_or(status)
}

/// `WebPIDecoder`.
pub struct Incremental<'a> {
    decoder: *mut sys::WebPIDecoder,
    /// libwebp keeps a pointer to it, and decodes into it.
    config: Box<sys::WebPDecoderConfig>,
    mode: Mode,
    /// `WebPIUpdate` keeps the buffer it is given.
    data: PhantomData<&'a [u8]>,
}

impl Drop for Incremental<'_> {
    fn drop(&mut self) {
        // SAFETY: both came from libwebp and are not used again.
        unsafe {
            sys::WebPIDelete(self.decoder);
            sys::WebPFreeDecBuffer(&mut self.config.output);
        }
    }
}

impl<'a> Incremental<'a> {
    /// `WebPIDecode`, without data yet.
    pub fn new(request: &Request) -> Self {
        let mut config = Box::new(request.config());
        // SAFETY: the configuration was initialised, and stays where it is for
        // as long as the decoder lives.
        let decoder = unsafe { sys::WebPIDecode(ptr::null(), 0, &mut *config) };
        assert!(!decoder.is_null(), "out of memory");
        Incremental {
            decoder,
            config,
            mode: request.mode,
            data: PhantomData,
        }
    }

    /// `WebPIAppend`. Not to be mixed with [`update`](Self::update).
    pub fn append(&mut self, data: &[u8]) -> VP8StatusCode {
        // SAFETY: libwebp copies the data.
        unsafe { sys::WebPIAppend(self.decoder, data.as_ptr(), data.len()) }
    }

    /// `WebPIUpdate`, with all the data so far.
    pub fn update(&mut self, data: &'a [u8]) -> VP8StatusCode {
        // SAFETY: the data outlives the decoder.
        unsafe { sys::WebPIUpdate(self.decoder, data.as_ptr(), data.len()) }
    }

    /// How many rows are final, and their pixels, packed: `WebPIDecGetRGB`.
    pub fn rows(&self) -> (u32, Vec<u8>) {
        let (mut last_y, mut width, mut height, mut stride) = (0, 0, 0, 0);
        // SAFETY: the object and the out-pointers are valid.
        let pixels = unsafe {
            sys::WebPIDecGetRGB(
                self.decoder,
                &mut last_y,
                &mut width,
                &mut height,
                &mut stride,
            )
        };
        if pixels.is_null() {
            return (0, Vec::new());
        }
        let data = (0..last_y as usize)
            // SAFETY: `last_y` rows of `stride` bytes are there, of which
            // `width` pixels are the image's.
            .flat_map(|y| unsafe {
                slice::from_raw_parts(
                    pixels.add(y * stride as usize),
                    width as usize * self.mode.bytes(),
                )
            })
            .copied()
            .collect();
        (last_y as u32, data)
    }
}
