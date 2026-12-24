//! Calls into libwebp for comparing the container writer and the animation encoder.

use std::ffi::{c_char, c_int, c_void};
use std::marker::PhantomData;
use std::{ptr, slice};

use crate::decode::Mode;
use crate::sys::{
    self, WebPAnimDecoder, WebPAnimEncoder, WebPAnimEncoderOptions, WebPChunkId, WebPConfig,
    WebPData, WebPEncodingError, WebPMemoryWriter, WebPMux, WebPMuxAnimBlend, WebPMuxAnimDispose,
    WebPMuxAnimParams, WebPMuxError, WebPMuxFrameInfo, WebPPicture,
};
use crate::{Picture, Source, Yuva};

unsafe extern "C" {
    // Declared in libwebp's `src/mux/animi.h`, which has no public binding.
    fn WebPAnimEncoderRefineRect(
        prev_canvas: *const WebPPicture,
        curr_canvas: *const WebPPicture,
        is_lossless: c_int,
        quality: f32,
        x_offset: *mut c_int,
        y_offset: *mut c_int,
        width: *mut c_int,
        height: *mut c_int,
    ) -> c_int;
}

/// One animation frame: `WebPMuxFrameInfo`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// A still WebP file, or the payload of a `VP8 ` or `VP8L` chunk.
    pub bitstream: Vec<u8>,
    pub x_offset: i32,
    pub y_offset: i32,
    pub duration: i32,
    pub dispose_background: bool,
    pub no_blend: bool,
    /// False for a still image. Not read when writing.
    pub in_animation: bool,
}

/// Everything a container is built from.
#[derive(Clone, Debug, Default)]
pub struct Parts {
    /// The still image, set before any frames are pushed.
    pub image: Option<Vec<u8>>,
    pub frames: Vec<Frame>,
    /// Set in order with `WebPMuxSetChunk`.
    pub chunks: Vec<([u8; 4], Vec<u8>)>,
    /// Background colour and loop count.
    pub anim_params: Option<(u32, i32)>,
    pub canvas: Option<(i32, i32)>,
}

/// What `WebPMuxCreate` finds in a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contents {
    pub canvas: (i32, i32),
    /// The `VP8X` flags.
    pub flags: u32,
    pub frames: Vec<Frame>,
    /// Background colour and loop count.
    pub anim_params: Option<(u32, i32)>,
}

/// A `WebPMux` that is deleted on drop.
struct Mux(*mut WebPMux);

impl Drop for Mux {
    fn drop(&mut self) {
        // SAFETY: the object came from libwebp and is not used again.
        unsafe { sys::WebPMuxDelete(self.0) };
    }
}

fn check(error: WebPMuxError) -> Result<(), WebPMuxError> {
    match error {
        WebPMuxError::WEBP_MUX_OK => Ok(()),
        error => Err(error),
    }
}

/// Borrows `bytes`. The result must not outlive them.
fn data(bytes: &[u8]) -> WebPData {
    WebPData {
        bytes: bytes.as_ptr(),
        size: bytes.len(),
    }
}

const EMPTY: WebPData = WebPData {
    bytes: ptr::null(),
    size: 0,
};

/// Copies and frees data that libwebp allocated.
///
/// # Safety
/// `data` must be an allocation that libwebp handed over, and is not used
/// again.
unsafe fn take(data: WebPData) -> Vec<u8> {
    if data.bytes.is_null() {
        return Vec::new();
    }
    // SAFETY: guaranteed by the caller.
    unsafe {
        let bytes = slice::from_raw_parts(data.bytes, data.size).to_vec();
        sys::WebPFree(data.bytes as *mut c_void);
        bytes
    }
}

impl Mux {
    /// `WebPMuxCreate`, keeping a copy of the file's parts.
    fn read(file: &[u8]) -> Option<Mux> {
        // SAFETY: `file` is valid for the call, and its data is copied.
        let mux =
            unsafe { sys::WebPMuxCreateInternal(&data(file), 1, sys::WebPGetMuxABIVersion()) };
        (!mux.is_null()).then_some(Mux(mux))
    }

    /// `WebPMuxAssemble`.
    fn assemble(&mut self) -> Result<Vec<u8>, WebPMuxError> {
        let mut out = EMPTY;
        // SAFETY: the object and the out-pointer are valid.
        check(unsafe { sys::WebPMuxAssemble(self.0, &mut out) })?;
        // SAFETY: a successful call hands over the file.
        Ok(unsafe { take(out) })
    }

    fn frame(&self, nth: u32) -> Result<Frame, WebPMuxError> {
        let mut info = frame_info(EMPTY, 0, 0, 0, false, false);
        // SAFETY: the object and the out-pointer are valid.
        check(unsafe { sys::WebPMuxGetFrame(self.0, nth, &mut info) })?;
        Ok(Frame {
            // SAFETY: a successful call hands over the bitstream.
            bitstream: unsafe { take(info.bitstream) },
            x_offset: info.x_offset,
            y_offset: info.y_offset,
            duration: info.duration,
            dispose_background: info.dispose_method
                == WebPMuxAnimDispose::WEBP_MUX_DISPOSE_BACKGROUND,
            no_blend: info.blend_method == WebPMuxAnimBlend::WEBP_MUX_NO_BLEND,
            in_animation: info.id == WebPChunkId::WEBP_CHUNK_ANMF,
        })
    }
}

fn frame_info(
    bitstream: WebPData,
    x_offset: i32,
    y_offset: i32,
    duration: i32,
    dispose_background: bool,
    no_blend: bool,
) -> WebPMuxFrameInfo {
    WebPMuxFrameInfo {
        bitstream,
        x_offset,
        y_offset,
        duration,
        id: WebPChunkId::WEBP_CHUNK_ANMF,
        dispose_method: if dispose_background {
            WebPMuxAnimDispose::WEBP_MUX_DISPOSE_BACKGROUND
        } else {
            WebPMuxAnimDispose::WEBP_MUX_DISPOSE_NONE
        },
        blend_method: if no_blend {
            WebPMuxAnimBlend::WEBP_MUX_NO_BLEND
        } else {
            WebPMuxAnimBlend::WEBP_MUX_BLEND
        },
        pad: [0],
    }
}

/// Builds a file with `WebPMuxAssemble`. The error is that of the first call
/// that fails.
pub fn assemble(parts: &Parts) -> Result<Vec<u8>, WebPMuxError> {
    let mut mux = Mux(sys::WebPMuxNew());
    assert!(!mux.0.is_null());
    if let Some(image) = &parts.image {
        // SAFETY: valid pointers; the object borrows `image`, which outlives
        // it.
        check(unsafe { sys::WebPMuxSetImage(mux.0, &data(image), 0) })?;
    }
    for frame in &parts.frames {
        let info = frame_info(
            data(&frame.bitstream),
            frame.x_offset,
            frame.y_offset,
            frame.duration,
            frame.dispose_background,
            frame.no_blend,
        );
        // SAFETY: as for the image.
        check(unsafe { sys::WebPMuxPushFrame(mux.0, &info, 0) })?;
    }
    for (fourcc, bytes) in &parts.chunks {
        // SAFETY: as for the image; the tag has the four bytes that are read.
        check(unsafe {
            sys::WebPMuxSetChunk(mux.0, fourcc.as_ptr().cast::<c_char>(), &data(bytes), 0)
        })?;
    }
    if let Some((bgcolor, loop_count)) = parts.anim_params {
        let params = WebPMuxAnimParams {
            bgcolor,
            loop_count,
        };
        // SAFETY: valid pointers.
        check(unsafe { sys::WebPMuxSetAnimationParams(mux.0, &params) })?;
    }
    if let Some((width, height)) = parts.canvas {
        // SAFETY: a valid object.
        check(unsafe { sys::WebPMuxSetCanvasSize(mux.0, width, height) })?;
    }
    mux.assemble()
}

/// Reads a file with `WebPMuxCreate` and writes it with `WebPMuxAssemble`.
/// `None` when it cannot be read.
pub fn remux(file: &[u8]) -> Option<Result<Vec<u8>, WebPMuxError>> {
    // SAFETY: `file` is valid until after the object is gone, and its data is
    // borrowed. A copy of an empty chunk counts as none, and the file is refused.
    let mux = unsafe { sys::WebPMuxCreateInternal(&data(file), 0, sys::WebPGetMuxABIVersion()) };
    (!mux.is_null()).then(|| Mux(mux).assemble())
}

/// Reads a file with `WebPMuxCreate`. `None` when libwebp refuses it.
pub fn read(file: &[u8]) -> Option<Contents> {
    let mux = Mux::read(file)?;
    let (mut width, mut height, mut flags, mut count) = (0, 0, 0, 0);
    let mut params = WebPMuxAnimParams {
        bgcolor: 0,
        loop_count: 0,
    };
    // SAFETY: the object and the out-pointers are valid.
    let has_params = unsafe {
        check(sys::WebPMuxGetCanvasSize(mux.0, &mut width, &mut height)).ok()?;
        check(sys::WebPMuxGetFeatures(mux.0, &mut flags)).ok()?;
        check(sys::WebPMuxNumChunks(
            mux.0,
            WebPChunkId::WEBP_CHUNK_IMAGE,
            &mut count,
        ))
        .ok()?;
        check(sys::WebPMuxGetAnimationParams(mux.0, &mut params)).is_ok()
    };
    Some(Contents {
        canvas: (width, height),
        flags,
        frames: (1..=count as u32)
            .map(|nth| mux.frame(nth))
            .collect::<Result<_, _>>()
            .ok()?,
        anim_params: has_params.then_some((params.bgcolor, params.loop_count)),
    })
}

/// A picture holding `width * height` ARGB pixels.
fn argb_picture(width: u32, height: u32, argb: &[u32]) -> Picture {
    let (w, h) = (width as usize, height as usize);
    assert_eq!(argb.len(), w * h);
    let mut picture = Picture::new(width, height);
    picture.0.use_argb = 1;
    // SAFETY: the picture has its dimensions and form set.
    assert!(unsafe { sys::WebPPictureAlloc(&mut picture.0) } != 0);
    for (y, row) in argb.chunks_exact(w).enumerate() {
        // SAFETY: the allocation has `h` rows of `argb_stride >= w` pixels.
        unsafe {
            ptr::copy_nonoverlapping(
                row.as_ptr(),
                picture.0.argb.add(y * picture.0.argb_stride as usize),
                w,
            );
        }
    }
    picture
}

/// Encodes ARGB pixels with `WebPEncode`. Unlike [`encode`](crate::encode),
/// a lossy encode converts to YUV itself, as its configuration says, which is
/// how the animation encoder calls it.
pub fn encode_argb(
    config: &WebPConfig,
    width: u32,
    height: u32,
    argb: &[u32],
) -> Result<Vec<u8>, WebPEncodingError> {
    let mut picture = argb_picture(width, height, argb);
    // SAFETY: zero is the state `WebPMemoryWriterInit` then sets up.
    let mut writer: WebPMemoryWriter = unsafe { std::mem::zeroed() };
    // SAFETY: `writer` outlives the encode and is cleared below.
    unsafe { sys::WebPMemoryWriterInit(&mut writer) };
    picture.0.writer = Some(sys::WebPMemoryWrite);
    picture.0.custom_ptr = (&raw mut writer).cast();
    // SAFETY: `config` and the picture are valid; the writer is installed.
    let ok = unsafe { sys::WebPEncode(config, &mut picture.0) };
    let result = if ok != 0 {
        // SAFETY: the writer holds `size` bytes at `mem`.
        Ok(unsafe { slice::from_raw_parts(writer.mem, writer.size) }.to_vec())
    } else {
        Err(picture.0.error_code)
    };
    // SAFETY: the writer was initialised above and is not used again.
    unsafe { sys::WebPMemoryWriterClear(&mut writer) };
    result
}

/// Converts planes to ARGB with `WebPPictureYUVAToARGB`.
pub fn yuva_to_argb(yuva: &Yuva) -> Option<Vec<u32>> {
    let mut picture = Picture::import(yuva.width, yuva.height, Source::Yuva(yuva), false)?;
    // SAFETY: the picture holds YUV planes.
    if unsafe { sys::WebPPictureYUVAToARGB(&mut picture.0) } == 0 {
        return None;
    }
    let (w, stride) = (yuva.width as usize, picture.0.argb_stride as usize);
    Some(
        (0..yuva.height as usize)
            .flat_map(|y| {
                // SAFETY: the conversion allocated `height` rows of `stride`
                // pixels, of which `w` are the image.
                unsafe { slice::from_raw_parts(picture.0.argb.add(y * stride), w) }
                    .iter()
                    .copied()
            })
            .collect(),
    )
}

/// A picture of an animation, the size of the canvas.
#[derive(Clone, Copy, Debug)]
pub enum AnimPicture<'a> {
    /// `width * height` pixels.
    Argb(&'a [u32]),
    /// Converted to ARGB by the encoder.
    Yuva(&'a Yuva),
}

/// `WebPAnimEncoderOptionsInit`.
pub fn anim_options() -> WebPAnimEncoderOptions {
    // SAFETY: plain integers, for which zero is valid.
    let mut options: WebPAnimEncoderOptions = unsafe { std::mem::zeroed() };
    // SAFETY: a valid reference for the duration of the call.
    let ok = unsafe {
        sys::WebPAnimEncoderOptionsInitInternal(&mut options, sys::WebPGetMuxABIVersion())
    };
    assert!(ok != 0);
    options
}

/// Encodes an animation one picture at a time: `WebPAnimEncoder`.
pub struct AnimEncoder {
    encoder: *mut WebPAnimEncoder,
    width: u32,
    height: u32,
}

impl Drop for AnimEncoder {
    fn drop(&mut self) {
        // SAFETY: the object came from libwebp and is not used again.
        unsafe { sys::WebPAnimEncoderDelete(self.encoder) };
    }
}

impl AnimEncoder {
    /// `WebPAnimEncoderNew`.
    pub fn new(width: u32, height: u32, options: &WebPAnimEncoderOptions) -> Option<AnimEncoder> {
        // SAFETY: valid options.
        let encoder = unsafe {
            sys::WebPAnimEncoderNewInternal(
                width as c_int,
                height as c_int,
                options,
                sys::WebPGetMuxABIVersion(),
            )
        };
        (!encoder.is_null()).then_some(AnimEncoder {
            encoder,
            width,
            height,
        })
    }

    fn add_picture(
        &mut self,
        mut picture: Picture,
        timestamp: i32,
        config: Option<&WebPConfig>,
    ) -> Option<()> {
        let config = config.map_or(ptr::null(), ptr::from_ref);
        // SAFETY: valid pointers, or null where that means the default; the
        // encoder keeps no reference to the picture.
        let ok =
            unsafe { sys::WebPAnimEncoderAdd(self.encoder, &mut picture.0, timestamp, config) };
        (ok != 0).then_some(())
    }

    /// `WebPAnimEncoderAdd`. `None` when libwebp refuses the picture.
    pub fn add(
        &mut self,
        picture: AnimPicture<'_>,
        timestamp: i32,
        config: Option<&WebPConfig>,
    ) -> Option<()> {
        let (width, height) = (self.width, self.height);
        let picture = match picture {
            AnimPicture::Argb(argb) => argb_picture(width, height, argb),
            AnimPicture::Yuva(yuva) => Picture::import(width, height, Source::Yuva(yuva), false)?,
        };
        self.add_picture(picture, timestamp, config)
    }

    /// `WebPPictureImportRGBA` and `WebPAnimEncoderAdd`.
    pub fn add_rgba(
        &mut self,
        rgba: &[u8],
        timestamp: i32,
        config: Option<&WebPConfig>,
    ) -> Option<()> {
        let picture = Picture::import(self.width, self.height, Source::Rgba(rgba), true)?;
        self.add_picture(picture, timestamp, config)
    }

    /// The final `WebPAnimEncoderAdd`, with no picture.
    pub fn end(&mut self, timestamp: i32) -> Option<()> {
        // SAFETY: a null picture ends the animation.
        let ok = unsafe {
            sys::WebPAnimEncoderAdd(self.encoder, ptr::null_mut(), timestamp, ptr::null())
        };
        (ok != 0).then_some(())
    }

    /// `WebPAnimEncoderSetChunk`.
    pub fn set_chunk(&mut self, fourcc: [u8; 4], bytes: &[u8]) -> Option<()> {
        // SAFETY: valid pointers; the data is copied.
        let result = unsafe {
            sys::WebPAnimEncoderSetChunk(self.encoder, fourcc.as_ptr().cast(), &data(bytes), 1)
        };
        check(result).ok()
    }

    /// `WebPAnimEncoderAssemble`.
    pub fn assemble(self) -> Option<Vec<u8>> {
        let mut out = EMPTY;
        // SAFETY: the object and the out-pointer are valid.
        let ok = unsafe { sys::WebPAnimEncoderAssemble(self.encoder, &mut out) };
        // SAFETY: the call hands over the file, or leaves the data empty.
        let file = unsafe { take(out) };
        (ok != 0).then_some(file)
    }
}

/// Encodes an animation with `WebPAnimEncoder`. Each picture comes with its
/// timestamp and configuration; `end` is the timestamp of the final call with
/// no frame, if there is to be one. `None` when any call fails.
pub fn anim_encode(
    width: u32,
    height: u32,
    options: &WebPAnimEncoderOptions,
    pictures: &[(AnimPicture<'_>, i32, Option<WebPConfig>)],
    end: Option<i32>,
    chunks: &[([u8; 4], &[u8])],
) -> Option<Vec<u8>> {
    let mut encoder = AnimEncoder::new(width, height, options)?;
    for (picture, timestamp, config) in pictures {
        encoder.add(*picture, *timestamp, config.as_ref())?;
    }
    if let Some(end) = end {
        encoder.end(end)?;
    }
    for (fourcc, bytes) in chunks {
        encoder.set_chunk(*fourcc, bytes)?;
    }
    encoder.assemble()
}

/// Decodes the frames of an animation to full RGBA canvases on one thread:
/// `WebPAnimDecoder` with its default options.
pub struct AnimDecoder<'a> {
    decoder: *mut WebPAnimDecoder,
    info: sys::WebPAnimInfo,
    /// libwebp reads the file as it decodes.
    file: PhantomData<&'a [u8]>,
}

impl Drop for AnimDecoder<'_> {
    fn drop(&mut self) {
        // SAFETY: the object came from libwebp and is not used again.
        unsafe { sys::WebPAnimDecoderDelete(self.decoder) };
    }
}

impl<'a> AnimDecoder<'a> {
    /// `WebPAnimDecoderNew`. `None` when libwebp refuses the file.
    pub fn new(file: &'a [u8]) -> Option<AnimDecoder<'a>> {
        AnimDecoder::with_mode(file, Mode::Rgba)
    }

    /// The same with a layout for the canvas. `None` also when libwebp does not
    /// have it for animations.
    pub fn with_mode(file: &'a [u8], mode: Mode) -> Option<AnimDecoder<'a>> {
        let options = sys::WebPAnimDecoderOptions {
            color_mode: mode.csp(),
            use_threads: 0,
            padding: [0; 7],
        };
        // SAFETY: the options are read during the call only, and `file`
        // outlives the decoder, which keeps a pointer to it.
        let decoder = unsafe { sys::WebPAnimDecoderNew(&data(file), &options) };
        if decoder.is_null() {
            return None;
        }
        let info = sys::WebPAnimInfo {
            canvas_width: 0,
            canvas_height: 0,
            loop_count: 0,
            bgcolor: 0,
            frame_count: 0,
            pad: [0; 4],
        };
        let mut decoder = AnimDecoder {
            decoder,
            info,
            file: PhantomData,
        };
        // SAFETY: the object and the out-pointer are valid.
        let ok = unsafe { sys::WebPAnimDecoderGetInfo(decoder.decoder, &mut decoder.info) };
        (ok != 0).then_some(decoder)
    }

    /// The width and height of the canvas.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.info.canvas_width, self.info.canvas_height)
    }

    pub fn num_frames(&self) -> u32 {
        self.info.frame_count
    }

    /// The canvas with the next frame on it, in libwebp's own memory, and the
    /// time in milliseconds at which the frame ends: `WebPAnimDecoderGetNext`.
    /// `None` after the last frame and when the frame cannot be decoded.
    pub fn next_frame(&mut self) -> Option<(&[u8], i32)> {
        let (mut canvas, mut timestamp) = (ptr::null_mut(), 0);
        // SAFETY: the object and the out-pointers are valid.
        let ok = unsafe { sys::WebPAnimDecoderGetNext(self.decoder, &mut canvas, &mut timestamp) };
        if ok == 0 {
            return None;
        }
        let len = self.info.canvas_width as usize * self.info.canvas_height as usize * 4;
        // SAFETY: the canvas has `len` bytes, and stays as it is until the
        // next call, which the borrow of `self` puts off.
        Some((unsafe { slice::from_raw_parts(canvas, len) }, timestamp))
    }
}

/// Shrinks a rectangle, given as `(x, y, width, height)`, to what changed
/// between two canvases: `WebPAnimEncoderRefineRect`.
pub fn refine_rect(
    (width, height): (u32, u32),
    prev: &[u32],
    curr: &[u32],
    is_lossless: bool,
    quality: f32,
    (mut x, mut y, mut w, mut h): (i32, i32, i32, i32),
) -> Option<(i32, i32, i32, i32)> {
    let prev = argb_picture(width, height, prev);
    let curr = argb_picture(width, height, curr);
    // SAFETY: two ARGB pictures of one size, and valid out-pointers.
    let ok = unsafe {
        WebPAnimEncoderRefineRect(
            &prev.0,
            &curr.0,
            is_lossless.into(),
            quality,
            &mut x,
            &mut y,
            &mut w,
            &mut h,
        )
    };
    (ok != 0).then_some((x, y, w, h))
}

/// Decodes a still file of this width into packed RGB or RGBA:
/// `WebPDecodeRGBInto` and `WebPDecodeRGBAInto`. False when libwebp refuses the
/// file or `pixels` is too small.
pub fn decode_into(file: &[u8], width: u32, has_alpha: bool, pixels: &mut [u8]) -> bool {
    let decode = if has_alpha {
        sys::WebPDecodeRGBAInto
    } else {
        sys::WebPDecodeRGBInto
    };
    let stride = width as c_int * if has_alpha { 4 } else { 3 };
    // SAFETY: the pointers and lengths describe `file` and `pixels`, and
    // libwebp writes nothing when the image does not fit in them.
    let out = unsafe {
        decode(
            file.as_ptr(),
            file.len(),
            pixels.as_mut_ptr(),
            pixels.len(),
            stride,
        )
    };
    !out.is_null()
}

/// What libwebp reads in the headers of a file: `WebPBitstreamFeatures`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    pub width: u32,
    pub height: u32,
    pub has_alpha: bool,
    pub has_animation: bool,
}

/// `WebPGetFeatures`. `None` when libwebp refuses the file by its headers.
pub fn features(file: &[u8]) -> Option<Features> {
    // SAFETY: zero is a valid value for a struct of integers.
    let mut features: sys::WebPBitstreamFeatures = unsafe { std::mem::zeroed() };
    // SAFETY: the pointer and length describe `file`, and the out-pointer is
    // valid.
    let status = unsafe { sys::WebPGetFeatures(file.as_ptr(), file.len(), &mut features) };
    (status == sys::VP8StatusCode::VP8_STATUS_OK).then_some(Features {
        width: features.width as u32,
        height: features.height as u32,
        has_alpha: features.has_alpha != 0,
        has_animation: features.has_animation != 0,
    })
}
