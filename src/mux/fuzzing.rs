//! What the targets in `fuzz/` run, as functions of the fuzzer's bytes. They
//! are here because the encoder and the container are private to the crate.
//!
//! The crate root declares this module under `cfg(fuzzing)`, which cargo-fuzz
//! sets, so it is in no other build.

use std::io::Cursor;

use crate::decoder::WebPDecoder;
use crate::enc::{AlphaFiltering, Config, EncodeError, FilterType, ImageHint, Picture, vp8, vp8l};
use crate::mux::{AnimEncoder, AnimEncoderOptions, AnimParams, Mux};

/// Takes settings and pixels from the input, and zeros once it runs out.
struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn next(&mut self) -> u8 {
        self.0.split_off_first().copied().unwrap_or(0)
    }

    /// A value in `0..=max`.
    fn up_to(&mut self, max: u8) -> u8 {
        (u16::from(self.next()) % (u16::from(max) + 1)) as u8
    }

    fn flag(&mut self) -> bool {
        self.next() & 1 != 0
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes([self.next(), self.next(), self.next(), self.next()])
    }

    fn side(&mut self, max: u8) -> usize {
        1 + usize::from(self.up_to(max - 1))
    }

    fn plane(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next()).collect()
    }

    /// Pixels, of which some repeat the last so that there are runs.
    fn argb(&mut self, width: usize, height: usize) -> Picture {
        let mut pixel = 0;
        let mut argb = Vec::with_capacity(width * height);
        while argb.len() < width * height {
            let run = 1 + usize::from(self.up_to(15));
            pixel = match self.up_to(3) {
                0 => self.u32(),
                1 => self.u32() | 0xff00_0000,
                2 => u32::wrapping_add(pixel, 0x0001_0101),
                _ => 0,
            };
            argb.extend(std::iter::repeat_n(pixel, run));
        }
        argb.truncate(width * height);
        Picture {
            use_argb: true,
            width,
            height,
            argb,
            argb_stride: width,
            ..Picture::default()
        }
    }

    /// A configuration that passes validation.
    fn config(&mut self, lossless: bool) -> Config {
        let qmin = self.up_to(100);
        let config = Config {
            lossless,
            quality: f32::from(self.up_to(100)),
            method: self.up_to(6),
            image_hint: match self.up_to(3) {
                0 => ImageHint::Default,
                1 => ImageHint::Picture,
                2 => ImageHint::Photo,
                _ => ImageHint::Graph,
            },
            target_size: if self.flag() { self.next().into() } else { 0 },
            target_psnr: if self.flag() {
                self.up_to(60).into()
            } else {
                0.0
            },
            segments: self.side(4) as u8,
            sns_strength: self.up_to(100),
            filter_strength: self.up_to(100),
            filter_sharpness: self.up_to(7),
            filter_type: if self.flag() {
                FilterType::Simple
            } else {
                FilterType::Strong
            },
            autofilter: self.flag(),
            alpha_compression: self.flag(),
            alpha_filtering: match self.up_to(2) {
                0 => AlphaFiltering::None,
                1 => AlphaFiltering::Fast,
                _ => AlphaFiltering::Best,
            },
            alpha_quality: self.up_to(100),
            pass: self.side(10) as u8,
            show_compressed: self.flag(),
            preprocessing: self.up_to(7),
            partitions: self.up_to(3),
            partition_limit: self.up_to(100),
            emulate_jpeg_size: self.flag(),
            thread_level: self.flag(),
            low_memory: self.flag(),
            near_lossless: if self.flag() { self.up_to(100) } else { 100 },
            exact: self.flag(),
            use_sharp_yuv: self.flag(),
            qmin,
            qmax: qmin + self.up_to(100 - qmin),
        };
        config.validate().expect("every setting is in range");
        config
    }
}

/// Decodes a still file, which must be `width` by `height`, to ARGB.
fn decode_still(file: &[u8], width: usize, height: usize) -> Vec<u32> {
    let mut decoder = WebPDecoder::new(Cursor::new(file)).expect("an encoded file has a header");
    assert_eq!(decoder.dimensions(), (width as u32, height as u32));
    let mut pixels = vec![0; decoder.output_buffer_size().expect("a small image")];
    decoder
        .read_image(&mut pixels)
        .expect("an encoded file decodes");
    pixels
        .chunks_exact(if decoder.has_alpha() { 4 } else { 3 })
        .map(|p| u32::from_be_bytes([p.get(3).copied().unwrap_or(0xff), p[0], p[1], p[2]]))
        .collect()
}

/// Encodes YUV planes, with or without alpha, and decodes the result.
pub fn encode_lossy(input: &[u8]) {
    let mut bytes = Bytes(input);
    let config = bytes.config(false);
    let (width, height) = (bytes.side(64), bytes.side(64));
    let (uv_width, uv_height) = (width.div_ceil(2), height.div_ceil(2));
    let has_alpha = bytes.flag();
    let picture = Picture {
        use_argb: false,
        width,
        height,
        y: bytes.plane(width * height),
        u: bytes.plane(uv_width * uv_height),
        v: bytes.plane(uv_width * uv_height),
        y_stride: width,
        uv_stride: uv_width,
        a: if has_alpha {
            bytes.plane(width * height)
        } else {
            Vec::new()
        },
        a_stride: if has_alpha { width } else { 0 },
        ..Picture::default()
    };
    let file = vp8::encode(&config, &picture).expect("a small picture encodes");
    decode_still(&file, width, height);
}

/// Encodes ARGB pixels and decodes the result, which must be the same but for
/// what the settings let the encoder change.
pub fn encode_lossless(input: &[u8]) {
    let mut bytes = Bytes(input);
    let config = bytes.config(true);
    let (width, height) = (bytes.side(64), bytes.side(64));
    let picture = bytes.argb(width, height);
    let file = vp8l::encode(&config, &picture).expect("a small picture encodes");
    let decoded = decode_still(&file, width, height);
    if config.near_lossless == 100 {
        for (&before, &after) in picture.argb.iter().zip(&decoded) {
            // The colour of a transparent pixel is kept only if asked.
            if config.exact || before >> 24 != 0 {
                assert_eq!(before, after);
            } else {
                assert_eq!(after >> 24, 0);
            }
        }
    }
}

/// Reads arbitrary bytes as a container. What can be written back must read
/// and write to the same bytes.
pub fn mux_read(input: &[u8]) {
    let Ok(mut mux) = Mux::read(input) else {
        return;
    };
    let _ = mux.canvas_size();
    let _ = mux.features();
    let _ = mux.animation_params();
    for index in 0..mux.num_images() {
        let _ = mux.frame(index);
    }
    for fourcc in [*b"ICCP", *b"EXIF", *b"XMP ", *b"VP8X", *b"ANIM"] {
        let _ = mux.chunk(fourcc);
    }
    if let Ok(file) = mux.assemble() {
        let mut again = Mux::read(&file).expect("a written file reads");
        assert_eq!(again.assemble().as_ref(), Ok(&file));
    }
}

/// Encodes an animation and decodes every frame of the result.
pub fn anim_encode(input: &[u8]) {
    let mut bytes = Bytes(input);
    let (width, height) = (bytes.side(32), bytes.side(32));
    let options = AnimEncoderOptions {
        params: AnimParams {
            bgcolor: bytes.u32(),
            loop_count: bytes.next().into(),
        },
        minimize_size: bytes.flag(),
        kmin: bytes.up_to(9).into(),
        kmax: bytes.up_to(9).into(),
        allow_mixed: bytes.flag(),
    };
    let mut encoder =
        AnimEncoder::new(width, height, options, encode_frame).expect("a small canvas");
    let mut timestamp = bytes.u32();
    for _ in 0..bytes.side(8) {
        let lossless = bytes.flag();
        let config = bytes.config(lossless);
        let picture = bytes.argb(width, height);
        encoder
            .add(&picture, timestamp, Some(&config))
            .expect("a small picture encodes");
        // Often zero, and sometimes near the longest a frame can have.
        let duration = u32::from(bytes.next()) << bytes.up_to(16);
        timestamp = timestamp.wrapping_add(duration);
    }
    if bytes.flag() {
        encoder.end(timestamp).expect("a duration in range");
    }
    let file = encoder.assemble().expect("an animation in range");

    let mut decoder = WebPDecoder::new(Cursor::new(&file)).expect("an encoded file has a header");
    assert_eq!(decoder.dimensions(), (width as u32, height as u32));
    let mut pixels = vec![0; decoder.output_buffer_size().expect("a small image")];
    if decoder.is_animated() {
        for _ in 0..decoder.num_frames() {
            decoder
                .read_frame(&mut pixels)
                .expect("an encoded frame decodes");
        }
    } else {
        decoder
            .read_image(&mut pixels)
            .expect("an encoded file decodes");
    }
}

/// The still encoder for a frame. A lossy one takes its planes straight from
/// the colour channels: what they show does not matter here.
fn encode_frame(config: &Config, picture: &Picture) -> Result<Vec<u8>, EncodeError> {
    if config.lossless {
        return vp8l::encode(config, picture);
    }
    let (width, height) = (picture.width, picture.height);
    let (uv_width, uv_height) = (picture.uv_width(), picture.uv_height());
    let plane =
        |shift: u32| -> Vec<u8> { picture.argb.iter().map(|p| (p >> shift) as u8).collect() };
    let chroma = |shift: u32| -> Vec<u8> {
        (0..uv_width * uv_height)
            .map(|i| picture.argb[i / uv_width * 2 * width + i % uv_width * 2])
            .map(|p| (p >> shift) as u8)
            .collect()
    };
    let has_alpha = picture.argb.iter().any(|p| p >> 24 != 0xff);
    let picture = Picture {
        use_argb: false,
        width,
        height,
        y: plane(8),
        u: chroma(0),
        v: chroma(16),
        y_stride: width,
        uv_stride: uv_width,
        a: if has_alpha { plane(24) } else { Vec::new() },
        a_stride: if has_alpha { width } else { 0 },
        ..Picture::default()
    };
    vp8::encode(config, &picture)
}
