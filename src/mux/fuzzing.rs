//! What the targets in `fuzz/` run, as functions of the fuzzer's bytes. They
//! are here because the encoder and the container are private to the crate.
//!
//! The crate root declares this module under `cfg(fuzzing)`, which cargo-fuzz
//! sets, so it is in no other build.

use crate::container::{AnimEncoder, AnimEncoderOptions, AnimParams, Mux, encode_still};
use crate::decode::{DecodeOptions, decode, read};
use crate::enc::{self, AlphaFilter, Config, FilterType, Picture};
use crate::pixel::{PixelFormat, Rgba};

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
    fn argb(&mut self, width: usize, height: usize) -> Picture<'static> {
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
                0 => AlphaFilter::None,
                1 => AlphaFilter::Fast,
                _ => AlphaFilter::Best,
            },
            alpha_quality: self.up_to(100),
            pass: self.side(10) as u8,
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
    let image = decode(file, u64::MAX).expect("an encoded file decodes");
    assert_eq!((image.width, image.height), (width as u32, height as u32));
    let pixels = image.pixels.chunks_exact(4);
    pixels
        .map(|p| u32::from_be_bytes([p[3], p[0], p[1], p[2]]))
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
        y: bytes.plane(width * height).into(),
        u: bytes.plane(uv_width * uv_height).into(),
        v: bytes.plane(uv_width * uv_height).into(),
        y_stride: width,
        uv_stride: uv_width,
        a: if has_alpha {
            bytes.plane(width * height).into()
        } else {
            Default::default()
        },
        a_stride: if has_alpha { width } else { 0 },
        ..Picture::default()
    };
    let file = enc::encode(&config, &picture).expect("a small picture encodes");
    decode_still(&file, width, height);
}

/// Encodes ARGB pixels and decodes the result, which must be the same but for
/// what the settings let the encoder change.
pub fn encode_lossless(input: &[u8]) {
    let mut bytes = Bytes(input);
    let config = bytes.config(true);
    let (width, height) = (bytes.side(64), bytes.side(64));
    let picture = bytes.argb(width, height);
    let file = enc::encode(&config, &picture).expect("a small picture encodes");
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
/// and write, and from then on to the same bytes. The parts are also put into
/// another container.
pub fn mux_read(input: &[u8]) {
    let Ok(mut mux) = Mux::read(input) else {
        return;
    };
    let mut copy = Mux::new();
    let _ = mux.features();
    if let Ok(params) = mux.animation_params() {
        copy.set_animation_params(params);
    }
    for index in 0..mux.num_images() {
        if let Ok(frame) = mux.frame(index) {
            let _ = copy.push_frame(frame);
        }
    }
    for fourcc in [*b"ICCP", *b"EXIF", *b"XMP ", *b"VP8X", *b"ANIM"] {
        if let Ok(data) = mux.chunk(fourcc) {
            let _ = copy.set_chunk(fourcc, data);
        }
    }
    let _ = copy.assemble();
    let _ = copy.set_image(input);
    let _ = copy.assemble();
    if let Ok(file) = mux.assemble() {
        let write = |file: &[u8]| {
            let mut again = Mux::read(file).expect("a written file reads");
            again.assemble().expect("a written file can be written")
        };
        // The first time, a chunk in a lone frame can become one of the file.
        let file = write(&file);
        assert_eq!(write(&file), file);
    }
}

/// Encodes an animation and decodes every frame of the result.
pub fn anim_encode(input: &[u8]) {
    let mut bytes = Bytes(input);
    let (width, height) = (bytes.side(32), bytes.side(32));
    let options = AnimEncoderOptions {
        params: AnimParams {
            background: Rgba::from_file(bytes.u32().to_le_bytes()),
            loop_count: bytes.next().into(),
        },
        minimize_size: bytes.flag(),
        kmin: bytes.up_to(9).into(),
        kmax: bytes.up_to(9).into(),
        allow_mixed: bytes.flag(),
    };
    let mut encoder =
        AnimEncoder::new(width, height, options, encode_still).expect("a small canvas");
    let mut timestamp = bytes.u32();
    for _ in 0..bytes.side(8) {
        let lossless = bytes.flag();
        let config = bytes.config(lossless);
        let picture = bytes.argb(width, height);
        encoder
            .add(picture, timestamp, Some(&config))
            .expect("a small picture encodes");
        // Often zero, and sometimes near the longest a frame can have.
        let duration = u32::from(bytes.next()) << bytes.up_to(16);
        timestamp = timestamp.wrapping_add(duration);
    }
    if bytes.flag() {
        encoder.end(timestamp).expect("a duration in range");
    }
    let file = encoder.assemble().expect("an animation in range");

    let image = read(&file, u64::MAX).expect("an encoded file has a header");
    assert_eq!(
        (image.width(), image.height()),
        (width as u32, height as u32)
    );
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    if image.is_animated() {
        let mut frames = image.animation(&options).expect("a small image");
        let mut pixels = vec![0; frames.output_size().len];
        let mut next = || frames.next_frame(&mut pixels);
        while next().expect("an encoded frame decodes").is_some() {}
    } else {
        image.to_pixels(&options).expect("an encoded file decodes");
    }
}
