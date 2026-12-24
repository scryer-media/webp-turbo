#![no_main]

use std::io::{BufRead, BufReader, Cursor, Seek};

use libfuzzer_sys::fuzz_target;
use webp_turbo::vp8::Vp8Decoder;
use webp_turbo::{UpsamplingMethod, WebPDecodeOptions, WebPDecoder};

/// Images with more pixels are not decoded: they only take the fuzzer's time.
const MAX_PIXELS: usize = 1 << 20;
/// The same for images that are decoded with a memory limit.
const MAX_PIXELS_LIMITED: usize = 1 << 22;

/// The memory limit for an input: small, enough for most images, or none.
fn memory_limit(input: &[u8]) -> Option<usize> {
    [Some(1 << 20), Some(64 << 20), None][input.len() % 3]
}

fn decode<R: BufRead + Seek>(mut decoder: WebPDecoder<R>, max_pixels: usize) {
    let _ = decoder.icc_profile();
    let _ = decoder.exif_metadata();
    let _ = decoder.xmp_metadata();
    let (width, height) = decoder.dimensions();
    if width as usize * height as usize <= max_pixels {
        let mut pixels = vec![0; decoder.output_buffer_size().expect("a small image")];
        let _ = decoder.read_image(&mut pixels);
    }
}

fuzz_target!(|input: &[u8]| {
    if let Ok(decoder) = WebPDecoder::new(Cursor::new(input)) {
        decode(decoder, MAX_PIXELS);
    }

    // With a memory limit for some, the other upsampling, and a reader that never has a
    // whole chunk in its buffer.
    let mut options = WebPDecodeOptions::default();
    options.lossy_upsampling = UpsamplingMethod::Simple;
    let reader = BufReader::with_capacity(16, Cursor::new(input));
    if let Ok(mut decoder) = WebPDecoder::new_with_options(reader, options) {
        let mut max_pixels = MAX_PIXELS;
        if let Some(limit) = memory_limit(input) {
            decoder.set_memory_limit(limit);
            max_pixels = MAX_PIXELS_LIMITED;
        }
        decode(decoder, max_pixels);
    }

    // The planes of a file that is a lone VP8 chunk.
    if let Some(frame) = input.get(20..)
        && let Some(&[w0, w1, h0, h1]) = frame.get(6..10)
    {
        let side = |bytes| usize::from(u16::from_le_bytes(bytes) & 0x3fff);
        if side([w0, w1]) * side([h0, h1]) <= MAX_PIXELS {
            let _ = Vp8Decoder::decode_frame(frame);
        }
    }
});
