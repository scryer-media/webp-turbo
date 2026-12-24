#![no_main]

use std::io::{BufRead, BufReader, Cursor, Seek};

use libfuzzer_sys::fuzz_target;
use webp_turbo::{UpsamplingMethod, WebPDecoder};

/// Larger canvases are not decoded, and an animation no further than this many
/// pixels: they only take the fuzzer's time.
const MAX_PIXELS: usize = 1 << 20;
/// The same for animations that are decoded with a memory limit.
const MAX_PIXELS_LIMITED: usize = 1 << 22;

/// The memory limit for an input: small, enough for most images, or none.
fn memory_limit(input: &[u8]) -> Option<usize> {
    [Some(1 << 20), Some(64 << 20), None][input.len() % 3]
}

fn decode<R: BufRead + Seek>(decoder: &mut WebPDecoder<R>, max_pixels: usize) {
    let (width, height) = decoder.dimensions();
    let canvas = width as usize * height as usize;
    if canvas > max_pixels {
        return;
    }
    let mut pixels = vec![0; decoder.output_buffer_size().expect("a small canvas")];
    for _ in 0..(max_pixels / canvas).min(64) {
        if decoder.read_frame(&mut pixels).is_err() {
            break;
        }
    }
    // The first frame alone, which leaves the animation where it is.
    let _ = decoder.read_image(&mut pixels);
    let _ = decoder.read_frame(&mut pixels);
}

fuzz_target!(|input: &[u8]| {
    let Ok(mut decoder) = WebPDecoder::new(Cursor::new(input)) else {
        return;
    };
    if !decoder.is_animated() {
        return;
    }
    decode(&mut decoder, MAX_PIXELS);

    // Again on a background color, with a memory limit for some, the other upsampling,
    // and a reader that never has a whole chunk in its buffer.
    let reader = BufReader::with_capacity(16, Cursor::new(input));
    let mut decoder = WebPDecoder::new(reader).expect("the file was read before");
    let mut max_pixels = MAX_PIXELS;
    if let Some(limit) = memory_limit(input) {
        decoder.set_memory_limit(limit);
        max_pixels = MAX_PIXELS_LIMITED;
    }
    decoder.set_lossy_upsampling(UpsamplingMethod::Simple);
    decoder
        .set_background_color([10, 20, 30, 128].into())
        .expect("an animation has a background");
    decode(&mut decoder, max_pixels);
    decoder.reset_animation();
    decode(&mut decoder, max_pixels);
});
