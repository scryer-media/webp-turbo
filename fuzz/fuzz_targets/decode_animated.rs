#![no_main]

use libfuzzer_sys::fuzz_target;
use webp_turbo::{Animation, DecodeLimits, DecodeOptions, Rgba, Upsampling, read};

/// Larger canvases are not decoded, and an animation no further than this many
/// pixels: they only take the fuzzer's time.
const MAX_PIXELS: u64 = 1 << 20;
/// The same for animations that are decoded with a memory limit.
const MAX_PIXELS_LIMITED: u64 = 1 << 22;

/// The memory limit for an input: small, enough for most images, or none.
fn limits(input: &[u8]) -> DecodeLimits {
    match input.len() % 3 {
        0 => DecodeLimits::new(MAX_PIXELS_LIMITED).with_max_memory(1 << 20),
        1 => DecodeLimits::new(MAX_PIXELS_LIMITED).with_max_memory(64 << 20),
        _ => DecodeLimits::new(MAX_PIXELS),
    }
}

fn decode(animation: &mut Animation<'_>, max_pixels: u64) {
    let size = animation.output_size();
    let canvas = u64::from(size.width) * u64::from(size.height);
    let mut pixels = vec![0; size.len];
    for _ in 0..(max_pixels / canvas).min(64) {
        if !matches!(animation.next_frame(&mut pixels), Ok(Some(_))) {
            break;
        }
    }
    let _ = animation.next_frame(&mut pixels);
}

fuzz_target!(|input: &[u8]| {
    let Ok(image) = read(input, MAX_PIXELS_LIMITED) else {
        return;
    };
    let options = DecodeOptions::new(image.native_format());
    let Ok(mut animation) = image.animation(&options) else {
        return;
    };
    if u64::from(image.width()) * u64::from(image.height()) <= MAX_PIXELS {
        decode(&mut animation, MAX_PIXELS);
        // The first frame alone.
        let _ = image.to_pixels(&options);
    }

    // Again on a background color, with a memory limit for some, and the other
    // upsampling.
    let limits = limits(input);
    let Ok(image) = read(input, limits) else {
        return;
    };
    let options = options.with_upsampling(Upsampling::Nearest);
    let animation = image.animation(&options).expect("it was one before");
    let mut animation = animation.with_background(Rgba::new(10, 20, 30, 128));
    decode(&mut animation, limits.max_pixels());
    animation.rewind();
    decode(&mut animation, limits.max_pixels());
});
