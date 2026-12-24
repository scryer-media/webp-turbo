#![no_main]

use libfuzzer_sys::fuzz_target;
use webp_turbo::{DecodeLimits, DecodeOptions, PixelFormat, Upsampling, read};

/// Images with more pixels are not decoded: they only take the fuzzer's time.
const MAX_PIXELS: u64 = 1 << 20;
/// The same for images that are decoded with a memory limit.
const MAX_PIXELS_LIMITED: u64 = 1 << 22;

/// The memory limit for an input: small, enough for most images, or none.
fn limits(input: &[u8]) -> DecodeLimits {
    match input.len() % 3 {
        0 => DecodeLimits::new(MAX_PIXELS_LIMITED).with_max_memory(1 << 20),
        1 => DecodeLimits::new(MAX_PIXELS_LIMITED).with_max_memory(64 << 20),
        _ => DecodeLimits::new(MAX_PIXELS),
    }
}

fuzz_target!(|input: &[u8]| {
    if let Ok(image) = read(input, MAX_PIXELS) {
        let _ = (image.icc_profile(), image.exif(), image.xmp());
        let options = DecodeOptions::new(image.native_format());
        let _ = image.memory_estimate(&options);
        let _ = image.to_pixels(&options);
    }

    // With a memory limit for some, the other upsampling, and room between the rows.
    if let Ok(image) = read(input, limits(input)) {
        let stride = image.width() as usize * 4 + input.len() % 5;
        let mut options = DecodeOptions::new(PixelFormat::Rgba8).with_upsampling(Upsampling::Nearest);
        if !image.is_animated() {
            options = options.with_stride(stride);
        }
        let _ = image.to_pixels(&options);
    }
});
