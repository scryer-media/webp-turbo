#![no_main]

use libfuzzer_sys::fuzz_target;
use webp_turbo::{
    Channel, DecodeError, DecodeLimits, DecodeOptions, DecodeOutput, PixelFormat, Upsampling, read,
};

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
        for output in [
            DecodeOutput::ToPixels(options),
            DecodeOutput::PixelRows(options),
            DecodeOutput::Planes,
            DecodeOutput::Rows,
        ] {
            let _ = image.memory_estimate(output);
        }
        let _ = image.to_pixels(&options);
    }

    // With a memory limit for some, the other upsampling, and room between the rows.
    if let Ok(image) = read(input, limits(input)) {
        let stride = image.width() as usize * 4 + input.len() % 5;
        let mut options =
            DecodeOptions::new(PixelFormat::Rgba8).with_upsampling(Upsampling::Nearest);
        if !image.is_animated() {
            options = options.with_stride(stride);
        }
        let pixels = image.to_pixels(&options);

        // Rows take another amount of memory, so that only one of them can be refused.
        let mut rows = Vec::new();
        let result = image.decode_pixel_rows(&options, |part| {
            for row in part.rows().filter_map(|y| part.row(y)) {
                rows.extend_from_slice(row);
            }
            Ok::<_, DecodeError>(())
        });
        if let (Ok(pixels), Ok(())) = (pixels, result) {
            let row_len = image.width() as usize * 4;
            let packed = pixels.chunks(if image.is_animated() { row_len } else { stride });
            assert!(
                packed.flat_map(|row| &row[..row_len]).eq(&rows),
                "other rows"
            );
        }

        let mut luma = Vec::new();
        let result = image.decode_rows(|part| {
            let plane = part.plane(Channel::Luma).expect("there is always luma");
            for row in plane.rows().filter_map(|y| plane.row(y)) {
                luma.extend_from_slice(row);
            }
            Ok::<_, DecodeError>(())
        });
        if let (Ok(planes), Ok(())) = (image.decode_planes(), result) {
            assert!(planes.luma == luma, "another plane");
        }
    }
});
