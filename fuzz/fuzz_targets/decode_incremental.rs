#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use webp_turbo::{
    CropRect, DecodingError, IncrementalDecoder, OutputFormat, WebPDecodeOptions, WebPDecoder,
};

/// Images with more pixels are not decoded: they only take the fuzzer's time.
const MAX_PIXELS: usize = 1 << 20;

fn decode(file: &[u8], options: &WebPDecodeOptions) -> Result<Vec<u8>, DecodingError> {
    let mut decoder = WebPDecoder::new_with_options(Cursor::new(file), options.clone())?;
    if decoder.is_animated() {
        return Err(DecodingError::UnsupportedFeature(String::new()));
    }
    let mut pixels = vec![0; decoder.output_buffer_size().expect("a small image")];
    decoder.read_image(&mut pixels)?;
    Ok(pixels)
}

fuzz_target!(|file: &[u8]| {
    // How it is decoded depends on all of it.
    let hash = |hash: u32, &b: &u8| (hash ^ u32::from(b)).wrapping_mul(0x0100_0193);
    let mut rng = file.iter().fold(0x811c_9dc5, hash) | 1;
    let (format, crop) = (rng >> 8, rng >> 16);
    let mut options = WebPDecodeOptions::default();
    options.output_format = match format % 4 {
        0 => None,
        1 => Some(OutputFormat::Bgr),
        2 => Some(OutputFormat::Bgra),
        _ => Some(OutputFormat::ArgbPremultiplied),
    };
    if let Ok(decoder) = WebPDecoder::new(Cursor::new(file)) {
        let (width, height) = decoder.dimensions();
        if width as usize * height as usize > MAX_PIXELS {
            return;
        }
        if crop & 1 != 0 {
            let (left, top) = (width * (crop >> 1 & 7) / 8, height / 3);
            options.crop = Some(CropRect::new(
                left,
                top,
                (width - left).div_ceil(2),
                1 + height / 3,
            ));
        }
    }
    let expected = decode(file, &options);

    let mut decoder = IncrementalDecoder::new_with_options(options);
    // For what `WebPDecoder` does not open.
    decoder.set_memory_limit(64 << 20);
    let mut rest = file;
    let mut num_rows = 0;
    let mut result = Ok(());
    while !rest.is_empty() && result.is_ok() {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        let len = (rng >> 8) as usize % (1 << (rng % 14));
        let (piece, after) = rest.split_at(len.min(rest.len()));
        rest = after;
        result = decoder.append(piece).map(|_| ());
        assert!(decoder.num_rows() >= num_rows, "rows went away");
        num_rows = decoder.num_rows();
        if let Ok(expected) = &expected {
            assert!(expected.starts_with(decoder.rows()), "other rows");
        }
    }
    let result = result.and_then(|()| decoder.finish());
    assert_eq!(result.is_ok(), expected.is_ok(), "{result:?}");
    if let Ok(expected) = expected {
        assert!(decoder.into_pixels() == expected, "another image");
    }
});
