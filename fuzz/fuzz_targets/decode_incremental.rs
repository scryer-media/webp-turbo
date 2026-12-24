#![no_main]

use libfuzzer_sys::fuzz_target;
use webp_turbo::{
    AlphaOutput, Crop, DecodeError, DecodeLimits, DecodeOptions, IncrementalDecoder, PixelFormat,
    Unsupported, read,
};

/// Images with more pixels are not decoded: they only take the fuzzer's time.
const MAX_PIXELS: u64 = 1 << 20;

fn decode(
    file: &[u8],
    limits: DecodeLimits,
    options: &DecodeOptions,
) -> Result<Vec<u8>, DecodeError> {
    let image = read(file, limits)?;
    if image.is_animated() {
        return Err(Unsupported::IncrementalAnimation.into());
    }
    image.to_pixels(options)
}

fuzz_target!(|file: &[u8]| {
    // How it is decoded depends on all of it.
    let hash = |hash: u32, &b: &u8| (hash ^ u32::from(b)).wrapping_mul(0x0100_0193);
    let mut rng = file.iter().fold(0x811c_9dc5, hash) | 1;
    let (format, crop) = (rng >> 8, rng >> 16);
    let mut options = match format % 4 {
        0 => DecodeOptions::new(PixelFormat::Rgba8),
        1 => DecodeOptions::new(PixelFormat::Bgr8),
        2 => DecodeOptions::new(PixelFormat::Bgra8),
        _ => DecodeOptions::new(PixelFormat::Argb8).with_alpha(AlphaOutput::Premultiplied),
    };
    let limits = DecodeLimits::new(MAX_PIXELS);
    if let Ok(image) = read(file, limits)
        && crop & 1 != 0
    {
        let (width, height) = (image.width(), image.height());
        let (left, top) = (width * (crop >> 1 & 7) / 8, height / 3);
        let crop = Crop::new(left, top, (width - left).div_ceil(2), 1 + height / 3);
        options = options.with_crop(crop);
    }
    let expected = decode(file, limits, &options);

    let mut decoder = IncrementalDecoder::new(limits, &options);
    let mut rest = file;
    let mut num_rows = 0;
    // How much of the pixels was compared.
    let mut checked = 0;
    let mut result = Ok(());
    while !rest.is_empty() && result.is_ok() {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        let len = (rng >> 8) as usize % (1 << (rng % 14));
        let (piece, after) = rest.split_at(len.min(rest.len()));
        rest = after;
        result = decoder.push(piece).map(|_| ());
        assert!(decoder.num_rows() >= num_rows, "rows went away");
        num_rows = decoder.num_rows();
        // Those from before are compared again at the end, once.
        let rows = decoder.rows();
        if let Ok(expected) = &expected
            && rows.len() > checked
        {
            let expected = expected.get(checked..rows.len());
            assert!(expected == Some(&rows[checked..]), "other rows");
            checked = rows.len();
        }
    }
    let result = result.and_then(|()| decoder.finish());
    assert_eq!(result.is_ok(), expected.is_ok(), "{result:?}");
    if let Ok(expected) = expected {
        assert!(decoder.into_pixels() == expected, "another image");
    }
});
