//! What the tests of the encoder share.

use libwebp_oracle::sys;

use super::{AlphaFiltering, Config, FilterType, ImageHint};
use crate::dsp::enc::tests::Rng;

/// One pixel, sides that are odd, whole macroblocks, and several of each.
pub(crate) const SIZES: [(u32, u32); 4] = [(1, 1), (15, 17), (64, 48), (131, 77)];

/// The same settings as libwebp's own struct.
pub(crate) fn to_libwebp(config: &Config) -> sys::WebPConfig {
    let mut c = libwebp_oracle::config();
    c.lossless = config.lossless.into();
    c.quality = config.quality;
    c.method = config.method.into();
    c.image_hint = match config.image_hint {
        ImageHint::Default => sys::WebPImageHint::WEBP_HINT_DEFAULT,
        ImageHint::Picture => sys::WebPImageHint::WEBP_HINT_PICTURE,
        ImageHint::Photo => sys::WebPImageHint::WEBP_HINT_PHOTO,
        ImageHint::Graph => sys::WebPImageHint::WEBP_HINT_GRAPH,
    };
    c.target_size = config.target_size as i32;
    c.target_PSNR = config.target_psnr;
    c.segments = config.segments.into();
    c.sns_strength = config.sns_strength.into();
    c.filter_strength = config.filter_strength.into();
    c.filter_sharpness = config.filter_sharpness.into();
    c.filter_type = match config.filter_type {
        FilterType::Simple => 0,
        FilterType::Strong => 1,
    };
    c.autofilter = config.autofilter.into();
    c.alpha_compression = config.alpha_compression.into();
    c.alpha_filtering = match config.alpha_filtering {
        AlphaFiltering::None => 0,
        AlphaFiltering::Fast => 1,
        AlphaFiltering::Best => 2,
    };
    c.alpha_quality = config.alpha_quality.into();
    c.pass = config.pass.into();
    c.show_compressed = config.show_compressed.into();
    c.preprocessing = config.preprocessing.into();
    c.partitions = config.partitions.into();
    c.partition_limit = config.partition_limit.into();
    c.emulate_jpeg_size = config.emulate_jpeg_size.into();
    c.thread_level = config.thread_level.into();
    c.low_memory = config.low_memory.into();
    c.near_lossless = config.near_lossless.into();
    c.exact = config.exact.into();
    c.use_sharp_yuv = config.use_sharp_yuv.into();
    c.qmin = config.qmin.into();
    c.qmax = config.qmax.into();
    c
}

/// What the alpha of a test image is like.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Alpha {
    /// 255 everywhere.
    Opaque,
    /// A gradient that is never 255.
    Translucent,
    /// Fully transparent areas, soft edges, and opaque areas.
    Holes,
}

/// Packed RGB: a gradient, noise, hard edges and a flat area side by side.
pub(crate) fn rgb((width, height): (u32, u32)) -> Vec<u8> {
    let mut rng = Rng::new(width * 7 + height);
    let mut out = Vec::new();
    for y in 0..height {
        for x in 0..width {
            out.extend(
                match (x / 24 + y / 20) % 4 {
                    0 => [x * 3 + y, y * 2 + 40, 255u32.wrapping_sub((x + y) / 2)],
                    1 => [0; 3].map(|_| rng.below(256)),
                    2 if (x / 5 + y / 7) % 2 == 0 => [230, 20 + x % 16, 60],
                    2 => [16, 200, 180 + y % 32],
                    _ => [90, 140, 200],
                }
                .map(|value| value as u8),
            );
        }
    }
    out
}

/// The same image with alpha. Transparent pixels keep their colour.
pub(crate) fn rgba(size: (u32, u32), alpha: Alpha) -> Vec<u8> {
    let (width, height) = size;
    let positions = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
    let mut out = Vec::new();
    for (pixel, (x, y)) in rgb(size).chunks_exact(3).zip(positions) {
        out.extend_from_slice(pixel);
        out.push(match alpha {
            Alpha::Opaque => 255,
            Alpha::Translucent => ((x * 2 + y * 3) % 255) as u8,
            Alpha::Holes => match (x / 20 + y / 18) % 3 {
                0 => 0,
                1 => 255,
                _ => (x * 9 + y) as u8,
            },
        });
    }
    out
}
