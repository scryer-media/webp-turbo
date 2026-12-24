// Ported from libwebp 1.6.0 (4fa2191): src/enc/webp_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; only the lossy half, and
// the encoded file is returned.

//! The lossy (VP8) encoder, ported from libwebp's `src/enc/`.
//!
//! [`encode`] takes a YUV 4:2:0 picture and returns the complete WebP file,
//! with the `ALPH` chunk from
//! [`alpha::encode_alpha`](super::alpha::encode_alpha) when the picture has
//! transparency. The file is the one libwebp writes with the same settings.
//!
//! With `thread_level`, a second thread takes part of the analysis, and then
//! encodes the alpha plane while this one codes the colours. That does not
//! change the file. The settings of the conversion from RGB apply in
//! [`encode`](super::encode), before this.

mod analysis;
mod bit_writer;
mod cost;
mod filter;
mod frame;
mod iterator;
#[cfg(all(test, not(target_family = "wasm")))]
mod perf;
mod quant;
mod recording;
mod syntax;
mod tables;
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;
mod token;
mod tree;
mod types;

use std::borrow::Cow;

use bit_writer::BitWriter;
use token::TokenBuffer;
use types::{
    ERROR_DIFFUSION_QUALITY, Encoder, FilterHeader, MAX_LF_LEVELS, MbInfo, NUM_MB_SEGMENTS, Proba,
    RdLevel, Score, SegmentHeader, SegmentInfo,
};

use super::{
    Config, EncodeError, FilterType, Picture, alpha,
    encode::{in_parallel, uses_threads},
};

/// The largest width and height.
const MAX_DIMENSION: usize = 16383;

fn new_encoder<'a, 'p>(config: &'a Config, pic: Cow<'a, Picture<'p>>) -> Encoder<'a, 'p> {
    let use_filter = config.filter_strength > 0 || config.autofilter;
    let mb_w = (pic.width + 15) >> 4;
    let mb_h = (pic.height + 15) >> 4;
    let preds_w = 4 * mb_w + 1;
    let preds_h = 4 * mb_h + 1;
    let num_segments = usize::from(config.segments);

    // Maps configured quality parameters to coding tools used.
    let rd_opt_level = match config.method {
        6.. => RdLevel::TrellisAll,
        5 => RdLevel::Trellis,
        3.. => RdLevel::Basic,
        _ => RdLevel::None,
    };
    let limit = 100 - i32::from(config.partition_limit);
    let use_tokens = !config.low_memory && rd_opt_level >= RdLevel::Basic; // need rd stats

    let mut proba = Box::new(Proba::new());
    tree::default_probas(&mut proba);

    Encoder {
        config,
        pic,
        dsp: crate::dsp::enc::dsp(),
        filter_hdr: FilterHeader {
            simple: true,
            level: 0,
            sharpness: 0,
            i4x4_lf_delta: 0,
        },
        segment_hdr: SegmentHeader {
            num_segments,
            update_map: num_segments > 1,
            size: 0,
        },
        profile: match (use_filter, config.filter_type) {
            (true, FilterType::Strong) => 0,
            (true, FilterType::Simple) => 1,
            (false, _) => 2,
        },
        mb_w,
        mb_h,
        preds_w,
        num_parts: if use_tokens {
            1 // doesn't work with multi-partition
        } else {
            1 << config.partitions
        },
        bw: BitWriter::new(0),
        parts: Vec::new(),
        tokens: TokenBuffer::default(),
        alpha_data: None,
        dqm: [SegmentInfo::default(); NUM_MB_SEGMENTS],
        base_quant: 0,
        alpha: 0,
        uv_alpha: 0,
        dq_y1_dc: 0,
        dq_y2_dc: 0,
        dq_y2_ac: 0,
        dq_uv_dc: 0,
        dq_uv_ac: 0,
        proba,
        method: config.method,
        rd_opt_level,
        // upper bound: up to 16bit per 4x4 block, modulated with a quadratic curve.
        max_i4_header_bits: 256 * 16 * 16 * (limit * limit) / (100 * 100),
        // partition0 = 512k max.
        mb_header_limit: 256 * 510 * 8 * 1024 / (mb_w * mb_h) as Score,
        do_search: config.target_size > 0 || config.target_psnr > 0.,
        use_tokens,
        mb_info: vec![MbInfo::default(); mb_w * mb_h],
        preds: vec![types::B_DC_PRED; preds_w * preds_h],
        nz: vec![0; mb_w + 1],
        y_top: vec![0; mb_w * 16],
        uv_top: vec![0; mb_w * 16],
        lf_stats: config
            .autofilter
            .then(|| Box::new([[0.; MAX_LF_LEVELS]; NUM_MB_SEGMENTS])),
        top_derr: (config.quality <= ERROR_DIFFUSION_QUALITY || config.pass > 1)
            .then(|| vec![Default::default(); mb_w]),
    }
}

/// Whether a plane holds `height` rows of `width` samples.
fn is_plane_valid(plane: &[u8], stride: usize, width: usize, height: usize) -> bool {
    stride >= width
        && stride
            .checked_mul(height - 1)
            .and_then(|size| size.checked_add(width))
            .is_some_and(|size| plane.len() >= size)
}

/// Encodes a YUV picture to a complete WebP file.
#[cfg(all(test, not(target_family = "wasm")))]
pub(crate) fn encode(config: &Config, picture: &Picture<'_>) -> Result<Vec<u8>, EncodeError> {
    encode_cow(config, Cow::Borrowed(picture))
}

/// The same with the encoder of the alpha plane.
#[cfg(all(test, not(target_family = "wasm")))]
fn encode_with(
    config: &Config,
    picture: &Picture<'_>,
    encode_alpha: impl FnOnce(&Config, &Picture<'_>) -> Result<Vec<u8>, EncodeError> + Send,
) -> Result<Vec<u8>, EncodeError> {
    encode_cow_with(config, Cow::Borrowed(picture), encode_alpha)
}

/// Encodes a YUV picture to a complete WebP file. An owned one is changed
/// rather than copied when transparent areas are cleaned up, and gives up its
/// alpha plane as soon as that is encoded.
pub(crate) fn encode_cow(
    config: &Config,
    picture: Cow<'_, Picture<'_>>,
) -> Result<Vec<u8>, EncodeError> {
    encode_cow_with(config, picture, alpha::encode_alpha)
}

fn encode_cow_with(
    config: &Config,
    mut picture: Cow<'_, Picture<'_>>,
    encode_alpha: impl FnOnce(&Config, &Picture<'_>) -> Result<Vec<u8>, EncodeError> + Send,
) -> Result<Vec<u8>, EncodeError> {
    config.validate()?;
    if config.lossless || picture.use_argb {
        return Err(EncodeError::InvalidConfiguration);
    }
    let (width, height) = (picture.width, picture.height);
    if !(1..=MAX_DIMENSION).contains(&width) || !(1..=MAX_DIMENSION).contains(&height) {
        return Err(EncodeError::BadDimension);
    }
    let (uv_width, uv_height) = (picture.uv_width(), picture.uv_height());
    if !is_plane_valid(&picture.y, picture.y_stride, width, height)
        || !is_plane_valid(&picture.u, picture.uv_stride, uv_width, uv_height)
        || !is_plane_valid(&picture.v, picture.uv_stride, uv_width, uv_height)
        || (picture.has_alpha_plane()
            && !is_plane_valid(&picture.a, picture.a_stride, width, height))
    {
        return Err(EncodeError::BadDimension);
    }

    let has_alpha = picture.has_transparency();
    if has_alpha && !config.exact {
        let picture = picture.to_mut();
        picture.own_colors()?;
        picture.cleanup_transparent_area();
    }

    let mut encode_alpha = has_alpha.then_some(encode_alpha);
    let mut alpha_data = None;
    if !uses_threads(config)
        && let Some(encode_alpha) = encode_alpha.take()
    {
        alpha_data = Some(encode_alpha(config, &picture)?);
    }
    // With threads, transparency is still to be encoded.
    if encode_alpha.is_none()
        && let Cow::Owned(picture) = &mut picture
    {
        picture.a = Cow::default();
        picture.a_stride = 0;
    }

    // The encoder gets the picture, to free it once it is not needed any more,
    // unless a second thread reads it too.
    let shared;
    let picture = if encode_alpha.is_some() {
        shared = picture;
        Cow::Borrowed(&*shared)
    } else {
        picture
    };
    let mut enc = new_encoder(config, picture);
    enc.alpha_data = alpha_data;
    analysis::analyze(&mut enc)?;
    if let Some(encode_alpha) = encode_alpha {
        let picture = enc.pic.clone();
        let side = || encode_alpha(config, &picture);
        let main = || {
            encode_colours(&mut enc);
            Ok(())
        };
        let (alpha_data, ()) = in_parallel(side, main)?;
        enc.alpha_data = Some(alpha_data);
    } else {
        encode_colours(&mut enc);
    }
    syntax::write(&mut enc)
}

fn encode_colours(enc: &mut Encoder) {
    if enc.use_tokens {
        frame::encode_token_loop(enc);
    } else {
        frame::encode_loop(enc);
    }
}
