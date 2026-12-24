// Ported from libwebp 1.6.0 (4fa2191): src/enc/webp_enc.c, src/enc/picture_tools_enc.c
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
//! Two settings are accepted and ignored: `thread_level`, as everything runs
//! on the calling thread, and `show_compressed`, as the reconstructed picture
//! is not handed back. Neither changes the file. The settings of the
//! conversion from RGB do not apply to a YUV picture.

mod analysis;
mod bit_writer;
mod cost;
mod filter;
mod frame;
mod iterator;
#[cfg(test)]
mod perf;
mod quant;
mod syntax;
mod tables;
#[cfg(test)]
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

use super::{Config, EncodeError, FilterType, Picture, alpha};

/// The largest width and height.
const MAX_DIMENSION: usize = 16383;

fn new_encoder<'a>(config: &'a Config, pic: &'a Picture) -> Encoder<'a> {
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

//------------------------------------------------------------------------------
// Samples under transparent pixels

// LANE-SEAM: duplicates src/enc/ (WebPCleanupTransparentArea is shared with the
// lossless encoder).

const SIZE: usize = 8;
const SIZE2: usize = SIZE / 2;

fn flatten(ptr: &mut [u8], v: u8, stride: usize, size: usize) {
    for row in ptr.chunks_mut(stride).take(size) {
        row[..size].fill(v);
    }
}

// Smoothen the luma components of transparent pixels. Return true if the whole
// block is transparent.
fn smoothen_block(
    a_ptr: &[u8],
    a_stride: usize,
    y_ptr: &mut [u8],
    y_stride: usize,
    width: usize,
    height: usize,
) -> bool {
    let (mut sum, mut count) = (0, 0);
    let rows = a_ptr.chunks(a_stride).zip(y_ptr.chunks(y_stride));
    for (a, y) in rows.take(height) {
        for (&a, &y) in a[..width].iter().zip(&y[..width]) {
            if a != 0 {
                count += 1;
                sum += usize::from(y);
            }
        }
    }
    if count > 0 && count < width * height {
        let avg = (sum / count) as u8;
        let rows = a_ptr.chunks(a_stride).zip(y_ptr.chunks_mut(y_stride));
        for (a, y) in rows.take(height) {
            for (&a, y) in a[..width].iter().zip(&mut y[..width]) {
                if a == 0 {
                    *y = avg;
                }
            }
        }
    }
    count == 0
}

/// Makes the samples under transparent pixels cheaper to code.
fn cleanup_transparent_area(pic: &mut Picture) {
    let (width, height) = (pic.width, pic.height);
    let (y_stride, uv_stride, a_stride) = (pic.y_stride, pic.uv_stride, pic.a_stride);
    for y in (0..height).step_by(SIZE) {
        let block_h = SIZE.min(height - y);
        let mut values = None;
        for x in (0..width).step_by(SIZE) {
            let block_w = SIZE.min(width - x);
            let y_off = y * y_stride + x;
            let transparent = smoothen_block(
                &pic.a[y * a_stride + x..],
                a_stride,
                &mut pic.y[y_off..],
                y_stride,
                block_w,
                block_h,
            );
            // note: only whole blocks are flattened.
            if block_w < SIZE || block_h < SIZE {
                continue;
            }
            if transparent {
                let uv_off = (y >> 1) * uv_stride + (x >> 1);
                let [luma, u, v] =
                    *values.get_or_insert([pic.y[y_off], pic.u[uv_off], pic.v[uv_off]]);
                flatten(&mut pic.y[y_off..], luma, y_stride, SIZE);
                flatten(&mut pic.u[uv_off..], u, uv_stride, SIZE2);
                flatten(&mut pic.v[uv_off..], v, uv_stride, SIZE2);
            } else {
                values = None;
            }
        }
    }
}

//------------------------------------------------------------------------------

/// Whether a plane holds `height` rows of `width` samples.
fn is_plane_valid(plane: &[u8], stride: usize, width: usize, height: usize) -> bool {
    stride >= width
        && stride
            .checked_mul(height - 1)
            .and_then(|size| size.checked_add(width))
            .is_some_and(|size| plane.len() >= size)
}

/// Whether any pixel is not opaque.
fn has_transparency(pic: &Picture) -> bool {
    pic.has_alpha_plane()
        && pic
            .a
            .chunks(pic.a_stride)
            .take(pic.height)
            .any(|row| row[..pic.width].iter().any(|&a| a != 0xff))
}

/// Encodes a YUV picture to a complete WebP file.
pub(crate) fn encode(config: &Config, picture: &Picture) -> Result<Vec<u8>, EncodeError> {
    encode_with(config, picture, alpha::encode_alpha)
}

/// The same, with the encoder of the alpha plane.
fn encode_with(
    config: &Config,
    picture: &Picture,
    encode_alpha: impl FnOnce(&Config, &Picture) -> Result<Vec<u8>, EncodeError>,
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

    let has_alpha = has_transparency(picture);
    let mut picture = Cow::Borrowed(picture);
    if has_alpha && !config.exact {
        cleanup_transparent_area(picture.to_mut());
    }

    let mut enc = new_encoder(config, &picture);
    analysis::analyze(&mut enc);
    if has_alpha {
        enc.alpha_data = Some(encode_alpha(config, &picture)?);
    }
    if enc.use_tokens {
        frame::encode_token_loop(&mut enc);
    } else {
        frame::encode_loop(&mut enc);
    }
    syntax::write(&mut enc)
}
