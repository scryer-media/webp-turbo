// Ported from libwebp 1.6.0 (4fa2191): src/enc/syntax_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the file is made
// in the vector of the alpha plane or the first token partition.

//! Header syntax writing.

use super::bit_writer::BitWriter;
use super::tree::{code_intra_modes, write_probas};
use super::types::{Encoder, FilterHeader};
use crate::enc::EncodeError;

/// Max size of partition 0, the headers and modes.
pub(super) const MAX_PARTITION0_SIZE: usize = 1 << 19;
/// Max size for token partitions.
const MAX_PARTITION_SIZE: usize = 1 << 24;

const TAG_SIZE: usize = 4;
const CHUNK_HEADER_SIZE: usize = 8;
const VP8X_CHUNK_SIZE: usize = 10;
const VP8_FRAME_HEADER_SIZE: usize = 10;
const VP8_SIGNATURE: [u8; 3] = [0x9d, 0x01, 0x2a];
const ALPHA_FLAG: u32 = 0x10;

fn put_chunk_header(out: &mut Vec<u8>, tag: &[u8; 4], size: usize) {
    out.extend_from_slice(tag);
    out.extend_from_slice(&(size as u32).to_le_bytes());
}

//------------------------------------------------------------------------------
// Writers for header's various pieces (in order of appearance)

fn put_vp8x_header(out: &mut Vec<u8>, enc: &Encoder) {
    put_chunk_header(out, b"VP8X", VP8X_CHUNK_SIZE);
    out.extend_from_slice(&ALPHA_FLAG.to_le_bytes());
    out.extend_from_slice(&(enc.pic.width as u32 - 1).to_le_bytes()[..3]);
    out.extend_from_slice(&(enc.pic.height as u32 - 1).to_le_bytes()[..3]);
}

fn put_vp8_frame_header(out: &mut Vec<u8>, enc: &Encoder, size0: usize) -> Result<(), EncodeError> {
    if size0 >= MAX_PARTITION0_SIZE {
        // partition #0 is too big to fit
        return Err(EncodeError::Partition0Overflow);
    }

    // Paragraph 9.1.
    let bits = (enc.profile << 1)   // keyframe (1b), profile (3b)
        | (1 << 4)                  // visible (1b)
        | ((size0 as u32) << 5); // partition length (19b)
    out.extend_from_slice(&bits.to_le_bytes()[..3]);
    out.extend_from_slice(&VP8_SIGNATURE);
    out.extend_from_slice(&(enc.pic.width as u16).to_le_bytes());
    out.extend_from_slice(&(enc.pic.height as u16).to_le_bytes());
    Ok(())
}

// Segmentation header
fn put_segment_header(bw: &mut BitWriter, enc: &Encoder) {
    let hdr = &enc.segment_hdr;
    if bw.put_bit_uniform(hdr.num_segments > 1) {
        bw.put_bit_uniform(hdr.update_map);
        // We always 'update' the quant and filter strength values
        bw.put_bit_uniform(true);
        // we always use absolute values, not relative ones
        bw.put_bit_uniform(true); // (segment_feature_mode = 1. Paragraph 9.3.)
        for dqm in &enc.dqm {
            bw.put_signed_bits(dqm.quant, 7);
        }
        for dqm in &enc.dqm {
            bw.put_signed_bits(dqm.fstrength, 6);
        }
        if hdr.update_map {
            for &proba in &enc.proba.segments {
                if bw.put_bit_uniform(proba != 255) {
                    bw.put_bits(proba.into(), 8);
                }
            }
        }
    }
}

// Filtering parameters header
fn put_filter_header(bw: &mut BitWriter, hdr: &FilterHeader) {
    let use_lf_delta = hdr.i4x4_lf_delta != 0;
    bw.put_bit_uniform(hdr.simple);
    bw.put_bits(hdr.level as u32, 6);
    bw.put_bits(hdr.sharpness as u32, 3);
    if bw.put_bit_uniform(use_lf_delta) {
        // '0' is the default value for i4x4_lf_delta at frame #0.
        bw.put_bit_uniform(true);
        // we don't use ref_lf_delta => emit four 0 bits
        bw.put_bits(0, 4);
        // we use mode_lf_delta for i4x4
        bw.put_signed_bits(hdr.i4x4_lf_delta, 6);
        bw.put_bits(0, 3); // all others unused
    }
}

// Nominal quantization parameters
fn put_quant(bw: &mut BitWriter, enc: &Encoder) {
    bw.put_bits(enc.base_quant as u32, 7);
    bw.put_signed_bits(enc.dq_y1_dc, 4);
    bw.put_signed_bits(enc.dq_y2_dc, 4);
    bw.put_signed_bits(enc.dq_y2_ac, 4);
    bw.put_signed_bits(enc.dq_uv_dc, 4);
    bw.put_signed_bits(enc.dq_uv_ac, 4);
}

// Partition sizes
fn emit_partitions_size(out: &mut Vec<u8>, enc: &Encoder) -> Result<(), EncodeError> {
    for part in &enc.parts[..enc.num_parts - 1] {
        let part_size = part.len();
        if part_size >= MAX_PARTITION_SIZE {
            return Err(EncodeError::PartitionOverflow);
        }
        out.extend_from_slice(&(part_size as u32).to_le_bytes()[..3]);
    }
    Ok(())
}

//------------------------------------------------------------------------------

fn generate_partition0(enc: &mut Encoder) {
    let mb_size = enc.mb_w * enc.mb_h;
    let mut bw = BitWriter::new(mb_size * 7 / 8); // ~7 bits per macroblock
    bw.put_bit_uniform(false); // colorspace
    bw.put_bit_uniform(false); // clamp type

    put_segment_header(&mut bw, enc);
    put_filter_header(&mut bw, &enc.filter_hdr);
    bw.put_bits(enc.num_parts.trailing_zeros(), 2);
    put_quant(&mut bw, enc);
    bw.put_bit_uniform(false); // no proba update
    write_probas(&mut bw, &enc.proba);
    enc.bw = bw;
    code_intra_modes(enc);
    enc.bw.finish();
}

/// Moves `data` up to make room for `start`, in a vector for `size` bytes.
fn put_before(mut data: Vec<u8>, start: &[u8], size: usize) -> Vec<u8> {
    let len = data.len();
    data.reserve_exact(size.saturating_sub(len));
    data.resize(start.len() + len, 0);
    data.copy_within(..len, start.len());
    data[..start.len()].copy_from_slice(start);
    data
}

/// Assembles the file.
pub(super) fn write(enc: &mut Encoder) -> Result<Vec<u8>, EncodeError> {
    // Partition #0 with header and partition sizes
    generate_partition0(enc);

    // Compute VP8 size
    let size0 = enc.bw.len();
    let mut vp8_size = VP8_FRAME_HEADER_SIZE + size0 + 3 * (enc.num_parts - 1);
    vp8_size += enc.parts.iter().map(BitWriter::len).sum::<usize>();
    let pad = vp8_size & 1;
    vp8_size += pad;

    // Compute RIFF size
    // At the minimum it is: "WEBPVP8 nnnn" + VP8 data size.
    let mut riff_size = TAG_SIZE + CHUNK_HEADER_SIZE + vp8_size;
    if let Some(alpha_data) = &enc.alpha_data {
        // Add size for: VP8X header + data, ALPH header + data.
        riff_size += CHUNK_HEADER_SIZE + VP8X_CHUNK_SIZE;
        riff_size += CHUNK_HEADER_SIZE + alpha_data.len() + (alpha_data.len() & 1);
    }
    // RIFF size should fit in 32-bits.
    if riff_size as u64 > 0xfffffffe {
        return Err(EncodeError::FileTooBig);
    }

    // What comes before the alpha plane, and the headers and partition #0 after it.
    let total_size = CHUNK_HEADER_SIZE + riff_size;
    let alpha_data = enc.alpha_data.take();
    let mut start = Vec::new();
    put_chunk_header(&mut start, b"RIFF", riff_size);
    start.extend_from_slice(b"WEBP");
    let mut head = Vec::new();
    if let Some(alpha_data) = &alpha_data {
        put_vp8x_header(&mut start, enc);
        put_chunk_header(&mut start, b"ALPH", alpha_data.len());
        if alpha_data.len() & 1 != 0 {
            head.push(0);
        }
    }
    put_chunk_header(&mut head, b"VP8 ", vp8_size);
    put_vp8_frame_header(&mut head, enc, size0)?;
    head.extend_from_slice(enc.bw.as_bytes());
    enc.bw = BitWriter::new(0);
    emit_partitions_size(&mut head, enc)?;

    // The largest part of the file becomes the file, so that it is not in memory
    // twice: the alpha plane or the first token partition.
    let mut parts = std::mem::take(&mut enc.parts).into_iter();
    let first = parts.next().map_or_else(Vec::new, BitWriter::into_bytes);
    let mut out = match alpha_data {
        Some(alpha_data) if alpha_data.len() > first.len() => {
            let mut out = put_before(alpha_data, &start, total_size);
            out.extend_from_slice(&head);
            out.extend_from_slice(&first);
            out
        }
        alpha_data => {
            start.reserve_exact(alpha_data.as_ref().map_or(0, Vec::len) + head.len());
            start.extend_from_slice(alpha_data.as_deref().unwrap_or_default());
            start.extend_from_slice(&head);
            drop(alpha_data);
            put_before(first, &start, total_size)
        }
    };
    for part in parts {
        out.extend_from_slice(part.as_bytes());
    }

    // Padding byte
    if pad != 0 {
        out.push(0);
    }
    out.shrink_to_fit();
    Ok(out)
}
