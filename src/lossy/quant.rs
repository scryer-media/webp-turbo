// Ported from libwebp 1.6.0 (4fa2191): src/dec/quant_dec.c
//
// Copyright 2010 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the tables are those the rest of the crate
// has; the strength for dithering is left out.

//! Quantizer initialization (Sections 9.6 and 14.1 of RFC 6386).

use super::bit_reader::BitReader;
use super::common::{AC_QUANT, DC_QUANT, MAX_SEGMENTS};
use super::vp8::SegmentHeader;

/// The factors of a segment, `[DC, AC]` for each kind of block.
#[derive(Clone, Copy, Default)]
pub(super) struct QuantMatrix {
    pub(super) y1_mat: [i32; 2],
    pub(super) y2_mat: [i32; 2],
    pub(super) uv_mat: [i32; 2],
}

fn dc(q: i32, max: i32) -> i32 {
    i32::from(DC_QUANT[q.clamp(0, max) as usize])
}

fn ac(q: i32) -> i32 {
    i32::from(AC_QUANT[q.clamp(0, 127) as usize])
}

pub(super) fn parse_quant(
    br: &mut BitReader<'_>,
    hdr: &SegmentHeader,
) -> [QuantMatrix; MAX_SEGMENTS] {
    let base_q0 = br.get_value(7);
    let dqy1_dc = br.get_optional_signed_value(4);
    let dqy2_dc = br.get_optional_signed_value(4);
    let dqy2_ac = br.get_optional_signed_value(4);
    let dquv_dc = br.get_optional_signed_value(4);
    let dquv_ac = br.get_optional_signed_value(4);

    hdr.quantizer.map(|quantizer| {
        let q = if !hdr.use_segment {
            base_q0
        } else if hdr.absolute_delta {
            quantizer
        } else {
            quantizer + base_q0
        };
        QuantMatrix {
            y1_mat: [dc(q + dqy1_dc, 127), ac(q)],
            y2_mat: [
                dc(q + dqy2_dc, 127) * 2,
                // For all x in [0..284], x*155/100 is bitwise equal to (x*101581) >> 16.
                // The smallest precision for that is '(x*6349) >> 12' but 16 is a good
                // word size.
                ((ac(q + dqy2_ac) * 101581) >> 16).max(8),
            ],
            uv_mat: [dc(q + dquv_dc, 117), ac(q + dquv_ac)],
        }
    })
}
