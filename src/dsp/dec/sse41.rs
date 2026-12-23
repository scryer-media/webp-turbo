// Ported from libwebp 1.6.0 (4fa2191): src/dsp/dec_sse41.c
//
// Copyright 2015 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust.

//! The lossy decoder's kernel for x86 SSE4.1. The others are the SSE2 ones.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{BPS, DecDsp};

/// Puts every kernel of this file into `dsp`.
pub(super) fn init(dsp: &mut DecDsp) {
    dsp.pred_luma16[3] = he16;
}

#[target_feature(enable = "sse4.1")]
unsafe fn he16(buf: &mut [u8], off: usize) {
    let shuffle3 = _mm_set1_epi8(3);
    for y in 0..16 {
        // SAFETY: `PredictFn` promises more than four bytes before `off` and
        // sixteen bytes in each of the sixteen rows.
        unsafe {
            let dst = buf.as_mut_ptr().add(off + y * BPS);
            let left = _mm_cvtsi32_si128(dst.sub(4).cast::<i32>().read_unaligned());
            _mm_storeu_si128(dst.cast(), _mm_shuffle_epi8(left, shuffle3));
        }
    }
}
