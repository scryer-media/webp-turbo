// Ported from libwebp 1.6.0 (4fa2191): src/enc/iterator_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; pointers into the encoder became
// indices; the progress report and the export of the coded samples are left out.

//! Walks over the macroblocks and keeps their neighbourhood.

use super::types::{DError, Encoder};
use crate::dsp::enc::{
    BPS, DSP_SCAN, PRED_SIZE_ENC, U_OFF_ENC, V_OFF_ENC, Y_OFF_ENC, YUV_SIZE_ENC,
};
use crate::enc::Picture;

/// Walks through macroblocks, pointing to the right neighbouring data
/// (samples, predictions, contexts, ...)
pub(super) struct Iterator {
    // current macroblock
    pub(super) x: usize,
    pub(super) y: usize,
    /// Input samples.
    pub(super) yuv_in: Box<[u8; YUV_SIZE_ENC]>,
    /// Output samples.
    pub(super) yuv_out: Box<[u8; YUV_SIZE_ENC]>,
    /// Secondary buffer swapped with yuv_out.
    pub(super) yuv_out2: Box<[u8; YUV_SIZE_ENC]>,
    /// Scratch buffer for prediction.
    pub(super) yuv_p: Box<[u8; PRED_SIZE_ENC]>,
    /// Index of the current macroblock.
    pub(super) mb: usize,
    /// Index of the current bit-writer.
    pub(super) bw: usize,
    /// Index of the current intra modes (4x4 blocks).
    pub(super) preds: usize,
    /// Index of the current non-zero pattern.
    pub(super) nz: usize,
    /// 32+5 boundary samples needed by intra4x4, and 3 that are not used.
    i4_boundary: [u8; 40],
    /// Index of the current top boundary sample.
    i4_top: usize,
    /// Current intra4x4 block being tested.
    pub(super) i4: usize,
    /// Top-non-zero context.
    pub(super) top_nz: [u32; 9],
    /// Left-non-zero. left_nz[8] is independent.
    pub(super) left_nz: [u32; 9],
    /// If true, perform extra level optimisation.
    pub(super) do_trellis: bool,
    /// Number of mb still to be processed.
    count_down: usize,
    /// Left error diffusion (u/v).
    pub(super) left_derr: DError,
    /// Left luma samples, after the top-left one.
    pub(super) y_left: [u8; 17],
    /// Left u samples after their top-left one, and the same for v from 16 on.
    pub(super) uv_left: [u8; 32],
    /// Top samples taken from the source instead of the coded picture.
    source_top: Option<[u8; 32]>,
}

impl Iterator {
    pub(super) fn new(enc: &mut Encoder) -> Self {
        let mut it = Iterator {
            x: 0,
            y: 0,
            yuv_in: Box::new([0; YUV_SIZE_ENC]),
            yuv_out: Box::new([0; YUV_SIZE_ENC]),
            yuv_out2: Box::new([0; YUV_SIZE_ENC]),
            yuv_p: Box::new([0; PRED_SIZE_ENC]),
            mb: 0,
            bw: 0,
            preds: 0,
            nz: 0,
            i4_boundary: [0; 40],
            i4_top: 0,
            i4: 0,
            top_nz: [0; 9],
            left_nz: [0; 9],
            do_trellis: false,
            count_down: 0,
            left_derr: [[0; 2]; 2],
            y_left: [0; 17],
            uv_left: [0; 32],
            source_top: None,
        };
        it.set_row(enc, 0);
        it.set_count_down(enc.mb_w * enc.mb_h); // default
        init_top(enc);
        it
    }

    fn init_left(&mut self) {
        self.y_left.fill(129);
        self.uv_left.fill(129);
        self.set_top_left([if self.y > 0 { 129 } else { 127 }; 3]);
        self.left_nz[8] = 0;
        self.left_derr = [[0; 2]; 2];
    }

    fn set_top_left(&mut self, [y, u, v]: [u8; 3]) {
        self.y_left[0] = y;
        self.uv_left[0] = u;
        self.uv_left[16] = v;
    }

    /// Resets the position to the start of row `y`.
    pub(super) fn set_row(&mut self, enc: &Encoder, y: usize) {
        self.x = 0;
        self.y = y;
        self.bw = y & (enc.num_parts - 1);
        self.preds = enc.preds_w + 1 + y * 4 * enc.preds_w;
        self.nz = 1;
        self.mb = y * enc.mb_w;
        self.init_left();
    }

    /// Sets the number of iterations to go.
    pub(super) fn set_count_down(&mut self, count_down: usize) {
        self.count_down = count_down;
    }

    /// Whether the iteration is finished.
    #[allow(dead_code)]
    pub(super) fn is_done(&self) -> bool {
        self.count_down == 0
    }

    /// Writes the four 16x16 luma predictions into `yuv_p`.
    pub(super) fn make_luma16_preds(&mut self, enc: &Encoder) {
        let left = (self.x > 0).then_some(&self.y_left[..]);
        let top = (self.y > 0).then(|| y_top(&self.source_top, enc, self.x));
        (enc.dsp.pred_luma16)(&mut self.yuv_p[..], left, top);
    }

    /// Writes the four 8x8 chroma predictions into `yuv_p`.
    pub(super) fn make_chroma8_preds(&mut self, enc: &Encoder) {
        let left = (self.x > 0).then_some(&self.uv_left[..]);
        let top = (self.y > 0).then(|| uv_top(&self.source_top, enc, self.x));
        (enc.dsp.pred_chroma8)(&mut self.yuv_p[..], left, top);
    }

    /// Writes the ten 4x4 luma predictions of the current block into `yuv_p`.
    pub(super) fn make_intra4_preds(&mut self, enc: &Encoder) {
        let edge = &self.i4_boundary[self.i4_top - 5..];
        (enc.dsp.pred_luma4)(&mut self.yuv_p[..], edge);
    }

    /// Whether all samples around the current 4x4 block that its predictions are
    /// made of are the same, and with them all predictions.
    #[inline]
    pub(super) fn has_flat_i4_boundary(&self) -> bool {
        let edge = &self.i4_boundary[self.i4_top - 5..][..13];
        *edge == [edge[0]; 13]
    }

    /// Imports uncompressed samples from the source, and those around the
    /// macroblock too if `boundary` is set.
    pub(super) fn import(&mut self, pic: &Picture<'_>, boundary: bool) {
        let (x, y) = (self.x, self.y);
        let ysrc = (y * pic.y_stride + x) * 16;
        let uvsrc = (y * pic.uv_stride + x) * 8;
        let w = (pic.width - x * 16).min(16);
        let h = (pic.height - y * 16).min(16);
        let uv_w = (w + 1) >> 1;
        let uv_h = (h + 1) >> 1;
        let (ys, uvs) = (pic.y_stride, pic.uv_stride);
        let yuv_in = &mut self.yuv_in[..];
        import_block::<16>(&pic.y[ysrc..], ys, &mut yuv_in[Y_OFF_ENC..], w, h);
        import_block::<8>(&pic.u[uvsrc..], uvs, &mut yuv_in[U_OFF_ENC..], uv_w, uv_h);
        import_block::<8>(&pic.v[uvsrc..], uvs, &mut yuv_in[V_OFF_ENC..], uv_w, uv_h);

        if !boundary {
            self.source_top = None;
            return;
        }

        // Import source (uncompressed) samples into boundary.
        if x == 0 {
            self.init_left();
        } else {
            if y == 0 {
                self.set_top_left([127; 3]);
            } else {
                self.set_top_left([
                    pic.y[ysrc - 1 - ys],
                    pic.u[uvsrc - 1 - uvs],
                    pic.v[uvsrc - 1 - uvs],
                ]);
            }
            import_line(&pic.y[ysrc - 1..], ys, &mut self.y_left[1..17], h);
            import_line(&pic.u[uvsrc - 1..], uvs, &mut self.uv_left[1..9], uv_h);
            import_line(&pic.v[uvsrc - 1..], uvs, &mut self.uv_left[17..25], uv_h);
        }

        let mut top = [127; 32];
        if y > 0 {
            import_line(&pic.y[ysrc - ys..], 1, &mut top[..16], w);
            import_line(&pic.u[uvsrc - uvs..], 1, &mut top[16..24], uv_w);
            import_line(&pic.v[uvsrc - uvs..], 1, &mut top[24..], uv_w);
        }
        self.source_top = Some(top);
    }

    /// Unpacks the non-zero context.
    pub(super) fn nz_to_bytes(&mut self, enc: &Encoder) {
        let bit = |nz: u32, n: u32| (nz >> n) & 1;
        let tnz = enc.nz[self.nz];
        let lnz = enc.nz[self.nz - 1];
        // Top: Y, U, V and DC
        self.top_nz = [12, 13, 14, 15, 18, 19, 22, 23, 24].map(|n| bit(tnz, n));
        // left: Y, U and V. left-DC is special, iterated separately
        let left = [3, 7, 11, 15, 17, 19, 21, 23].map(|n| bit(lnz, n));
        self.left_nz[..8].copy_from_slice(&left);
    }

    /// Packs the non-zero context.
    pub(super) fn bytes_to_nz(&mut self, enc: &mut Encoder) {
        let (top_nz, left_nz) = (&self.top_nz, &self.left_nz);
        let mut nz = 0;
        // top
        nz |= (top_nz[0] << 12) | (top_nz[1] << 13);
        nz |= (top_nz[2] << 14) | (top_nz[3] << 15);
        nz |= (top_nz[4] << 18) | (top_nz[5] << 19);
        nz |= (top_nz[6] << 22) | (top_nz[7] << 23);
        nz |= top_nz[8] << 24; // we propagate the _top_ bit, esp. for intra4
        // left
        nz |= (left_nz[0] << 3) | (left_nz[1] << 7);
        nz |= left_nz[2] << 11;
        nz |= (left_nz[4] << 17) | (left_nz[6] << 21);
        enc.nz[self.nz] = nz;
    }

    /// Saves the boundary values of 'yuv_out' for the next iterations.
    pub(super) fn save_boundary(&mut self, enc: &mut Encoder) {
        let (x, y) = (self.x, self.y);
        let ysrc = &self.yuv_out[Y_OFF_ENC..];
        let uvsrc = &self.yuv_out[U_OFF_ENC..];
        let y_top = &mut enc.y_top[x * 16..][..16];
        let uv_top = &mut enc.uv_top[x * 16..][..16];
        if x < enc.mb_w - 1 {
            // left
            for i in 0..16 {
                self.y_left[1 + i] = ysrc[15 + i * BPS];
            }
            for i in 0..8 {
                self.uv_left[1 + i] = uvsrc[7 + i * BPS];
                self.uv_left[17 + i] = uvsrc[15 + i * BPS];
            }
            // top-left (before 'top'!)
            self.y_left[0] = y_top[15];
            self.uv_left[0] = uv_top[7];
            self.uv_left[16] = uv_top[8 + 7];
        }
        if y < enc.mb_h - 1 {
            // top
            y_top.copy_from_slice(&ysrc[15 * BPS..][..16]);
            uv_top.copy_from_slice(&uvsrc[7 * BPS..][..16]);
        }
    }

    /// Goes to the next macroblock. Returns false when finished.
    pub(super) fn next(&mut self, enc: &Encoder) -> bool {
        self.x += 1;
        if self.x == enc.mb_w {
            self.set_row(enc, self.y + 1);
        } else {
            self.preds += 4;
            self.mb += 1;
            self.nz += 1;
        }
        self.count_down = self.count_down.saturating_sub(1);
        self.count_down > 0
    }

    // Helper functions to set mode properties

    pub(super) fn set_intra16_mode(&self, enc: &mut Encoder, mode: u8) {
        for y in 0..4 {
            enc.preds[self.preds + y * enc.preds_w..][..4].fill(mode);
        }
        enc.mb_info[self.mb].i16 = true;
    }

    pub(super) fn set_intra4_mode(&self, enc: &mut Encoder, modes: &[u8; 16]) {
        for (y, modes) in modes.chunks_exact(4).enumerate() {
            enc.preds[self.preds + y * enc.preds_w..][..4].copy_from_slice(modes);
        }
        enc.mb_info[self.mb].i16 = false;
    }

    pub(super) fn set_intra_uv_mode(&self, enc: &mut Encoder, mode: u8) {
        enc.mb_info[self.mb].set_uv_mode(mode);
    }

    pub(super) fn set_skip(&self, enc: &mut Encoder, skip: bool) {
        enc.mb_info[self.mb].set_skip(skip);
    }

    // Intra4x4 sub-blocks iteration
    //
    //  We store and update the boundary samples into an array of 37 pixels. They
    //  are updated as we iterate and reconstructs each intra4x4 blocks in turn.
    //  The position of the samples has the following snake pattern:
    //
    // 16|17 18 19 20|21 22 23 24|25 26 27 28|29 30 31 32|33 34 35 36  <- Top-right
    // --+-----------+-----------+-----------+-----------+
    // 15|         19|         23|         27|         31|
    // 14|         18|         22|         26|         30|
    // 13|         17|         21|         25|         29|
    // 12|13 14 15 16|17 18 19 20|21 22 23 24|25 26 27 28|
    // --+-----------+-----------+-----------+-----------+
    // 11|         15|         19|         23|         27|
    // 10|         14|         18|         22|         26|
    //  9|         13|         17|         21|         25|
    //  8| 9 10 11 12|13 14 15 16|17 18 19 20|21 22 23 24|
    // --+-----------+-----------+-----------+-----------+
    //  7|         11|         15|         19|         23|
    //  6|         10|         14|         18|         22|
    //  5|          9|         13|         17|         21|
    //  4| 5  6  7  8| 9 10 11 12|13 14 15 16|17 18 19 20|
    // --+-----------+-----------+-----------+-----------+
    //  3|          7|         11|         15|         19|
    //  2|          6|         10|         14|         18|
    //  1|          5|          9|         13|         17|
    //  0| 1  2  3  4| 5  6  7  8| 9 10 11 12|13 14 15 16|
    // --+-----------+-----------+-----------+-----------+

    /// Starts on the first 4x4 block.
    pub(super) fn start_i4(&mut self, enc: &Encoder) {
        self.i4 = 0; // first 4x4 sub-block
        self.i4_top = usize::from(TOP_LEFT_I4[0]);

        // Import the boundary samples
        for i in 0..17 {
            // left
            self.i4_boundary[i] = self.y_left[16 - i];
        }
        let mut top = [0; 20];
        let src = y_top(&self.source_top, enc, self.x);
        // top-right samples have a special case on the far right of the picture
        if self.x < enc.mb_w - 1 {
            top.copy_from_slice(&src[..20]);
        } else {
            // else, replicate the last valid pixel four times
            top[..16].copy_from_slice(&src[..16]);
            top[16..].fill(src[15]);
        }
        self.i4_boundary[17..37].copy_from_slice(&top);
        self.nz_to_bytes(enc); // import the non-zero context
    }

    /// Goes to the next 4x4 block, with the coded luma so far in `yuv_out2`.
    /// Returns true if not done.
    pub(super) fn rotate_i4(&mut self) -> bool {
        let at = Y_OFF_ENC + DSP_SCAN[self.i4];
        self.rotate(fresh_samples(&self.yuv_out2[at..]))
    }

    /// The same, with the coded luma in `yuv_out`.
    pub(super) fn rotate_i4_with_yuv_out(&mut self) -> bool {
        let at = Y_OFF_ENC + DSP_SCAN[self.i4];
        self.rotate(fresh_samples(&self.yuv_out[at..]))
    }

    fn rotate(&mut self, [bottom, right]: [[u8; 4]; 2]) -> bool {
        let top = self.i4_top;
        let edge = &mut self.i4_boundary;

        // Update the cache with 7 fresh samples
        edge[top - 4..top].copy_from_slice(&bottom); // store future top samples
        if self.i4 & 3 != 3 {
            // if not on the right sub-blocks #3, #7, #11, #15
            edge[top..top + 3].copy_from_slice(&right[..3]); // store future left samples
        } else {
            // else replicate top-right samples, as says the specs.
            edge.copy_within(top + 4..top + 8, top);
        }
        // move pointers to next sub-block
        self.i4 += 1;
        if self.i4 == 16 {
            // we're done
            return false;
        }
        self.i4_top = usize::from(TOP_LEFT_I4[self.i4]);
        true
    }
}

/// The bottom row of a 4x4 block, and its right column from the bottom up but
/// without the corner.
fn fresh_samples(blk: &[u8]) -> [[u8; 4]; 2] {
    let at = |i: usize| blk[i];
    [
        [0, 1, 2, 3].map(|i| at(i + 3 * BPS)),
        [at(3 + 2 * BPS), at(3 + BPS), at(3), 0],
    ]
}

/// The luma samples above macroblock `x`, and those to the right of them.
fn y_top<'a>(source: &'a Option<[u8; 32]>, enc: &'a Encoder, x: usize) -> &'a [u8] {
    match source {
        Some(top) => top,
        None => &enc.y_top[x * 16..],
    }
}

/// The chroma samples above macroblock `x`: 8 U, then 8 V.
fn uv_top<'a>(source: &'a Option<[u8; 32]>, enc: &'a Encoder, x: usize) -> &'a [u8] {
    match source {
        Some(top) => &top[16..],
        None => &enc.uv_top[x * 16..],
    }
}

fn init_top(enc: &mut Encoder) {
    enc.y_top.fill(127);
    enc.uv_top.fill(127);
    enc.nz.fill(0);
    if let Some(top_derr) = &mut enc.top_derr {
        top_derr.fill([[0; 2]; 2]);
    }
}

// Import the source samples into the cache. Takes care of replicating
// boundary pixels if necessary.
fn import_block<const SIZE: usize>(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    w: usize,
    h: usize,
) {
    if (w, h) == (SIZE, SIZE) {
        // Rows of a size known here need no call to copy them.
        for (dst, src) in dst.chunks_mut(BPS).zip(src.chunks(src_stride)).take(SIZE) {
            dst[..SIZE].copy_from_slice(&src[..SIZE]);
        }
        return;
    }
    for i in 0..h {
        let row = &mut dst[i * BPS..][..SIZE];
        row[..w].copy_from_slice(&src[i * src_stride..][..w]);
        let last = row[w - 1];
        row[w..].fill(last);
    }
    for i in h..SIZE {
        dst.copy_within((i - 1) * BPS..(i - 1) * BPS + SIZE, i * BPS);
    }
}

fn import_line(src: &[u8], src_stride: usize, dst: &mut [u8], len: usize) {
    for (i, d) in dst[..len].iter_mut().enumerate() {
        *d = src[i * src_stride];
    }
    let last = dst[len - 1];
    dst[len..].fill(last);
}

// Array to record the position of the top sample to pass to the prediction
// functions.
const TOP_LEFT_I4: [u8; 16] = [17, 21, 25, 29, 13, 17, 21, 25, 9, 13, 17, 21, 5, 9, 13, 17];
