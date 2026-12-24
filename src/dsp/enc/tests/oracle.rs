//! Stands in for libwebp in the tests on WebAssembly, where the C library cannot
//! be built: the same functions, from the portable kernels. Other targets compare
//! those with libwebp.

use super::*;

pub(super) type Matrix = Vp8Matrix;

pub(super) fn itransform(reference: &[u8], input: &[i16], dst: &mut [u8], do_two: bool) {
    (PORTABLE.itransform)(reference, input, dst, do_two);
}

pub(super) fn ftransform(src: &[u8], reference: &[u8], out: &mut [i16], two: bool) {
    if two {
        (PORTABLE.ftransform2)(src, reference, out);
    } else {
        (PORTABLE.ftransform)(src, reference, out);
    }
}

pub(super) fn ftransform_wht(input: &[i16; 256], out: &mut [i16; 16]) {
    (PORTABLE.ftransform_wht)(input, out);
}

pub(super) fn transform_wht(input: &[i16; 16], out: &mut [i16; 256]) {
    DecDsp::portable(true).transform_wht(input, out);
}

pub(super) fn pred_luma4(dst: &mut [u8; PRED_SIZE_ENC], edge: &[u8; 16]) {
    (PORTABLE.pred_luma4)(dst, edge);
}

type Edge<'a> = Option<&'a [u8; 32]>;

pub(super) fn pred_luma16(dst: &mut [u8; PRED_SIZE_ENC], left: Edge, top: Edge) {
    (PORTABLE.pred_luma16)(dst, left.map(|l| &l[..]), top.map(|t| &t[..]));
}

pub(super) fn pred_chroma8(dst: &mut [u8; PRED_SIZE_ENC], left: Edge, top: Edge) {
    (PORTABLE.pred_chroma8)(dst, left.map(|l| &l[..]), top.map(|t| &t[..]));
}

pub(super) fn sse(a: &[u8], b: &[u8], w: usize, h: usize) -> i32 {
    let metric = match (w, h) {
        (16, 16) => PORTABLE.sse16x16,
        (16, 8) => PORTABLE.sse16x8,
        (8, 8) => PORTABLE.sse8x8,
        _ => PORTABLE.sse4x4,
    };
    metric(a, b)
}

pub(super) fn tdisto(a: &[u8], b: &[u8], w: &[u16; 16], whole: bool) -> i32 {
    if whole {
        (PORTABLE.tdisto16x16)(a, b, w)
    } else {
        (PORTABLE.tdisto4x4)(a, b, w)
    }
}

pub(super) fn mean16x4(reference: &[u8]) -> [u32; 4] {
    let mut dc = [0; 4];
    (PORTABLE.mean16x4)(reference, &mut dc);
    dc
}

pub(super) fn quantize_block(
    input: &mut [i16; 16],
    out: &mut [i16; 16],
    m: &Matrix,
    wht: bool,
) -> bool {
    if wht {
        (PORTABLE.quantize_block_wht)(input, out, m)
    } else {
        (PORTABLE.quantize_block)(input, out, m)
    }
}

pub(super) fn quantize2_blocks(input: &mut [i16; 32], out: &mut [i16; 32], m: &Matrix) -> u32 {
    let counts = (PORTABLE.quantize2_blocks)(input, out, m);
    u32::from(counts[0] != 0) | u32::from(counts[1] != 0) << 1
}

pub(super) fn collect_histogram(
    reference: &[u8],
    pred: &[u8],
    start: usize,
    end: usize,
) -> (i32, i32) {
    let histogram = (PORTABLE.collect_histogram)(reference, pred, start, end);
    (histogram.max_value, histogram.last_non_zero)
}

/// Takes the costs without the fixed ones, as libwebp does.
pub(super) fn residual_cost(
    ctx0: usize,
    first: usize,
    coeffs: &[i16; 16],
    prob: &ProbaArray,
    variable: &CostArray,
) -> (i32, i32) {
    let mut costs = *variable;
    for table in costs.as_flattened_mut() {
        let costs = table[..MAX_VARIABLE_LEVEL].iter_mut();
        costs
            .zip(LEVEL_FIXED_COSTS)
            .for_each(|(c, fixed)| *c += fixed);
    }
    let last = (PORTABLE.last_non_zero)(coeffs);
    let residual = Vp8Residual {
        first,
        last,
        coeffs,
        coeff_type: 0,
        prob,
        costs: &costs,
    };
    (last, (PORTABLE.get_residual_cost)(ctx0, &residual))
}

pub(super) fn ssim_get(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> f64 {
    (PORTABLE.ssim_get)(src1, stride1, src2, stride2)
}

pub(super) fn ssim_get_clipped(
    src1: &[u8],
    src2: &[u8],
    xo: usize,
    yo: usize,
    w: usize,
    h: usize,
) -> f64 {
    ssim::ssim_get_clipped(src1, w, src2, w, xo, yo, w, h)
}

pub(super) fn accumulate_sse(src1: &[u8], src2: &[u8]) -> u32 {
    (PORTABLE.accumulate_sse)(src1, src2)
}
