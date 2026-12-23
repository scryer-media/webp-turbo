//! Calls into libwebp for comparing the lossless decoder and its kernels.
//!
//! The kernels are libwebp's internal symbols: the versions it picked for this
//! CPU, except the predictors, which are its portable C versions.

use std::ffi::c_int;

type PredictorAddSub = unsafe extern "C" fn(*const u32, *const u32, c_int, *mut u32);
type Convert = unsafe extern "C" fn(*const u32, c_int, *mut u8);
type ExtractGreen = unsafe extern "C" fn(*const u32, *mut u8, c_int);

/// `VP8LTransform`.
#[repr(C)]
struct RawTransform {
    kind: c_int,
    bits: c_int,
    xsize: c_int,
    ysize: c_int,
    data: *const u32,
}

unsafe extern "C" {
    fn VP8LDspInit();
    fn WebPInitAlphaProcessing();
    static VP8LPredictorsAdd_C: [Option<PredictorAddSub>; 16];
    static VP8LConvertBGRAToRGB: Option<Convert>;
    static VP8LConvertBGRAToRGBA: Option<Convert>;
    static WebPExtractGreen: Option<ExtractGreen>;
    fn VP8LInverseTransform(
        transform: *const RawTransform,
        row_start: c_int,
        row_end: c_int,
        input: *const u32,
        out: *mut u32,
    );
    fn VP8LColorIndexInverseTransformAlpha(
        transform: *const RawTransform,
        y_start: c_int,
        y_end: c_int,
        src: *const u8,
        dst: *mut u8,
    );
}

/// A length as C takes it.
fn int(n: usize) -> c_int {
    c_int::try_from(n).expect("a test-sized length")
}

/// A transform to undo. `kind` is the format's number for it.
pub struct Transform<'a> {
    pub kind: u32,
    pub bits: u32,
    pub xsize: usize,
    pub ysize: usize,
    pub data: &'a [u32],
}

impl Transform<'_> {
    fn raw(&self) -> RawTransform {
        RawTransform {
            kind: self.kind as c_int,
            bits: self.bits as c_int,
            xsize: int(self.xsize),
            ysize: int(self.ysize),
            data: self.data.as_ptr(),
        }
    }

    fn packed_width(&self) -> usize {
        (self.xsize + (1 << self.bits) - 1) >> self.bits
    }

    /// Panics unless `data` covers what libwebp reads for rows up to `rows`.
    fn check(&self, rows: usize) {
        assert!(self.kind <= 3 && self.bits <= 9 && rows <= self.ysize);
        let needed = match self.kind {
            0 | 1 => self.packed_width() * ((rows + (1 << self.bits) - 1) >> self.bits),
            2 => 0,
            _ => {
                assert!(self.bits <= 3);
                1 << (8 >> self.bits)
            }
        };
        assert!(self.data.len() >= needed);
    }
}

/// `VP8LPredictorsAdd_C[mode]`. `upper` has one pixel more than `input` on
/// each side, and `left` is the pixel before the first output.
pub fn predictor_add(mode: usize, input: &[u32], upper: &[u32], left: u32) -> Vec<u32> {
    assert_eq!(upper.len(), input.len() + 2);
    let mut out = vec![0; input.len() + 1];
    out[0] = left;
    // SAFETY: the table is filled by `VP8LDspInit` and only read afterwards.
    // The kernel reads `input`, `upper` from one before to one past its
    // pixels, and `out` from one before; all are allocated above.
    unsafe {
        VP8LDspInit();
        let add = VP8LPredictorsAdd_C[mode].expect("filled by VP8LDspInit");
        add(
            input.as_ptr(),
            upper.as_ptr().add(1),
            int(input.len()),
            out.as_mut_ptr().add(1),
        );
    }
    out.split_off(1)
}

/// `VP8LConvertBGRAToRGB`.
pub fn convert_bgra_to_rgb(src: &[u32]) -> Vec<u8> {
    let mut out = vec![0; 3 * src.len()];
    // SAFETY: the pointer is filled by `VP8LDspInit`; `out` has three bytes
    // per pixel.
    unsafe {
        VP8LDspInit();
        let convert = VP8LConvertBGRAToRGB.expect("filled by VP8LDspInit");
        convert(src.as_ptr(), int(src.len()), out.as_mut_ptr());
    }
    out
}

/// `VP8LConvertBGRAToRGBA`.
pub fn convert_bgra_to_rgba(src: &[u32]) -> Vec<u8> {
    let mut out = vec![0; 4 * src.len()];
    // SAFETY: the pointer is filled by `VP8LDspInit`; `out` has four bytes per
    // pixel.
    unsafe {
        VP8LDspInit();
        let convert = VP8LConvertBGRAToRGBA.expect("filled by VP8LDspInit");
        convert(src.as_ptr(), int(src.len()), out.as_mut_ptr());
    }
    out
}

/// `WebPExtractGreen`.
pub fn extract_green(argb: &[u32]) -> Vec<u8> {
    let mut out = vec![0; argb.len()];
    // SAFETY: the pointer is filled by `WebPInitAlphaProcessing`; `out` has a
    // byte per pixel.
    unsafe {
        WebPInitAlphaProcessing();
        let extract = WebPExtractGreen.expect("filled by WebPInitAlphaProcessing");
        extract(argb.as_ptr(), out.as_mut_ptr(), int(argb.len()));
    }
    out
}

/// `VP8LInverseTransform`. `buffer` is one row of `xsize` pixels from the
/// previous call and then the output rows. `in_place` puts `input` at the
/// start of the output first and transforms it there.
pub fn inverse_transform(
    transform: &Transform<'_>,
    row_start: usize,
    row_end: usize,
    input: &[u32],
    in_place: bool,
    buffer: &mut [u32],
) {
    transform.check(row_end);
    assert!(row_start < row_end);
    let rows = row_end - row_start;
    let in_width = if transform.kind == 3 {
        transform.packed_width()
    } else {
        transform.xsize
    };
    assert_eq!(input.len(), rows * in_width);
    assert_eq!(buffer.len(), (rows + 1) * transform.xsize);
    if in_place {
        buffer[transform.xsize..][..input.len()].copy_from_slice(input);
    }
    // SAFETY: the lengths checked above are what libwebp reads and writes:
    // the input rows, the output rows and the row before them.
    unsafe {
        VP8LDspInit();
        let out = buffer.as_mut_ptr().add(transform.xsize);
        let input = if in_place {
            out.cast_const()
        } else {
            input.as_ptr()
        };
        VP8LInverseTransform(&transform.raw(), int(row_start), int(row_end), input, out);
    }
}

/// `VP8LColorIndexInverseTransformAlpha` over the whole image.
pub fn color_index_inverse_transform_alpha(
    bits: u32,
    xsize: usize,
    ysize: usize,
    color_map: &[u32],
    src: &[u8],
) -> Vec<u8> {
    let transform = Transform {
        kind: 3,
        bits,
        xsize,
        ysize,
        data: color_map,
    };
    transform.check(ysize);
    assert_eq!(src.len(), ysize * transform.packed_width());
    let mut out = vec![0; xsize * ysize];
    // SAFETY: the map, source and output have the lengths libwebp uses,
    // checked above.
    unsafe {
        VP8LDspInit();
        VP8LColorIndexInverseTransformAlpha(
            &transform.raw(),
            0,
            int(ysize),
            src.as_ptr(),
            out.as_mut_ptr(),
        );
    }
    out
}

/// `VP8LBitReader`.
#[repr(C)]
struct RawBitReader {
    val: u64,
    buf: *const u8,
    len: usize,
    pos: usize,
    bit_pos: c_int,
    eos: c_int,
}

/// `HuffmanCode`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RawHuffmanCode {
    bits: u8,
    value: u16,
}

/// `HuffmanTablesSegment`.
#[repr(C)]
struct RawTablesSegment {
    start: *mut RawHuffmanCode,
    curr_table: *mut RawHuffmanCode,
    next: *mut RawTablesSegment,
    size: c_int,
}

/// `HuffmanTables`.
#[repr(C)]
struct RawHuffmanTables {
    root: RawTablesSegment,
    curr_segment: *mut RawTablesSegment,
}

unsafe extern "C" {
    fn VP8LInitBitReader(br: *mut RawBitReader, start: *const u8, length: usize);
    fn VP8LReadBits(br: *mut RawBitReader, n_bits: c_int) -> u32;
    fn VP8LHuffmanTablesAllocate(size: c_int, tables: *mut RawHuffmanTables) -> c_int;
    fn VP8LHuffmanTablesDeallocate(tables: *mut RawHuffmanTables);
    fn VP8LBuildHuffmanTable(
        root_table: *mut RawHuffmanTables,
        root_bits: c_int,
        code_lengths: *const c_int,
        code_lengths_size: c_int,
    ) -> c_int;
}

/// Reads fields of the given sizes with `VP8LReadBits`. Each comes with
/// whether the reader was past the end after it.
pub fn read_bits(data: &[u8], sizes: &[u32]) -> Vec<(u32, bool)> {
    let mut br = RawBitReader {
        val: 0,
        buf: data.as_ptr(),
        len: 0,
        pos: 0,
        bit_pos: 0,
        eos: 0,
    };
    // SAFETY: `br` keeps a pointer to `data`, which outlives it, and its
    // length.
    unsafe {
        VP8LInitBitReader(&mut br, data.as_ptr(), data.len());
        sizes
            .iter()
            .map(|&n| (VP8LReadBits(&mut br, n as c_int), br.eos != 0))
            .collect()
    }
}

/// `VP8LBuildHuffmanTable`: the table's (bits, value) entries, or nothing if
/// libwebp refuses the lengths.
pub fn build_huffman_table(root_bits: u32, code_lengths: &[u8]) -> Option<Vec<(u8, u16)>> {
    assert!((1..=8).contains(&root_bits));
    assert!((1..=2328).contains(&code_lengths.len()));
    let lengths: Vec<c_int> = code_lengths.iter().map(|&len| c_int::from(len)).collect();
    let mut tables = RawHuffmanTables {
        root: RawTablesSegment {
            start: std::ptr::null_mut(),
            curr_table: std::ptr::null_mut(),
            next: std::ptr::null_mut(),
            size: 0,
        },
        curr_segment: std::ptr::null_mut(),
    };
    // SAFETY: `tables` stays in place while `curr_segment` points into it. A
    // size other than 0 is the number of entries written to the current
    // segment, which are copied before the segments are freed.
    unsafe {
        assert!(VP8LHuffmanTablesAllocate(4096, &mut tables) != 0);
        let size = VP8LBuildHuffmanTable(
            &mut tables,
            root_bits as c_int,
            lengths.as_ptr(),
            int(lengths.len()),
        );
        let table = (size > 0).then(|| {
            let start = (*tables.curr_segment).curr_table;
            (0..size as usize)
                .map(|i| ((*start.add(i)).bits, (*start.add(i)).value))
                .collect()
        });
        VP8LHuffmanTablesDeallocate(&mut tables);
        table
    }
}
