// Ported from libwebp 1.6.0 (4fa2191): src/enc/picture_csp_enc.c
//
// Copyright 2014 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; the inverse-alpha table is
// computed rather than written out; the random numbers for dithering are made
// many at a time; long parts of rows whose colors have no alpha weights are
// converted as opaque ones are; rows can be imported a band at a time.

//! Importing pixels and converting between ARGB and YUV 4:2:0.

use std::{borrow::Cow, ops::Range};

use super::{
    alloc::{plane_fits, validate_size, zeroed},
    random::Random,
};
use crate::{
    dsp::{
        dec::yuv::{ChromaRows, PixelFormat, RowPair, YuvDsp},
        picture::{
            ARGB_ALPHA_OFFSET, alpha, argb_as_bytes, argb_as_bytes_mut,
            yuv::{self, GammaTables, PixelBytes, YUV_FIX, YUV_HALF, rgb_to_u, rgb_to_v, rgb_to_y},
        },
    },
    enc::{EncodeError, Picture},
    sharpyuv::{self, MatrixType, RgbSource, SharpYuvError, TransferFunction, YuvPlanes},
};

/// The byte order of pixels to import. `X` is a byte that is skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PixelLayout {
    /// `WebPPictureImportRGB`.
    Rgb,
    /// `WebPPictureImportRGBA`.
    Rgba,
    /// `WebPPictureImportRGBX`.
    Rgbx,
    /// `WebPPictureImportBGR`.
    Bgr,
    /// `WebPPictureImportBGRA`.
    Bgra,
    /// `WebPPictureImportBGRX`.
    Bgrx,
    /// Alpha first, which libwebp does not import.
    Argb,
    /// The same with a byte in the place of alpha.
    Xrgb,
}

impl PixelLayout {
    /// The layout of the public API's pixels, whose alpha counts unless they are
    /// `opaque`.
    pub(crate) fn of(format: crate::PixelFormat, opaque: bool) -> Self {
        use crate::PixelFormat;
        match (format, opaque) {
            (PixelFormat::Rgb8, _) => Self::Rgb,
            (PixelFormat::Bgr8, _) => Self::Bgr,
            (PixelFormat::Rgba8, false) => Self::Rgba,
            (PixelFormat::Rgba8, true) => Self::Rgbx,
            (PixelFormat::Bgra8, false) => Self::Bgra,
            (PixelFormat::Bgra8, true) => Self::Bgrx,
            (PixelFormat::Argb8, false) => Self::Argb,
            (PixelFormat::Argb8, true) => Self::Xrgb,
        }
    }

    /// Bytes from one pixel to the next.
    pub(crate) fn step(self) -> usize {
        match self {
            PixelLayout::Rgb | PixelLayout::Bgr => 3,
            _ => 4,
        }
    }

    /// The offset of alpha in a pixel, if it counts.
    fn alpha(self) -> Option<usize> {
        match self {
            PixelLayout::Rgba | PixelLayout::Bgra => Some(3),
            PixelLayout::Argb => Some(0),
            _ => None,
        }
    }

    /// The offsets of red, green and blue in a pixel.
    fn rgb(self) -> [usize; 3] {
        match self {
            PixelLayout::Bgr | PixelLayout::Bgra | PixelLayout::Bgrx => [2, 1, 0],
            PixelLayout::Argb | PixelLayout::Xrgb => [1, 2, 3],
            _ => [0, 1, 2],
        }
    }

    /// Checks that `pixels` holds `height` rows of `width` pixels.
    fn check(
        self,
        pixels: &[u8],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Result<(), EncodeError> {
        validate_size(width, height)?;
        let row_len = width.checked_mul(self.step());
        let row_len = row_len.ok_or(EncodeError::BadDimension)?;
        if plane_fits(pixels.len(), row_len, height, stride) {
            Ok(())
        } else {
            Err(EncodeError::InvalidConfiguration)
        }
    }
}

/// How ARGB becomes YUV 4:2:0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum YuvConversion {
    /// `WebPPictureARGBToYUVA`: chroma is averaged in linear light.
    Plain,
    /// `WebPPictureARGBToYUVADithered`: the same with dithering of this
    /// strength, in 0.0..=1.0.
    Dithered(f32),
    /// `WebPPictureSharpARGBToYUVA`, which `WebPPictureSmartARGBToYUVA` is
    /// another name for. Pictures under 4 pixels wide or high are converted
    /// as with `Plain`.
    Sharp,
}

impl YuvConversion {
    /// Whether it goes over a picture of this size several times.
    fn is_iterative(self, width: usize, height: usize) -> bool {
        self == YuvConversion::Sharp
            && width >= MIN_DIMENSION_SHARP
            && height >= MIN_DIMENSION_SHARP
    }
}

/// Interleaved pixels to convert, with the position of each channel in one.
struct Source<'a> {
    pixels: &'a [u8],
    stride: usize,
    step: usize,
    rgb: [usize; 3],
    alpha: Option<usize>,
    /// The same pixels and stride as values, if that is what they are.
    argb: Option<(&'a [u32], usize)>,
}

impl<'a> Source<'a> {
    fn new(pixels: &'a [u8], stride: usize, layout: PixelLayout) -> Self {
        Self {
            pixels,
            stride,
            step: layout.step(),
            rgb: layout.rgb(),
            alpha: layout.alpha(),
            argb: None,
        }
    }
}

impl Source<'_> {
    fn row(&self, y: usize, width: usize) -> &[u8] {
        &self.pixels[y * self.stride..][..width * self.step]
    }

    /// The colours, for the sharp conversion.
    fn channels(&self) -> RgbSource<'_, u8> {
        let [r, g, b] = self.rgb.map(|offset| &self.pixels[offset..]);
        RgbSource {
            r,
            g,
            b,
            step: self.step,
            stride: self.stride,
            bit_depth: 8,
        }
    }

    fn pixel_bytes(&self) -> Option<PixelBytes> {
        match (self.step, self.rgb) {
            (3, [0, 1, 2]) => Some(PixelBytes::Rgb),
            (3, [2, 1, 0]) => Some(PixelBytes::Bgr),
            (4, [0, 1, 2]) => Some(PixelBytes::Rgbx),
            (4, [2, 1, 0]) => Some(PixelBytes::Bgrx),
            _ => None,
        }
    }

    /// `ConvertRowToY`, or the kernel that does the same, from column `x` on.
    fn luma(&self, y: usize, x: usize, dst: &mut [u8]) {
        let kernels = yuv::kernels();
        let row = &self.row(y, x + dst.len())[x * self.step..];
        let [r, _, b] = self.rgb;
        if let Some((argb, stride)) = self.argb {
            (kernels.argb_to_y)(&argb[y * stride + x..][..dst.len()], dst);
        } else if self.step == 3 && r < b {
            (kernels.rgb24_to_y)(row, dst);
        } else if self.step == 3 {
            (kernels.bgr24_to_y)(row, dst);
        } else {
            const PIXELS: usize = 64;
            let mut argb = [0; PIXELS];
            let pixels = row.as_chunks::<4>().0.chunks(PIXELS);
            for (pixels, dst) in pixels.zip(dst.chunks_mut(PIXELS)) {
                let argb = &mut argb[..dst.len()];
                // Whole pixels where possible, which the compiler does several of
                // at a time. The fourth byte is not used.
                let pixels = pixels.iter().zip(&mut *argb);
                match self.rgb {
                    [0, 1, 2] => pixels.for_each(|(&p, v)| *v = u32::from_be_bytes(p) >> 8),
                    [2, 1, 0] => pixels.for_each(|(&p, v)| *v = u32::from_le_bytes(p)),
                    [r, g, b] => {
                        pixels.for_each(|(p, v)| *v = u32::from_be_bytes([0, p[r], p[g], p[b]]))
                    }
                }
                (kernels.argb_to_y)(argb, dst);
            }
        }
    }

    /// `ConvertRowToY` with dithering.
    fn dithered_luma(&self, y: usize, random: &mut Random, dst: &mut [u8]) {
        let row = self.row(y, dst.len());
        // Offsets that are known here are what lets the compiler use vectors.
        match (self.step, self.rgb) {
            (3, [0, 1, 2]) => dithered_luma::<3>(row, [0, 1, 2], random, dst),
            (3, rgb) => dithered_luma::<3>(row, rgb, random, dst),
            (_, [2, 1, 0]) => dithered_luma::<4>(row, [2, 1, 0], random, dst),
            (_, [0, 1, 2]) => dithered_luma::<4>(row, [0, 1, 2], random, dst),
            (_, rgb) => dithered_luma::<4>(row, rgb, random, dst),
        }
    }

    /// `CheckNonOpaque`.
    fn has_transparency(&self, width: usize, height: usize) -> bool {
        self.alpha.is_some_and(|alpha| {
            let has_alpha = alpha::kernels().has_alpha_32b;
            (0..height).any(|y| has_alpha(&self.row(y, width)[alpha..], width))
        })
    }
}

/// How many samples are dithered at a time.
const DITHERED: usize = 64;

#[inline(always)]
fn dithered_luma<const STEP: usize>(
    row: &[u8],
    [r, g, b]: [usize; 3],
    random: &mut Random,
    dst: &mut [u8],
) {
    let mut roundings = [0; DITHERED];
    let (pixels, _) = row.as_chunks::<STEP>();
    for (pixels, dst) in pixels.chunks(DITHERED).zip(dst.chunks_mut(DITHERED)) {
        let roundings = &mut roundings[..dst.len()];
        random.fill(YUV_FIX, roundings);
        for ((p, dst), &mut rounding) in pixels.iter().zip(dst).zip(roundings) {
            *dst = rgb_to_y(p[r].into(), p[g].into(), p[b].into(), rounding);
        }
    }
}

/// A 2x2 block of pixels.
struct Block<'a> {
    row0: &'a [u8],
    row1: &'a [u8],
    /// Bytes from the left pixels to the right ones.
    step: usize,
}

impl Block<'_> {
    #[inline(always)]
    fn channel(&self, offset: usize) -> [u8; 4] {
        [
            self.row0[offset],
            self.row0[offset + self.step],
            self.row1[offset],
            self.row1[offset + self.step],
        ]
    }
}

/// Splits two rows into 2x2 blocks and stores the four sums of each. The last
/// column of an odd width counts twice.
#[inline(always)]
fn accumulate<const STEP: usize>(
    row0: &[u8],
    row1: &[u8],
    dst: &mut [u16],
    sums: impl Fn(Block<'_>) -> [u16; 4],
) {
    let blocks0 = row0.chunks_exact(2 * STEP);
    let blocks1 = row1.chunks_exact(2 * STEP);
    let (last0, last1) = (blocks0.remainder(), blocks1.remainder());
    let mut dst = dst.chunks_exact_mut(4);
    for ((row0, row1), dst) in blocks0.zip(blocks1).zip(&mut dst) {
        let step = STEP;
        dst.copy_from_slice(&sums(Block { row0, row1, step }));
    }
    if !last0.is_empty()
        && let Some(dst) = dst.next()
    {
        dst.copy_from_slice(&sums(Block {
            row0: last0,
            row1: last1,
            step: 0,
        }));
    }
}

/// `AccumulateRGB`: the sums of R, G and B, and an unused value.
fn accumulate_rgb<const STEP: usize>(
    gamma: &GammaTables,
    [r, g, b]: [usize; 3],
    row0: &[u8],
    row1: &[u8],
    dst: &mut [u16],
) {
    // Most of them as opaque pixels.
    const PIXELS: usize = 32;
    let sums = yuv::kernels().accumulate_rgba;
    let mut opaque = [[[0; 4]; PIXELS]; 2];
    let parts = [row0, row1].map(|row| row.as_chunks::<STEP>().0.as_chunks::<PIXELS>().0);
    // The rest can still have as many blocks as a part, with an odd width.
    let (dst_parts, dst) = dst.split_at_mut(parts[0].len() * 2 * PIXELS);
    let dst_parts = dst_parts.chunks_exact_mut(2 * PIXELS);
    for ((part0, part1), dst) in parts[0].iter().zip(parts[1]).zip(dst_parts) {
        for (opaque, part) in opaque.iter_mut().zip([part0, part1]) {
            for (opaque, p) in opaque.iter_mut().zip(part) {
                *opaque = [p[r], p[g], p[b], 0xFF];
            }
        }
        let rows = opaque.each_ref().map(|row| row.as_flattened());
        sums(rows, [0, 1, 2, 3], gamma, dst);
    }
    let done = parts[0].len() * PIXELS * STEP;
    let (row0, row1) = (&row0[done..], &row1[done..]);
    accumulate::<STEP>(row0, row1, dst, |block| {
        let sum = |offset: usize| gamma.sum_4(block.channel(offset));
        [sum(r), sum(g), sum(b), 0]
    });
}

/// `AccumulateRGBA`: the same with the pixels weighted by alpha, and the sum
/// of alpha.
fn accumulate_rgba(
    gamma: &GammaTables,
    [r, g, b]: [usize; 3],
    a: usize,
    row0: &[u8],
    row1: &[u8],
    dst: &mut [u16],
) {
    let sums = yuv::kernels().accumulate_rgba;
    let channels = [r, g, b, a];
    let (blocks, last) = dst.split_at_mut(row0.len() / 8 * 4);
    sums([row0, row1], channels, gamma, blocks);
    // The last column of an odd width counts twice.
    if let ([.., p0], [.., p1]) = (row0.as_chunks::<4>().0, row1.as_chunks::<4>().0)
        && !last.is_empty()
    {
        let [row0, row1] = [p0, p1].map(|p| [*p; 2]);
        sums(
            [row0.as_flattened(), row1.as_flattened()],
            channels,
            gamma,
            last,
        );
    }
}

/// `ConvertRowsToUV` with dithering.
fn dithered_uv(rgb: &[u16], u: &mut [u8], v: &mut [u8], random: &mut Random) {
    // One for U, then one for V.
    let mut roundings = [0; 2 * DITHERED];
    let rgb = rgb.chunks(4 * DITHERED);
    for ((rgb, u), v) in rgb.zip(u.chunks_mut(DITHERED)).zip(v.chunks_mut(DITHERED)) {
        let roundings = &mut roundings[..2 * u.len()];
        random.fill(YUV_FIX + 2, roundings);
        let (rgb, _) = rgb.as_chunks::<4>();
        let (roundings, _) = roundings.as_chunks::<2>();
        for (((rgb, u), v), roundings) in rgb.iter().zip(u).zip(v).zip(roundings) {
            let [r, g, b] = [rgb[0], rgb[1], rgb[2]].map(i32::from);
            *u = rgb_to_u(r, g, b, roundings[0]);
            *v = rgb_to_v(r, g, b, roundings[1]);
        }
    }
}

/// libwebp's `kMinDimensionIterativeConversion`: below it the sharp conversion
/// is not worth its cost.
const MIN_DIMENSION_SHARP: usize = 4;

/// The next columns from `x` on where the alpha of a 2x2 block may be neither
/// all 0 nor all 255, so that its colors have weights. Between them are long
/// parts without any, or else converting those apart is not worth it.
fn weighted_columns(alpha: [&[u8]; 2], x: usize) -> Range<usize> {
    const COLUMNS: usize = 16;
    const APART: usize = 4;
    let width = alpha[0].len();
    let [(row0, rest), (row1, _)] = alpha.map(|row| row[x..].as_chunks::<COLUMNS>());
    let mut weighted = row0.iter().zip(row1).map(|(a0, a1)| {
        let (a0, a1) = (u128::from_ne_bytes(*a0), u128::from_ne_bytes(*a1));
        (a0 | a1) != 0 && (a0 & a1) != u128::MAX
    });
    // What is left at the end counts as weighted: that is always right.
    let tail = width - rest.len()..width;
    let Some(start) = weighted.position(|weighted| weighted) else {
        return tail;
    };
    let (mut end, mut plain) = (start + 1, 0);
    for weighted in weighted {
        plain += 1;
        if weighted {
            end += plain;
            plain = 0;
        } else if plain == APART {
            return x + start * COLUMNS..x + end * COLUMNS;
        }
    }
    x + start * COLUMNS..width
}

/// `ImportYUVAFromRGBA`. The caller has checked that the source holds `width`
/// by `height` pixels, neither of them zero.
fn import_yuva(
    source: &Source<'_>,
    width: usize,
    height: usize,
    conversion: YuvConversion,
) -> Result<Picture<'static>, EncodeError> {
    if conversion.is_iterative(width, height) {
        let mut picture = YuvaImport::sharp_picture(width, height)?;
        let (matrix, transfer) = (MatrixType::WebP.matrix(), TransferFunction::Srgb);
        let planes = sharpyuv::convert(&source.channels(), width, height, 8, matrix, transfer);
        set_planes(&mut picture, planes.map_err(sharp_error)?);
        if let Some(offset) = source.alpha
            && source.has_transparency(width, height)
        {
            let (argb, stride) = (&source.pixels[offset..], source.stride);
            let mut alpha = zeroed(width.checked_mul(height))?;
            (alpha::kernels().extract_alpha)(argb, stride, width, height, &mut alpha, width);
            picture.a = alpha.into();
            picture.a_stride = width;
        }
        return Ok(picture);
    }

    let mut import = YuvaImport::new(width, height, conversion)?;
    import.push(source, height)?;
    import.finish()
}

/// `ImportYUVAFromRGBA` for a band of rows at a time.
struct YuvaImport {
    /// The rows so far. It has an alpha plane from the first band on in which a
    /// pixel is not opaque. With `sharp` it has no other planes until the end.
    picture: Picture<'static>,
    /// How many rows it has.
    done: usize,
    random: Option<Random>,
    /// Those of a row of 2x2 blocks.
    sums: Vec<u16>,
    /// What does the sharp conversion.
    sharp: Option<sharpyuv::Converter<u8>>,
}

impl YuvaImport {
    /// A picture without the planes that the sharp conversion makes.
    fn sharp_picture(width: usize, height: usize) -> Result<Picture<'static>, EncodeError> {
        validate_size(width, height)?;
        Ok(Picture {
            use_argb: false,
            width,
            height,
            y_stride: width,
            uv_stride: width.div_ceil(2),
            ..Picture::default()
        })
    }

    fn new(width: usize, height: usize, conversion: YuvConversion) -> Result<Self, EncodeError> {
        if conversion.is_iterative(width, height) {
            let matrix = MatrixType::WebP.matrix();
            let transfer = TransferFunction::Srgb;
            let kept = sharpyuv::Converter::<u8>::ALL;
            let sharp = sharpyuv::Converter::new(width, height, [8, 8], matrix, transfer, kept);
            return Ok(Self {
                picture: Self::sharp_picture(width, height)?,
                done: 0,
                random: None,
                sums: Vec::new(),
                sharp: Some(sharp.map_err(sharp_error)?),
            });
        }
        let picture = Picture::alloc_yuva(width, height, false)?;
        let sums = zeroed::<u16>(picture.uv_width().checked_mul(4))?;
        let random = match conversion {
            YuvConversion::Dithered(dithering) if dithering > 0. => Some(Random::new(dithering)),
            _ => None,
        };
        Ok(Self {
            picture,
            done: 0,
            random,
            sums,
            sharp: None,
        })
    }

    /// Converts the next `rows` rows, which are those of `source`: an even number,
    /// except at the end of a picture of an odd height.
    fn push(&mut self, source: &Source<'_>, rows: usize) -> Result<(), EncodeError> {
        let Self {
            picture,
            done,
            random,
            sums,
            sharp,
        } = self;
        let first = *done;
        *done += rows;
        let (width, uv_width) = (picture.width, picture.uv_width());
        if !picture.has_alpha_plane() && source.has_transparency(width, rows) {
            let mut plane = zeroed(width.checked_mul(picture.height))?;
            plane[..first * width].fill(0xFF);
            picture.a = plane.into();
            picture.a_stride = width;
        }
        let alpha_offset = source.alpha.filter(|_| picture.has_alpha_plane());
        let extract_alpha = alpha::kernels().extract_alpha;
        if let Some(sharp) = sharp {
            sharp.push(&source.channels(), rows).map_err(sharp_error)?;
            if let Some(offset) = alpha_offset {
                let argb = &source.pixels[offset..];
                let alpha = &mut picture.a.to_mut()[first * width..];
                extract_alpha(argb, source.stride, width, rows, alpha, width);
            }
            return Ok(());
        }

        let gamma = GammaTables::get();
        let yuv::YuvKernels {
            rgba32_to_uv,
            convert_rows,
            ..
        } = *yuv::kernels();
        // The kernels do not dither.
        let pixel_bytes = source.pixel_bytes().filter(|_| random.is_none());

        let chroma_rows = picture
            .u
            .to_mut()
            .chunks_exact_mut(uv_width)
            .zip(picture.v.to_mut().chunks_exact_mut(uv_width))
            .skip(first / 2);
        for ((pair, luma), (u, v)) in picture.y.to_mut()[first * width..][..rows * width]
            .chunks_mut(2 * width)
            .enumerate()
            .zip(chroma_rows)
        {
            // Of the band, and of the picture.
            let y = 2 * pair;
            let picture_y = first + y;
            let rows = luma.len() / width;
            // The last row of an odd height counts twice.
            let row0 = source.row(y, width);
            let row1 = source.row(y + rows - 1, width);

            let rows_alpha = alpha_offset.filter(|&offset| {
                let argb = &source.pixels[y * source.stride + offset..];
                let alpha = &mut picture.a.to_mut()[picture_y * width..][..rows * width];
                !extract_alpha(argb, source.stride, width, rows, alpha, width)
            });

            // Columns from an even one on, whose alpha is that at `alpha`, if it
            // has to be taken into account.
            let mut convert = |columns: Range<usize>, alpha: Option<usize>| {
                let (mut x, end) = (columns.start, columns.end);
                if let Some(bytes) = pixel_bytes
                    && alpha.is_none()
                    && rows == 2
                {
                    let (y0, y1) = luma.split_at_mut(width);
                    let rows = [row0, row1].map(|row| &row[x * source.step..end * source.step]);
                    let uv = x / 2..end.div_ceil(2);
                    let y = [&mut y0[x..end], &mut y1[x..end]];
                    x += convert_rows(rows, bytes, gamma, y, &mut u[uv.clone()], &mut v[uv]);
                }
                if x == end {
                    return;
                }
                for (row, luma) in luma.chunks_exact_mut(width).enumerate() {
                    match &mut *random {
                        // All of the row: without `pixel_bytes` there are no parts.
                        Some(random) => source.dithered_luma(y + row, random, luma),
                        None => source.luma(y + row, x, &mut luma[x..end]),
                    }
                }
                let [row0, row1] = [row0, row1].map(|row| &row[x * source.step..end * source.step]);
                let uv = x / 2..end.div_ceil(2);
                let (u, v) = (&mut u[uv.clone()], &mut v[uv]);
                let sums = &mut sums[..4 * u.len()];
                if let Some(offset) = alpha {
                    accumulate_rgba(gamma, source.rgb, offset, row0, row1, sums);
                } else if source.step == 3 {
                    accumulate_rgb::<3>(gamma, source.rgb, row0, row1, sums);
                } else {
                    accumulate_rgb::<4>(gamma, source.rgb, row0, row1, sums);
                }
                match &mut *random {
                    Some(random) => dithered_uv(sums, u, v, random),
                    None => rgba32_to_uv(sums, u, v),
                }
            };
            if rows_alpha.is_none() || pixel_bytes.is_none() {
                convert(0..width, rows_alpha);
                continue;
            }
            let alpha = &picture.a[picture_y * width..][..rows * width];
            let alpha = [&alpha[..width], &alpha[(rows - 1) * width..]];
            let mut x = 0;
            while x < width {
                let weighted = weighted_columns(alpha, x);
                if x < weighted.start {
                    convert(x..weighted.start, None);
                }
                x = weighted.end;
                if !weighted.is_empty() {
                    convert(weighted, rows_alpha);
                }
            }
        }
        Ok(())
    }

    /// The picture, once it has all rows.
    fn finish(self) -> Result<Picture<'static>, EncodeError> {
        let mut picture = self.picture;
        if let Some(sharp) = self.sharp {
            let planes = sharp.finish().map_err(sharp_error)?;
            set_planes(
                &mut picture,
                planes.ok_or(EncodeError::InvalidConfiguration)?,
            );
        }
        Ok(picture)
    }
}

/// Those of the sharp conversion.
fn set_planes(picture: &mut Picture<'_>, planes: YuvPlanes<u8>) {
    picture.y = planes.y.into();
    picture.u = planes.u.into();
    picture.v = planes.v.into();
}

fn sharp_error(error: SharpYuvError) -> EncodeError {
    match error {
        SharpYuvError::InvalidArgument => EncodeError::InvalidConfiguration,
        SharpYuvError::OutOfMemory => EncodeError::OutOfMemory,
    }
}

/// Rows of `width` pixels, `stride` bytes apart, as values.
fn pack_argb(pixels: &[u8], stride: usize, layout: PixelLayout, width: usize, argb: &mut [u32]) {
    let step = layout.step();
    let rgb = layout.rgb();
    let pack_rgb24 = alpha::kernels().pack_rgb24;
    for (row, dst) in pixels.chunks(stride).zip(argb.chunks_mut(width)) {
        let row = &row[..width * step];
        match layout {
            PixelLayout::Rgb => pack_rgb24(row, dst),
            PixelLayout::Bgra => {
                for (p, dst) in row.chunks_exact(4).zip(dst) {
                    *dst = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                }
            }
            PixelLayout::Rgba => {
                // A swap and a rotation, which compilers do several of at
                // a time.
                for (p, dst) in row.as_chunks::<4>().0.iter().zip(dst) {
                    *dst = u32::from_be_bytes(*p).rotate_right(8);
                }
            }
            PixelLayout::Argb => {
                for (p, dst) in row.as_chunks::<4>().0.iter().zip(dst) {
                    *dst = u32::from_be_bytes(*p);
                }
            }
            _ => {
                let [r, g, b] = rgb.map(|offset| &row[offset..]);
                alpha::pack_rgb(r, g, b, step, dst);
            }
        }
    }
}

/// A picture made of rows that come in bands: what [`Picture::import_yuva`] or, without
/// a conversion, [`Picture::import`] as ARGB makes of all of them.
pub(crate) struct RowImport {
    layout: PixelLayout,
    rows: Rows,
}

enum Rows {
    Argb {
        picture: Picture<'static>,
        done: usize,
    },
    Yuva(Box<YuvaImport>),
}

impl RowImport {
    pub(crate) fn new(
        width: usize,
        height: usize,
        layout: PixelLayout,
        conversion: Option<YuvConversion>,
    ) -> Result<Self, EncodeError> {
        let rows = match conversion {
            Some(conversion) => Rows::Yuva(Box::new(YuvaImport::new(width, height, conversion)?)),
            None => Rows::Argb {
                picture: Picture::alloc_argb(width, height)?,
                done: 0,
            },
        };
        Ok(Self { layout, rows })
    }

    /// Takes the next rows, whole and without gaps: an even number of them, except at
    /// the end of a picture of an odd height, and no more than are left.
    pub(crate) fn push(&mut self, pixels: &[u8]) -> Result<(), EncodeError> {
        let layout = self.layout;
        match &mut self.rows {
            Rows::Argb { picture, done } => {
                let argb = &mut picture.argb[*done..];
                let stride = layout.step() * picture.width;
                pack_argb(pixels, stride, layout, picture.width, argb);
                *done += pixels.len() / layout.step();
                Ok(())
            }
            Rows::Yuva(import) => {
                let stride = layout.step() * import.picture.width;
                import.push(&Source::new(pixels, stride, layout), pixels.len() / stride)
            }
        }
    }

    /// The picture, once it has all rows.
    pub(crate) fn finish(self) -> Result<Picture<'static>, EncodeError> {
        match self.rows {
            Rows::Argb { picture, .. } => Ok(picture),
            Rows::Yuva(import) => import.finish(),
        }
    }
}

impl Picture<'_> {
    /// The YUV picture that [`import`](Self::import) as ARGB and
    /// [`argb_to_yuva`](Self::argb_to_yuva) make, without the ARGB one.
    pub(crate) fn import_yuva(
        width: usize,
        height: usize,
        pixels: &[u8],
        stride: usize,
        layout: PixelLayout,
        conversion: YuvConversion,
    ) -> Result<Picture<'static>, EncodeError> {
        layout.check(pixels, width, height, stride)?;
        let source = Source::new(pixels, stride, layout);
        import_yuva(&source, width, height, conversion)
    }

    /// `WebPPictureImportRGB` and its relatives: a picture from `height` rows
    /// of `width` pixels, `stride` bytes apart, held as ARGB if `use_argb` and
    /// as YUV otherwise. The last row may end with its last pixel.
    pub(crate) fn import(
        width: usize,
        height: usize,
        pixels: &[u8],
        stride: usize,
        layout: PixelLayout,
        use_argb: bool,
    ) -> Result<Picture<'static>, EncodeError> {
        if !use_argb {
            let conversion = YuvConversion::Plain;
            return Picture::import_yuva(width, height, pixels, stride, layout, conversion);
        }
        layout.check(pixels, width, height, stride)?;
        let mut picture = Picture::alloc_argb(width, height)?;
        pack_argb(pixels, stride, layout, width, &mut picture.argb);
        Ok(picture)
    }

    /// A picture from grey pixels: `height` rows of `width`, `stride` bytes
    /// apart, each a byte or with `has_alpha` two. Gives what
    /// [`import`](Self::import) gives for three equal channels.
    pub(crate) fn import_grey(
        width: usize,
        height: usize,
        pixels: &[u8],
        stride: usize,
        has_alpha: bool,
        use_argb: bool,
    ) -> Result<Picture<'static>, EncodeError> {
        validate_size(width, height)?;
        let row_len = width.checked_mul(1 + usize::from(has_alpha));
        let row_len = row_len.ok_or(EncodeError::BadDimension)?;
        if !plane_fits(pixels.len(), row_len, height, stride) {
            return Err(EncodeError::InvalidConfiguration);
        }
        let rows = || {
            pixels
                .chunks(stride)
                .take(height)
                .map(|row| &row[..row_len])
        };
        if use_argb {
            let mut picture = Picture::alloc_argb(width, height)?;
            let argb = |grey: u8, alpha: u8| u32::from_be_bytes([alpha, grey, grey, grey]);
            for (dst, row) in picture.argb.chunks_exact_mut(width).zip(rows()) {
                if has_alpha {
                    for (dst, p) in dst.iter_mut().zip(row.chunks_exact(2)) {
                        *dst = argb(p[0], p[1]);
                    }
                } else {
                    for (dst, &grey) in dst.iter_mut().zip(row) {
                        *dst = argb(grey, 0xFF);
                    }
                }
            }
            return Ok(picture);
        }

        let transparent = has_alpha && rows().any(|row| row.chunks_exact(2).any(|p| p[1] != 0xFF));
        let mut picture = Picture::alloc_yuva(width, height, transparent)?;
        let luma = |grey: u8| {
            let grey = i32::from(grey);
            rgb_to_y(grey, grey, grey, YUV_HALF)
        };
        for (y, row) in picture.y.to_mut().chunks_exact_mut(width).zip(rows()) {
            if has_alpha {
                for (y, p) in y.iter_mut().zip(row.chunks_exact(2)) {
                    *y = luma(p[0]);
                }
            } else {
                for (y, &grey) in y.iter_mut().zip(row) {
                    *y = luma(grey);
                }
            }
        }
        for (a, row) in picture.a.to_mut().chunks_exact_mut(width).zip(rows()) {
            for (a, p) in a.iter_mut().zip(row.chunks_exact(2)) {
                *a = p[1];
            }
        }
        // The coefficients of U and of V add up to zero.
        picture.u.to_mut().fill(128);
        picture.v.to_mut().fill(128);
        Ok(picture)
    }

    /// `WebPPictureHasTransparency`.
    pub(crate) fn has_transparency(&self) -> bool {
        if self.use_argb {
            let has_alpha = alpha::kernels().has_alpha_32b;
            let mut rows = self.argb.chunks(self.argb_stride.max(1)).take(self.height);
            rows.any(|row| {
                let row = &row[..self.width];
                !row.is_empty() && has_alpha(&argb_as_bytes(row)[ARGB_ALPHA_OFFSET..], self.width)
            })
        } else {
            let has_alpha = alpha::kernels().has_alpha_8b;
            let mut rows = self.a.chunks(self.a_stride.max(1)).take(self.height);
            rows.any(|row| has_alpha(&row[..self.width]))
        }
    }

    /// Turns an ARGB picture into a YUV one, which has an alpha plane if any
    /// pixel is not opaque. The picture is unchanged on error.
    pub(crate) fn argb_to_yuva(&mut self, conversion: YuvConversion) -> Result<(), EncodeError> {
        self.validate()?;
        if !self.use_argb {
            return Err(EncodeError::InvalidConfiguration);
        }
        let rgb = if cfg!(target_endian = "little") {
            [2, 1, 0]
        } else {
            [1, 2, 3]
        };
        let source = Source {
            pixels: argb_as_bytes(&self.argb),
            stride: 4 * self.argb_stride,
            step: 4,
            rgb,
            alpha: Some(ARGB_ALPHA_OFFSET),
            argb: Some((&self.argb, self.argb_stride)),
        };
        *self = import_yuva(&source, self.width, self.height, conversion)?;
        Ok(())
    }

    /// The conversion of `WebPPictureYUVAToARGB`: the pixels of a YUV picture
    /// in rows of `width`.
    fn yuva_pixels(&self) -> Result<Vec<u32>, EncodeError> {
        let (width, height) = (self.width, self.height);
        let mut argb = zeroed::<u32>(width.checked_mul(height))?;
        let dsp = YuvDsp::get();
        let upsample = |y: usize, [above, below]: [usize; 2], dst: &mut [u8]| {
            let luma = |y: usize| &self.y[y * self.y_stride..][..width];
            let (top, bottom) = dst.split_at_mut(4 * width);
            let bottom = (!bottom.is_empty()).then(|| RowPair {
                y: luma(y + 1),
                dst: bottom,
            });
            let top = RowPair {
                y: luma(y),
                dst: top,
            };
            let uv = ChromaRows {
                top_u: &self.u[above * self.uv_stride..],
                top_v: &self.v[above * self.uv_stride..],
                cur_u: &self.u[below * self.uv_stride..],
                cur_v: &self.v[below * self.uv_stride..],
            };
            dsp.upsample_line_pair(PixelFormat::Bgra, top, bottom, uv, width);
        };
        // The first row has no other chroma row above it, nor the last row of
        // an even height one below. Each pair between them lies between two.
        let (first, pairs) = argb_as_bytes_mut(&mut argb).split_at_mut(4 * width);
        upsample(0, [0, 0], first);
        for (i, dst) in pairs.chunks_mut(8 * width).enumerate() {
            let below = (i + 1).min(self.uv_height() - 1);
            upsample(2 * i + 1, [i, below], dst);
        }
        if cfg!(target_endian = "big") {
            for argb in &mut argb {
                *argb = u32::from_le(*argb);
            }
        }
        if self.has_alpha_plane() {
            let rows = argb.chunks_exact_mut(width);
            for (dst, alpha) in rows.zip(self.a.chunks(self.a_stride)) {
                for (dst, &alpha) in dst.iter_mut().zip(alpha) {
                    *dst = (*dst & 0x00FF_FFFF) | u32::from(alpha) << 24;
                }
            }
        }
        Ok(argb)
    }

    /// `WebPPictureYUVAToARGB`: turns a YUV picture into an ARGB one. The
    /// picture is unchanged on error.
    pub(crate) fn yuva_to_argb(&mut self) -> Result<(), EncodeError> {
        *self = self.yuva_as_argb()?;
        Ok(())
    }

    /// The ARGB picture that [`yuva_to_argb`](Self::yuva_to_argb) turns this
    /// one into.
    pub(crate) fn yuva_as_argb(&self) -> Result<Picture<'static>, EncodeError> {
        self.validate()?;
        if self.use_argb {
            return Err(EncodeError::InvalidConfiguration);
        }
        Ok(Picture {
            use_argb: true,
            width: self.width,
            height: self.height,
            argb: self.yuva_pixels()?,
            argb_stride: self.width,
            ..Picture::default()
        })
    }

    /// The picture's pixels and their stride, converted if it is YUV.
    pub(super) fn to_argb(&self) -> Result<(Cow<'_, [u32]>, usize), EncodeError> {
        self.validate()?;
        if self.use_argb {
            Ok((Cow::Borrowed(&self.argb), self.argb_stride))
        } else {
            Ok((Cow::Owned(self.yuva_pixels()?), self.width))
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::{
        Source as OracleSource, ToYuv,
        picture::{self as oracle, Layout, Pixels},
        to_yuva,
    };

    use super::*;
    use crate::{
        dsp::picture::test_util::Random as TestRandom,
        enc::picture::test_util::{SIZES, argb, pixels, yuva},
    };

    /// A picture whose colours change slowly, as in a photograph.
    fn smooth(width: usize, height: usize, step: usize) -> Vec<u8> {
        (0..width * height * step)
            .map(|i| {
                let (x, y, c) = (i / step % width, i / step / width, i % step);
                ((x * (3 + c) + y * (7 - c) + c * 60) % 256) as u8
            })
            .collect()
    }

    #[test]
    fn conversions_to_yuv_match_libwebp() {
        let conversions = [
            (YuvConversion::Plain, ToYuv::Plain),
            (YuvConversion::Sharp, ToYuv::Sharp),
            (YuvConversion::Sharp, ToYuv::Smart),
            (YuvConversion::Dithered(0.0), ToYuv::Dithered(0.0)),
            (YuvConversion::Dithered(0.4), ToYuv::Dithered(0.4)),
            (YuvConversion::Dithered(1.0), ToYuv::Dithered(1.0)),
        ];
        let mut random = TestRandom::new(3);
        for &(width, height) in SIZES {
            let images = [
                (PixelLayout::Rgb, random.bytes(3 * width * height)),
                (PixelLayout::Rgb, smooth(width, height, 3)),
                (PixelLayout::Rgba, random.bytes(4 * width * height)),
                (PixelLayout::Rgba, smooth(width, height, 4)),
            ];
            for (index, (layout, image)) in images.iter().enumerate() {
                for (ours, theirs) in conversions {
                    let source = match layout {
                        PixelLayout::Rgb => OracleSource::Rgb(image),
                        _ => OracleSource::Rgba(image),
                    };
                    let expected = to_yuva(width as u32, height as u32, source, theirs).unwrap();
                    let stride = width * layout.step();
                    let mut picture =
                        Picture::import(width, height, image, stride, *layout, true).unwrap();
                    picture.argb_to_yuva(ours).unwrap();
                    let direct =
                        Picture::import_yuva(width, height, image, stride, *layout, ours).unwrap();
                    let expected = Pixels::Yuva(expected);
                    for (how, picture) in [("from ARGB", picture), ("directly", direct)] {
                        assert!(
                            pixels(&picture) == expected,
                            "{width}x{height}, image {index}, {theirs:?} {how}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn long_parts_without_weights_match_libwebp() {
        let mut random = TestRandom::new(5);
        for (width, height) in [(333, 7), (512, 4), (81, 1), (160, 5)] {
            for _ in 0..8 {
                let mut image = random.bytes(4 * width * height);
                // Parts of all lengths, some of which start in one row only.
                for row in image.chunks_exact_mut(4 * width) {
                    let mut pixels = row.as_chunks_mut::<4>().0;
                    while !pixels.is_empty() {
                        let length = 1 + random.below(120) as usize;
                        let (part, rest) = pixels.split_at_mut(length.min(pixels.len()));
                        match random.below(5) {
                            0 => part.iter_mut().for_each(|p| p[3] = 0),
                            1 => {}
                            _ => part.iter_mut().for_each(|p| p[3] = 0xFF),
                        }
                        pixels = rest;
                    }
                }
                for (layout, theirs) in [
                    (PixelLayout::Rgba, Layout::Rgba),
                    (PixelLayout::Bgra, Layout::Bgra),
                ] {
                    let expected =
                        oracle::import(theirs, width, height, &image, 4 * width, false).unwrap();
                    let conversion = YuvConversion::Plain;
                    let direct =
                        Picture::import_yuva(width, height, &image, 4 * width, layout, conversion);
                    let mut picture =
                        Picture::import(width, height, &image, 4 * width, layout, true).unwrap();
                    picture.argb_to_yuva(conversion).unwrap();
                    assert!(pixels(&direct.unwrap()) == expected, "{width}, {layout:?}");
                    assert!(pixels(&picture) == expected, "{width}, ARGB, {layout:?}");
                }
            }
        }
    }

    #[test]
    fn imports_match_libwebp() {
        let mut random = TestRandom::new(4);
        let layouts = [
            (PixelLayout::Rgb, Layout::Rgb),
            (PixelLayout::Rgba, Layout::Rgba),
            (PixelLayout::Rgbx, Layout::Rgbx),
            (PixelLayout::Bgr, Layout::Bgr),
            (PixelLayout::Bgra, Layout::Bgra),
            (PixelLayout::Bgrx, Layout::Bgrx),
        ];
        for &(width, height) in SIZES {
            for (ours, theirs) in layouts {
                let stride = width * ours.step() + 5;
                // The last row ends with its last pixel.
                let image = random.bytes(stride * height - 5);
                for use_argb in [false, true] {
                    let expected =
                        oracle::import(theirs, width, height, &image, stride, use_argb).unwrap();
                    let picture =
                        Picture::import(width, height, &image, stride, ours, use_argb).unwrap();
                    assert!(
                        pixels(&picture) == expected,
                        "{width}x{height}, {ours:?}, ARGB {use_argb}"
                    );
                }
            }
        }
    }

    #[test]
    fn grey_pixels_import_as_three_equal_channels() {
        let mut random = TestRandom::new(7);
        for &(width, height) in SIZES {
            let noise = random.bytes(2 * width * height);
            let opaque: Vec<u8> = noise.chunks_exact(2).flat_map(|p| [p[0], 0xFF]).collect();
            for use_argb in [false, true] {
                for image in [&noise, &opaque] {
                    let rgba = image.chunks_exact(2);
                    let rgba: Vec<u8> = rgba.flat_map(|p| [p[0], p[0], p[0], p[1]]).collect();
                    let layout = PixelLayout::Rgba;
                    let expected =
                        Picture::import(width, height, &rgba, 4 * width, layout, use_argb);
                    let grey =
                        Picture::import_grey(width, height, image, 2 * width, true, use_argb);
                    assert_eq!(grey, expected, "{width}x{height}, ARGB {use_argb}");
                }
                let image = &noise[..width * height];
                let rgb: Vec<u8> = image.iter().flat_map(|&p| [p; 3]).collect();
                let layout = PixelLayout::Rgb;
                let expected = Picture::import(width, height, &rgb, 3 * width, layout, use_argb);
                let grey = Picture::import_grey(width, height, image, width, false, use_argb);
                assert_eq!(grey, expected, "{width}x{height}, ARGB {use_argb}");
            }
        }
    }

    #[test]
    fn an_opaque_alpha_channel_gives_no_alpha_plane() {
        let mut image = smooth(9, 7, 4);
        image.iter_mut().skip(3).step_by(4).for_each(|a| *a = 0xFF);
        let picture = Picture::import(9, 7, &image, 36, PixelLayout::Rgba, false).unwrap();
        assert!(!picture.has_alpha_plane() && !picture.has_transparency());
        *image.last_mut().unwrap() = 0xFE;
        let picture = Picture::import(9, 7, &image, 36, PixelLayout::Rgba, false).unwrap();
        assert!(picture.has_alpha_plane() && picture.has_transparency());
    }

    #[test]
    fn conversion_to_argb_matches_libwebp() {
        let mut random = TestRandom::new(5);
        for &(width, height) in SIZES {
            for alpha in [false, true] {
                let mut picture = yuva(&mut random, width, height, alpha);
                let expected = oracle::yuva_to_argb(&pixels(&picture)).unwrap();
                picture.yuva_to_argb().unwrap();
                assert!(
                    pixels(&picture) == expected,
                    "{width}x{height}, alpha {alpha}"
                );
            }
        }
    }

    #[test]
    fn transparency_matches_libwebp() {
        let mut random = TestRandom::new(6);
        for &(width, height) in SIZES {
            for picture in [
                argb(&mut random, width, height),
                yuva(&mut random, width, height, true),
                yuva(&mut random, width, height, false),
            ] {
                assert_eq!(
                    picture.has_transparency(),
                    oracle::has_transparency(&pixels(&picture))
                );
            }
        }
    }

    #[test]
    fn short_buffers_are_refused() {
        let import = |len: usize, stride: usize| {
            let image = vec![0; len];
            Picture::import(4, 3, &image, stride, PixelLayout::Rgb, true).map(|_| ())
        };
        assert_eq!(import(36, 12), Ok(()));
        assert_eq!(import(35, 12), Err(EncodeError::InvalidConfiguration));
        assert_eq!(import(36, 11), Err(EncodeError::InvalidConfiguration));
        assert_eq!(import(36, 0), Err(EncodeError::InvalidConfiguration));
    }
}
