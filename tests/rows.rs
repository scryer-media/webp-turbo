//! Decoding a few rows at a time and to planes, against all the pixels at once and
//! libwebp.

// libwebp is not built for WebAssembly.
#![cfg(not(target_family = "wasm"))]

mod stills;

use std::io::{self, Read};

use libwebp_oracle::decode::Mode;
use stills::{FORMATS, Rng, encoded, files};
use webp_turbo::{
    Channel, Compression, Crop, DecodeError, DecodeLimits, DecodeOptions, EncodeOptions, Image,
    Lossless, OutputSize, PixelFormat, PixelRows, ReadError, Rgba, Unsupported, Upsampling,
    decode_pixel_rows_from, encode_planes, encode_rgba8, read, write_pixels_from,
};

const LIMITS: DecodeLimits = DecodeLimits::new(1 << 24);

/// Rows that are put together again, and checked to come in order.
struct Assembled {
    size: OutputSize,
    bytes_per_pixel: usize,
    pixels: Vec<u8>,
    num_rows: u32,
}

/// What is between rows. The decoder must not write there.
const PADDING: u8 = 0xa5;

impl Assembled {
    fn new(size: OutputSize, format: PixelFormat) -> Self {
        Self {
            pixels: vec![PADDING; size.len],
            size,
            bytes_per_pixel: format.bytes_per_pixel(),
            num_rows: 0,
        }
    }

    fn add(&mut self, rows: &PixelRows<'_>) {
        assert_eq!(
            (rows.width(), rows.height()),
            (self.size.width, self.size.height)
        );
        assert_eq!(rows.rows().start, self.num_rows);
        self.num_rows = rows.rows().end;
        assert!(!rows.rows().is_empty() && self.num_rows <= rows.height());

        let row_len = rows.width() as usize * self.bytes_per_pixel;
        let all_but_one = rows.height() as usize - 1;
        assert_eq!(all_but_one * rows.stride() + row_len, self.size.len);
        let count = rows.rows().len();
        assert_eq!(rows.pixels().len(), (count - 1) * rows.stride() + row_len);
        for y in rows.rows() {
            let row = rows.row(y).unwrap();
            assert_eq!(row.len(), row_len);
            let start = y as usize * rows.stride();
            self.pixels[start..start + row_len].copy_from_slice(row);
        }
        assert!(rows.row(self.num_rows).is_none());
        if let Some(before) = rows.rows().start.checked_sub(1) {
            assert!(rows.row(before).is_none());
        }
    }

    fn finish(self) -> Vec<u8> {
        assert_eq!(self.num_rows, self.size.height);
        self.pixels
    }
}

/// Gives a random number of bytes at a time.
struct Pieces<'a, 'b>(&'a [u8], &'b mut Rng);

impl Read for Pieces<'_, '_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let len = 1 + (self.1.next() >> 8) as usize % (1 << (self.1.next() % 14));
        let (piece, rest) = self.0.split_at(len.min(buffer.len()).min(self.0.len()));
        buffer[..piece.len()].copy_from_slice(piece);
        self.0 = rest;
        Ok(piece.len())
    }
}

/// All the pixels, with [`PADDING`] between the rows.
fn at_once(image: &Image<'_>, options: &DecodeOptions) -> Vec<u8> {
    let mut pixels = vec![PADDING; image.output_size(options).unwrap().len];
    image.write_pixels(&mut pixels, options).unwrap();
    pixels
}

fn format_of(mode: Mode) -> PixelFormat {
    match mode {
        Mode::Rgb => PixelFormat::Rgb8,
        Mode::Bgr => PixelFormat::Bgr8,
        Mode::Rgba | Mode::RgbaPremultiplied => PixelFormat::Rgba8,
        Mode::Bgra | Mode::BgraPremultiplied => PixelFormat::Bgra8,
        Mode::Argb | Mode::ArgbPremultiplied => PixelFormat::Argb8,
    }
}

/// `format` is that of the options.
fn check(name: &str, file: &[u8], format: PixelFormat, options: DecodeOptions, rng: &mut Rng) {
    let image = read(file, LIMITS).unwrap();
    let size = image.output_size(&options).unwrap();
    let expected = at_once(&image, &options);

    let mut rows = Assembled::new(size, format);
    let result = image.decode_pixel_rows(&options, |part| {
        rows.add(part);
        Ok::<_, DecodeError>(())
    });
    result.unwrap_or_else(|e| panic!("{name}: {e:?}"));
    assert!(rows.finish() == expected, "{name}, {options:?}");

    let mut rows = Assembled::new(size, format);
    let result = decode_pixel_rows_from(Pieces(file, rng), LIMITS, &options, |part| {
        rows.add(part);
        Ok::<_, ReadError>(())
    });
    let actual = result.unwrap_or_else(|e| panic!("{name}: {e:?}"));
    assert_eq!(actual, size, "{name}");
    assert!(
        rows.finish() == expected,
        "from a reader: {name}, {options:?}"
    );

    // A buffer that is longer than needed, at any address.
    let offset = rng.next() as usize % 4;
    let mut buffer = vec![PADDING; offset + size.len + 9];
    let out = &mut buffer[offset..];
    let actual = write_pixels_from(Pieces(file, rng), LIMITS, out, &options);
    assert_eq!(actual.unwrap(), size, "{name}");
    assert!(
        out[..size.len] == expected,
        "to a buffer: {name}, {options:?}"
    );
    assert!(out[size.len..].iter().all(|&v| v == PADDING), "{name}");
}

#[test]
fn rows_are_those_of_the_whole_picture() {
    let mut rng = Rng(0x2545_f491);
    for (name, file) in files().into_iter().chain(encoded()) {
        let image = read(&file, LIMITS).unwrap();
        let (width, height) = (image.width(), image.height());
        let format = image.native_format();
        check(&name, &file, format, DecodeOptions::new(format), &mut rng);
        let all = if width < 100 { FORMATS.len() } else { 1 };
        for _ in 0..all {
            let (options, mode) = FORMATS[rng.next() as usize % FORMATS.len()];
            let format = format_of(mode);
            check(&name, &file, format, options, &mut rng);

            let (left, top) = (rng.next() % width, rng.next() % height);
            let part_width = 1 + rng.next() % (width - left);
            let part_height = 1 + rng.next() % (height - top);
            let row_len = part_width as usize * format.bytes_per_pixel();
            let options = options
                .with_crop(Crop::new(left, top, part_width, part_height))
                .with_stride(row_len + rng.next() as usize % 7)
                .with_upsampling(Upsampling::Nearest);
            check(&name, &file, format, options, &mut rng);
        }
    }
}

fn animations() -> Vec<Vec<u8>> {
    ["random_lossy", "random_lossless", "dispose_background"]
        .map(|name| std::fs::read(format!("tests/images/animated/{name}.webp")).unwrap())
        .into()
}

#[test]
fn the_rows_of_an_animation_are_those_of_its_first_frame() {
    let mut rng = Rng(0x2545_f491);
    for file in animations() {
        for format in [PixelFormat::Rgb8, PixelFormat::Bgra8] {
            check(
                "animation",
                &file,
                format,
                DecodeOptions::new(format),
                &mut rng,
            );
        }
    }
}

#[derive(Debug, PartialEq)]
enum Stop {
    Enough,
    Failed(DecodeError),
}

impl From<DecodeError> for Stop {
    fn from(error: DecodeError) -> Self {
        Self::Failed(error)
    }
}

impl From<ReadError> for Stop {
    fn from(error: ReadError) -> Self {
        match error {
            ReadError::Decode(error) => Self::Failed(error),
            ReadError::Io(error) => panic!("{error}"),
        }
    }
}

/// Runs `decode` with a function that fails at its call number `last`.
fn stop_at(
    last: usize,
    decode: impl FnOnce(&mut dyn FnMut() -> Result<(), Stop>) -> Result<(), Stop>,
) {
    let mut calls = 0;
    let result = decode(&mut || {
        calls += 1;
        assert!(calls <= last, "called again");
        if calls == last {
            Err(Stop::Enough)
        } else {
            Ok(())
        }
    });
    assert_eq!(result, Err(Stop::Enough));
    assert_eq!(calls, last);
}

#[test]
fn an_error_of_the_caller_stops_the_decoder() {
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    for (name, file) in files() {
        let image = read(&file, LIMITS).unwrap();
        let mut calls = 0;
        let count = image.decode_pixel_rows(&options, |_| {
            calls += 1;
            Ok::<_, DecodeError>(())
        });
        count.unwrap();
        for last in [1, calls.min(2), calls] {
            stop_at(last, |take| image.decode_pixel_rows(&options, |_| take()));
        }
        stop_at(1, |take| {
            decode_pixel_rows_from(&file[..], LIMITS, &options, |_| take()).map(|_| ())
        });
        if image.compression() == Compression::Lossy {
            stop_at(1, |take| image.decode_rows(|_| take()));
        }
        println!("{name}: {calls} calls");
    }
    stop_at(1, |take| {
        let file = animations().remove(0);
        read(&file, LIMITS)?.decode_pixel_rows(&options, |_| take())
    });
}

/// The rows before the damage are handed out, and the error is the same.
#[test]
fn damage_shows_after_the_rows_before_it() {
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    let mut stopped = 0;
    for (name, file) in encoded() {
        let image = read(&file, LIMITS).unwrap();
        let expected = image.to_pixels(&options).unwrap();
        let cut = &file[..file.len() * 2 / 3];
        let Ok(image) = read(cut, LIMITS) else {
            continue;
        };
        let Err(error) = image.to_pixels(&options) else {
            continue;
        };
        let mut pixels = Vec::new();
        let result = image.decode_pixel_rows(&options, |rows| {
            pixels.extend_from_slice(rows.pixels());
            Ok::<_, DecodeError>(())
        });
        assert_eq!(result, Err(error), "{name}");
        assert!(expected.starts_with(&pixels), "{name}");
        stopped += 1;
    }
    assert!(stopped > 20, "{stopped}");
}

#[test]
fn planes_are_those_of_libwebp() {
    let mut with_alpha = 0;
    for (name, file) in files().into_iter().chain(encoded()) {
        let image = read(&file, LIMITS).unwrap();
        if image.compression() != Compression::Lossy {
            let expected: DecodeError = Unsupported::PlanesOfLossless.into();
            assert_eq!(image.decode_planes(), Err(expected), "{name}");
            let result = image.decode_rows(|_| Ok::<_, DecodeError>(()));
            assert_eq!(result, Err(expected), "{name}");
            continue;
        }
        let actual = image
            .decode_planes()
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let expected = libwebp_oracle::decode_yuv(&file).unwrap();
        assert_eq!(
            (actual.width, actual.height),
            (expected.width, expected.height)
        );
        assert!(actual.luma == expected.y, "{name}: luma");
        assert!(actual.cb == expected.u, "{name}: cb");
        assert!(actual.cr == expected.v, "{name}: cr");
        assert_eq!(actual.alpha.is_some(), image.has_alpha(), "{name}");
        if let Some(alpha) = &actual.alpha {
            let rgba = libwebp_oracle::decode_rgba(&file).unwrap().data;
            assert!(rgba.iter().skip(3).step_by(4).eq(alpha), "{name}: alpha");
            with_alpha += 1;
        }

        // The same a few rows at a time.
        let mut planes = [const { Vec::new() }; 4];
        let mut end = 0;
        let result = image.decode_rows(|rows| {
            assert_eq!((rows.width(), rows.height()), (actual.width, actual.height));
            assert_eq!(rows.bit_depth(), 8);
            assert!(!rows.is_full_range() && !rows.is_alpha());
            assert_eq!(rows.plane(Channel::Alpha).is_some(), image.has_alpha());
            let range = rows.rows();
            assert_eq!(range.start, end);
            assert!(!range.is_empty() && range.start % 2 == 0);
            assert!(range.end % 2 == 0 || range.end == rows.height());
            end = range.end;
            let channels = [Channel::Luma, Channel::Cb, Channel::Cr, Channel::Alpha];
            let given = rows.planes().iter().map(|plane| plane.channel());
            assert!(given.eq(channels.into_iter().take(rows.planes().len())));
            for (channel, all) in channels.into_iter().zip(&mut planes) {
                let Some(plane) = rows.plane(channel) else {
                    assert!(channel == Channel::Alpha && !image.has_alpha());
                    continue;
                };
                let is_half = matches!(channel, Channel::Cb | Channel::Cr);
                let half = |n: u32| if is_half { n.div_ceil(2) } else { n };
                assert_eq!(plane.width(), half(rows.width()));
                assert_eq!(plane.rows(), half(range.start)..half(range.end));
                let len = (plane.rows().len() - 1) * plane.stride() + plane.width() as usize;
                assert_eq!(plane.samples().len(), len);
                for y in plane.rows() {
                    all.extend_from_slice(plane.row(y).unwrap());
                }
                assert!(plane.row(plane.rows().end).is_none());
            }
            Ok::<_, DecodeError>(())
        });
        result.unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(end, actual.height);
        let [luma, cb, cr, alpha] = planes;
        assert!(
            (luma, cb, cr) == (actual.luma, actual.cb, actual.cr),
            "{name}"
        );
        assert!(alpha == actual.alpha.unwrap_or_default(), "{name}");
    }
    assert!(with_alpha > 20, "{with_alpha}");

    for file in animations() {
        let image = read(&file, LIMITS).unwrap();
        let expected: DecodeError = Unsupported::PlanesOfAnimation.into();
        assert_eq!(image.decode_planes(), Err(expected));
        let result = image.decode_rows(|_| Ok::<_, DecodeError>(()));
        assert_eq!(result, Err(expected));
    }
}

/// Planes can be encoded again. That is what libwebp makes of the same planes.
#[test]
fn planes_can_be_encoded() {
    for name in ["gallery1/2", "gallery2/1_webp_a"] {
        let file = std::fs::read(format!("tests/images/{name}.webp")).unwrap();
        let planes = read(&file, LIMITS).unwrap().decode_planes().unwrap();
        let again = encode_planes(&planes.as_image(), &EncodeOptions::lossy(90.0)).unwrap();
        let again = read(&again, LIMITS).unwrap().decode_planes().unwrap();
        assert_eq!((again.width, again.height), (planes.width, planes.height));
        // Alpha is without loss.
        assert!(again.alpha == planes.alpha, "{name}");
        let difference = |a: &[u8], b: &[u8]| {
            let sum: u64 = a
                .iter()
                .zip(b)
                .map(|(&a, &b)| u64::from(a.abs_diff(b)))
                .sum();
            sum as f64 / a.len() as f64
        };
        assert!(difference(&planes.luma, &again.luma) < 3.0, "{name}");
        assert!(difference(&planes.cb, &again.cb) < 3.0, "{name}");
    }
}

/// These copy from as far back as the format allows, and more.
#[test]
fn lossless_rows_that_are_repeated_from_afar() {
    let mut rng = Rng(0x2545_f491);
    for (width, height, period, colors) in [
        (300_u32, 260_u32, 40_u32, 1_u32 << 24),
        (300, 260, 200, 1 << 24),
        (64, 1500, 1200, 1 << 24),
        (700, 150, 90, 200),
        (701, 150, 100, 12),
        (703, 150, 100, 4),
        (1025, 150, 100, 2),
    ] {
        let mut noise = Rng(0x9e37_79b9);
        let tile: Vec<Rgba> = (0..width * period)
            .map(|_| {
                let n = (noise.next() >> 7) % colors;
                Rgba::new((n * 37) as u8, (n >> 8) as u8, (n >> 16) as u8, 255)
            })
            .collect();
        let pixels: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                let pixel = tile[(i % tile.len() as u32) as usize];
                [pixel.r, pixel.g, pixel.b, pixel.a]
            })
            .collect();
        for method in [0, 3] {
            let options = EncodeOptions::new(Lossless::new().with_method(method));
            let file = encode_rgba8(&pixels, width, height, &options).unwrap();
            let name = format!("{width}x{height}, period {period}, {colors} colors");
            for (options, mode) in FORMATS {
                check(&name, &file, format_of(mode), options, &mut rng);
            }
            let out = read(&file, LIMITS).unwrap();
            assert!(at_once(&out, &DecodeOptions::new(PixelFormat::Rgba8)) == pixels);
        }
    }
}

#[test]
fn a_buffer_that_is_too_short_is_unchanged() {
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    for file in animations()
        .into_iter()
        .chain(files().into_iter().map(|f| f.1))
    {
        let len = read(&file, LIMITS)
            .unwrap()
            .output_size(&options)
            .unwrap()
            .len;
        let mut buffer = vec![PADDING; len - 1];
        let result = write_pixels_from(&file[..], LIMITS, &mut buffer, &options);
        let Err(ReadError::Decode(error)) = result else {
            panic!("{result:?}")
        };
        assert!(
            matches!(error, DecodeError::BufferLength { .. }),
            "{error:?}"
        );
        assert!(buffer.iter().all(|&v| v == PADDING));
    }
}
