//! Decoding while the file arrives, in pieces of any size, against decoding all
//! of it at once and against libwebp's incremental decoder.

// libwebp, which these compare with, is not built for WebAssembly.
#![cfg(not(target_family = "wasm"))]

mod stills;

use libwebp_oracle::decode::{Incremental, Request};
use stills::{FORMATS, Rng, encoded, files};
use webp_turbo::{
    Crop, DecodeError, DecodeLimits, DecodeOptions, Image, IncrementalDecoder, PixelFormat,
    Progress, Unsupported, Upsampling, read,
};

fn open(file: &[u8]) -> Image<'_> {
    read(file, DecodeLimits::default()).unwrap()
}

/// All of the picture, with alpha if it has any.
fn native(file: &[u8]) -> DecodeOptions {
    DecodeOptions::new(open(file).native_format())
}

/// What all of a file decodes to at once.
fn decode(file: &[u8], options: &DecodeOptions) -> Result<Vec<u8>, DecodeError> {
    read(file, DecodeLimits::default())?.to_pixels(options)
}

/// A decoder that is checked at each step against the image it should give.
struct Checked<'a> {
    name: &'a str,
    decoder: IncrementalDecoder,
    expected: &'a [u8],
    num_rows: u32,
}

impl<'a> Checked<'a> {
    fn new(name: &'a str, options: &DecodeOptions, expected: &'a [u8]) -> Self {
        Self {
            name,
            decoder: IncrementalDecoder::new(DecodeLimits::default(), options),
            expected,
            num_rows: 0,
        }
    }

    /// The rows that are final have to be right at once, and stay.
    fn check(&mut self) {
        let (name, num_rows) = (self.name, self.decoder.num_rows());
        assert!(num_rows >= self.num_rows, "{name}: rows went away");
        if num_rows > self.num_rows {
            let rows = self.decoder.rows();
            let size = self.decoder.output_size().unwrap();
            assert_eq!(size.len, self.expected.len());
            assert_eq!(
                rows.len() * size.height as usize,
                num_rows as usize * size.len
            );
            assert!(
                rows == &self.expected[..rows.len()],
                "{name}: the first {num_rows} rows"
            );
            self.num_rows = num_rows;
        }
    }

    fn push(&mut self, piece: &[u8]) -> Progress {
        let status = self.decoder.push(piece);
        self.check();
        status.unwrap_or_else(|e| panic!("{}: {e}", self.name))
    }

    /// After all of the file.
    fn finish(mut self) {
        let name = self.name;
        self.decoder
            .finish()
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        // More of it makes no difference.
        assert_eq!(self.push(&[1, 2, 3]), Progress::Complete);
        assert!(self.decoder.into_pixels() == self.expected, "{name}");
    }
}

fn check_pieces(
    name: &str,
    file: &[u8],
    options: &DecodeOptions,
    expected: &[u8],
    mut piece: impl FnMut() -> usize,
) {
    let mut checked = Checked::new(name, options, expected);
    let mut rest = file;
    let mut status = Progress::NeedsData;
    while !rest.is_empty() {
        let (first, after) = rest.split_at(piece().min(rest.len()));
        status = checked.push(first);
        rest = after;
    }
    assert_eq!(status, Progress::Complete, "{name}");
    checked.finish();
}

#[test]
fn pieces_of_any_size_give_the_same_image() {
    let mut rng = Rng(0x2545_f491);
    for (name, file) in files().into_iter().chain(encoded()) {
        let options = native(&file);
        let expected = decode(&file, &options).unwrap();
        for size in [1, 7, 4096, usize::MAX] {
            let name = format!("{name}, {size} bytes at a time");
            check_pieces(&name, &file, &options, &expected, || size);
        }
        let name = format!("{name}, random pieces");
        let random = || {
            let bits = rng.next() % 14;
            (rng.next() % (1 << bits)) as usize
        };
        check_pieces(&name, &file, &options, &expected, random);

        // The same from one buffer.
        let mut checked = Checked::new(&name, &options, &expected);
        let mut len = 0;
        while len < file.len() {
            len = (len + rng.next() as usize % 3000).min(file.len());
            checked.decoder.update(&file[..len]).unwrap();
            checked.check();
        }
        checked.decoder.finish().unwrap();
        assert!(checked.decoder.rows() == expected, "{name}, updated");
    }
}

#[test]
fn every_layout_and_part_is_the_same() {
    let mut rng = Rng(77);
    for (name, file) in encoded() {
        let (width, height) = (open(&file).width(), open(&file).height());
        for (options, mode) in FORMATS {
            let (left, top) = (rng.next() % width, rng.next() % height);
            let crop = Crop::new(
                left,
                top,
                1 + rng.next() % (width - left),
                1 + rng.next() % (height - top),
            );
            let mut options = options.with_crop(crop);
            if rng.next().is_multiple_of(2) {
                options = options.with_upsampling(Upsampling::Nearest);
            }
            let expected = decode(&file, &options).unwrap();
            let name = format!("{name}, {mode:?}, {crop:?}");
            check_pieces(&name, &file, &options, &expected, || {
                1 + rng.next() as usize % 200
            });

            // Rows with something between them.
            let row_len = crop.width as usize * mode.bytes();
            let stride = row_len + 1 + rng.next() as usize % 9;
            let options = options.with_stride(stride);
            let mut padded = expected
                .chunks(row_len)
                .collect::<Vec<_>>()
                .join(&vec![0; stride - row_len][..]);
            let mut decoder = IncrementalDecoder::new(DecodeLimits::default(), &options);
            for piece in file.chunks(1 + rng.next() as usize % 200) {
                let _ = decoder.push(piece).unwrap();
                assert!(padded.starts_with(decoder.rows()), "{name}, padded");
            }
            assert!(decoder.into_pixels() == padded, "{name}, padded");
            padded.fill(7);
            open(&file).write_pixels(&mut padded, &options).unwrap();
            for (row, there) in expected.chunks(row_len).zip(padded.chunks(stride)) {
                assert!(there.starts_with(row), "{name}, {stride} bytes a row");
                assert!(there[row_len..].iter().all(|&b| b == 7), "{name}, padding");
            }
        }
    }
}

#[test]
fn a_file_can_be_cut_anywhere() {
    for (name, file) in encoded() {
        if name.contains("75x61") {
            continue;
        }
        let options = native(&file);
        let expected = decode(&file, &options).unwrap();
        for at in 0..=file.len() {
            let name = format!("{name}, cut at {at}");
            let (first, rest) = file.split_at(at);
            let mut checked = Checked::new(&name, &options, &expected);
            checked.push(first);
            checked.push(rest);
            checked.finish();

            // Without the rest, the result is that of the file cut off there.
            let mut checked = Checked::new(&name, &options, &expected);
            checked.push(first);
            let result = checked.decoder.finish();
            checked.check();
            match decode(first, &options) {
                Ok(pixels) => {
                    assert!(result.is_ok(), "{name}: {result:?}");
                    assert!(checked.decoder.rows() == pixels, "{name}");
                }
                Err(e) => assert!(result.is_err(), "{name}: {e}"),
            }
        }
    }
}

/// How many rows are there after how many bytes.
fn progress(file: &[u8], step: usize, mut rows: impl FnMut(&[u8]) -> u32) -> Vec<(usize, u32)> {
    let mut len = 0;
    let pieces = file.chunks(step).map(|piece| {
        len += piece.len();
        (len, rows(piece))
    });
    pieces.collect()
}

#[test]
fn rows_are_there_as_soon_as_from_libwebp() {
    for (name, file) in files().into_iter().chain(encoded()) {
        let options = native(&file);
        let expected = decode(&file, &options).unwrap();
        let has_alpha = open(&file).has_alpha();
        let (_, mode) = FORMATS[usize::from(has_alpha)];
        let step = (file.len() / 300).max(1);

        let mut libwebp = Incremental::new(&Request::new(mode));
        let theirs = progress(&file, step, |piece| {
            let status = libwebp.append(piece);
            // `VP8_STATUS_OK` or `VP8_STATUS_SUSPENDED`.
            assert!([0, 5].contains(&(status as u32)), "{name}: {status:?}");
            let (num_rows, pixels) = libwebp.rows();
            assert!(pixels == expected[..pixels.len()], "{name}");
            num_rows
        });
        let mut checked = Checked::new(&name, &options, &expected);
        let ours = progress(&file, step, |piece| {
            checked.push(piece);
            checked.num_rows
        });

        // A lossy image is read 7 bytes at a time while there are 8, and the
        // tables of a lossless image are not looked for at every byte.
        let is_lossless = file.windows(4).take(200).any(|name| name == b"VP8L");
        for &(len, num_rows) in &theirs {
            let len = if is_lossless { len + len / 8 } else { len };
            let len = (len + 16 + step).min(file.len());
            let &(_, there) = ours.iter().rfind(|&&(ours, _)| ours <= len).unwrap();
            assert!(
                there >= num_rows,
                "{name}: {there} of {num_rows} rows after {len} of {} bytes",
                file.len()
            );
        }
    }
}

#[test]
fn damaged_files_fail_as_they_do_at_once() {
    let mut rng = Rng(0x1357_2468);
    for (name, file) in encoded() {
        for i in 0..12 {
            let mut file = file.clone();
            for _ in 0..=i % 3 {
                let at = rng.next() as usize % file.len();
                file[at] ^= 1 << (rng.next() % 8);
            }
            let limits = DecodeLimits::new(1 << 20);
            let image = read(&file, limits);
            if let Err(DecodeError::TooLarge { .. }) = image {
                continue;
            }
            let is_animated = image.as_ref().is_ok_and(|image| image.is_animated());
            let options = DecodeOptions::new(PixelFormat::Rgba8);
            let mut incremental = IncrementalDecoder::new(limits, &options);
            let mut result = Ok(());
            let mut rest = &file[..];
            while !rest.is_empty() && result.is_ok() {
                let (piece, after) = rest.split_at((rng.next() as usize % 300).min(rest.len()));
                result = incremental.push(piece).map(|_| ());
                rest = after;
            }
            let result = result.and_then(|()| incremental.finish());
            match decode(&file, &options) {
                Ok(pixels) if !is_animated => {
                    assert!(result.is_ok(), "{name}, {i}: {result:?}");
                    assert!(incremental.rows() == pixels, "{name}, {i}");
                }
                Ok(_) => assert!(result.is_err(), "{name}, {i}"),
                Err(e) => assert!(result.is_err(), "{name}, {i}: {e}"),
            }
        }
    }
}

#[test]
fn animations_are_refused() {
    let file = std::fs::read("tests/images/animated/random_lossy.webp").unwrap();
    let mut decoder = rgba();
    let result = decoder.push(&file[..100]);
    let error = Unsupported::IncrementalAnimation.into();
    assert_eq!(result, Err(error));
    // And so is everything after it.
    assert_eq!(decoder.push(&file[100..]), Err(error));
    assert_eq!(decoder.finish(), Err(error));
    assert_eq!(decoder.num_rows(), 0);
    assert!(decoder.rows().is_empty());
}

fn rgba() -> IncrementalDecoder {
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    IncrementalDecoder::new(DecodeLimits::default(), &options)
}

#[test]
fn what_is_known_before_the_pixels() {
    let (_, file) = files().remove(0);
    let (width, height) = (open(&file).width(), open(&file).height());
    let options = DecodeOptions::new(PixelFormat::Bgra8);
    let inside = options.with_crop(Crop::new(2, 4, 30, 20));
    let mut decoder = IncrementalDecoder::new(DecodeLimits::default(), &inside);
    assert_eq!(decoder.push(&file[..12]), Ok(Progress::NeedsData));
    assert_eq!(decoder.dimensions(), None);
    assert_eq!(decoder.output_size(), None);
    assert_eq!(decoder.push(&file[12..100]), Ok(Progress::NeedsData));
    assert_eq!(decoder.dimensions(), Some((width, height)));
    let size = decoder.output_size().unwrap();
    assert_eq!((size.width, size.height, size.len), (30, 20, 30 * 20 * 4));
    assert!(matches!(
        decoder.finish(),
        Err(DecodeError::Truncated { within: Some(_) })
    ));

    let crop = Crop::new(2, 4, width, 20);
    let mut decoder = IncrementalDecoder::new(DecodeLimits::default(), &options.with_crop(crop));
    let outside = DecodeError::Crop {
        crop,
        width,
        height,
    };
    assert_eq!(decoder.push(&file), Err(outside));

    let limits = DecodeLimits::new(100);
    let mut decoder = IncrementalDecoder::new(limits, &options);
    let too_large = DecodeError::TooLarge {
        width,
        height,
        limits,
    };
    assert_eq!(decoder.push(&file), Err(too_large));
}

#[test]
fn the_data_comes_in_one_way() {
    let (_, file) = files().remove(0);
    let mut decoder = rgba();
    assert_eq!(decoder.push(&file[..50]), Ok(Progress::NeedsData));
    assert_eq!(decoder.update(&file), Err(DecodeError::InputMode));
    assert_eq!(decoder.push(&file[50..]), Ok(Progress::Complete));
    decoder.finish().unwrap();

    let mut decoder = rgba();
    assert_eq!(decoder.update(&file[..50]), Ok(Progress::NeedsData));
    assert_eq!(decoder.push(&file[50..]), Err(DecodeError::InputMode));
    assert_eq!(decoder.update(&file[..49]), Err(DecodeError::InputMode));
    assert_eq!(decoder.update(&file), Ok(Progress::Complete));
    decoder.finish().unwrap();

    let nothing = DecodeError::Truncated { within: None };
    assert_eq!(rgba().finish(), Err(nothing));
}
