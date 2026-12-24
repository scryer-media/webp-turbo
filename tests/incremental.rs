//! Decoding while the file arrives, in pieces of any size, against decoding all
//! of it at once and against libwebp's incremental decoder.

// libwebp, which these compare with, is not built for WebAssembly.
#![cfg(not(target_family = "wasm"))]

mod stills;

use std::io::Cursor;

use libwebp_oracle::decode::{Incremental, Request};
use stills::{FORMATS, Rng, encoded, files};
use webp_turbo::{
    CropRect, DecodingError, IncrementalDecoder, IncrementalStatus, OutputFormat, UpsamplingMethod,
    WebPDecodeOptions, WebPDecoder,
};

/// What all of a file decodes to at once.
fn decode(file: &[u8], options: &WebPDecodeOptions) -> Result<Vec<u8>, DecodingError> {
    let mut decoder = WebPDecoder::new_with_options(Cursor::new(file), options.clone())?;
    let mut pixels = vec![0; decoder.output_buffer_size().unwrap()];
    decoder.read_image(&mut pixels)?;
    Ok(pixels)
}

/// A decoder that is checked at each step against the image it should give.
struct Checked<'a> {
    name: &'a str,
    decoder: IncrementalDecoder,
    expected: &'a [u8],
    num_rows: u32,
}

impl<'a> Checked<'a> {
    fn new(name: &'a str, options: &WebPDecodeOptions, expected: &'a [u8]) -> Self {
        Self {
            name,
            decoder: IncrementalDecoder::new_with_options(options.clone()),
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
            let (width, height) = self.decoder.output_dimensions().unwrap();
            let bytes = self.decoder.output_format().unwrap().bytes_per_pixel();
            assert_eq!(rows.len(), num_rows as usize * width as usize * bytes);
            assert_eq!(
                self.expected.len(),
                height as usize * width as usize * bytes
            );
            assert!(
                rows == &self.expected[..rows.len()],
                "{name}: the first {num_rows} rows"
            );
            self.num_rows = num_rows;
        }
    }

    fn append(&mut self, piece: &[u8]) -> IncrementalStatus {
        let status = self.decoder.append(piece);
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
        assert_eq!(self.append(&[1, 2, 3]), IncrementalStatus::Complete);
        assert!(self.decoder.into_pixels() == self.expected, "{name}");
    }
}

fn check_pieces(
    name: &str,
    file: &[u8],
    options: &WebPDecodeOptions,
    expected: &[u8],
    mut piece: impl FnMut() -> usize,
) {
    let mut checked = Checked::new(name, options, expected);
    let mut rest = file;
    let mut status = IncrementalStatus::NeedsData;
    while !rest.is_empty() {
        let (first, after) = rest.split_at(piece().min(rest.len()));
        status = checked.append(first);
        rest = after;
    }
    assert_eq!(status, IncrementalStatus::Complete, "{name}");
    checked.finish();
}

#[test]
fn pieces_of_any_size_give_the_same_image() {
    let options = WebPDecodeOptions::default();
    let mut rng = Rng(0x2545_f491);
    for (name, file) in files().into_iter().chain(encoded()) {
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
        let decoder = WebPDecoder::new(Cursor::new(&file)).unwrap();
        let (width, height) = decoder.dimensions();
        for (format, _) in FORMATS {
            let mut options = WebPDecodeOptions::default();
            options.output_format = Some(format);
            let (left, top) = (rng.next() % width, rng.next() % height);
            options.crop = Some(CropRect::new(
                left,
                top,
                1 + rng.next() % (width - left),
                1 + rng.next() % (height - top),
            ));
            if rng.next().is_multiple_of(2) {
                options.lossy_upsampling = UpsamplingMethod::Simple;
            }
            let expected = decode(&file, &options).unwrap();
            let name = format!("{name}, {format:?}, {:?}", options.crop);
            check_pieces(&name, &file, &options, &expected, || {
                1 + rng.next() as usize % 200
            });
        }
    }
}

#[test]
fn a_file_can_be_cut_anywhere() {
    let options = WebPDecodeOptions::default();
    for (name, file) in encoded() {
        if name.contains("75x61") {
            continue;
        }
        let expected = decode(&file, &options).unwrap();
        for at in 0..=file.len() {
            let name = format!("{name}, cut at {at}");
            let (first, rest) = file.split_at(at);
            let mut checked = Checked::new(&name, &options, &expected);
            checked.append(first);
            checked.append(rest);
            checked.finish();

            // Without the rest, the result is that of the file cut off there.
            let mut checked = Checked::new(&name, &options, &expected);
            checked.append(first);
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
    let options = WebPDecodeOptions::default();
    for (name, file) in files().into_iter().chain(encoded()) {
        let expected = decode(&file, &options).unwrap();
        let has_alpha = WebPDecoder::new(Cursor::new(&file)).unwrap().has_alpha();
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
            checked.append(piece);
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
    let options = WebPDecodeOptions::default();
    let mut rng = Rng(0x1357_2468);
    for (name, file) in encoded() {
        for i in 0..12 {
            let mut file = file.clone();
            for _ in 0..=i % 3 {
                let at = rng.next() as usize % file.len();
                file[at] ^= 1 << (rng.next() % 8);
            }
            let decoder = WebPDecoder::new(Cursor::new(&file));
            if let Ok(decoder) = &decoder
                && decoder.output_buffer_size().is_none_or(|len| len > 1 << 22)
            {
                continue;
            }
            let is_animated = decoder.is_ok_and(|decoder| decoder.is_animated());
            let mut incremental = IncrementalDecoder::new();
            let mut result = Ok(());
            let mut rest = &file[..];
            while !rest.is_empty() && result.is_ok() {
                let (piece, after) = rest.split_at((rng.next() as usize % 300).min(rest.len()));
                result = incremental.append(piece).map(|_| ());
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
    let mut decoder = IncrementalDecoder::new();
    let result = decoder.append(&file[..100]);
    assert!(matches!(result, Err(DecodingError::UnsupportedFeature(_))));
    // And so is everything after it.
    let result = decoder.append(&file[100..]);
    assert!(matches!(result, Err(DecodingError::InvalidParameter(_))));
    assert!(decoder.finish().is_err());
    assert_eq!(decoder.num_rows(), 0);
    assert!(decoder.rows().is_empty());
}

#[test]
fn what_is_known_before_the_pixels() {
    let (_, file) = files().remove(0);
    let (width, height) = WebPDecoder::new(Cursor::new(&file)).unwrap().dimensions();
    let mut options = WebPDecodeOptions::default();
    options.output_format = Some(OutputFormat::Bgra);
    options.crop = Some(CropRect::new(2, 4, 30, 20));
    let mut decoder = IncrementalDecoder::new_with_options(options.clone());
    decoder.append(&file[..12]).unwrap();
    assert_eq!(decoder.dimensions(), None);
    assert_eq!(decoder.output_dimensions(), None);
    assert_eq!(decoder.output_format(), None);
    decoder.append(&file[12..100]).unwrap();
    assert_eq!(decoder.dimensions(), Some((width, height)));
    assert_eq!(decoder.output_dimensions(), Some((30, 20)));
    assert_eq!(decoder.output_format(), Some(OutputFormat::Bgra));
    assert!(decoder.finish().is_err());

    options.crop = Some(CropRect::new(2, 4, width, 20));
    let mut decoder = IncrementalDecoder::new_with_options(options);
    let result = decoder.append(&file);
    assert!(matches!(result, Err(DecodingError::InvalidParameter(_))));
}

#[test]
fn the_data_comes_in_one_way() {
    let (_, file) = files().remove(0);
    let mut decoder = IncrementalDecoder::new();
    decoder.append(&file[..50]).unwrap();
    let result = decoder.update(&file);
    assert!(matches!(result, Err(DecodingError::InvalidParameter(_))));
    decoder.append(&file[50..]).unwrap();
    decoder.finish().unwrap();

    let mut decoder = IncrementalDecoder::new();
    decoder.update(&file[..50]).unwrap();
    assert!(decoder.append(&file[50..]).is_err());
    assert!(decoder.update(&file[..49]).is_err());
    decoder.update(&file).unwrap();
    decoder.finish().unwrap();

    assert!(IncrementalDecoder::new().finish().is_err());
}
