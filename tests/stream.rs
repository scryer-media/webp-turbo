//! Decoding from readers, against decoding the same bytes at once.

// libwebp, which `stills` is made with, is not built for WebAssembly.
#![cfg(not(target_family = "wasm"))]

mod stills;

use std::error::Error;
use std::io::{self, ErrorKind, Read};

use stills::{FORMATS, Rng, encoded, files};
use webp_turbo::{
    Crop, DecodeError, DecodeLimits, DecodeOptions, DecodedPixels, FrameInfo, Image, LoopCount,
    OutputSize, PixelFormat, ReadError, Unsupported, decode_from, read, read_from,
};

const LIMITS: DecodeLimits = DecodeLimits::new(1 << 24);

/// Gives at most `len()` bytes at a time, and an error now and then if there is one.
struct Source<'a, F> {
    rest: &'a [u8],
    len: F,
    /// Every so many reads are interrupted.
    interrupted: Option<u32>,
    /// What comes after `rest`.
    end: Option<io::Error>,
    reads: u32,
}

impl<'a, F: FnMut() -> usize> Source<'a, F> {
    fn new(rest: &'a [u8], len: F) -> Self {
        Self {
            rest,
            len,
            interrupted: None,
            end: None,
            reads: 0,
        }
    }
}

impl<F: FnMut() -> usize> Read for Source<'_, F> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.reads += 1;
        if let Some(every) = self.interrupted
            && self.reads.is_multiple_of(every)
        {
            return Err(ErrorKind::Interrupted.into());
        }
        if self.rest.is_empty()
            && let Some(error) = self.end.take()
        {
            return Err(error);
        }
        let len = (self.len)().min(buffer.len()).min(self.rest.len());
        let (piece, rest) = self.rest.split_at(len);
        buffer[..len].copy_from_slice(piece);
        self.rest = rest;
        Ok(len)
    }
}

fn at_once(file: &[u8], options: &DecodeOptions) -> Result<(OutputSize, Vec<u8>), DecodeError> {
    let image = read(file, LIMITS)?;
    Ok((image.output_size(options)?, image.to_pixels(options)?))
}

fn decode(reader: impl Read, options: &DecodeOptions) -> Result<DecodedPixels, ReadError> {
    decode_from(reader, LIMITS, options)
}

fn check(name: &str, reader: impl Read, options: &DecodeOptions, expected: &(OutputSize, Vec<u8>)) {
    let picture = decode(reader, options).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    let size = (picture.width, picture.height, picture.pixels.len());
    let OutputSize {
        width, height, len, ..
    } = expected.0;
    assert_eq!(size, (width, height, len), "{name}");
    assert!(picture.pixels == expected.1, "{name}");
}

fn decode_error(result: Result<DecodedPixels, ReadError>) -> DecodeError {
    match result {
        Err(ReadError::Decode(error)) => error,
        other => panic!("{:?}", other),
    }
}

#[test]
fn every_reader_gives_the_image_of_the_bytes() {
    let mut rng = Rng(0x2545_f491);
    for (name, file) in files().into_iter().chain(encoded()) {
        let format = read(&file, LIMITS).unwrap().native_format();
        let options = DecodeOptions::new(format);
        let expected = at_once(&file, &options).unwrap();
        assert_eq!(decode(&file[..], &options).unwrap().format, format);
        check(&name, &file[..], &options, &expected);
        check(&name, Source::new(&file, || 1), &options, &expected);
        check(&name, Source::new(&file, || 7), &options, &expected);
        let random = || {
            let bits = rng.next() % 16;
            1 + (rng.next() % (1 << bits)) as usize
        };
        let mut source = Source::new(&file, random);
        source.interrupted = Some(3);
        check(&name, source, &options, &expected);

        let (width, height) = (expected.0.width, expected.0.height);
        let crop = Crop::new(width / 3, height / 3, width.div_ceil(2), height.div_ceil(2));
        let row = 4 * crop.width as usize;
        let (options, _) = FORMATS[rng.next() as usize % FORMATS.len()];
        let options = options.with_crop(crop).with_stride(row + 5);
        let expected = at_once(&file, &options).unwrap();
        check(&name, &file[..], &options, &expected);
    }
}

#[test]
fn a_failing_reader_gives_its_own_error() {
    for (name, file) in encoded() {
        for len in [0, 1, 11, 25, file.len() / 2] {
            let mut source = Source::new(&file[..len], || 1000);
            source.end = Some(io::Error::new(ErrorKind::ConnectionReset, "the cable"));
            let error = decode(&mut source, &DecodeOptions::new(PixelFormat::Rgb8)).unwrap_err();
            let text = error.source().unwrap().to_string();
            assert_eq!(text, "the cable", "{name}, {len}");
            let ReadError::Io(error) = error else {
                panic!("{name}, {len}: {error:?}")
            };
            assert_eq!(error.kind(), ErrorKind::ConnectionReset);
            assert_eq!(error.to_string(), "the cable");
        }
    }
}

#[test]
fn a_reader_that_ends_early_is_a_truncated_file() {
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    for (name, file) in encoded() {
        for len in (0..file.len().min(60)).chain([file.len() / 2, file.len() - 9]) {
            let cut = &file[..len];
            let mut decoder = webp_turbo::IncrementalDecoder::new(LIMITS, &options);
            let expected = decoder.push(cut).and_then(|_| decoder.finish());
            let result = decode(Source::new(cut, || 13), &options);
            match expected {
                Err(error) => {
                    assert_eq!(decode_error(result), error, "{name}, {len}");
                }
                Ok(()) => assert!(result.unwrap().pixels == decoder.rows()),
            }
        }
        let error = decode_error(decode(&file[..file.len() / 2], &options));
        assert!(matches!(error, DecodeError::Truncated { .. }), "{name}");
    }
}

/// The reader is not asked for more once the picture is there.
#[test]
fn nothing_is_read_after_the_picture() {
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    for (name, file) in encoded() {
        let mut source = Source::new(&file, || 100);
        source.end = Some(ErrorKind::WouldBlock.into());
        assert!(decode(&mut source, &options).is_ok(), "{name}");
        assert!(source.end.is_some(), "{name}");
    }
}

#[test]
fn what_cannot_be_decoded_is_refused() {
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    let limits = DecodeLimits::new(1);
    for (name, file) in encoded().into_iter().chain(animations()) {
        let image = read(&file, LIMITS).unwrap();
        if (image.width(), image.height()) == (1, 1) {
            continue;
        }
        let error = decode_error(decode_from(&file[..], limits, &options));
        assert!(matches!(error, DecodeError::TooLarge { limits: l, .. } if l == limits));
        // Before the rest of the file is read.
        let mut source = Source::new(&file, || 64);
        let Err(ReadError::Decode(again)) = read_from(&mut source, limits) else {
            panic!("{name}")
        };
        assert_eq!(again, error);
        assert_eq!(source.reads, 1, "{name}");
    }
    let file = &b"GIF89a, which is not a WebP file"[..];
    let error = decode_error(decode(file, &options));
    assert_eq!(error, DecodeError::NotWebP);
    let error = read_from(file, LIMITS).unwrap_err();
    assert!(matches!(error, ReadError::Decode(DecodeError::NotWebP)));

    for (name, file) in animations() {
        let options = options.with_crop(Crop::new(0, 0, 1, 1));
        let mut source = Source::new(&file, || 64);
        let error = decode_error(decode(&mut source, &options));
        assert_eq!(error, Unsupported::CropOfAnimation.into(), "{name}");
        assert_eq!(source.reads, 1, "{name}");
    }
}

fn animations() -> Vec<(String, Vec<u8>)> {
    let folder = std::fs::read_dir("tests/images/animated").unwrap();
    let paths = folder.map(|entry| entry.unwrap().path());
    let mut files: Vec<_> = paths
        .filter(|path| path.extension().is_some_and(|e| e == "webp"))
        .map(|path| (path.display().to_string(), std::fs::read(path).unwrap()))
        .collect();
    files.sort();
    assert!(files.len() > 2);
    files
}

type Frames = (LoopCount, Vec<(FrameInfo, Vec<u8>)>);

fn frames(image: &Image<'_>) -> Frames {
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    let mut animation = image.animation(&options).unwrap();
    let mut canvas = vec![0; animation.output_size().len];
    let mut frames = Vec::new();
    while let Some(frame) = animation.next_frame(&mut canvas).unwrap() {
        frames.push((frame, canvas.clone()));
    }
    (animation.loop_count(), frames)
}

/// Calls `f` with the file in readers that give it in all kinds of ways.
fn with_readers(file: &[u8], rng: &mut Rng, mut f: impl FnMut(&mut dyn Read)) {
    f(&mut { file });
    f(&mut Source::new(file, || 1));
    f(&mut Source::new(file, || 7));
    let random = || {
        let bits = rng.next() % 16;
        1 + (rng.next() % (1 << bits)) as usize
    };
    let mut source = Source::new(file, random);
    source.interrupted = Some(3);
    f(&mut source);
}

#[test]
fn an_animation_is_read_whole() {
    let mut rng = Rng(0x2545_f491);
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    for (name, mut file) in animations() {
        let end = file.len();
        let first = at_once(&file, &options).unwrap();
        let expected = frames(&read(&file, LIMITS).unwrap());
        // What follows the file is not a part of it.
        file.extend_from_slice(&[7; 40_000]);
        with_readers(&file, &mut rng, |reader| {
            check(&name, &mut *reader, &options, &first);
            let mut rest = Vec::new();
            reader.read_to_end(&mut rest).unwrap();
            assert!(rest.len() >= 40_000 - 16 * 1024, "{name}");
        });
        with_readers(&file, &mut rng, |reader| {
            let image = read_from(reader, LIMITS).unwrap();
            assert!(frames(&image.image()) == expected, "{name}");
            assert!(image.clone().into_bytes() == file[..end], "{name}");
        });
    }
}

/// A still picture can be read whole too, with all that is in the file.
#[test]
fn a_still_picture_can_be_kept() {
    let mut rng = Rng(0x2545_f491);
    for (name, file) in encoded() {
        let expected = read(&file, LIMITS).unwrap().to_rgba8(Default::default());
        with_readers(&file, &mut rng, |reader| {
            let image = read_from(reader, LIMITS).unwrap();
            let pixels = image.image().to_rgba8(Default::default());
            assert!(pixels == expected, "{name}");
            assert!(image.into_bytes() == file, "{name}");
        });
    }
}

#[test]
fn an_animation_that_stops_is_an_error() {
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    for (name, file) in animations() {
        let lens = (0..60).chain([file.len() / 2, file.len() - 1]);
        for len in lens.filter(|&len| len < file.len()) {
            let cut = &file[..len];
            let truncated = DecodeError::Truncated { within: None };
            let error = decode_error(decode(Source::new(cut, || 13), &options));
            assert_eq!(error, truncated, "{name}, {len}");
            let error = read_from(Source::new(cut, || 13), LIMITS).unwrap_err();
            assert!(matches!(error, ReadError::Decode(error) if error == truncated));

            let failing = || {
                let mut source = Source::new(cut, || 1000);
                source.end = Some(io::Error::new(ErrorKind::TimedOut, "too slow"));
                source
            };
            let errors = [
                decode(failing(), &options).unwrap_err(),
                read_from(failing(), LIMITS).unwrap_err(),
            ];
            for error in errors {
                let ReadError::Io(error) = error else {
                    panic!("{name}, {len}: {error:?}")
                };
                assert_eq!(error.kind(), ErrorKind::TimedOut);
                assert_eq!(error.to_string(), "too slow");
            }
        }
    }
}

/// It says that it read more than it was given room for.
struct Liar;

impl Read for Liar {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        Ok(buffer.len() + 1)
    }
}

#[test]
fn a_wrong_length_is_an_error() {
    let result = decode(Liar, &DecodeOptions::new(PixelFormat::Rgb8));
    assert!(matches!(result, Err(ReadError::Io(error)) if error.kind() == ErrorKind::InvalidData));
}
