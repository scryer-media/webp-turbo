//! The memory limit of the decoder: it holds, it only refuses, and it lets an
//! image through that takes about as much.

use std::io::{BufRead, BufReader, Cursor, Seek};

use libwebp_oracle::alloc::{Counting, peak};
use webp_turbo::mux::{AnimEncoder, AnimEncoderOptions};
use webp_turbo::{
    ColorType, Compression, CropRect, DecodeError, DecodeLimits, DecodeOptions, DecodingError,
    EncoderConfig, IncrementalDecoder, OutputFormat, PixelFormat, WebPDecoder, WebPEncoder, read,
};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Every frame of a file, or its image, and the most memory that took.
fn decode<R: BufRead + Seek>(
    reader: R,
    limit: Option<usize>,
) -> (Result<Vec<Vec<u8>>, DecodingError>, usize) {
    let mut decoder = WebPDecoder::new(reader).unwrap();
    if let Some(limit) = limit {
        decoder.set_memory_limit(limit);
    }
    let count = decoder.num_frames().max(1) as usize;
    let mut frames = vec![vec![1; decoder.output_buffer_size().unwrap()]; count];
    let (result, memory) = peak(|| {
        for frame in &mut frames {
            if decoder.is_animated() {
                decoder.read_frame(frame)?;
            } else {
                decoder.read_image(frame)?;
            }
        }
        // The first frame again, while the canvas may be in use.
        if decoder.is_animated() {
            decoder.reset_animation();
            decoder.read_frame(&mut frames[0])?;
            decoder.read_image(&mut frames[0])?;
        }
        Ok(())
    });
    (result.map(|()| frames), memory)
}

fn is_refused(result: &Result<Vec<Vec<u8>>, DecodingError>) -> bool {
    matches!(result, Err(DecodingError::MemoryLimitExceeded))
}

/// Checks the limit on a file. Gives the memory it took, and the smallest limit
/// that lets it through, up to 1%.
fn check(name: &str, file: &[u8]) -> (usize, usize) {
    let (expected, memory) = decode(Cursor::new(file), None);
    let expected = expected.unwrap();
    assert!(memory > 0, "{name}: nothing was counted");

    // Less than what is taken is not enough.
    let (result, _) = decode(Cursor::new(file), Some(memory - 1));
    assert!(is_refused(&result), "{name}: takes {memory} bytes");

    // Also if the data has to be copied out of the reader.
    let reader = || BufReader::with_capacity(16, Cursor::new(file));
    let (result, copied) = decode(reader(), None);
    assert!(result.unwrap() == expected, "{name}");
    // A tiny chunk may be in the buffer after all when there is a limit.
    let (result, limited) = decode(reader(), Some(copied - 1));
    assert!(limited < copied, "{name}: takes {limited} bytes, copied");
    assert!(is_refused(&result) || result.unwrap() == expected, "{name}");

    let (mut low, mut high) = (memory - 1, 1 << 40);
    while high as f64 / low as f64 > 1.01 {
        let limit = (low as f64 * high as f64).sqrt() as usize;
        let (result, memory) = decode(Cursor::new(file), Some(limit));
        assert!(memory <= limit, "{name}: {memory} bytes, limit {limit}");
        if is_refused(&result) {
            low = limit;
        } else {
            assert!(result.unwrap() == expected, "{name}: with a limit");
            high = limit;
        }
    }
    println!(
        "{name}: {} KiB taken, {} KiB needed, {:.2}x",
        memory / 1024,
        high / 1024,
        high as f64 / memory as f64
    );
    (memory, high)
}

fn images(directory: &str) -> Vec<(String, Vec<u8>)> {
    let mut files: Vec<_> = std::fs::read_dir(format!("tests/images/{directory}"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    files.sort();
    files
        .into_iter()
        .map(|path| (path.display().to_string(), std::fs::read(&path).unwrap()))
        .collect()
}

/// A gradient with some texture, as RGBA.
fn pixels(width: u32, height: u32, step: u32, opaque: bool) -> Vec<u8> {
    let position = (0..height).flat_map(|y| (0..width).map(move |x| (x + step * 8, y)));
    position
        .flat_map(|(x, y)| {
            let texture = (x.wrapping_mul(y) >> 3) as u8 & 15;
            let alpha = if opaque { 255 } else { (x / 4 + y) as u8 };
            [(x / 5) as u8, (y / 3) as u8 ^ texture, texture * 9, alpha]
        })
        .collect()
}

fn encoded(width: u32, height: u32, lossless: bool, opaque: bool) -> Vec<u8> {
    let config = EncoderConfig {
        lossless,
        method: 0,
        ..EncoderConfig::default()
    };
    let mut file = Vec::new();
    let mut encoder = WebPEncoder::new(&mut file);
    encoder.set_config(config);
    let data = pixels(width, height, 0, opaque);
    encoder
        .encode(&data, width, height, ColorType::Rgba8)
        .unwrap();
    file
}

fn animated(width: u32, height: u32, lossless: bool, opaque: bool) -> Vec<u8> {
    let config = EncoderConfig {
        lossless,
        method: 0,
        ..EncoderConfig::default()
    };
    let mut encoder = AnimEncoder::new(width, height, AnimEncoderOptions::default()).unwrap();
    for step in 0..3 {
        let data = pixels(width, height, step, opaque);
        encoder
            .add(&data, ColorType::Rgba8, step * 40, Some(&config))
            .unwrap();
    }
    encoder.end(120).unwrap();
    encoder.assemble().unwrap()
}

/// Checks that a limit a little over what each file takes is enough.
fn check_all(files: Vec<(String, Vec<u8>)>, ratio: f64) {
    for (name, file) in files {
        let (memory, needed) = check(&name, &file);
        assert!(
            needed as f64 <= ratio * memory as f64,
            "{name}: needs a limit of {needed} bytes for {memory}"
        );
    }
}

/// What the colors of a lossy image take is estimated from its width.
#[test]
fn lossy_images_need_a_limit_close_to_what_they_take() {
    let mut files = images("gallery1");
    for (width, height) in [(1600, 1200), (4000, 40)] {
        let name = format!("lossy {width}x{height}");
        files.push((name, encoded(width, height, false, true)));
    }
    files.push(("lossy animation".into(), animated(640, 480, false, true)));
    check_all(files, 1.25);
}

/// Neither another layout nor a part of an image takes more memory, and the limit
/// holds for them as well.
#[test]
fn a_layout_or_a_part_takes_no_more_memory() {
    let mut files = images("gallery1");
    files.truncate(2);
    files.extend(images("gallery2").into_iter().take(4));
    files.extend(images("regression"));
    for (name, file) in files {
        let decode = |format, crop, limit| {
            let mut decoder = WebPDecoder::new(Cursor::new(&file)).unwrap();
            decoder.set_output_format(format).unwrap();
            decoder.set_crop(crop).unwrap();
            decoder.set_memory_limit(limit);
            let mut image = vec![1; decoder.output_buffer_size().unwrap()];
            let (result, memory) = peak(|| decoder.read_image(&mut image));
            (result.map(|()| image), memory)
        };
        let (width, height) = WebPDecoder::new(Cursor::new(&file)).unwrap().dimensions();
        let (_, default) = decode(None, None, usize::MAX);
        for crop in [
            None,
            Some(CropRect::new(0, 0, width, height.div_ceil(2))),
            Some(CropRect::new(0, height / 2, width.div_ceil(3), 1)),
        ] {
            for format in [
                OutputFormat::Bgr,
                OutputFormat::Bgra,
                OutputFormat::RgbaPremultiplied,
            ] {
                let what = format!("{name}, {format:?}, {crop:?}");
                let (expected, memory) = decode(Some(format), crop, usize::MAX);
                let expected = expected.unwrap();
                // Only a palette is used in the pixels themselves, or a buffer
                // of four bytes for each, if it has all of them.
                let is_in_place = !WebPDecoder::new(Cursor::new(&file)).unwrap().is_lossy();
                let window = 2 * 4 * (width as usize * 17 + (1 << 15));
                let allowed = default + if is_in_place { window } else { 0 };
                assert!(memory <= allowed, "{what}: {memory} bytes, not {default}");
                let (result, _) = decode(Some(format), crop, memory - 1);
                assert!(matches!(result, Err(DecodingError::MemoryLimitExceeded)));
                let (result, _) = decode(Some(format), crop, memory + memory / 4);
                assert!(result.unwrap() == expected, "{what}");
            }
        }
    }
}

/// What lossless data takes is counted.
#[test]
fn lossless_images_and_alpha_need_a_limit_close_to_what_they_take() {
    let mut files = images("gallery2");
    files.extend(images("animated"));
    files.extend(images("regression"));
    files.push(("lossless 1600x1200".into(), encoded(1600, 1200, true, true)));
    files.push(("alpha 1600x1200".into(), encoded(1600, 1200, false, false)));
    files.push(("lossless animation".into(), animated(320, 240, true, false)));
    files.push(("alpha animation".into(), animated(320, 240, false, false)));
    check_all(files, 1.25);
}

/// Writes bits, least significant first.
#[derive(Default)]
struct BitWriter(Vec<bool>);

impl BitWriter {
    fn put(&mut self, value: u32, n_bits: u32) -> &mut Self {
        let bit = |i| value.checked_shr(i).unwrap_or(0) & 1 != 0;
        self.0.extend((0..n_bits).map(bit));
        self
    }

    /// A Huffman code with one or two symbols.
    fn put_code(&mut self, symbols: &[u32]) -> &mut Self {
        self.put(1, 1).put(symbols.len() as u32 - 1, 1).put(1, 1);
        for &symbol in symbols {
            self.put(symbol, 8);
        }
        self
    }

    fn lossless_file(&self) -> Vec<u8> {
        let byte = |bits: &[bool]| (0..bits.len()).map(|i| u8::from(bits[i]) << i).sum();
        let mut data: Vec<u8> = self.0.chunks(8).map(byte).collect();
        data.resize(data.len().next_multiple_of(2), 0);
        let len = data.len() as u32;
        let riff_len = (len + 12).to_le_bytes();
        let parts = [
            &b"RIFF"[..],
            &riff_len,
            b"WEBPVP8L",
            &len.to_le_bytes(),
            &data,
        ];
        parts.concat()
    }
}

/// An image that names groups of Huffman codes with numbers of 1280 at most, and
/// uses 512 of them, or one.
fn many_groups(all: bool) -> Vec<u8> {
    let (width, height) = (128, 64);
    let mut w = BitWriter::default();
    // No transforms and no color cache. The groups are for 4x4 pixels.
    w.put(0x2f, 8)
        .put(width - 1, 14)
        .put(height - 1, 14)
        .put(0, 4)
        .put(0, 2)
        .put(1, 1)
        .put(0, 3);
    // The image of group numbers: green is the low byte, and red the high one.
    w.put(0, 1);
    if all {
        // Lengths of 8 for the first 256 symbols. That is the only length, so
        // none takes any bits.
        w.put(0, 1).put(12 - 4, 4).put(0, 11 * 3).put(1, 3);
        w.put(1, 1).put(3, 3).put(254, 8);
        w.put_code(&[0, 4]);
    } else {
        w.put_code(&[255]).put_code(&[4]);
    }
    w.put_code(&[0]).put_code(&[0]).put_code(&[0]);
    if all {
        for i in 0..512 {
            w.put(i, 9);
        }
    }
    for group in 0..1280 {
        w.put_code(&[group & 0xff, group >> 8 | 0x80])
            .put_code(&[11])
            .put_code(&[12])
            .put_code(&[255])
            .put_code(&[0]);
    }
    for i in 0..width * height {
        w.put(i / 7, 1);
    }
    w.lossless_file()
}

/// The groups that are used get other places than their numbers then.
#[test]
fn many_groups_of_codes_need_a_limit_close_to_what_they_take() {
    let files = [true, false].map(|all| (format!("groups, all: {all}"), many_groups(all)));
    for (name, file) in &files {
        let expected = libwebp_oracle::decode_rgba(file).unwrap();
        let actual = decode(Cursor::new(file), None).0.unwrap();
        let expected = expected.data.chunks(4).map(|pixel| &pixel[..3]);
        assert!(actual[0].chunks(3).eq(expected), "{name}");
    }
    for (name, memory) in files.iter().zip([512, 1]).map(|((name, file), groups)| {
        let memory = decode(Cursor::new(file), None).1;
        (name, memory.saturating_sub(groups * 6000))
    }) {
        // Five tables of 256 entries for each group in use, and little else.
        assert!(memory < 100 << 10, "{name}: {memory} bytes too many");
    }
    check_all(files.into(), 1.25);
}

/// No memory is taken for groups that the file is too short to have.
#[test]
fn groups_that_cannot_be_there_take_no_memory() {
    const KEPT: usize = 2000;
    let mut file = many_groups(true);
    assert!(file.len() > 20 + KEPT);
    file.truncate(20 + KEPT);
    file[4..8].copy_from_slice(&(KEPT as u32 + 12).to_le_bytes());
    file[16..20].copy_from_slice(&(KEPT as u32).to_le_bytes());
    assert!(libwebp_oracle::decode_rgba(&file).is_none());
    let (result, memory) = decode(Cursor::new(&file), None);
    assert!(matches!(result, Err(DecodingError::BitStreamError)));
    assert!(memory < 64 << 10, "{memory} bytes");
}

/// An image that was refused, from its headers or while it was read, can be read
/// with the same decoder.
#[test]
fn an_image_can_be_read_after_the_limit_is_raised() {
    for lossless in [true, false] {
        let file = encoded(300, 200, lossless, false);
        let (expected, memory) = decode(Cursor::new(&file), None);
        let mut decoder = WebPDecoder::new(Cursor::new(&file)).unwrap();
        let mut image = vec![1; decoder.output_buffer_size().unwrap()];
        for limit in [0, 1000, memory / 4, memory / 2, memory - 1] {
            decoder.set_memory_limit(limit);
            let result = decoder.read_image(&mut image);
            assert!(matches!(result, Err(DecodingError::MemoryLimitExceeded)));
            assert!(!lossless || image.iter().all(|&v| v == 1));
        }
        decoder.set_memory_limit(usize::MAX);
        decoder.read_image(&mut image).unwrap();
        assert!(image == expected.unwrap()[0]);
    }
}

/// A refusal leaves the canvas and the animation as they were.
#[test]
fn an_animation_goes_on_after_the_limit_is_raised() {
    let files = [
        std::fs::read("tests/images/animated/random_lossy.webp").unwrap(),
        std::fs::read("tests/images/animated/random_lossless.webp").unwrap(),
        std::fs::read("tests/images/animated/dispose_background.webp").unwrap(),
        animated(320, 240, true, false),
        animated(320, 240, true, true),
        animated(320, 240, false, true),
    ];
    for (n, file) in files.iter().enumerate() {
        let mut unlimited = WebPDecoder::new(Cursor::new(file)).unwrap();
        let mut decoder = WebPDecoder::new(Cursor::new(file)).unwrap();
        let mut frame = vec![0; decoder.output_buffer_size().unwrap()];
        let mut expected = frame.clone();
        for i in 0..decoder.num_frames() {
            let before = frame.clone();
            let (result, memory) = peak(|| unlimited.read_frame(&mut expected));
            result.unwrap();
            // Less than what is allocated for the frame is not enough.
            for limit in [0, memory / 2, memory - 1] {
                decoder.set_memory_limit(limit);
                let result = decoder.read_frame(&mut frame);
                assert!(
                    matches!(result, Err(DecodingError::MemoryLimitExceeded)),
                    "file {n}, frame {i}, {limit} of {memory} bytes"
                );
                assert!(frame == before, "file {n}, frame {i}");
            }
            decoder.set_memory_limit(usize::MAX);
            decoder.read_frame(&mut frame).unwrap();
            assert!(frame == expected, "file {n}, frame {i}");
        }
    }
}

#[test]
fn a_file_that_arrives_in_pieces_takes_little_more_memory() {
    let mut files = images("gallery1");
    files.extend(images("gallery2"));
    files.extend(images("regression"));
    for (name, file) in files {
        let image = read(&file, DecodeLimits::default()).unwrap();
        let options = DecodeOptions::new(image.native_format());
        let (expected, at_once) = peak(|| image.to_pixels(&options).unwrap());
        let decode = |size, limit| {
            peak(|| {
                let limits = DecodeLimits::default().with_max_memory(limit as u64);
                let mut decoder = IncrementalDecoder::new(limits, &options);
                for piece in file.chunks(size) {
                    let _ = decoder.push(piece)?;
                }
                decoder.finish()?;
                Ok(decoder.into_pixels())
            })
        };
        for size in [100, 4096, usize::MAX] {
            let name = format!("{name}, {size} bytes at a time");
            let (result, memory): (Result<_, DecodeError>, _) = decode(size, usize::MAX);
            assert!(result.unwrap() == expected, "{name}");
            // The pixels of a lossless image are not decoded in the output, the
            // state between two pieces is not on the stack, and what is kept of
            // the file is moved as it grows.
            let is_lossless = image.compression() == Compression::Lossless;
            let window = 2 * 4 * (image.width() as usize * 17 + (1 << 15));
            let allowed = at_once + 3 * file.len() + if is_lossless { window } else { 1 << 13 };
            assert!(memory <= allowed, "{name}: {memory}, not {at_once}");

            let (result, _) = decode(size, memory - 1);
            assert!(
                matches!(result, Err(DecodeError::TooMuchMemory { .. })),
                "{name}: takes {memory} bytes"
            );
            for part in [2, 3, 5, 10] {
                let limit = memory - memory / part;
                let (result, taken) = decode(size, limit);
                assert!(result.is_err(), "{name}");
                assert!(taken <= limit + (1 << 12), "{name}: {taken} of {limit}");
            }
            let (result, _) = decode(size, memory + memory / 4 + (1 << 12));
            assert!(result.unwrap() == expected, "{name}");
        }
    }
}

#[test]
fn an_estimate_is_more_than_what_decoding_takes() {
    let mut files = Vec::new();
    for directory in ["gallery1", "gallery2", "regression", "animated"] {
        files.extend(images(directory));
    }
    for (width, height) in [(1, 1), (17, 5), (300, 200), (2000, 30), (30, 2000)] {
        for (lossless, opaque) in [(false, false), (false, true), (true, false), (true, true)] {
            let name = format!("{width}x{height}, {lossless}, {opaque}");
            files.push((name, encoded(width, height, lossless, opaque)));
        }
    }
    for (name, file) in files {
        let image = read(&file, DecodeLimits::default()).unwrap();
        for format in [PixelFormat::Rgb8, PixelFormat::Rgba8] {
            let options = DecodeOptions::new(format);
            let estimate = image.memory_estimate(&options).unwrap();
            let mut pixels = vec![0; image.output_size(&options).unwrap().len];
            let (result, memory) = peak(|| {
                if image.is_animated() {
                    let mut animation = image.animation(&options)?;
                    while animation.next_frame(&mut pixels)?.is_some() {}
                    return Ok(());
                }
                image.write_pixels(&mut pixels, &options)
            });
            result.unwrap();
            assert!(
                memory as u64 <= estimate,
                "{name}, {format:?}: {memory}, not {estimate}"
            );
            // An estimate far too high is of no use either.
            let len = pixels.len() as u64;
            assert!(estimate <= 5 * len + (1 << 18), "{name}: {estimate}");
        }
    }
}
