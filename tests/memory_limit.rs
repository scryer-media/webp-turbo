//! The memory limit of the decoder: it holds, it only refuses, and it lets an
//! image through that takes about as much.

// libwebp, which these compare with, is not built for WebAssembly.
#![cfg(not(target_family = "wasm"))]

use libwebp_oracle::alloc::{Counting, peak, peak_moving};
use webp_turbo::mux::{Mux, MuxFrame};
use webp_turbo::{
    AlphaOutput, AnimationEncoder, AnimationOptions, Coding, Compression, Crop, DecodeError,
    DecodeLimits, DecodeOptions, DecodeOutput, EncodeOptions, IncrementalDecoder, Lossless,
    LosslessError, Lossy, Malformed, PixelFormat, Pixels, Progress, ReadError, decode_from,
    decode_pixel_rows_from, encode_rgba8, read, read_from, write_pixels_from,
};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn limits(memory: usize) -> DecodeLimits {
    DecodeLimits::default().with_max_memory(memory as u64)
}

/// Every frame of a file, or its image, and the most memory that took.
fn decode(file: &[u8], limit: usize) -> (Result<Vec<Vec<u8>>, DecodeError>, usize) {
    let image = match read(file, limits(limit)) {
        Ok(image) => image,
        Err(error) => return (Err(error), 0),
    };
    let options = DecodeOptions::new(image.native_format());
    let len = image.output_size(&options).unwrap().len;
    if !image.is_animated() {
        let mut pixels = vec![1; len];
        let (result, memory) = peak(|| image.write_pixels(&mut pixels, &options));
        return (result.map(|()| vec![pixels]), memory);
    }
    let count = image.animation(&options).unwrap().num_frames();
    let mut frames = vec![vec![1; len]; count as usize];
    let (result, memory) = peak(|| {
        let mut animation = image.animation(&options)?;
        for frame in &mut frames {
            animation.next_frame(frame)?;
        }
        // The first frame again, while the canvas may be in use.
        animation.rewind();
        animation.next_frame(&mut frames[0])?;
        drop(animation);
        image.write_pixels(&mut frames[0], &options)
    });
    (result.map(|()| frames), memory)
}

fn is_refused<T>(result: &Result<T, DecodeError>) -> bool {
    matches!(result, Err(DecodeError::TooMuchMemory { .. }))
}

/// Checks the limit on a file. Gives the memory it took, and the smallest limit
/// that lets it through, up to 1%.
fn check(name: &str, file: &[u8]) -> (usize, usize) {
    let (expected, memory) = decode(file, usize::MAX);
    let expected = expected.unwrap();
    assert!(memory > 0, "{name}: nothing was counted");

    // Less than what is taken is not enough.
    let (result, _) = decode(file, memory - 1);
    assert!(is_refused(&result), "{name}: takes {memory} bytes");

    let (mut low, mut high) = (memory - 1, 1 << 40);
    while high as f64 / low as f64 > 1.01 {
        let limit = (low as f64 * high as f64).sqrt() as usize;
        let (result, memory) = decode(file, limit);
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

fn coding(lossless: bool) -> Coding {
    if lossless {
        Lossless::new().with_method(0).into()
    } else {
        Lossy::new(75.0).with_method(0).into()
    }
}

fn encoded(width: u32, height: u32, lossless: bool, opaque: bool) -> Vec<u8> {
    let options = EncodeOptions::new(coding(lossless));
    encode_rgba8(pixels(width, height, 0, opaque), width, height, &options).unwrap()
}

fn animated(width: u32, height: u32, lossless: bool, opaque: bool) -> Vec<u8> {
    let mut encoder = AnimationEncoder::new(width, height, &AnimationOptions::new()).unwrap();
    for step in 0..3 {
        let data = pixels(width, height, step, opaque);
        let frame = Pixels::new(data, width, height, PixelFormat::Rgba8);
        encoder
            .add_frame(frame, u64::from(step) * 40, coding(lossless))
            .unwrap();
    }
    encoder.finish(Some(120)).unwrap()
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
        let decode = |options: &DecodeOptions, limit| {
            let image = match read(&file, limits(limit)) {
                Ok(image) => image,
                Err(error) => return (Err(error), 0),
            };
            let mut pixels = vec![1; image.output_size(options).unwrap().len];
            let (result, memory) = peak(|| image.write_pixels(&mut pixels, options));
            (result.map(|()| pixels), memory)
        };
        let image = read(&file, DecodeLimits::default()).unwrap();
        let (width, height) = (image.width(), image.height());
        let (_, default) = decode(&DecodeOptions::new(image.native_format()), usize::MAX);
        for crop in [
            None,
            Some(Crop::new(0, 0, width, height.div_ceil(2))),
            Some(Crop::new(0, height / 2, width.div_ceil(3), 1)),
        ] {
            for (format, alpha) in [
                (PixelFormat::Bgr8, AlphaOutput::Straight),
                (PixelFormat::Bgra8, AlphaOutput::Straight),
                (PixelFormat::Rgba8, AlphaOutput::Premultiplied),
            ] {
                let what = format!("{name}, {format:?}, {alpha:?}, {crop:?}");
                let mut options = DecodeOptions::new(format).with_alpha(alpha);
                if let Some(crop) = crop {
                    options = options.with_crop(crop);
                }
                let (expected, memory) = decode(&options, usize::MAX);
                let expected = expected.unwrap();
                // Only a palette is used in the pixels themselves, or a buffer
                // of four bytes for each, if it has all of them.
                let is_in_place = image.compression() == Compression::Lossless;
                let window = 2 * 4 * (width as usize * 17 + (1 << 15));
                let allowed = default + if is_in_place { window } else { 0 };
                assert!(memory <= allowed, "{what}: {memory} bytes, not {default}");
                let (result, _) = decode(&options, memory - 1);
                assert!(is_refused(&result), "{what}");
                let (result, _) = decode(&options, memory + memory / 4);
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
        let actual = decode(file, usize::MAX).0.unwrap();
        let expected = expected.data.chunks(4).map(|pixel| &pixel[..3]);
        assert!(actual[0].chunks(3).eq(expected), "{name}");
    }
    for (name, memory) in files.iter().zip([512, 1]).map(|((name, file), groups)| {
        let memory = decode(file, usize::MAX).1;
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
    let (result, memory) = decode(&file, usize::MAX);
    assert!(matches!(
        result,
        Err(DecodeError::Truncated { .. }
            | DecodeError::Malformed(Malformed::Lossless(LosslessError::Data)))
    ));
    assert!(memory < 64 << 10, "{memory} bytes");
}

/// Whether an image is refused from its headers or while it is decoded, a lossless
/// one is not written in part.
#[test]
fn a_refused_image_can_be_read_with_a_higher_limit() {
    for lossless in [true, false] {
        let file = encoded(300, 200, lossless, false);
        let (expected, memory) = decode(&file, usize::MAX);
        let expected = expected.unwrap();
        let mut pixels = vec![1; expected[0].len()];
        for limit in [0, 1000, memory / 4, memory / 2, memory - 1] {
            let result = read(&file, limits(limit)).and_then(|image| {
                let options = DecodeOptions::new(image.native_format());
                image.write_pixels(&mut pixels, &options)
            });
            assert!(is_refused(&result));
            assert!(!lossless || pixels.iter().all(|&v| v == 1));
        }
        assert!(decode(&file, usize::MAX).0.unwrap() == expected);
    }
}

/// What is read at a time counts like the rest.
#[test]
fn a_limit_covers_what_reading_takes() {
    let files = [
        encoded(300, 200, false, true),
        encoded(300, 200, false, false),
        encoded(300, 200, true, false),
    ];
    for file in files {
        let options = DecodeOptions::new(read(&file, limits(usize::MAX)).unwrap().native_format());
        let decode = |limit| peak(|| decode_from(&file[..], limits(limit), &options));
        let (picture, most) = decode(usize::MAX);
        let picture = picture.unwrap();
        assert!(most > picture.pixels.len() + 16 * 1024);
        assert!(
            most < picture.pixels.len() + 3 * file.len() + 600_000,
            "{most}"
        );
        let mut accepted = 0;
        for step in 0..=40 {
            let limit = 2 * most * step / 40;
            let (result, memory) = decode(limit);
            assert!(memory <= limit, "{memory} bytes, limit {limit}");
            match result {
                Ok(again) => {
                    assert!(again == picture);
                    accepted += 1;
                }
                Err(ReadError::Decode(DecodeError::TooMuchMemory { estimate, limits })) => {
                    assert!(estimate > limit as u64);
                    assert_eq!(limits.max_memory(), limit as u64);
                    assert_eq!(accepted, 0, "a lower limit was enough");
                }
                Err(error) => panic!("{error:?}"),
            }
        }
        assert!(accepted > 10, "{accepted}");
    }
}

/// So do the bytes of an animation, which are all kept.
#[test]
fn a_limit_covers_the_bytes_of_an_animation() {
    let mut encoder = AnimationEncoder::new(200, 120, &AnimationOptions::new()).unwrap();
    for n in 0..4 {
        let pixels: Vec<u8> = (0..200 * 120 * 4u32)
            .map(|i| {
                let i = (i + (n << 20)).wrapping_mul(0x9e37_79b1);
                ((i ^ (i >> 15)).wrapping_mul(0x85eb_ca77) >> 24) as u8
            })
            .collect();
        let pixels = Pixels::new(&pixels, 200, 120, PixelFormat::Rgba8);
        encoder
            .add_frame(pixels, u64::from(n) * 100, Lossless::new())
            .unwrap();
    }
    let file = encoder.finish(None).unwrap();
    assert!(file.len() > 200_000);
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    let first = read(&file, limits(usize::MAX)).unwrap();
    let first = first.to_pixels(&options).unwrap();
    let mut canvas = vec![0; first.len()];

    let mut decode = |all: bool, limit| {
        peak(|| -> Result<(), ReadError> {
            if all {
                let image = read_from(&file[..], limits(limit))?;
                let mut animation = image.image().animation(&options)?;
                while animation.next_frame(&mut canvas)?.is_some() {}
                Ok(())
            } else {
                let picture = decode_from(&file[..], limits(limit), &options)?;
                assert!(picture.pixels == first);
                Ok(())
            }
        })
    };
    for all in [false, true] {
        let (result, most) = decode(all, usize::MAX);
        result.unwrap();
        assert!(most > file.len());
        // Refused before it is read.
        let (result, memory) = decode(all, file.len() - 1);
        assert!(memory <= 16 * 1024, "{memory}");
        let Err(ReadError::Decode(DecodeError::TooMuchMemory { estimate, .. })) = result else {
            panic!("{result:?}")
        };
        assert_eq!(estimate, file.len() as u64);

        // The least that is enough.
        let (mut below, mut enough) = (0, 4 * most);
        while enough - below > 1 {
            let limit = below + (enough - below) / 2;
            let (result, memory) = decode(all, limit);
            assert!(memory <= limit, "{memory} bytes, limit {limit}");
            match result {
                Ok(()) => enough = limit,
                Err(ReadError::Decode(DecodeError::TooMuchMemory { estimate, .. })) => {
                    assert!(estimate > limit as u64);
                    below = limit;
                }
                Err(error) => panic!("{error:?}"),
            }
        }
        assert!(enough >= most, "{enough} is enough, {most} are used");
        assert!(
            enough < most + file.len(),
            "{enough} are needed, {most} are used"
        );
        assert!(decode(all, enough + 1000).0.is_ok());
    }
}

/// An animation whose second frame takes more than the first.
fn growing() -> Vec<u8> {
    let mut mux = Mux::new();
    mux.push_frame(MuxFrame::new(encoded(8, 8, true, false), 40))
        .unwrap();
    mux.push_frame(MuxFrame::new(encoded(200, 150, true, false), 40))
        .unwrap();
    mux.to_bytes().unwrap()
}

/// A refusal leaves the canvas and the animation as they were, so that the same
/// frame is next.
#[test]
fn a_refused_frame_leaves_the_canvas_and_the_animation() {
    let files = [
        std::fs::read("tests/images/animated/random_lossy.webp").unwrap(),
        std::fs::read("tests/images/animated/random_lossless.webp").unwrap(),
        std::fs::read("tests/images/animated/dispose_background.webp").unwrap(),
        animated(320, 240, true, false),
        animated(320, 240, true, true),
        animated(320, 240, false, true),
        growing(),
    ];
    let mut refused_later = 0;
    for (n, file) in files.iter().enumerate() {
        let image = read(file, DecodeLimits::default()).unwrap();
        let options = DecodeOptions::new(image.native_format());
        let mut animation = image.animation(&options).unwrap();
        let mut frame = vec![0; animation.output_size().len];
        let mut frames = Vec::new();
        // What each of them takes is known from the one without a limit.
        let mut memories = Vec::new();
        for _ in 0..animation.num_frames() {
            let (result, memory) = peak(|| animation.next_frame(&mut frame));
            result.unwrap();
            frames.push(frame.clone());
            memories.push(memory);
        }
        // The canvas that is kept comes on top of what a frame takes.
        let most = *memories.iter().max().unwrap();
        let total = most + 4 * image.width() as usize * image.height() as usize;
        let tried = (0..32).map(|step| total * step / 32);
        for limit in tried.chain(memories.iter().map(|memory| memory - 1)) {
            let image = match read(file, limits(limit)) {
                Ok(image) => image,
                Err(error) => {
                    assert!(is_refused(&Err::<(), _>(error)), "file {n}, limit {limit}");
                    // What lossy data takes is estimated.
                    assert!(limit < memories[0] * 5 / 4, "file {n}, limit {limit}");
                    continue;
                }
            };
            let mut animation = image.animation(&options).unwrap();
            let mut last = vec![0; frame.len()];
            let mut canvas = last.clone();
            let mut num_read = 0;
            let refusal = loop {
                match animation.next_frame(&mut canvas) {
                    Ok(Some(info)) => {
                        assert_eq!(info.index as usize, num_read);
                        assert!(canvas == frames[num_read], "file {n}, frame {num_read}");
                        last.clone_from(&canvas);
                        num_read += 1;
                    }
                    result => break result,
                }
            };
            if limit >= most && refusal == Ok(None) {
                assert_eq!(num_read, frames.len());
                continue;
            }
            let what = format!("file {n}, frame {num_read}, limit {limit}");
            assert!(is_refused(&refusal), "{what}: {refusal:?}");
            assert!(canvas == last, "{what}");
            assert_eq!(animation.next_frame(&mut canvas), refusal, "{what}");
            assert!(canvas == last, "{what}");
            refused_later += u32::from(num_read > 0);
        }
    }
    assert!(refused_later > 0);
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
                let mut decoder = IncrementalDecoder::new(limits(limit), &options);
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
            assert!(is_refused(&result), "{name}: takes {memory} bytes");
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
        let lossy_still = !image.is_animated() && image.compression() == Compression::Lossy;
        let mut outputs = vec![DecodeOutput::WriteRgba8, DecodeOutput::ToRgba8];
        for format in [PixelFormat::Rgb8, PixelFormat::Rgba8] {
            let options = DecodeOptions::new(format);
            outputs.extend([
                DecodeOutput::WritePixels(options),
                DecodeOutput::ToPixels(options),
                DecodeOutput::PixelRows(options),
            ]);
        }
        for output in [DecodeOutput::Planes, DecodeOutput::Rows] {
            if lossy_still {
                outputs.push(output);
            } else {
                let refused = image.memory_estimate(output);
                assert!(
                    matches!(refused, Err(DecodeError::Unsupported(_))),
                    "{name}"
                );
            }
        }
        let mut pixels = vec![0; image.rgba_len()];
        for output in outputs {
            let estimate = image.memory_estimate(output).unwrap();
            let (result, memory) = peak(|| match output {
                DecodeOutput::WriteRgba8 => image.write_rgba8(&mut pixels, AlphaOutput::Straight),
                DecodeOutput::ToRgba8 => image.to_rgba8(AlphaOutput::Straight).map(drop),
                DecodeOutput::WritePixels(options) if image.is_animated() => {
                    let mut animation = image.animation(&options)?;
                    while animation.next_frame(&mut pixels)?.is_some() {}
                    Ok(())
                }
                DecodeOutput::WritePixels(options) => image.write_pixels(&mut pixels, &options),
                DecodeOutput::ToPixels(options) => image.to_pixels(&options).map(drop),
                DecodeOutput::PixelRows(options) => image.decode_pixel_rows(&options, |_| Ok(())),
                DecodeOutput::Planes => image.decode_planes().map(drop),
                DecodeOutput::Rows => image.decode_rows(|_| Ok(())),
                _ => unreachable!(),
            });
            result.unwrap();
            assert!(
                memory as u64 <= estimate,
                "{name}, {output:?}: {memory}, not {estimate}"
            );
            // An estimate far too high is of no use either.
            let len = pixels.len() as u64;
            assert!(
                estimate <= 6 * len + (1 << 18),
                "{name}, {output:?}: {estimate}"
            );
        }
    }
}

/// `read` refuses a picture that no output is within the limit for, and no other.
#[test]
fn what_no_output_is_within_the_limit_for_is_not_read() {
    let mut files = Vec::new();
    for directory in ["gallery1", "gallery2", "animated"] {
        files.extend(images(directory));
    }
    files.push(("lossy with alpha".into(), encoded(1600, 20, false, false)));
    files.push(("lossless".into(), encoded(1600, 20, true, false)));
    // A frame that is not all of the canvas.
    let mut mux = Mux::new();
    mux.push_frame(MuxFrame::new(encoded(8, 8, false, true), 40).with_offset(800, 600))
        .unwrap();
    mux.set_canvas_size(Some((808, 608))).unwrap();
    files.push(("part of a canvas".into(), mux.to_bytes().unwrap()));
    for (name, file) in files {
        let is_read = |limit| match read(&file, limits(limit)) {
            Ok(_) => true,
            Err(DecodeError::TooMuchMemory { estimate, limits }) => {
                assert!(estimate > limit as u64, "{name}");
                assert_eq!(limits.max_memory(), limit as u64, "{name}");
                false
            }
            Err(error) => panic!("{name}: {error:?}"),
        };
        let (mut below, mut enough) = (0, 1 << 30);
        assert!(!is_read(below) && is_read(enough), "{name}");
        while enough - below > 1 {
            let limit = below + (enough - below) / 2;
            if is_read(limit) {
                enough = limit;
            } else {
                below = limit;
            }
        }
        // From a reader, the bytes of the file count, too.
        let result = read_from(&file[..], limits(file.len() + below));
        let is_right = matches!(
            result,
            Err(ReadError::Decode(DecodeError::TooMuchMemory { .. }))
        );
        assert!(is_right, "{name}");

        // The least that is let through is about what the smallest output takes, or less.
        let image = read(&file, DecodeLimits::default()).unwrap();
        let mut options = DecodeOptions::new(PixelFormat::Rgb8);
        if !image.is_animated() {
            options = options.with_crop(Crop::new(0, 0, 1, 1));
        }
        let mut pixels = vec![0; image.output_size(&options).unwrap().len];
        let (result, memory) = peak(|| image.write_pixels(&mut pixels, &options));
        result.unwrap();
        assert!(enough <= memory * 5 / 4, "{name}: {memory}, not {enough}");
        // For lossy data it is what one takes.
        let is_lossy_still = !image.is_animated() && image.compression() == Compression::Lossy;
        if is_lossy_still {
            let estimate = image.memory_estimate(DecodeOutput::WritePixels(options));
            assert!(estimate.unwrap() <= enough as u64 + 3, "{name}");
            let limited = read(&file, limits(enough)).unwrap();
            let rows = limited.decode_rows(|_| Ok::<_, DecodeError>(()));
            assert!(image.has_alpha() || rows.is_ok(), "{name}: {rows:?}");
        }
    }
}

/// Neither the pixels nor the planes are held, and the limit holds for each way to get a
/// few rows at a time.
#[test]
fn a_few_rows_at_a_time_take_little_memory() {
    let (width, height) = (1600, 1200);
    let len = (width * height * 4) as usize;
    for (name, lossless, opaque, most) in [
        // A few rows of pixels and of samples.
        ("lossy", false, true, 400_000),
        // For alpha there is a window of a byte for each pixel, and its tables.
        ("lossy with alpha", false, false, 1_200_000),
        // The rows that can be copied from.
        ("lossless", true, false, 9_500_000),
    ] {
        let file = encoded(width, height, lossless, opaque);
        let options = DecodeOptions::new(PixelFormat::Rgba8);
        let decode = |how, limit| {
            peak(|| -> Result<u32, ReadError> {
                let mut num_rows = 0;
                match how {
                    "rows" => read(&file, limits(limit))?.decode_pixel_rows(&options, |rows| {
                        num_rows += rows.rows().len() as u32;
                        Ok::<_, DecodeError>(())
                    })?,
                    "planes" => read(&file, limits(limit))?.decode_rows(|rows| {
                        num_rows += rows.rows().len() as u32;
                        Ok::<_, DecodeError>(())
                    })?,
                    _ => {
                        let limits = limits(limit);
                        decode_pixel_rows_from(&file[..], limits, &options, |rows| {
                            num_rows += rows.rows().len() as u32;
                            Ok::<_, ReadError>(())
                        })?;
                    }
                }
                Ok(num_rows)
            })
        };
        for how in ["rows", "from a reader", "planes"] {
            if lossless && how == "planes" {
                continue;
            }
            let (result, memory) = decode(how, usize::MAX);
            assert_eq!(result.unwrap(), height, "{name}, {how}");
            println!("{name}, {how}: {memory} bytes, {} for the file", file.len());
            let allowed = most
                + if how == "from a reader" {
                    file.len()
                } else {
                    0
                };
            assert!(memory < allowed.min(len), "{name}, {how}: {memory} bytes");

            let mut accepted = 0;
            for step in 0..=20 {
                let limit = 2 * memory * step / 20;
                let (result, memory) = decode(how, limit);
                assert!(memory <= limit, "{name}, {how}: {memory}, limit {limit}");
                match result {
                    Ok(_) => accepted += 1,
                    Err(ReadError::Decode(DecodeError::TooMuchMemory { estimate, .. })) => {
                        assert!(estimate > limit as u64);
                        assert_eq!(accepted, 0, "{name}, {how}: a lower limit was enough");
                    }
                    Err(error) => panic!("{name}, {how}: {error:?}"),
                }
            }
            assert!(accepted > 5, "{name}, {how}: {accepted}");
        }
    }
}

/// So does it for planes, and for the caller's buffer.
#[test]
fn a_limit_covers_planes_and_what_goes_to_a_buffer() {
    for (lossless, opaque) in [(false, true), (false, false), (true, false)] {
        let file = encoded(640, 480, lossless, opaque);
        let options = DecodeOptions::new(PixelFormat::Rgba8);
        let mut buffer = vec![0; 640 * 480 * 4];
        let mut decode = |planes: bool, limit| {
            peak(|| -> Result<(), ReadError> {
                if planes {
                    let planes = read(&file, limits(limit))?.decode_planes()?;
                    assert_eq!(planes.luma.len(), 640 * 480);
                } else {
                    write_pixels_from(&file[..], limits(limit), &mut buffer, &options)?;
                }
                Ok(())
            })
        };
        for planes in [true, false] {
            if planes && lossless {
                continue;
            }
            let (result, most) = decode(planes, usize::MAX);
            result.unwrap();
            println!("lossless {lossless}, opaque {opaque}, planes {planes}: {most} bytes");
            for step in 0..=20 {
                let limit = 2 * most * step / 20;
                let (result, memory) = decode(planes, limit);
                assert!(memory <= limit, "{memory} bytes, limit {limit}");
                match result {
                    // What lossy colours take is estimated.
                    Ok(()) => assert!(limit >= most),
                    Err(ReadError::Decode(DecodeError::TooMuchMemory { estimate, .. })) => {
                        assert!(estimate > limit as u64);
                        assert!(limit < most + most / 4, "{limit}, {most} are used");
                    }
                    Err(error) => panic!("{error:?}"),
                }
            }
        }
    }
}

/// `file`, a lossy image and nothing else, whose first partition is as long as one can be.
/// What it has more is zeros at its end, which no macroblock needs.
fn with_long_first_partition(file: &[u8]) -> Vec<u8> {
    const LONGEST: u32 = (1 << 19) - 1;
    assert_eq!(&file[12..16], b"VP8 ");
    let len = u32::from_le_bytes(file[16..20].try_into().unwrap()) as usize;
    let frame = &file[20..][..len];
    let tag = u32::from_le_bytes([frame[0], frame[1], frame[2], 0]);
    let tokens = 10 + (tag >> 5) as usize;

    let mut data = ((tag & 0x1f) | (LONGEST << 5)).to_le_bytes()[..3].to_vec();
    data.extend(&frame[3..tokens]);
    data.resize(10 + LONGEST as usize, 0);
    data.extend(&frame[tokens..]);
    let len = data.len() as u32;
    data.resize(data.len().next_multiple_of(2), 0);
    let riff_len = (data.len() as u32 + 12).to_le_bytes();
    [
        &b"RIFF"[..],
        &riff_len,
        b"WEBPVP8 ",
        &len.to_le_bytes(),
        &data,
    ]
    .concat()
}

/// The first partition of a lossy image is copied when the file is in the caller's hands.
/// Its length is what the file says, and counts before that.
#[test]
fn a_first_partition_over_the_limit_is_not_copied() {
    const LIMIT: usize = 64 << 10;
    let short = encoded(61, 41, false, true);
    let long = with_long_first_partition(&short);
    let options = DecodeOptions::new(PixelFormat::Rgb8);
    let at_once = |file| {
        let image = read(file, DecodeLimits::default()).unwrap();
        image.to_pixels(&options).unwrap()
    };
    let expected = at_once(&short);
    assert!(at_once(&long) == expected);
    let decode = |file: &[u8], update: bool, limit| -> (Result<_, DecodeError>, _) {
        peak(|| {
            let mut decoder = IncrementalDecoder::new(limits(limit), &options);
            let progress = if update {
                decoder.update(file)?
            } else {
                decoder.push(file)?
            };
            assert_eq!(progress, Progress::Complete);
            Ok(decoder.into_pixels())
        })
    };
    for update in [true, false] {
        assert!(decode(&short, update, LIMIT).0.unwrap() == expected);
        for (name, file) in [("short", &short), ("long", &long)] {
            // The least that is enough.
            let (mut below, mut enough) = (0, 1 << 30);
            while enough - below > 1 {
                let limit = below + (enough - below) / 2;
                match decode(file, update, limit).0 {
                    Ok(pixels) => {
                        assert!(pixels == expected);
                        enough = limit;
                    }
                    result => {
                        assert!(is_refused(&result), "{result:?}");
                        below = limit;
                    }
                }
            }
            println!("{name}, update: {update}: {enough} bytes are enough");
            assert!(decode(file, update, enough).1 <= enough);
        }
        let (result, memory) = decode(&long, update, LIMIT);
        assert!(is_refused(&result), "{result:?}");
        assert!(memory <= LIMIT, "update: {update}: {memory} bytes");
    }
}

/// The limit also holds while the colours of a palette are prepared.
#[test]
fn a_limit_covers_an_image_with_a_palette() {
    let (width, height) = (128, 128);
    let pixels: Vec<u8> = (0..width * height)
        .flat_map(|i: u32| {
            let color = (i.wrapping_mul(0x9e37_79b1) >> 24) as u8;
            [color, color.wrapping_mul(7), color ^ 0x5a, 255]
        })
        .collect();
    let options = EncodeOptions::new(coding(true));
    let file = encode_rgba8(&pixels, width, height, &options).unwrap();
    // There is a transform, and the first is the palette.
    assert_eq!(&file[12..16], b"VP8L");
    assert_eq!(file[25] & 0b111, 0b111);

    let image = read(&file, DecodeLimits::default()).unwrap();
    for format in [PixelFormat::Rgb8, PixelFormat::Rgba8] {
        let options = DecodeOptions::new(format);
        let mut out = vec![0; image.output_size(&options).unwrap().len];
        let expected = image.to_pixels(&options).unwrap();
        let mut decode = |limit| {
            peak(|| read(&file, limits(limit)).and_then(|i| i.write_pixels(&mut out, &options)))
        };
        let (result, most) = decode(usize::MAX);
        result.unwrap();
        let mut accepted = 0;
        let mut over = 0;
        for limit in (0..most + most / 4).step_by(64) {
            let (result, memory) = decode(limit);
            over = over.max(memory.saturating_sub(limit));
            match result {
                Ok(()) => accepted += 1,
                result => assert!(is_refused(&result), "{result:?}"),
            }
        }
        assert!(accepted > 0, "{format:?}");
        assert_eq!(over, 0, "{format:?}: bytes over the limit, {most} are used");
        assert!(out == expected, "{format:?}");
    }
}

/// An image with 512 groups of Huffman codes that are numbered in order, so that
/// they are stored one after the other as they are read.
fn groups_in_order() -> Vec<u8> {
    let (width, height) = (128, 64);
    let mut w = BitWriter::default();
    w.put(0x2f, 8)
        .put(width - 1, 14)
        .put(height - 1, 14)
        .put(0, 4)
        .put(0, 2)
        .put(1, 1)
        .put(0, 3);
    w.put(0, 1);
    w.put(0, 1).put(12 - 4, 4).put(0, 11 * 3).put(1, 3);
    w.put(1, 1).put(3, 3).put(254, 8);
    w.put_code(&[0, 1]);
    w.put_code(&[0]).put_code(&[0]).put_code(&[0]);
    for i in 0..512 {
        w.put(i, 9);
    }
    for group in 0..512 {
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

/// An allocator may move a buffer that grows, and then the old one is there until
/// the new one has its contents. The limit holds then as well, and no more is needed
/// than without.
#[test]
fn a_limit_holds_if_buffers_that_grow_are_moved() {
    let mut files = images("gallery2");
    files.extend(images("regression"));
    files.push(("lossless 640x480".into(), encoded(640, 480, true, true)));
    files.push(("alpha 640x480".into(), encoded(640, 480, false, false)));
    files.push(("groups, all: true".into(), many_groups(true)));
    files.push(("groups, all: false".into(), many_groups(false)));
    files.push(("groups in order".into(), groups_in_order()));
    let moved = |file: &[u8], limit: usize| {
        let image = match read(file, limits(limit)) {
            Ok(image) => image,
            Err(error) => return (Err(error), 0),
        };
        let options = DecodeOptions::new(image.native_format());
        let mut pixels = vec![1; image.output_size(&options).unwrap().len];
        peak_moving(|| image.write_pixels(&mut pixels, &options))
    };
    for (name, file) in files {
        if read(&file, DecodeLimits::default()).unwrap().is_animated() {
            continue;
        }
        if name == "groups in order" {
            assert!(libwebp_oracle::decode_rgba(&file).is_some(), "{name}");
        }
        let (result, counted) = decode(&file, usize::MAX);
        result.unwrap();
        let (result, memory) = moved(&file, counted);
        result.unwrap();
        assert!(memory <= counted, "{name}: {memory} bytes, limit {counted}");
        let mut limit = 1024;
        while limit < counted {
            let (result, memory) = moved(&file, limit);
            assert!(is_refused(&result), "{name}: limit {limit} of {counted}");
            assert!(memory <= limit, "{name}: {memory} bytes, limit {limit}");
            limit += (limit / 16).max(64);
        }
    }
}
