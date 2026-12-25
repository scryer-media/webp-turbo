//! Damaged files, decoded by this crate and by libwebp.
//!
//! Files that both accept have to give the same pixels, and a file that only
//! one accepts is a failure, but for the differences that [`Repair`] names.
//! Nothing may panic, and memory has to stay in proportion to the file and the
//! image. The damage is the same in every run.
//!
//! `WEBP_TURBO_ROBUST_SCALE` multiplies the number of random mutants, and
//! changes nothing else. `WEBP_TURBO_ROBUST_DUMP` names a directory for the
//! files that fail.

// libwebp, which these compare with, is not built for WebAssembly.
#![cfg(not(target_family = "wasm"))]

use std::collections::BTreeMap;
use std::fmt::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};

use libwebp_oracle::alloc::{Counting, peak};
use libwebp_oracle::mux as oracle;
use webp_turbo::mux::{Blend, Dispose, Mux};
use webp_turbo::{
    AlphaFilter, AnimationEncoder, AnimationOptions, Coding, DecodeError, DecodeLimits,
    DecodeOptions, EncodeOptions, IncrementalDecoder, LoopCount, LoopFilter, Lossless, Lossy,
    PixelFormat, Pixels, encode_rgba8, read,
};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Images with more pixels are not decoded, here or by libwebp.
const MAX_PIXELS: u64 = 1 << 20;
/// Animations are not decoded further than this.
const MAX_ANIMATION_PIXELS: u64 = 1 << 23;

/// Numbers with a fixed seed: SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as u32
    }

    fn below(&mut self, limit: usize) -> usize {
        self.next() as usize % limit.max(1)
    }
}

// ---------------------------------------------------------------------------
// The container

/// A chunk as its header describes it. The file can be shorter.
#[derive(Clone, Copy)]
struct Chunk {
    tag: [u8; 4],
    /// Where its header is.
    at: usize,
    size: usize,
    in_frame: bool,
}

impl Chunk {
    fn data(&self) -> usize {
        self.at + 8
    }

    fn end(&self) -> usize {
        self.data() + self.size + self.size % 2
    }

    fn is_image(&self) -> bool {
        matches!(&self.tag, b"VP8 " | b"VP8L")
    }
}

fn u24(file: &[u8], at: usize) -> usize {
    usize::from(file[at]) | usize::from(file[at + 1]) << 8 | usize::from(file[at + 2]) << 16
}

fn u32_at(file: &[u8], at: usize) -> usize {
    u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize
}

fn put(file: &mut [u8], at: usize, value: usize, bytes: usize) {
    if let Some(place) = file.get_mut(at..at + bytes) {
        place.copy_from_slice(&(value as u32).to_le_bytes()[..bytes]);
    }
}

/// The chunks whose headers are in the file, with those of a frame after it.
fn chunks(file: &[u8]) -> Vec<Chunk> {
    fn walk(file: &[u8], mut at: usize, end: usize, in_frame: bool, found: &mut Vec<Chunk>) {
        while at + 8 <= end.min(file.len()) {
            let chunk = Chunk {
                tag: file[at..at + 4].try_into().unwrap(),
                at,
                size: u32_at(file, at + 4),
                in_frame,
            };
            found.push(chunk);
            if &chunk.tag == b"ANMF" && !in_frame {
                walk(file, chunk.data() + 16, chunk.end(), true, found);
            }
            at = chunk.end();
        }
    }
    let mut found = Vec::new();
    walk(file, 12, file.len(), false, &mut found);
    found
}

/// Makes the size in the header that of the file.
fn set_riff_size(file: &mut [u8]) {
    let size = file.len().saturating_sub(8);
    put(file, 4, size, 4);
}

/// A file of these chunks, each with its header and padding.
fn join<T: AsRef<[u8]>>(parts: &[T]) -> Vec<u8> {
    let mut file = b"RIFF\0\0\0\0WEBP".to_vec();
    for part in parts {
        file.extend_from_slice(part.as_ref());
    }
    set_riff_size(&mut file);
    file
}

fn chunk(tag: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut chunk = tag.to_vec();
    chunk.extend_from_slice(&(data.len() as u32).to_le_bytes());
    chunk.extend_from_slice(data);
    if data.len() % 2 == 1 {
        chunk.push(0);
    }
    chunk
}

// ---------------------------------------------------------------------------
// The two decoders

/// What is in a file. Pixels are RGBA if there is alpha and RGB if not, and
/// always RGBA from libwebp.
enum Decoded {
    Still {
        size: (u32, u32),
        has_alpha: bool,
        pixels: Vec<u8>,
    },
    Animation {
        size: (u32, u32),
        has_alpha: bool,
        /// How long each is shown, and the canvas.
        frames: Vec<(u64, Vec<u8>)>,
        /// The error that came after the last frame.
        error: Option<String>,
        /// Whether decoding went on to the last frame.
        whole: bool,
    },
    /// The headers are good, and the image is not worth the time.
    Large((u32, u32)),
}

fn describe(result: &Result<Decoded, String>) -> String {
    match result {
        Err(error) => format!("refused: {error}"),
        Ok(Decoded::Still {
            size, has_alpha, ..
        }) => format!("still {size:?} alpha {has_alpha}"),
        Ok(Decoded::Animation {
            size,
            has_alpha,
            frames,
            error,
            ..
        }) => {
            let count = frames.len();
            format!("animation {size:?} alpha {has_alpha}, {count} frames, then {error:?}")
        }
        Ok(Decoded::Large(size)) => format!("large {size:?}"),
    }
}

/// Whether all of the file was decoded.
fn accepted(result: &Result<Decoded, String>) -> bool {
    match result {
        Err(_) => false,
        Ok(Decoded::Animation { error, .. }) => error.is_none(),
        Ok(_) => true,
    }
}

fn is_large((width, height): (u32, u32)) -> bool {
    u64::from(width) * u64::from(height) > MAX_PIXELS
}

/// How many frames of an animation to decode.
fn frame_limit((width, height): (u32, u32)) -> usize {
    (MAX_ANIMATION_PIXELS / (u64::from(width) * u64::from(height))).max(1) as usize
}

fn text(error: DecodeError) -> String {
    format!("{error:?}")
}

/// Decodes a still file that arrives in pieces.
fn in_pieces(file: &[u8], options: &DecodeOptions) -> Result<Vec<u8>, DecodeError> {
    let mut decoder = IncrementalDecoder::new(MAX_PIXELS, options);
    for piece in file.chunks(16 + file.len() / 20) {
        let _ = decoder.push(piece)?;
    }
    decoder.finish()?;
    Ok(decoder.into_pixels())
}

/// Decodes a file with this crate through every way in, and checks that they
/// agree and what they allocate.
fn ours(file: &[u8]) -> Result<Decoded, String> {
    let (image, memory) = peak(|| read(file, u64::MAX));
    assert_eq!(memory, 0, "bytes to read the headers");
    let image = image.map_err(text)?;
    for metadata in [image.icc_profile(), image.exif(), image.xmp()] {
        assert!(metadata.is_none_or(|data| !data.is_empty() && data.len() < file.len()));
    }

    let size = (image.width(), image.height());
    let has_alpha = image.has_alpha();
    let options = DecodeOptions::new(image.native_format());
    let channels = if has_alpha { 4 } else { 3 };
    let (width, height) = (size.0 as usize, size.1 as usize);
    let len = width * height * channels;
    assert!(len > 0);
    assert_eq!(image.output_size(&options).unwrap().len, len);
    for short in [0, len - 1] {
        // Unless it would itself be a large one.
        if short <= MAX_PIXELS as usize * 4 {
            let error = image.write_pixels(&mut vec![0; short], &options);
            let (expected, actual) = (len, short);
            assert_eq!(error, Err(DecodeError::BufferLength { expected, actual }));
        }
    }
    if is_large(size) {
        return Ok(Decoded::Large(size));
    }

    // Lossless pixels take four bytes, and tables and rows come on top.
    let allowed = 12 * width * height + 4 * file.len() + (1 << 20);
    let mut pixels = vec![0; len];
    let (result, memory) = peak(|| image.write_pixels(&mut pixels, &options));
    assert!(memory <= allowed, "{memory} bytes for {width}x{height}");

    if !image.is_animated() {
        let other = in_pieces(file, &options);
        assert_eq!(result.is_ok(), other.is_ok(), "{result:?}, in pieces");
        assert!(other.is_err() || other.as_ref() == Ok(&pixels), "in pieces");
    }

    // A limit holds for whatever the file has, and changes nothing else. This
    // one is enough for some of the files.
    const LIMIT: usize = 1 << 20;
    let limits = DecodeLimits::default().with_max_memory(LIMIT as u64);
    let limited_image = read(file, limits).unwrap();
    let mut other = vec![1; len];
    let (limited, memory) = peak(|| limited_image.write_pixels(&mut other, &options));
    assert!(memory <= LIMIT, "{memory} bytes under a limit");
    if let Err(DecodeError::TooMuchMemory { .. }) = limited {
        // Alpha comes after the colors, and a frame is decoded in place.
        let is_unchanged = other.iter().all(|&v| v == 1);
        assert!(is_unchanged || image.is_animated() || has_alpha, "refused");
    } else {
        assert_eq!(result.is_ok(), limited.is_ok());
        assert!(result.is_err() || pixels == other, "with a limit");
    }

    if !image.is_animated() {
        result.map_err(text)?;
        return Ok(Decoded::Still {
            size,
            has_alpha,
            pixels,
        });
    }

    let mut animation = image.animation(&options).map_err(text)?;
    let count = animation.num_frames() as usize;
    assert!(count > 0 && count <= file.len() / 16, "{count} frames");
    let limit = frame_limit(size);
    let mut frames = Vec::new();
    let mut error = None;
    let mut canvas = vec![0; len];
    while frames.len() < limit {
        let (frame, memory) = peak(|| animation.next_frame(&mut canvas));
        assert!(memory <= allowed, "{memory} bytes for a frame");
        match frame {
            Ok(Some(frame)) => frames.push((frame.duration_ms, canvas.clone())),
            Ok(None) => {
                assert_eq!(frames.len(), count);
                break;
            }
            Err(e) => {
                // The canvas is that of the frame before, now and later.
                for _ in 0..2 {
                    match frames.last() {
                        Some((_, last)) => assert!(&canvas == last, "canvas after an error"),
                        None => assert!(canvas.iter().all(|&v| v == 0), "canvas after an error"),
                    }
                    assert_eq!(animation.next_frame(&mut canvas), Err(e));
                }
                error = Some(text(e));
                break;
            }
        }
    }
    match (result, frames.first()) {
        (Ok(()), Some((_, first))) => assert!(first == &pixels, "the image is the first frame"),
        (Err(_), None) => {}
        _ => panic!("the image and the first frame disagree"),
    }
    let whole = frames.len() < limit;
    Ok(Decoded::Animation {
        size,
        has_alpha,
        frames,
        error,
        whole,
    })
}

fn theirs(file: &[u8]) -> Result<Decoded, String> {
    if !file.starts_with(b"RIFF") {
        return Err("no container".into());
    }
    let features = oracle::features(file).ok_or("WebPGetFeatures")?;
    let size = (features.width, features.height);
    if is_large(size) {
        return Ok(Decoded::Large(size));
    }
    if !features.has_animation {
        let image = libwebp_oracle::decode_rgba(file).ok_or("WebPDecode")?;
        assert_eq!((image.width, image.height), size);
        return Ok(Decoded::Still {
            size,
            has_alpha: features.has_alpha,
            pixels: image.data,
        });
    }
    let mut decoder = oracle::AnimDecoder::new(file).ok_or("WebPAnimDecoderNew")?;
    assert_eq!(decoder.dimensions(), size);
    let limit = frame_limit(size);
    let count = decoder.num_frames() as usize;
    let mut frames = Vec::new();
    let mut last_time = 0;
    while frames.len() < limit
        && let Some((canvas, time)) = decoder.next_frame()
    {
        frames.push((time.wrapping_sub(last_time) as u32 as u64, canvas.to_vec()));
        last_time = time;
    }
    let whole = frames.len() < limit;
    let error = (whole && frames.len() < count).then(|| "WebPAnimDecoderGetNext".to_owned());
    Ok(Decoded::Animation {
        size,
        has_alpha: features.has_alpha,
        frames,
        error,
        whole,
    })
}

/// Whether RGB or RGBA pixels are the RGBA ones of libwebp.
fn same_pixels(ours: &[u8], has_alpha: bool, theirs: &[u8]) -> bool {
    if has_alpha {
        return ours == theirs;
    }
    let ours = ours.as_chunks::<3>().0;
    let theirs = theirs.as_chunks::<4>().0;
    ours.len() == theirs.len() && ours.iter().zip(theirs).all(|(a, b)| a[..] == b[..3])
}

/// How two results differ, if they do. Both can be a refusal, whatever the
/// reason and wherever in an animation it comes.
fn difference(
    ours: &Result<Decoded, String>,
    theirs: &Result<Decoded, String>,
) -> Option<&'static str> {
    match (ours, theirs) {
        (Ok(Decoded::Large(ours)), Ok(Decoded::Large(theirs))) => {
            return (ours != theirs).then_some("size");
        }
        // Only the headers were read, so there is no saying whether the file
        // is good.
        (Ok(Decoded::Large(_)), _) | (_, Ok(Decoded::Large(_))) => return None,
        _ => {}
    }
    // The frames before an error are the same too.
    if let (
        Ok(Decoded::Animation {
            size: our_size,
            has_alpha,
            frames: our_frames,
            whole: our_whole,
            error: our_error,
        }),
        Ok(Decoded::Animation {
            size: their_size,
            frames: their_frames,
            whole: their_whole,
            error: their_error,
            ..
        }),
    ) = (ours, theirs)
    {
        if our_size != their_size {
            return Some("canvas size");
        }
        for (ours, theirs) in our_frames.iter().zip(their_frames) {
            if ours.0 != theirs.0 {
                return Some("duration");
            }
            if !same_pixels(&ours.1, *has_alpha, &theirs.1) {
                return Some("pixels of a frame");
            }
        }
        if our_error.is_none() && their_error.is_none() {
            let same = our_frames.len() == their_frames.len() && our_whole == their_whole;
            return (!same).then_some("number of frames");
        }
    }
    match (accepted(ours), accepted(theirs)) {
        (false, false) => return None,
        (true, false) => return Some("only this crate accepts"),
        (false, true) => return Some("only libwebp accepts"),
        (true, true) => {}
    }
    let (
        Ok(Decoded::Still {
            size: our_size,
            has_alpha,
            pixels: our_pixels,
        }),
        Ok(Decoded::Still {
            size: their_size,
            has_alpha: their_alpha,
            pixels: their_pixels,
        }),
    ) = (ours, theirs)
    else {
        // Two animations that were compared above.
        return matches!(
            (ours, theirs),
            (Ok(Decoded::Still { .. }), _) | (_, Ok(Decoded::Still { .. }))
        )
        .then_some("kind");
    };
    if our_size != their_size {
        Some("size")
    } else if *their_alpha && !has_alpha {
        Some("alpha that is left out")
    } else if !same_pixels(our_pixels, *has_alpha, their_pixels) {
        Some("pixels")
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// The differences that are meant

/// A way in which one decoder is more lenient than the other. The file is
/// repaired for the stricter one, which then has to accept it and give what the
/// other gave for the damaged file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Repair {
    /// The file is shorter than its headers say. This crate decodes it if it
    /// does not need what is missing; libwebp refuses. In `docs/libwebp.md`.
    MissingEnd,
    /// Reserved bits of `VP8X` or `ALPH` are set. Readers have to ignore them
    /// (RFC 9649, sections 2.7 and 2.7.1.2), and this crate does.
    ReservedBits,
    /// The data of a still image goes on after the end of its chunk. libwebp
    /// reads on through whatever follows, up to the end of the file. In a
    /// frame it reads the padding byte.
    ImageAfterChunk,
    /// The size in an `ANMF` chunk is not that of the image in it. libwebp
    /// takes the image's.
    FrameSize,
    /// The colour space bit of a lossy image. In `docs/libwebp.md`. The error
    /// says so, and there is nothing to repair.
    ColorSpace,
}

/// The file as libwebp accepts it, and what was wrong with it.
fn repaired_for_libwebp(file: &[u8]) -> (Vec<u8>, Vec<Repair>) {
    let mut fixed = file.to_vec();
    let mut repairs = Vec::new();
    if fixed.len() < 16 {
        return (fixed, repairs);
    }
    if u32_at(&fixed, 4) + 8 > fixed.len() {
        repairs.push(Repair::MissingEnd);
        // The file ends with the last chunk that has a header.
        let end = chunks(file).iter().map(Chunk::end).max().unwrap_or(12);
        if end <= fixed.len() + (1 << 20) {
            fixed.resize(end, 0);
        } else {
            // Too much to add, so the chunks get the size of what is there.
            fixed.resize(fixed.len().next_multiple_of(2), 0);
            let len = fixed.len();
            for chunk in chunks(&fixed) {
                if chunk.end() > len {
                    put(&mut fixed, chunk.at + 4, len - chunk.data(), 4);
                }
            }
        }
        set_riff_size(&mut fixed);
    }
    let mut clear = |at: usize, mask: u8| {
        if let Some(byte) = fixed.get_mut(at)
            && *byte & mask != 0
        {
            *byte &= !mask;
            repairs.push(Repair::ReservedBits);
        }
    };
    for chunk in chunks(file) {
        match &chunk.tag {
            b"VP8X" => clear(chunk.data(), 0b1100_0001),
            b"ALPH" => clear(chunk.data(), 0b1100_0000),
            _ => {}
        }
    }
    (fixed, repairs)
}

/// The size in the header of an image.
fn image_size(file: &[u8], chunk: Chunk) -> Option<(usize, usize)> {
    let data = file.get(chunk.data()..)?;
    if &chunk.tag == b"VP8L" {
        let bits = u32_at(data.get(..5)?, 1);
        Some(((bits & 0x3fff) + 1, (bits >> 14 & 0x3fff) + 1))
    } else {
        let sizes = u32_at(data.get(..10)?, 6);
        Some((sizes & 0x3fff, sizes >> 16 & 0x3fff))
    }
}

/// The file as this crate accepts it, and what was wrong with it.
fn repaired_for_us(file: &[u8]) -> (Vec<u8>, Vec<Repair>) {
    let mut fixed = file.to_vec();
    let mut repairs = Vec::new();
    let all = chunks(file);
    let mut frame = None;
    for chunk in &all {
        if &chunk.tag == b"ANMF" {
            frame = Some(*chunk);
        } else if chunk.is_image() && chunk.in_frame {
            if let (Some(frame), Some((width, height))) = (frame, image_size(file, *chunk))
                && width > 0
                && height > 0
                && (u24(file, frame.data() + 6), u24(file, frame.data() + 9))
                    != (width - 1, height - 1)
            {
                put(&mut fixed, frame.data() + 6, width - 1, 3);
                put(&mut fixed, frame.data() + 9, height - 1, 3);
                repairs.push(Repair::FrameSize);
            }
            if chunk.size % 2 == 1 {
                put(&mut fixed, chunk.at + 4, chunk.size + 1, 4);
                repairs.push(Repair::ImageAfterChunk);
            }
        }
    }
    if let Some(image) = all.iter().find(|chunk| chunk.is_image())
        && !image.in_frame
        && image.data() + image.size < file.len()
    {
        put(&mut fixed, image.at + 4, file.len() - image.data(), 4);
        set_riff_size(&mut fixed);
        if fixed.len() % 2 == 1 {
            fixed.push(0);
            set_riff_size(&mut fixed);
        }
        repairs.push(Repair::ImageAfterChunk);
    }
    (fixed, repairs)
}

/// Compares the two decoders on a file. The repairs that explain a difference,
/// or what is wrong.
fn compare(file: &[u8]) -> Result<Vec<Repair>, String> {
    let caught = |file: &[u8]| {
        catch_unwind(AssertUnwindSafe(|| ours(file))).map_err(|panic| {
            let text = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|&text| text.to_owned()));
            format!("panic: {}", text.unwrap_or_default())
        })
    };
    let a = caught(file)?;
    let b = theirs(file);
    let Some(what) = difference(&a, &b) else {
        return Ok(Vec::new());
    };
    if what == "only libwebp accepts" {
        let color_space = |error: &String| error.contains("Vp8(ColorSpace)");
        let error = match &a {
            Err(error) => Some(error),
            Ok(Decoded::Animation { error, .. }) => error.as_ref(),
            Ok(_) => None,
        };
        if error.is_some_and(color_space) {
            return Ok(vec![Repair::ColorSpace]);
        }
    }

    let (for_libwebp, mut repairs) = repaired_for_libwebp(file);
    let (for_us, more) = repaired_for_us(file);
    // What was accepted as it is has to be accepted with the repairs as well,
    // and with the same pixels.
    let explains_ours = !repairs.is_empty() && difference(&a, &theirs(&for_libwebp)).is_none();
    let explains_theirs = !more.is_empty() && difference(&caught(&for_us)?, &b).is_none();
    let explained = match (accepted(&a), accepted(&b)) {
        (true, true) if explains_theirs => {
            repairs = more;
            true
        }
        (true, _) => explains_ours,
        (false, _) => {
            repairs = more;
            explains_theirs
        }
    };
    if explained {
        repairs.sort();
        repairs.dedup();
        return Ok(repairs);
    }
    Err(format!(
        "{what}: this crate {}, libwebp {}",
        describe(&a),
        describe(&b)
    ))
}

/// Compares what the container's reader finds in a file, and what is written from
/// that.
fn compare_mux(file: &[u8]) -> Result<(), String> {
    type Contents = (oracle::Contents, Option<Vec<u8>>);
    let read = || -> Option<Contents> {
        let (mux, memory) = peak(|| Mux::read(file));
        assert!(memory <= 8 * file.len() + 4096, "{memory} bytes to read");
        let mux = mux.ok()?;
        let (width, height) = mux.canvas_size()?;
        let frames = (0..mux.num_frames())
            .map(|index| {
                let frame = mux.frame(index).ok()?;
                Some(oracle::Frame {
                    bitstream: frame.image().to_vec(),
                    x_offset: frame.x() as i32,
                    y_offset: frame.y() as i32,
                    duration: frame.duration_ms() as i32,
                    dispose_background: frame.dispose() == Dispose::Background,
                    no_blend: frame.blend() == Blend::Replace,
                    in_animation: false,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let color = mux.background();
        let loop_count = match mux.loop_count() {
            LoopCount::Times(times) => times.get().into(),
            _ => 0,
        };
        let contents = oracle::Contents {
            canvas: (width as i32, height as i32),
            flags: 0,
            frames,
            anim_params: Some((
                u32::from_be_bytes([color.a, color.r, color.g, color.b]),
                loop_count,
            )),
        };
        Some((contents, mux.to_bytes().ok()))
    };
    let ours = catch_unwind(AssertUnwindSafe(read)).map_err(|_| "Mux: panic".to_owned())?;
    let theirs = oracle::read(file).map(|mut theirs| {
        // libwebp reads a frame header that is not there if a still image is among
        // the frames. This crate has an error for it.
        let is_mixed = theirs.frames.len() > 1 && theirs.frames.iter().any(|f| !f.in_animation);
        // The flags of the file are not in the API. Those written are in the bytes.
        theirs.flags = 0;
        for frame in &mut theirs.frames {
            frame.in_animation = false;
        }
        // White and forever are what this crate says without them.
        theirs.anim_params.get_or_insert((u32::MAX, 0));
        let written = if is_mixed { None } else { oracle::remux(file) };
        (theirs, written.and_then(Result::ok))
    });
    match (&ours, &theirs) {
        _ if ours == theirs => Ok(()),
        (Some(_), None) => Err("Mux::read: only this crate accepts".into()),
        (None, Some(_)) => Err("Mux::read: only libwebp accepts".into()),
        (Some((a, _)), Some((b, _))) if a != b => Err("Mux::read: other contents".into()),
        (Some((_, Some(_))), Some((_, None))) => Err("Mux::to_bytes: only this crate".into()),
        (Some((_, None)), Some((_, Some(_)))) => Err("Mux::to_bytes: only libwebp".into()),
        _ => Err("Mux::to_bytes: other bytes".into()),
    }
}

// ---------------------------------------------------------------------------
// The files

struct Seed {
    name: String,
    file: Vec<u8>,
}

/// Pixels of a kind that makes the lossless encoder take one way or another.
fn pixels(kind: &str, width: usize, height: usize) -> Vec<u8> {
    let mut rng = Rng(width as u64 * 1000 + height as u64);
    let palette: Vec<[u8; 4]> = (0..256)
        .map(|_| rng.next().to_le_bytes())
        .map(|[r, g, b, _]| [r, g, b, 255])
        .collect();
    (0..width * height)
        .flat_map(|i| {
            let (x, y) = (i % width, i / width);
            let noise = rng.next();
            match kind {
                "smooth" => [(x * 5 + y) as u8, (x * 2 + y * 3) as u8, (y * 4) as u8, 255],
                "photo" => {
                    let light = (x * 3 + y * 2) as u8 / 2;
                    let [r, g, b, _] = (noise & 0x0707_0707).to_le_bytes();
                    [light + r, light / 2 + g, 200 - light / 2 + b, 255]
                }
                "noise" => {
                    let [r, g, b, _] = noise.to_le_bytes();
                    [r, g, b, 255]
                }
                "alpha" => {
                    let alpha = (x * 9 + y * 5) as u8;
                    [(x * 4) as u8, (y * 6) as u8, alpha / 2, alpha]
                }
                "holes" => {
                    let alpha = if (x / 5 + y / 3).is_multiple_of(2) {
                        255
                    } else {
                        0
                    };
                    [(noise % 64) as u8, (x * 4) as u8, (y * 6) as u8, alpha]
                }
                "one colour" => [10, 20, 30, 255],
                _ => {
                    let colors: usize = kind.parse().unwrap();
                    palette[(x / 3 + y / 2 + (noise % 3) as usize) % colors]
                }
            }
        })
        .collect()
}

fn encode(
    (width, height): (usize, usize),
    kind: &str,
    metadata: usize,
    coding: impl Into<Coding>,
) -> Vec<u8> {
    let chunks = [
        vec![1; metadata],
        vec![2; metadata + 1],
        vec![3; metadata + 4],
    ];
    let mut options = EncodeOptions::new(coding);
    if metadata > 0 {
        options = options
            .with_icc_profile(&chunks[0])
            .with_exif(&chunks[1])
            .with_xmp(&chunks[2]);
    }
    let data = pixels(kind, width, height);
    encode_rgba8(&data, width as u32, height as u32, &options).unwrap()
}

/// A shape that moves over a background, so that frames cover a part of it.
fn animation(lossless: bool, mixed: bool, alpha: bool, count: usize) -> Vec<u8> {
    let (width, height) = (40, 28);
    let options = AnimationOptions::new()
        .with_mixed_coding(mixed)
        .with_key_frame_interval(2, 4);
    let mut encoder = AnimationEncoder::new(width as u32, height as u32, &options).unwrap();
    let coding: Coding = if lossless {
        Lossless::new().with_effort(60.0).into()
    } else {
        Lossy::new(60.0).into()
    };
    let background = pixels(if alpha { "holes" } else { "photo" }, width, height);
    for n in 0..count {
        let mut frame = background.clone();
        for y in 0..9 {
            for x in 0..11 {
                let at = ((y + n * 3) * width + x + n * 5) * 4;
                let alpha = if alpha { 255 - (x * n * 9) as u8 } else { 255 };
                frame[at..at + 4].copy_from_slice(&[(x * 20) as u8, (n * 30) as u8, 90, alpha]);
            }
        }
        let frame = Pixels::new(frame, width as u32, height as u32, PixelFormat::Rgba8);
        encoder.add_frame(frame, n as u64 * 70, coding).unwrap();
    }
    encoder.finish(Some(count as u64 * 70)).unwrap()
}

fn lossy_seeds() -> Vec<Seed> {
    let mut seeds = Vec::new();
    let mut add = |name: &str, file: Vec<u8>| {
        let name = format!("lossy {name}");
        seeds.push(Seed { name, file });
    };
    let default = Lossy::new(75.0);
    add("tiny", encode((1, 1), "one colour", 0, default));
    add("photo", encode((37, 29), "photo", 0, Lossy::new(40.0)));
    add(
        "partitions",
        encode((50, 90), "photo", 0, Lossy::new(80.0).with_partitions(8)),
    );
    let simple = Lossy::new(10.0)
        .with_loop_filter(LoopFilter::new(60).with_luma_only(true))
        .with_segments(1);
    add("simple filter", encode((33, 17), "smooth", 0, simple));
    add("alpha", encode((40, 30), "alpha", 0, default));
    add(
        "holes",
        encode(
            (31, 23),
            "holes",
            0,
            default.with_alpha_filter(AlphaFilter::Best),
        ),
    );
    let raw = default
        .with_raw_alpha(true)
        .with_alpha_filter(AlphaFilter::None);
    add("raw alpha", encode((21, 13), "alpha", 0, raw));
    add("metadata", encode((20, 20), "alpha", 7, default));
    seeds
}

fn lossless_seeds() -> Vec<Seed> {
    let mut seeds = Vec::new();
    for (kind, size, method) in [
        ("one colour", (1, 1), 4),
        ("one colour", (30, 20), 4),
        ("2", (45, 21), 4),
        ("4", (30, 31), 4),
        ("16", (33, 20), 4),
        ("200", (40, 40), 4),
        ("smooth", (50, 30), 4),
        ("smooth", (64, 64), 0),
        ("photo", (45, 37), 6),
        ("photo", (100, 90), 3),
        ("noise", (13, 11), 4),
        ("alpha", (30, 20), 4),
        ("holes", (24, 30), 5),
        ("photo", (200, 2), 4),
        ("photo", (2, 200), 4),
    ] {
        let coding = Lossless::new().with_method(method).with_effort(90.0);
        let file = encode(size, kind, 0, coding);
        let name = format!("lossless {kind} {size:?} method {method}");
        seeds.push(Seed { name, file });
    }
    let file = encode((16, 16), "alpha", 5, Lossless::new());
    let name = "lossless metadata".into();
    seeds.push(Seed { name, file });
    seeds
}

fn animated_seeds() -> Vec<Seed> {
    let kinds = [
        (true, false, false, 4),
        (true, false, true, 6),
        (false, false, false, 4),
        (false, false, true, 5),
        (true, true, true, 6),
    ];
    kinds
        .iter()
        .map(|&(lossless, mixed, alpha, count)| Seed {
            name: format!("animation lossless {lossless} mixed {mixed} alpha {alpha}"),
            file: animation(lossless, mixed, alpha, count),
        })
        .collect()
}

fn seeds_in(directories: &[&str]) -> Vec<Seed> {
    let mut paths: Vec<_> = directories
        .iter()
        .flat_map(|directory| std::fs::read_dir(format!("tests/images/{directory}")).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "webp"))
        .collect();
    paths.sort();
    paths
        .into_iter()
        .map(|path| Seed {
            name: path.display().to_string(),
            file: std::fs::read(&path).unwrap(),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The damage

/// Sizes to put in place of the right one: none, and what is near a limit.
const SIZES: [usize; 6] = [0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_fff6, 0xffff_ffff];

/// Truncated at the chunks' ends and in their headers.
fn truncations(file: &[u8], each: &mut impl FnMut(&str, Vec<u8>)) {
    let mut cuts: Vec<usize> = (0..=20).collect();
    for chunk in chunks(file) {
        let (data, end) = (chunk.data(), chunk.end());
        cuts.extend([chunk.at, chunk.at + 3, chunk.at + 6]);
        cuts.extend([data, data + 1, data + 4, data + 9, data + 11, data + 16]);
        cuts.extend([end - 3, end - 2, end - 1]);
    }
    cuts.retain(|&cut| cut < file.len());
    cuts.sort();
    cuts.dedup();
    for cut in cuts {
        truncate(file, cut, each);
    }
}

/// Truncated as a file, and with sizes that say so.
fn truncate(file: &[u8], cut: usize, each: &mut impl FnMut(&str, Vec<u8>)) {
    each("truncated", file[..cut].to_vec());
    let mut fixed = file[..cut].to_vec();
    if cut < 12 {
        return;
    }
    for chunk in chunks(&fixed) {
        if chunk.data() + chunk.size > cut {
            put(&mut fixed, chunk.at + 4, cut - chunk.data(), 4);
        }
    }
    set_riff_size(&mut fixed);
    each("truncated, with its sizes", fixed.clone());
    if cut % 2 == 1 {
        fixed.push(0);
        set_riff_size(&mut fixed);
        each("truncated, with its sizes and padding", fixed);
    }
}

/// Every field of the container and of the images' headers.
fn fields(file: &[u8], each: &mut impl FnMut(&str, Vec<u8>)) {
    let mut set = |what: &str, at: usize, value: usize, bytes: usize| {
        let mut mutant = file.to_vec();
        put(&mut mutant, at, value, bytes);
        if mutant != file {
            each(what, mutant);
        }
    };
    let riff_size = u32_at(file, 4);
    let near = |size: usize| {
        [
            size.wrapping_sub(2),
            size.wrapping_sub(1),
            size + 1,
            size + 2,
        ]
    };
    for size in SIZES.into_iter().chain(near(riff_size)).chain([8, 12, 22]) {
        set("RIFF size", 4, size, 4);
    }
    let kinds = [
        b"VP8 ", b"VP8L", b"VP8X", b"ALPH", b"ANIM", b"ANMF", b"ICCP", b"EXIF", b"JUNK",
    ];
    for chunk in chunks(file) {
        let data = chunk.data();
        for size in SIZES.into_iter().chain(near(chunk.size)) {
            set("chunk size", chunk.at + 4, size, 4);
        }
        for kind in kinds {
            set("chunk kind", chunk.at, u32_at(kind, 0), 4);
        }
        let mut flip = |what: &str, range: std::ops::Range<usize>| {
            for bit in range {
                let at = data + bit / 8;
                if at < file.len() {
                    set(what, at, usize::from(file[at] ^ 1 << (bit % 8)), 1);
                }
            }
        };
        match &chunk.tag {
            b"VP8X" => {
                flip("VP8X flags", 0..32);
                for at in [data + 4, data + 7] {
                    let side = u24(file, at);
                    for value in near(side).into_iter().chain([0, 0x3fff, 0xff_ffff]) {
                        set("canvas size", at, value, 3);
                    }
                }
            }
            b"ANMF" => {
                flip("ANMF flags", 120..128);
                for at in [0, 3, 6, 9, 12] {
                    let value = u24(file, data + at);
                    for value in near(value).into_iter().chain([0, 0x3fff, 0xff_ffff]) {
                        set("ANMF field", data + at, value, 3);
                    }
                }
            }
            b"ANIM" => flip("ANIM", 0..48),
            b"ALPH" => flip("ALPH header", 0..8 * 6),
            b"VP8 " => flip("VP8 header", 0..8 * 14),
            b"VP8L" => flip("VP8L header", 0..8 * 8),
            _ => {}
        }
    }
}

/// Chunks taken out, repeated, moved, and added.
fn reordered(file: &[u8], each: &mut impl FnMut(&str, Vec<u8>)) {
    let parts: Vec<&[u8]> = chunks(file)
        .iter()
        .filter(|chunk| !chunk.in_frame)
        .map(|chunk| &file[chunk.at..chunk.end().min(file.len())])
        .collect();
    let junk = chunk(b"JUNK", &[1, 2, 3, 4, 5]);
    let unpadded = &junk[..junk.len() - 1];
    let image = encode((9, 7), "photo", 0, Lossy::new(75.0));
    let alpha = chunk(b"ALPH", &[0; 64]);
    for n in 0..=parts.len() {
        for (what, extra) in [
            ("unknown chunk", &junk[..]),
            ("unknown chunk without padding", unpadded),
            ("other image", &image[12..]),
            ("other alpha", &alpha),
            ("other animation", &chunk(b"ANIM", &[9; 6])),
            ("empty frame", &chunk(b"ANMF", &[0; 16])),
        ] {
            let mut mutant = parts.clone();
            mutant.insert(n, extra);
            each(what, join(&mutant));
        }
        if n == parts.len() {
            break;
        }
        let mut mutant = parts.clone();
        mutant.remove(n);
        each("chunk removed", join(&mutant));
        let mut mutant = parts.clone();
        mutant.insert(n, parts[n]);
        each("chunk repeated", join(&mutant));
        let mut mutant = parts.clone();
        let part = mutant.remove(n);
        mutant.push(part);
        each("chunk last", join(&mutant));
        if n > 0 {
            let mut mutant = parts.clone();
            mutant.swap(n - 1, n);
            each("chunks swapped", join(&mutant));
        }
    }
    let mut mutant = parts.clone();
    mutant.reverse();
    each("chunks reversed", join(&mutant));

    // The padding byte of each chunk that has one.
    for chunk in chunks(file) {
        if chunk.size % 2 == 1 && chunk.end() <= file.len() {
            let mut mutant = file.to_vec();
            mutant.remove(chunk.end() - 1);
            set_riff_size(&mut mutant);
            each("no padding", mutant);
        }
    }
    let mut mutant = file.to_vec();
    mutant.extend_from_slice(b"some more");
    each("bytes after the end", mutant.clone());
    set_riff_size(&mut mutant);
    each("bytes at the end", mutant);
}

/// A few bits or bytes at random, mostly in what comes first in the images.
fn random(file: &[u8], rng: &mut Rng, each: &mut impl FnMut(&str, Vec<u8>)) {
    let all = chunks(file);
    let images: Vec<Chunk> = all
        .into_iter()
        .filter(|chunk| chunk.is_image() || &chunk.tag == b"ALPH")
        .collect();
    let place = |rng: &mut Rng| {
        if images.is_empty() || rng.below(8) == 0 {
            return rng.below(file.len());
        }
        let image = images[rng.below(images.len())];
        let reach = match rng.below(4) {
            0 => 12,
            1 => 40,
            2 => 150,
            _ => image.size,
        };
        (image.data() + rng.below(image.size.min(reach))).min(file.len() - 1)
    };
    if rng.below(8) == 0 {
        truncate(file, place(rng), each);
        return;
    }
    let mut mutant = file.to_vec();
    let what = match rng.below(5) {
        0 | 1 => {
            mutant[place(rng)] ^= 1 << rng.below(8);
            "bit"
        }
        2 => {
            for _ in 0..2 + rng.below(6) {
                mutant[place(rng)] ^= 1 << rng.below(8);
            }
            "bits"
        }
        3 => {
            for _ in 0..1 + rng.below(3) {
                mutant[place(rng)] = [0, 255, rng.next() as u8][rng.below(3)];
            }
            "bytes"
        }
        _ => {
            // A run of bytes from another place.
            let (from, to) = (place(rng), place(rng));
            let len = (1 + rng.below(12)).min(file.len() - from.max(to));
            mutant[to..to + len].copy_from_slice(&file[from..from + len]);
            "copied bytes"
        }
    };
    each(what, mutant);
}

// ---------------------------------------------------------------------------

/// Compares every mutant of the seeds, `random_mutants` of them random.
fn run(seeds: &[Seed], structure: bool, random_mutants: usize) {
    // Without these, libwebp's pixels for some damage depend on the CPU.
    libwebp_oracle::lossy_dec::use_c_transforms();
    let scale = std::env::var("WEBP_TURBO_ROBUST_SCALE")
        .ok()
        .map_or(1, |scale| scale.parse().expect("a number"));
    let dump = std::env::var_os("WEBP_TURBO_ROBUST_DUMP").map(std::path::PathBuf::from);
    // A panic that is a failure is reported with its file, further down.
    std::panic::set_hook(Box::new(|_| {}));

    let mut mutants = 0;
    let mut explained: BTreeMap<Vec<Repair>, usize> = BTreeMap::new();
    // How often, and the first file of the kind.
    let mut failures: BTreeMap<String, (usize, String)> = BTreeMap::new();
    for (number, seed) in seeds.iter().enumerate() {
        let mut check = |what: &str, file: Vec<u8>| {
            mutants += 1;
            let mut fail = |error: String| {
                let kind = format!("{error} ({what})");
                let count = failures.len();
                let (times, _) = failures.entry(kind).or_insert_with(|| {
                    let mut text = format!("{}, {} bytes", seed.name, file.len());
                    if let Some(dump) = &dump {
                        let path = dump.join(format!("{number}-{count}.webp"));
                        std::fs::write(&path, &file).unwrap();
                        write!(text, ", {}", path.display()).unwrap();
                    } else if file.len() <= 300 {
                        text.push_str(": ");
                        for byte in &file {
                            write!(text, "{byte:02x}").unwrap();
                        }
                    }
                    (0, text)
                });
                *times += 1;
            };
            match compare(&file) {
                Ok(repairs) if repairs.is_empty() => {}
                Ok(repairs) => *explained.entry(repairs).or_default() += 1,
                Err(error) => fail(error),
            }
            if let Err(error) = compare_mux(&file) {
                fail(error);
            }
        };
        check("undamaged", seed.file.clone());
        if structure {
            truncations(&seed.file, &mut check);
            fields(&seed.file, &mut check);
            reordered(&seed.file, &mut check);
        }
        let mut rng = Rng(seed.file.len() as u64 ^ (number as u64) << 32);
        for _ in 0..random_mutants * scale {
            random(&seed.file, &mut rng, &mut check);
        }
    }
    let _ = std::panic::take_hook();
    println!("{mutants} mutants, explained: {explained:?}");
    if !failures.is_empty() {
        let mut text = String::new();
        for (kind, (times, first)) in &failures {
            writeln!(text, "{times} x {kind}\n    {first}").unwrap();
        }
        panic!("{} kinds of failure:\n{text}", failures.len());
    }
}

#[test]
fn damaged_lossy_files() {
    run(&lossy_seeds(), true, 60);
}

#[test]
fn damaged_lossless_files() {
    run(&lossless_seeds(), true, 80);
}

#[test]
fn damaged_animations() {
    run(&animated_seeds(), true, 60);
}

#[test]
fn damaged_files_of_the_tree() {
    run(&seeds_in(&["regression"]), true, 30);
}

#[test]
fn damaged_animations_of_the_tree() {
    let (small, large): (Vec<_>, Vec<_>) = seeds_in(&["animated"])
        .into_iter()
        .partition(|seed| seed.file.len() < 5000);
    run(&small, true, 20);
    run(&large, false, 40);
}

#[test]
fn damaged_large_files_of_the_tree() {
    run(&seeds_in(&["gallery1", "gallery2"]), false, 8);
}

/// The first token partition starts with 0xff. libwebp looks at 32 bits of the
/// value it is reading from, and this crate at 64.
#[test]
fn a_value_over_the_range_is_read_as_libwebp_reads_it() {
    let hex = "524946465c000000574542505650382050000000f404009d012a3d0029003e6d\
               309249022a0000d8967062807eff91387007e007e00025b98e1975cc6ca36410\
               00feee5e3fffdd3d210347fcc1ffff3d2898fe7cccf72b789097d838fc8fa507\
               b8000000";
    let file: Vec<u8> = hex
        .as_bytes()
        .chunks_exact(2)
        .map(|byte| u8::from_str_radix(std::str::from_utf8(byte).unwrap(), 16).unwrap())
        .collect();
    assert_eq!(compare(&file), Ok(Vec::new()));
}
