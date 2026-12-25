//! The public container, whose files are those of the one it is made of.

use std::num::NonZeroU16;

use super::api::{Mux, MuxError, MuxFrame};
use super::internal::{Blend, Dispose};
use crate::decode::LoopCount;
use crate::error::{FourCc, LosslessError, Malformed, Unsupported, Vp8Error};
use crate::pixel::Rgba;
use crate::{EncodeOptions, encode_rgba8};

fn still(width: u32, height: u32, options: &EncodeOptions<'_>) -> Vec<u8> {
    let pixel = |i: u32| [i as u8, (i * 3) as u8, 90, (i % 5 * 60) as u8];
    let rgba: Vec<u8> = (0..width * height).flat_map(pixel).collect();
    encode_rgba8(rgba, width, height, options).unwrap()
}

fn lossless(width: u32, height: u32) -> Vec<u8> {
    still(width, height, &EncodeOptions::lossless())
}

const VENDOR: FourCc = FourCc(*b"TEST");

#[test]
fn metadata_is_set_replaced_and_removed() {
    let plain = still(9, 7, &EncodeOptions::lossy(50.0));
    let options = EncodeOptions::lossy(50.0)
        .with_icc_profile(b"icc")
        .with_exif(b"exif!")
        .with_xmp(b"xmp");
    let full = still(9, 7, &options);

    // The still encoder lays metadata out the same way.
    let mut mux = Mux::read(&plain).unwrap();
    assert_eq!(
        (mux.icc_profile(), mux.exif(), mux.xmp()),
        (None, None, None)
    );
    mux.set_xmp(&b"xmp"[..]).unwrap();
    mux.set_exif(&b"another"[..]).unwrap();
    mux.set_exif(&b"exif!"[..]).unwrap();
    mux.set_icc_profile(b"icc".to_vec()).unwrap();
    assert!(mux.to_bytes().unwrap() == full);
    // It can be written again.
    assert!(mux.to_bytes().unwrap() == full);

    let mut mux = Mux::read(&full).unwrap();
    assert_eq!(mux.icc_profile(), Some(&b"icc"[..]));
    assert_eq!(mux.exif(), Some(&b"exif!"[..]));
    assert_eq!(mux.xmp(), Some(&b"xmp"[..]));
    mux.set_icc_profile(&[][..]).unwrap();
    mux.set_exif(&[][..]).unwrap();
    mux.set_xmp(&[][..]).unwrap();
    assert_eq!(
        (mux.icc_profile(), mux.exif(), mux.xmp()),
        (None, None, None)
    );
    // The alpha of a lossy image needs the extended format.
    assert!(mux.to_bytes().unwrap() == plain);
}

/// They say as much as chunks that are not there, but stay in the file.
#[test]
fn empty_chunks_are_none() {
    let options = EncodeOptions::lossless().with_xmp(b"x");
    let mut file = still(4, 4, &options);
    // An XMP packet of one byte and its padding, at the end.
    file.truncate(file.len() - 10);
    file[20] |= 0x08 | 0x20;
    for tag in [b"ICCP", b"EXIF", b"XMP ", b"TEST"] {
        file.extend_from_slice(tag);
        file.extend_from_slice(&[0; 4]);
    }
    let size = file.len() as u32 - 8;
    file[4..8].copy_from_slice(&size.to_le_bytes());
    let mux = Mux::read(&file).unwrap();
    assert_eq!((mux.icc_profile(), mux.exif()), (None, None));
    assert_eq!((mux.xmp(), mux.unknown_chunk(VENDOR)), (None, None));
    let written = mux.to_bytes().unwrap();
    assert_eq!(written.len(), file.len());
}

#[test]
fn unknown_chunks_keep_their_place() {
    let file = lossless(4, 4);
    let mut mux = Mux::read(&file).unwrap();
    let other = FourCc(*b"MORE");
    mux.set_unknown_chunk(VENDOR, &b"one"[..]).unwrap();
    mux.set_unknown_chunk(other, &b"two"[..]).unwrap();
    mux.set_unknown_chunk(VENDOR, &b"three"[..]).unwrap();
    let file = mux.to_bytes().unwrap();
    let at = |what: &[u8]| file.windows(what.len()).position(|part| part == what);
    assert!(at(b"three").unwrap() < at(b"two").unwrap());
    assert_eq!(at(b"one"), None);

    let mut mux = Mux::read(&file).unwrap();
    assert_eq!(mux.unknown_chunk(VENDOR), Some(&b"three"[..]));
    mux.set_unknown_chunk(VENDOR, Vec::new()).unwrap();
    assert_eq!(mux.unknown_chunk(VENDOR), None);
    assert_eq!(mux.unknown_chunk(other), Some(&b"two"[..]));
    for tag in [
        b"VP8 ", b"VP8L", b"VP8X", b"ALPH", b"ANIM", b"ANMF", b"ICCP", b"EXIF", b"XMP ",
    ] {
        let error = mux.set_unknown_chunk(FourCc(*tag), &b"x"[..]);
        assert_eq!(error, Err(MuxError::ReservedChunk(FourCc(*tag))));
        assert_eq!(mux.unknown_chunk(FourCc(*tag)), None);
    }
}

#[test]
fn frames_read_back() {
    let (large, small) = (lossless(16, 12), lossless(5, 4));
    let frame = MuxFrame::new(&small, 70)
        .with_offset(8, 6)
        .with_blend(Blend::Replace)
        .with_dispose(Dispose::Background);
    let mut mux = Mux::new();
    assert_eq!((mux.num_frames(), mux.canvas_size()), (0, None));
    mux.push_frame(MuxFrame::new(&large, 40)).unwrap();
    mux.push_frame(frame.clone()).unwrap();
    assert_eq!(mux.canvas_size(), Some((16, 12)));
    assert_eq!(mux.loop_count(), LoopCount::Forever);
    assert_eq!(mux.background(), Rgba::new(255, 255, 255, 255));
    let times = LoopCount::Times(NonZeroU16::new(3).unwrap());
    let color = Rgba::new(1, 2, 3, 4);
    mux.set_loop_count(times);
    mux.set_background(color);
    mux.set_canvas_size(Some((20, 14))).unwrap();
    let file = mux.to_bytes().unwrap();

    let mut mux = Mux::read(&file).unwrap();
    assert_eq!((mux.num_frames(), mux.canvas_size()), (2, Some((20, 14))));
    assert_eq!((mux.loop_count(), mux.background()), (times, color));
    assert_eq!(mux.frame(1).unwrap(), frame);
    let first = mux.frame(0).unwrap();
    assert_eq!((first.x(), first.y(), first.duration_ms()), (0, 0, 40));
    assert_eq!(
        (first.blend(), first.dispose()),
        (Blend::Over, Dispose::None)
    );
    assert!(first.image() == large);

    let error = |index, num_frames| Err(MuxError::NoSuchFrame { index, num_frames });
    assert_eq!(mux.frame(2).map(|_| ()), error(2, 2));
    assert_eq!(mux.remove_frame(2), error(2, 2));
    mux.remove_frame(0).unwrap();
    assert_eq!(mux.remove_frame(1), error(1, 1));
    // The file read still has its canvas.
    assert_eq!(mux.canvas_size(), Some((20, 14)));
    mux.set_canvas_size(None).unwrap();
    // A lone frame is written as a still image, without its place.
    assert_eq!(mux.canvas_size(), Some((5, 4)));
    mux.remove_frame(0).unwrap();
    assert_eq!(mux.to_bytes(), Err(MuxError::NoImage));
}

/// An animation without parameters gets those that the accessors say.
#[test]
fn default_parameters_are_written() {
    let image = lossless(4, 4);
    let mut mux = Mux::new();
    for _ in 0..2 {
        mux.push_frame(MuxFrame::new(&image, 10)).unwrap();
    }
    let file = mux.to_bytes().unwrap();
    let mux = Mux::read(&file).unwrap();
    assert_eq!(mux.loop_count(), LoopCount::Forever);
    assert_eq!(mux.background(), Rgba::new(255, 255, 255, 255));
    let image = crate::read(&file, 1 << 10).unwrap();
    assert!(image.is_animated());
}

#[test]
fn an_image_takes_the_place_of_frames() {
    let (one, other) = (lossless(6, 4), lossless(10, 2));
    let mut mux = Mux::new();
    mux.push_frame(MuxFrame::new(&one, 10)).unwrap();
    mux.push_frame(MuxFrame::new(&one, 10)).unwrap();
    mux.set_canvas_size(Some((50, 50))).unwrap();
    for bad in [&b""[..], b"RIFF", b"no image"] {
        assert_eq!(mux.set_image(bad), Err(MuxError::InvalidImage));
        let frame = MuxFrame::new(bad, 10);
        assert_eq!(mux.push_frame(frame), Err(MuxError::InvalidImage));
    }
    assert_eq!((mux.num_frames(), mux.canvas_size()), (2, Some((50, 50))));
    mux.set_image(&other).unwrap();
    assert_eq!((mux.num_frames(), mux.canvas_size()), (1, Some((10, 2))));
    assert!(mux.to_bytes().unwrap() == other);
    let frame = MuxFrame::new(&one, 10);
    assert_eq!(mux.push_frame(frame), Err(MuxError::StillImage));
}

#[test]
fn what_cannot_be_written_is_named() {
    let image = lossless(6, 4);
    let mut mux = Mux::new();
    let mut push = |frame| mux.push_frame(frame);
    for (x, y) in [(1, 0), (0, 3), (1 << 24, 0), (0, 1 << 24)] {
        let frame = MuxFrame::new(&image, 10).with_offset(x, y);
        assert_eq!(push(frame), Err(MuxError::Offset { x, y }));
    }
    for duration_ms in [1 << 24, 1 << 32, u64::MAX] {
        let frame = MuxFrame::new(&image, duration_ms);
        assert_eq!(push(frame), Err(MuxError::Duration { duration_ms }));
    }
    push(MuxFrame::new(&image, 10)).unwrap();
    push(MuxFrame::new(&image, 10).with_offset(2, 0)).unwrap();

    for (width, height) in [(0, 4), (4, 0), ((1 << 24) + 1, 1), (1 << 16, 1 << 16)] {
        let error = Err(MuxError::CanvasSize { width, height });
        assert_eq!(mux.set_canvas_size(Some((width, height))), error);
    }
    mux.set_canvas_size(Some((7, 4))).unwrap();
    let error = Err(MuxError::FrameOutsideCanvas { index: 1 });
    assert_eq!(mux.to_bytes(), error);

    let mut mux = Mux::read(&image).unwrap();
    let (width, height) = (7, 4);
    mux.set_canvas_size(Some((width, height))).unwrap();
    assert_eq!(mux.to_bytes(), Err(MuxError::CanvasSize { width, height }));
    mux.set_canvas_size(None).unwrap();
    assert!(mux.to_bytes().unwrap() == image);
}

/// `file` with chunks after it, and the size of the whole in its header.
fn with_chunks(file: &[u8], chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut file = file.to_vec();
    for (tag, data) in chunks {
        assert_eq!(data.len() % 2, 0);
        file.extend_from_slice(*tag);
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(data);
    }
    let size = file.len() as u32 - 8;
    file[4..8].copy_from_slice(&size.to_le_bytes());
    file
}

fn refusal(file: &[u8]) -> MuxError {
    Mux::read(file).unwrap_err()
}

#[test]
fn files_cut_short_are_refused() {
    let file = lossless(6, 4);
    assert_eq!(refusal(b"no WebP file here"), MuxError::NotWebP);
    assert_eq!(refusal(b"RIFF\0\0\0\0WAVEfmt "), MuxError::NotWebP);
    for len in 0..file.len() {
        // The header of the image is complete at 20.
        let within = (len >= 20).then_some(FourCc(*b"VP8L"));
        let expected = MuxError::Truncated { within };
        assert_eq!(refusal(&file[..len]), expected, "{len} bytes");
    }
    let file = with_chunks(&file, &[(b"TEST", b"data")]);
    let within = |len: usize| refusal(&file[..file.len() - len]);
    let test = Some(FourCc(*b"TEST"));
    assert_eq!(within(1), MuxError::Truncated { within: test });
    assert_eq!(within(4), MuxError::Truncated { within: test });
    assert_eq!(within(5), MuxError::Truncated { within: None });
    assert_eq!(within(12), MuxError::Truncated { within: None });
}

#[test]
fn what_is_wrong_with_a_file_is_named() {
    let kind = |tag: &[u8; 4]| FourCc(*tag);
    let malformed = |file: &[u8], rule| {
        let error = refusal(file);
        assert_eq!(error, MuxError::Malformed(rule));
        let source = std::error::Error::source(&error).unwrap();
        assert_eq!(source.to_string(), rule.to_string());
    };
    malformed(b"RIFF\x04\0\0\0WEBP", Malformed::FileSize);

    let simple = lossless(6, 4);
    let with = |file: &[u8], at: usize, byte: u8| {
        let mut file = file.to_vec();
        file[at] = byte;
        file
    };
    let mut junk = simple.clone();
    junk[12..16].copy_from_slice(b"junk");
    malformed(&junk, Malformed::MisplacedChunk(kind(b"junk")));
    let signature = Malformed::Lossless(LosslessError::Signature);
    malformed(&with(&simple, 20, 0), signature);
    let version = Malformed::Lossless(LosslessError::Version);
    malformed(&with(&simple, 24, simple[24] | 0x20), version);
    // An image as long as the chunk says is not there: the file is, though.
    malformed(
        &with(&simple, 17, 0x7f),
        Malformed::ChunkSize(kind(b"VP8L")),
    );
    let exif = with_chunks(&simple, &[(b"EXIF", b"exif")]);
    malformed(&exif, Malformed::UndeclaredChunk(kind(b"EXIF")));
    let two = with_chunks(&simple, &[(b"VP8L", &simple[20..])]);
    malformed(&two, Malformed::MisplacedChunk(kind(b"VP8L")));
    let alpha = with_chunks(&simple, &[(b"ALPH", b"\0\0")]);
    malformed(&alpha, Malformed::MisplacedChunk(kind(b"ALPH")));

    let extended = still(6, 4, &EncodeOptions::lossless().with_exif(b"exif"));
    let flags = extended[20];
    let undeclared = Malformed::UndeclaredChunk;
    malformed(
        &with(&extended, 20, flags & !0x08),
        undeclared(kind(b"EXIF")),
    );
    malformed(
        &with(&extended, 20, flags & !0x10),
        undeclared(kind(b"VP8L")),
    );
    let missing = Malformed::MissingChunk;
    malformed(&with(&extended, 20, flags | 0x20), missing(kind(b"ICCP")));
    malformed(&with(&extended, 20, flags | 0x02), missing(kind(b"ANIM")));
    malformed(&with(&extended, 24, 6), Malformed::ImageSize);
    let twice = with_chunks(&extended, &[(b"EXIF", b"exif")]);
    malformed(&twice, Malformed::DuplicateChunk(kind(b"EXIF")));
    let size = extended.len() - 8;
    malformed(
        &with(&extended, size, 6),
        Malformed::ChunkSize(kind(b"EXIF")),
    );

    let lossy = encode_rgba8(vec![255; 96], 6, 4, &EncodeOptions::lossy(50.0)).unwrap();
    let unsupported = |file: &[u8], what| {
        assert_eq!(refusal(file), MuxError::Unsupported(what));
    };
    unsupported(&with(&lossy, 20, lossy[20] | 1), Unsupported::InterFrame);
    unsupported(
        &with(&lossy, 20, lossy[20] & !0x10),
        Unsupported::HiddenFrame,
    );
    malformed(&with(&lossy, 23, 0), Malformed::Vp8(Vp8Error::Signature));
    malformed(&with(&lossy, 22, 0xff), Malformed::Vp8(Vp8Error::TooShort));
}

/// A still image after the frames of an animation is read, as by libwebp, and
/// cannot be written.
#[test]
fn a_still_among_frames_is_not_written() {
    let image = lossless(6, 4);
    let mut mux = Mux::new();
    mux.push_frame(MuxFrame::new(&image, 10)).unwrap();
    mux.push_frame(MuxFrame::new(&image, 10)).unwrap();
    let file = with_chunks(&mux.to_bytes().unwrap(), &[(b"VP8L", &image[20..])]);
    let rule = Malformed::MisplacedChunk(FourCc(*b"VP8L"));
    let error = Mux::read(&file).unwrap().to_bytes();
    assert_eq!(error, Err(MuxError::Malformed(rule)));
}
