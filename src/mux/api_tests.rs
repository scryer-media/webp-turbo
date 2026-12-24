//! The public container, whose files are those of the one it is made of.

use std::num::NonZeroU16;

use super::api::{Mux, MuxError, MuxFrame};
use super::internal::{Blend, Dispose};
use crate::decode::LoopCount;
use crate::error::FourCc;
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

#[test]
fn bad_files_are_refused() {
    let file = lossless(6, 4);
    let error = |file: &[u8]| Mux::read(file).unwrap_err();
    assert_eq!(error(b"no WebP file here"), MuxError::NotWebP);
    assert_eq!(error(b"RIFF\0\0\0\0WAVEfmt "), MuxError::NotWebP);
    for len in 0..file.len() {
        assert_eq!(error(&file[..len]), MuxError::Truncated, "{len} bytes");
    }
    let mut bad = file;
    bad[12..16].copy_from_slice(b"junk");
    assert_eq!(error(&bad), MuxError::Malformed);
}
