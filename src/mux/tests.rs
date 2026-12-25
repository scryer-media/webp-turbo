//! The container writer and reader against libwebp's.

use std::borrow::Cow;

use libwebp_oracle::Source;
use libwebp_oracle::mux as oracle;
use libwebp_oracle::sys::WebPMuxError;

use super::internal::Features;
use super::{AnimParams, Blend, Dispose, Frame, Mux, MuxError};
use crate::Rgba;
use crate::error::{FourCc, Malformed};

/// A small generator with a fixed seed.
pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn next(&mut self) -> u32 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as u32
    }

    pub(super) fn below(&mut self, limit: u32) -> u32 {
        self.next() % limit
    }
}

/// An encoded still image. The kinds are lossy, lossy with alpha, lossless,
/// and lossless with alpha.
fn still(width: u32, height: u32, kind: u32) -> Vec<u8> {
    let (lossless, alpha) = (kind >= 2, kind % 2 == 1);
    let mut rng = Rng(u64::from(width * 1000 + height * 10 + kind));
    let rgba: Vec<u8> = (0..width * height)
        .flat_map(|i| {
            let shade = (i % width * 200 / width) as u8;
            let a = if alpha { rng.below(256) as u8 } else { 255 };
            [shade, (i / width * 8) as u8, rng.below(32) as u8, a]
        })
        .collect();
    let mut config = libwebp_oracle::config();
    config.lossless = lossless.into();
    libwebp_oracle::encode(&config, width, height, Source::Rgba(&rgba)).unwrap()
}

fn to_ours(frame: &oracle::Frame) -> Frame<'_> {
    Frame {
        bitstream: Cow::Borrowed(&frame.bitstream),
        x_offset: frame.x_offset as u32,
        y_offset: frame.y_offset as u32,
        duration: frame.duration as u32,
        dispose: if frame.dispose_background {
            Dispose::Background
        } else {
            Dispose::None
        },
        blend: if frame.no_blend {
            Blend::Replace
        } else {
            Blend::Over
        },
    }
}

fn error_code(error: MuxError) -> WebPMuxError {
    match error {
        MuxError::NotFound => WebPMuxError::WEBP_MUX_NOT_FOUND,
        MuxError::InvalidArgument | MuxError::InvalidParts(_) => {
            WebPMuxError::WEBP_MUX_INVALID_ARGUMENT
        }
        MuxError::BadData(_) => WebPMuxError::WEBP_MUX_BAD_DATA,
        MuxError::NotEnoughData(_) => WebPMuxError::WEBP_MUX_NOT_ENOUGH_DATA,
        MuxError::OutOfMemory => WebPMuxError::WEBP_MUX_MEMORY_ERROR,
    }
}

/// The calls that [`oracle::assemble`] makes, in its order.
fn assemble(parts: &oracle::Parts) -> Result<Vec<u8>, MuxError> {
    let mut mux = Mux::new();
    if let Some(image) = &parts.image {
        mux.set_image(&image[..])?;
    }
    for frame in &parts.frames {
        mux.push_frame(to_ours(frame))?;
    }
    for (fourcc, data) in &parts.chunks {
        mux.set_chunk(*fourcc, &data[..])?;
    }
    if let Some((bgcolor, loop_count)) = parts.anim_params {
        mux.set_animation_params(AnimParams {
            background: Rgba::from_file(bgcolor.to_le_bytes()),
            loop_count: loop_count as u16,
        });
    }
    if let Some((width, height)) = parts.canvas {
        mux.set_canvas_size(width as u32, height as u32)?;
    }
    mux.assemble()
}

/// Compares the file, or the error, and returns the file.
fn compare(name: &str, parts: &oracle::Parts) -> Option<Vec<u8>> {
    let ours = assemble(parts).map_err(error_code);
    let theirs = oracle::assemble(parts);
    assert!(ours == theirs, "{name}: {ours:?} is not {theirs:?}");
    ours.ok()
}

fn frame(bitstream: Vec<u8>, x_offset: i32, y_offset: i32, duration: i32) -> oracle::Frame {
    oracle::Frame {
        bitstream,
        x_offset,
        y_offset,
        duration,
        dispose_background: false,
        no_blend: false,
        in_animation: true,
    }
}

#[test]
fn stills_with_every_mix_of_metadata_match_libwebp() {
    // Odd and even lengths, for the padding.
    let metadata = [
        (*b"ICCP", vec![1; 5]),
        (*b"EXIF", vec![2; 6]),
        (*b"XMP ", vec![3; 7]),
        (*b"ABCD", vec![4; 3]),
        (*b"ICCP", Vec::new()),
    ];
    for kind in 0..4 {
        let image = still(19, 12, kind);
        for mask in 0..1u32 << metadata.len() {
            let chunks = (0..metadata.len()).filter(|i| mask >> i & 1 != 0);
            let parts = oracle::Parts {
                image: Some(image.clone()),
                chunks: chunks.map(|i| metadata[i].clone()).collect(),
                ..oracle::Parts::default()
            };
            let name = format!("kind {kind} metadata {mask:05b}");
            assert!(compare(&name, &parts).is_some());
        }
    }
}

#[test]
fn animations_match_libwebp() {
    let mut rng = Rng(7);
    for case in 0..60 {
        let count = 1 + rng.below(5);
        let frames = (0..count).map(|_| {
            let (width, height) = (1 + rng.below(20), 1 + rng.below(20));
            let kind = rng.below(4);
            let mut frame = frame(
                still(width, height, kind),
                rng.below(9) as i32,
                rng.below(9) as i32,
                rng.below(1 << 24) as i32,
            );
            frame.dispose_background = rng.below(2) == 0;
            frame.no_blend = rng.below(2) == 0;
            frame
        });
        let mut parts = oracle::Parts {
            frames: frames.collect(),
            ..oracle::Parts::default()
        };
        if rng.below(4) != 0 {
            parts.anim_params = Some((rng.next(), rng.below(1 << 16) as i32));
        }
        // Sometimes too small, or exactly the size of a lone frame.
        parts.canvas = match rng.below(4) {
            0 => None,
            1 => Some((12, 12)),
            2 => Some((19, 19)),
            _ => Some((40, 30)),
        };
        if rng.below(3) == 0 {
            parts.chunks.push((*b"EXIF", vec![9; 11]));
        }
        compare(&format!("case {case}"), &parts);
    }
}

#[test]
fn a_lone_frame_that_covers_the_canvas_becomes_a_still() {
    let parts = |canvas| oracle::Parts {
        frames: vec![frame(still(8, 6, 2), 0, 0, 100)],
        anim_params: Some((0, 3)),
        canvas,
        ..oracle::Parts::default()
    };
    let covers = compare("covers", &parts(Some((8, 6)))).unwrap();
    assert_eq!(covers, still(8, 6, 2));
    assert_eq!(compare("no canvas", &parts(None)).unwrap(), covers);
    let within = compare("within", &parts(Some((9, 6)))).unwrap();
    assert_eq!(&within[12..16], b"VP8X");
}

#[test]
fn refusals_match_libwebp() {
    let image = still(8, 6, 0);
    let cases: [(&str, oracle::Parts); 9] = [
        ("nothing", oracle::Parts::default()),
        (
            "a frame after a still",
            oracle::Parts {
                image: Some(image.clone()),
                frames: vec![frame(image.clone(), 0, 0, 1)],
                ..oracle::Parts::default()
            },
        ),
        (
            "an offset out of range",
            oracle::Parts {
                frames: vec![frame(image.clone(), 1 << 24, 0, 1)],
                ..oracle::Parts::default()
            },
        ),
        (
            "a duration out of range",
            oracle::Parts {
                frames: vec![frame(image.clone(), 0, 0, 1 << 24)],
                ..oracle::Parts::default()
            },
        ),
        (
            "frames with no animation parameters",
            oracle::Parts {
                frames: vec![frame(image.clone(), 0, 0, 1); 2],
                ..oracle::Parts::default()
            },
        ),
        (
            "a canvas with one zero side",
            oracle::Parts {
                image: Some(image.clone()),
                canvas: Some((0, 4)),
                ..oracle::Parts::default()
            },
        ),
        (
            "a second undefined chunk",
            oracle::Parts {
                image: Some(image.clone()),
                chunks: vec![(*b"ABCD", vec![1]), (*b"EFGH", vec![2])],
                ..oracle::Parts::default()
            },
        ),
        (
            "an image set as metadata",
            oracle::Parts {
                image: Some(image.clone()),
                chunks: vec![(*b"ALPH", vec![1])],
                ..oracle::Parts::default()
            },
        ),
        (
            "bytes that are no image",
            oracle::Parts {
                image: Some(vec![7; 40]),
                ..oracle::Parts::default()
            },
        ),
    ];
    for (name, parts) in &cases {
        assert_eq!(compare(name, parts), None, "{name}");
    }
}

/// Reads with both, and compares what is found and what is written back.
fn compare_read(name: &str, file: &[u8]) -> bool {
    let theirs = oracle::read(file);
    let ours = Mux::read(file).ok();
    assert_eq!(ours.is_some(), theirs.is_some(), "{name}");
    let (Some(mut ours), Some(theirs)) = (ours, theirs) else {
        return false;
    };
    let (width, height) = ours.canvas_size().unwrap();
    assert_eq!((width as i32, height as i32), theirs.canvas, "{name}");
    assert_eq!(ours.features().unwrap().0, theirs.flags, "{name}");
    let params = ours.animation_params().ok();
    assert_eq!(
        params.map(|p| (
            u32::from_le_bytes(p.background.to_file()),
            i32::from(p.loop_count)
        )),
        theirs.anim_params,
        "{name}"
    );
    assert_eq!(ours.num_images(), theirs.frames.len(), "{name}");
    for (index, frame) in theirs.frames.iter().enumerate() {
        assert_eq!(ours.frame(index).unwrap(), to_ours(frame), "{name}");
    }
    // libwebp asserts on a still image beside a frame.
    let frames = theirs.frames.iter().filter(|f| f.in_animation).count();
    if frames == 0 || frames == theirs.frames.len() {
        assert_eq!(
            ours.assemble().map_err(error_code),
            oracle::remux(file).unwrap(),
            "{name}"
        );
    }
    true
}

fn sample_files() -> Vec<Vec<u8>> {
    let mut files: Vec<Vec<u8>> = (0..4).map(|kind| still(9, 7, kind)).collect();
    files.push(
        oracle::assemble(&oracle::Parts {
            image: Some(still(9, 7, 1)),
            chunks: vec![
                (*b"ICCP", vec![1; 5]),
                (*b"EXIF", vec![2; 6]),
                (*b"XMP ", vec![3; 7]),
                (*b"ABCD", vec![4; 3]),
            ],
            ..oracle::Parts::default()
        })
        .unwrap(),
    );
    files.push(
        oracle::assemble(&oracle::Parts {
            frames: (0..4)
                .map(|kind| frame(still(5, 4, kind), 2 * kind as i32, 2, 40))
                .collect(),
            chunks: vec![(*b"EXIF", vec![2; 3])],
            anim_params: Some((0x1122_3344, 5)),
            canvas: Some((16, 16)),
            ..oracle::Parts::default()
        })
        .unwrap(),
    );
    files
}

#[test]
fn files_read_back_as_libwebp_reads_them() {
    for (index, file) in sample_files().iter().enumerate() {
        assert!(compare_read(&format!("file {index}"), file));
        let mut longer = file.clone();
        longer.extend_from_slice(b"trailing bytes");
        assert!(compare_read(&format!("file {index} longer"), &longer));
    }
}

#[test]
fn metadata_reads_back() {
    let file = &sample_files()[4];
    let mux = Mux::read(file).unwrap();
    assert_eq!(mux.chunk(*b"ICCP"), Ok(&[1; 5][..]));
    assert_eq!(mux.chunk(*b"ABCD"), Ok(&[4; 3][..]));
    assert_eq!(mux.chunk(*b"NONE"), Err(MuxError::NotFound));
    assert_eq!(mux.chunk(*b"VP8 "), Err(MuxError::InvalidArgument));
    let all = Features::ICCP | Features::EXIF | Features::XMP | Features::ALPHA;
    assert_eq!(mux.features().unwrap().0, all);
}

#[test]
fn damaged_files_are_judged_as_libwebp_judges_them() {
    let mut rng = Rng(11);
    let mut accepted = 0;
    for (index, file) in sample_files().iter().enumerate() {
        for length in 0..file.len() {
            compare_read(&format!("file {index} cut to {length}"), &file[..length]);
        }
        for case in 0..400 {
            let mut damaged = file.clone();
            for _ in 0..1 + rng.below(3) {
                // Mostly in the headers, where the structure is.
                let limit = if rng.below(2) == 0 { 64 } else { file.len() };
                let at = rng.below(limit.min(file.len()) as u32) as usize;
                damaged[at] = match rng.below(3) {
                    0 => rng.below(256) as u8,
                    1 => damaged[at] ^ (1 << rng.below(8)),
                    _ => [0, 0xff][rng.below(2) as usize],
                };
            }
            accepted += u32::from(compare_read(&format!("file {index} case {case}"), &damaged));
        }
    }
    assert!(accepted > 0);
}

#[test]
fn a_still_beside_a_frame_is_refused_not_written() {
    let animation = &sample_files()[5];
    let image = still(16, 16, 2);
    let mut file = animation.clone();
    file.extend_from_slice(&image[12..]);
    let size = file.len() as u32 - 8;
    file[4..8].copy_from_slice(&size.to_le_bytes());
    let mut mux = Mux::read(&file).unwrap();
    assert_eq!(mux.num_images(), 5);
    let misplaced = Malformed::MisplacedChunk(FourCc(*b"VP8L"));
    assert_eq!(mux.assemble(), Err(MuxError::InvalidParts(misplaced)));
}

/// An image or chunk that is refused does not take the place of what is there.
#[test]
fn a_refused_change_leaves_the_container() {
    let animation = &sample_files()[5];
    let mut mux = Mux::read(animation).unwrap();
    mux.set_chunk(*b"JUNK", &b"kept"[..]).unwrap();
    let before = mux.clone().assemble().unwrap();
    for bad in [&b""[..], b"RIFF", b"no image"] {
        mux.set_image(bad).unwrap_err();
    }
    mux.set_chunk(*b"MORE", &b"lost"[..]).unwrap_err();
    mux.set_chunk(*b"VP8 ", &b"lost"[..]).unwrap_err();
    assert_eq!(mux.assemble().unwrap(), before);
}

/// What follows the image in a frame is after the image of the file once the
/// frame is written as a still. It is the file's when that is read, and makes
/// it an extended one.
#[test]
fn a_chunk_in_a_lone_frame_is_kept_as_libwebp_keeps_it() {
    let image = still(16, 16, 2);
    let mut frame = vec![0; 16];
    frame[6] = 15;
    frame[9] = 15;
    frame.extend_from_slice(&image[12..]);
    frame.extend_from_slice(b"abcd\x02\0\0\0xy");
    let mut chunks = b"WEBPVP8X\x0a\0\0\0\x02\0\0\0\x0f\0\0\x0f\0\0".to_vec();
    chunks.extend_from_slice(b"ANIM\x06\0\0\0\0\0\0\0\0\0ANMF");
    chunks.extend_from_slice(&(frame.len() as u32).to_le_bytes());
    chunks.extend_from_slice(&frame);
    let mut file = b"RIFF".to_vec();
    file.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    file.extend_from_slice(&chunks);

    let mut written = Vec::new();
    for _ in 0..3 {
        let ours = Mux::read(&file).unwrap().assemble().unwrap();
        assert!(ours == oracle::remux(&file).unwrap().unwrap());
        written.push(ours.clone());
        file = ours;
    }
    assert_eq!(written[0].len() + 18, written[1].len());
    assert!(written[1] == written[2]);
}
