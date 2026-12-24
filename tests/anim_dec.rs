//! Compares the canvases of animations with those of libwebp's
//! `WebPAnimDecoder`, byte for byte.

use std::io::Cursor;

use libwebp_oracle::mux::{self as oracle, AnimDecoder, Frame, Parts};
use webp_turbo::{DecodingError, WebPDecoder};

/// Numbers with a fixed seed.
struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Rng {
        Rng(0x9e37_79b9 ^ (seed + 1))
    }

    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next() >> 8) % n
    }

    fn one_in(&mut self, n: u32) -> bool {
        self.below(n) == 0
    }

    /// A colour channel or an alpha, often at an end of the range.
    fn channel(&mut self) -> u32 {
        match self.below(8) {
            0 => 0,
            1 => 255,
            _ => self.below(256),
        }
    }

    fn argb(&mut self, alpha: u32) -> u32 {
        alpha << 24 | self.channel() << 16 | self.channel() << 8 | self.channel()
    }
}

/// Every canvas of a file, against libwebp's. Where the file is said to have no
/// alpha, this crate gives RGB. Returns how many canvases there were.
fn check(file: &[u8], what: &str) -> u32 {
    let mut expected = AnimDecoder::new(file).unwrap_or_else(|| panic!("{what}: libwebp refuses"));
    let mut decoder = WebPDecoder::new(Cursor::new(file)).unwrap();
    assert_eq!(decoder.dimensions(), expected.dimensions(), "{what}");
    assert_eq!(decoder.num_frames(), expected.num_frames(), "{what}");
    let channels = if decoder.has_alpha() { 4 } else { 3 };
    let mut canvas = vec![0; decoder.output_buffer_size().unwrap()];

    let mut last_time = 0;
    let mut first = Vec::new();
    for n in 0..decoder.num_frames() {
        let duration = decoder.read_frame(&mut canvas).unwrap();
        let (pixels, time) = expected.next_frame().unwrap();
        assert_eq!(duration as i32, time - last_time, "{what}, frame {n}");
        last_time = time;
        let pairs = canvas
            .chunks_exact(channels)
            .zip(pixels.as_chunks::<4>().0)
            .enumerate();
        for (i, (actual, expected)) in pairs {
            let x = i % decoder.dimensions().0 as usize;
            let y = i / decoder.dimensions().0 as usize;
            assert_eq!(actual, &expected[..channels], "{what}, frame {n}, {x},{y}");
        }
        if n == 0 {
            first.clone_from(&canvas);
        }
    }
    assert!(expected.next_frame().is_none(), "{what}");
    let end = decoder.read_frame(&mut canvas);
    assert!(matches!(end, Err(DecodingError::NoMoreFrames)), "{what}");

    decoder.read_image(&mut canvas).unwrap();
    assert!(canvas == first, "{what}: the image is not the first frame");
    decoder.reset_animation();
    decoder.read_frame(&mut canvas).unwrap();
    assert!(canvas == first, "{what}: the first frame changes");
    decoder.num_frames()
}

/// A still lossless file that keeps the colours of transparent pixels.
fn lossless(width: u32, height: u32, argb: &[u32]) -> Vec<u8> {
    let mut config = libwebp_oracle::config();
    config.lossless = 1;
    config.exact = 1;
    config.method = 0;
    config.quality = 0.;
    oracle::encode_argb(&config, width, height, argb).unwrap()
}

fn lossy(width: u32, height: u32, argb: &[u32]) -> Vec<u8> {
    let mut config = libwebp_oracle::config();
    config.method = 0;
    config.exact = 1;
    oracle::encode_argb(&config, width, height, argb).unwrap()
}

/// The VP8L data of a still file, with the bit cleared that says there is alpha.
fn without_alpha_bit(still: &[u8]) -> Vec<u8> {
    assert_eq!(&still[12..16], b"VP8L");
    let mut data = still[20..].to_vec();
    assert_eq!(data[0], 0x2f);
    data[4] &= !0x10;
    data
}

fn frame(bitstream: Vec<u8>) -> Frame {
    Frame {
        bitstream,
        x_offset: 0,
        y_offset: 0,
        duration: 40,
        dispose_background: false,
        no_blend: false,
        in_animation: true,
    }
}

/// An animation with a background colour, which is not to be seen anywhere.
fn animation(canvas: (u32, u32), frames: Vec<Frame>) -> Vec<u8> {
    let parts = Parts {
        frames,
        anim_params: Some((0xA012_3456, 0)),
        canvas: Some((canvas.0 as i32, canvas.1 as i32)),
        ..Parts::default()
    };
    oracle::assemble(&parts).unwrap()
}

#[test]
fn animations_in_the_tree_match_libwebp() {
    let mut paths: Vec<_> = std::fs::read_dir("tests/images/animated")
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "webp")
        })
        .collect();
    paths.sort();
    assert!(paths.len() >= 4);
    for path in paths {
        let file = std::fs::read(&path).unwrap();
        assert!(check(&file, &path.display().to_string()) > 1);
    }
}

/// Every alpha over every other, and then more on top of what that gives.
#[test]
fn every_pair_of_alphas_blends_as_in_libwebp() {
    for seed in 0..3 {
        let mut rng = Rng::new(seed);
        let mut picture = |alpha: fn(u32, u32) -> u32| {
            let pixels = (0..256 * 256).map(|i| rng.argb(alpha(i % 256, i / 256)));
            frame(lossless(256, 256, &pixels.collect::<Vec<_>>()))
        };
        let frames = vec![
            picture(|x, _| x),
            picture(|_, y| y),
            picture(|x, y| (x * 7 + y * 3) % 256),
            picture(|x, y| (x + y) / 2),
        ];
        check(&animation((256, 256), frames), &format!("seed {seed}"));
    }
}

/// The pixels of a frame: noise, areas of one kind, or soft edges.
fn picture(rng: &mut Rng, width: u32, height: u32) -> Vec<u32> {
    let kind = rng.below(5);
    let color = rng.argb(0);
    (0..width * height)
        .map(|i| {
            let (x, y) = (i % width, i / width);
            match kind {
                0 => {
                    let alpha = rng.channel();
                    rng.argb(alpha)
                }
                1 => rng.argb(255),
                // Transparent pixels with a colour.
                2 => rng.argb((x / 5 + y / 3) % 2 * 255),
                3 => color | (((x * 9 + y * 5) % 256) << 24),
                _ => {
                    let alpha = 1 + rng.below(20);
                    rng.argb(alpha)
                }
            }
        })
        .collect()
}

#[test]
fn composed_frames_match_libwebp() {
    // How often the previous frame was disposed of, and the frame was blended.
    let mut seen = [[0; 2]; 2];
    for seed in 0..150 {
        let mut rng = Rng::new(seed);
        let (width, height) = (2 + rng.below(50), 2 + rng.below(20));
        let mut frames: Vec<Frame> = Vec::new();
        for n in 0..8 {
            let (mut x, mut y, mut w, mut h) = (0, 0, width, height);
            if !rng.one_in(3) {
                x = rng.below(width) & !1;
                y = rng.below(height) & !1;
                w = 1 + rng.below(width - x);
                h = 1 + rng.below(height - y);
            }
            let pixels = picture(&mut rng, w, h);
            let bitstream = match rng.below(6) {
                0 => lossy(w, h, &pixels),
                1 => without_alpha_bit(&lossless(w, h, &pixels)),
                _ => lossless(w, h, &pixels),
            };
            let frame = Frame {
                bitstream,
                x_offset: x as i32,
                y_offset: y as i32,
                duration: 10 + n,
                dispose_background: rng.one_in(2),
                no_blend: rng.one_in(3),
                in_animation: true,
            };
            if let Some(previous) = frames.last() {
                seen[usize::from(previous.dispose_background)][usize::from(frame.no_blend)] += 1;
            }
            frames.push(frame);
        }
        check(&animation((width, height), frames), &format!("seed {seed}"));
    }
    assert!(seen.as_flattened().iter().all(|&n| n > 100), "{seen:?}");
}

/// Files that libwebp's own encoder makes, which picks the rectangles, the
/// blending and the disposal.
#[test]
fn encoded_animations_match_libwebp() {
    let (width, height) = (61, 43);
    for (minimize, mixed) in [(false, false), (true, false), (true, true)] {
        let mut options = oracle::anim_options();
        options.minimize_size = minimize.into();
        options.allow_mixed = mixed.into();
        let mut config = libwebp_oracle::config();
        config.lossless = i32::from(!mixed);
        config.method = 0;
        // A soft spot that moves over a translucent gradient.
        let canvases: Vec<Vec<u32>> = (0..6)
            .map(|n| {
                (0..width * height)
                    .map(|i| {
                        let (x, y) = ((i % width) as i32, (i / width) as i32);
                        let (dx, dy) = (x - 10 - 7 * n, y - 20);
                        let spot = (255 - 2 * (dx * dx + dy * dy)).max(0) as u32;
                        let alpha = spot.max((x * 2) as u32);
                        alpha << 24 | spot << 16 | (y as u32 * 5) << 8 | 90
                    })
                    .collect()
            })
            .collect();
        let pictures: Vec<_> = (canvases.iter().zip(0..))
            .map(|(argb, n)| (oracle::AnimPicture::Argb(argb), n * 50, Some(config)))
            .collect();
        let file = oracle::anim_encode(width, height, &options, &pictures, Some(300), &[]).unwrap();
        check(&file, &format!("minimize {minimize}, mixed {mixed}"));
    }
}

/// A background color that the caller sets is under everything.
#[test]
fn a_background_color_that_is_set_shows() {
    let mut spot = frame(lossless(1, 1, &[0]));
    spot.dispose_background = true;
    let file = animation((3, 1), vec![spot, frame(lossless(1, 1, &[0xFF01_0203]))]);
    let mut decoder = WebPDecoder::new(Cursor::new(&file[..])).unwrap();
    // As the file has it: blue, green, red and alpha.
    let hint = decoder.background_color_hint();
    assert_eq!(hint, Some([0x56, 0x34, 0x12, 0xA0]));
    let color = [9, 8, 7, 255];
    decoder.set_background_color(color).unwrap();
    let mut canvas = [0; 12];
    decoder.read_frame(&mut canvas).unwrap();
    assert_eq!(canvas, *[color; 3].as_flattened());
    decoder.read_frame(&mut canvas).unwrap();
    assert_eq!(canvas, *[[1, 2, 3, 255], color, color].as_flattened());
}
