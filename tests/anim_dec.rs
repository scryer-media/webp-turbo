//! Compares the canvases of animations with those of libwebp's
//! `WebPAnimDecoder`, byte for byte.

// libwebp, which these compare with, is not built for WebAssembly.
#![cfg(not(target_family = "wasm"))]

use libwebp_oracle::mux::{self as oracle, AnimDecoder, Frame, Parts};
use webp_turbo::{Animation, DecodeLimits, DecodeOptions, Rgba, read};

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

/// The frames of a file, as RGB if it says that there is no alpha.
fn open(file: &[u8]) -> Animation<'_> {
    let image = read(file, DecodeLimits::default()).unwrap();
    let options = DecodeOptions::new(image.native_format());
    image.animation(&options).unwrap()
}

/// Every canvas of a file, against libwebp's. Where the file is said to have no
/// alpha, this crate gives RGB. Returns how many canvases there were.
fn check(file: &[u8], what: &str) -> u32 {
    let mut expected = AnimDecoder::new(file).unwrap_or_else(|| panic!("{what}: libwebp refuses"));
    let image = read(file, DecodeLimits::default()).unwrap();
    let options = DecodeOptions::new(image.native_format());
    let mut animation = image.animation(&options).unwrap();
    let size = (image.width(), image.height());
    assert_eq!(size, expected.dimensions(), "{what}");
    assert_eq!(animation.num_frames(), expected.num_frames(), "{what}");
    let channels = if image.has_alpha() { 4 } else { 3 };
    let mut canvas = vec![0; animation.output_size().len];

    let mut last_time = 0;
    let mut first = Vec::new();
    for n in 0..animation.num_frames() {
        let frame = animation.next_frame(&mut canvas).unwrap().unwrap();
        let (pixels, time) = expected.next_frame().unwrap();
        assert_eq!(frame.index, n);
        assert_eq!(frame.timestamp_ms, last_time as u64, "{what}, frame {n}");
        let duration = frame.duration_ms as i32;
        assert_eq!(duration, time - last_time, "{what}, frame {n}");
        last_time = time;
        let pairs = canvas
            .chunks_exact(channels)
            .zip(pixels.as_chunks::<4>().0)
            .enumerate();
        for (i, (actual, expected)) in pairs {
            let (x, y) = (i % size.0 as usize, i / size.0 as usize);
            assert_eq!(actual, &expected[..channels], "{what}, frame {n}, {x},{y}");
        }
        if n == 0 {
            first.clone_from(&canvas);
        }
    }
    assert!(expected.next_frame().is_none(), "{what}");
    let last = canvas.clone();
    assert_eq!(animation.next_frame(&mut canvas), Ok(None), "{what}");
    assert!(canvas == last, "{what}: the canvas after the last frame");

    let still = image.to_pixels(&options).unwrap();
    assert!(still == first, "{what}: the image is not the first frame");
    animation.rewind();
    animation.next_frame(&mut canvas).unwrap();
    assert!(canvas == first, "{what}: the first frame changes");
    animation.num_frames()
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

/// Random frames of files that say they have no alpha. The pixels of some have,
/// all the same.
fn without_alpha(rng: &mut Rng, (width, height): (u32, u32), lying: bool) -> Vec<Frame> {
    (0..8)
        .map(|_| {
            let (mut x, mut y, mut w, mut h) = (0, 0, width, height);
            if rng.one_in(2) {
                x = rng.below(width) & !1;
                y = rng.below(height) & !1;
                w = 1 + rng.below(width - x);
                h = 1 + rng.below(height - y);
            }
            let mut pixels = picture(rng, w, h);
            let bitstream = if lying && rng.one_in(6) {
                without_alpha_bit(&lossless(w, h, &pixels))
            } else {
                pixels.iter_mut().for_each(|argb| *argb |= 0xff << 24);
                if rng.one_in(2) {
                    lossy(w, h, &pixels)
                } else {
                    lossless(w, h, &pixels)
                }
            };
            Frame {
                x_offset: x as i32,
                y_offset: y as i32,
                dispose_background: rng.one_in(2),
                no_blend: rng.one_in(3),
                ..frame(bitstream)
            }
        })
        .collect()
}

#[test]
fn frames_without_alpha_match_libwebp() {
    for seed in 0..150 {
        let mut rng = Rng::new(seed);
        let size = (2 + rng.below(50), 2 + rng.below(20));
        let file = animation(size, without_alpha(&mut rng, size, seed % 3 != 0));
        assert!(!read(&file, DecodeLimits::default()).unwrap().has_alpha());
        check(&file, &format!("seed {seed}"));
    }
}

/// Going back to the first frame after any other gives the same frames again.
#[test]
fn an_animation_can_be_rewound_after_any_frame() {
    for seed in 0..60 {
        let mut rng = Rng::new(seed);
        let size = (2 + rng.below(30), 2 + rng.below(20));
        let file = animation(size, without_alpha(&mut rng, size, true));
        let frames = canvases(&file);
        let mut animation = open(&file);
        let mut canvas = vec![0; animation.output_size().len];
        for n in 0..=frames.len() {
            for (i, frame) in frames[..n].iter().enumerate() {
                animation.next_frame(&mut canvas).unwrap().unwrap();
                assert!(&canvas == frame, "seed {seed}, frame {i} of {n}");
            }
            animation.rewind();
        }
    }
}

fn canvases(file: &[u8]) -> Vec<Vec<u8>> {
    let mut animation = open(file);
    let mut canvas = vec![0; animation.output_size().len];
    let mut canvases = Vec::new();
    while animation.next_frame(&mut canvas).unwrap().is_some() {
        canvases.push(canvas.clone());
    }
    canvases
}

/// Cuts the image of frame `n` in half. The sizes in the file stay consistent.
fn cut_frame(file: &[u8], n: usize) -> Vec<u8> {
    let mut file = file.to_vec();
    let read = |file: &[u8], at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap());
    let next = |file: &[u8], at: usize| at + 8 + read(file, at + 4).next_multiple_of(2) as usize;
    let mut at = 12;
    let mut frame = 0;
    while &file[at..at + 4] != b"ANMF" || frame < n {
        frame += usize::from(&file[at..at + 4] == b"ANMF");
        at = next(&file, at);
    }
    let end = next(&file, at);
    let mut image = at + 24;
    while next(&file, image) < end {
        image = next(&file, image);
    }
    let size = read(&file, image + 4);
    let new_size = size / 4 * 2;
    let cut = end as u32 - (image as u32 + 8 + new_size);
    for (at, size) in [
        (4, read(&file, 4) - cut),
        (at + 4, read(&file, at + 4) - cut),
        (image + 4, new_size),
    ] {
        file[at..at + 4].copy_from_slice(&size.to_le_bytes());
    }
    file.drain(end - cut as usize..end);
    file
}

/// The buffer has the last canvas after a damaged frame, whatever the decoder
/// kept of it.
#[test]
fn a_damaged_frame_leaves_the_last_canvas() {
    let mut damaged = 0;
    for seed in 0..60 {
        let mut rng = Rng::new(seed);
        let size = (20 + rng.below(30), 20 + rng.below(20));
        let mut frames = without_alpha(&mut rng, size, seed % 2 == 0);
        if seed % 4 == 1 {
            // An RGBA canvas.
            let pixels = picture(&mut rng, size.0, size.1);
            frames[3].bitstream = lossless(size.0, size.1, &pixels);
            (frames[3].x_offset, frames[3].y_offset) = (0, 0);
        }
        let file = animation(size, frames);
        let expected = canvases(&file);
        for n in 1..expected.len() {
            let cut = cut_frame(&file, n);
            let mut animation = open(&cut);
            let mut canvas = vec![0; animation.output_size().len];
            for expected in &expected[..n] {
                animation.next_frame(&mut canvas).unwrap().unwrap();
                assert!(&canvas == expected, "seed {seed}, before {n}");
            }
            for _ in 0..2 {
                if animation.next_frame(&mut canvas).is_ok() {
                    break;
                }
                damaged += 1;
                assert!(canvas == expected[n - 1], "seed {seed}, damaged {n}");
            }
        }
    }
    assert!(damaged > 400, "{damaged}");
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
    let animation = open(&file);
    assert_eq!(animation.background(), Rgba::new(0x12, 0x34, 0x56, 0xA0));
    let color = [9, 8, 7, 255];
    let mut animation = animation.with_background(color.into());
    let mut canvas = [0; 12];
    animation.next_frame(&mut canvas).unwrap();
    assert_eq!(canvas, *[color; 3].as_flattened());
    animation.next_frame(&mut canvas).unwrap();
    assert_eq!(canvas, *[[1, 2, 3, 255], color, color].as_flattened());
}

/// The canvas color is also under pixels that have alpha in a file that says it has
/// none. libwebp has no such setting, so this follows the frames one by one.
#[test]
fn a_background_color_is_under_every_frame() {
    // How often a whole frame is on the canvas of the last one.
    let mut seen = 0;
    for seed in 0..300 {
        let mut rng = Rng::new(seed);
        let (width, height) = (2 + rng.below(20), 2 + rng.below(20));
        let mut frames = Vec::new();
        let mut pictures = Vec::new();
        for _ in 0..8 {
            let (mut x, mut y, mut w, mut h) = (0, 0, width, height);
            if rng.one_in(4) {
                x = rng.below(width) & !1;
                y = rng.below(height) & !1;
                w = 1 + rng.below(width - x);
                h = 1 + rng.below(height - y);
            }
            let is_opaque = rng.one_in(2);
            let pixels: Vec<u32> = (0..w * h)
                .map(|_| {
                    let is_clear = !is_opaque && rng.one_in(2);
                    rng.argb(if is_clear { 0 } else { 255 })
                })
                .collect();
            frames.push(Frame {
                x_offset: x as i32,
                y_offset: y as i32,
                dispose_background: rng.one_in(3),
                no_blend: rng.one_in(4),
                ..frame(without_alpha_bit(&lossless(w, h, &pixels)))
            });
            pictures.push(((x, y, w, h), pixels));
        }
        let is_blended: Vec<_> = frames.iter().map(|frame| !frame.no_blend).collect();
        let is_disposed: Vec<_> = frames.iter().map(|f| f.dispose_background).collect();
        let file = animation((width, height), frames);
        assert!(!read(&file, DecodeLimits::default()).unwrap().has_alpha());

        let mut color = [0; 4];
        if !rng.one_in(3) {
            color = [rng.channel(), rng.channel(), rng.channel(), 255].map(|v| v as u8);
        }
        let mut decoder = open(&file).with_background(color.into());
        let mut actual = vec![0; decoder.output_size().len];
        let mut canvas = vec![[0; 3]; (width * height) as usize];
        // The area to clear before the next frame.
        let mut disposed = None;
        let mut was_key = true;
        for (n, ((x, y, w, h), pixels)) in pictures.into_iter().enumerate() {
            let [r, g, b, _] = color;
            if n == 0 {
                canvas.fill([r, g, b]);
            }
            let is_full = (w, h) == (width, height);
            let is_key = n == 0
                || is_full
                || disposed.is_some_and(|area| area == (0, 0, width, height) || was_key);
            if let Some((x, y, w, h)) = disposed {
                for y in y..y + h {
                    canvas[(y * width + x) as usize..][..w as usize].fill([r, g, b]);
                }
            }
            let blend = is_blended[n] && !(is_key && color == [0; 4]);
            seen += u32::from(color != [0; 4] && is_full && blend && n > 0 && disposed.is_none());
            for (i, argb) in (0..).zip(&pixels) {
                let (x, y) = (x + i % w, y + i / w);
                // Nothing is blended with an area that is cleared to nothing.
                let is_cleared = color == [0; 4]
                    && disposed.is_some_and(|(left, top, w, h)| {
                        (left..left + w).contains(&x) && (top..top + h).contains(&y)
                    });
                let [b, g, r, a] = argb.to_le_bytes();
                if a == 255 || !blend || is_cleared {
                    canvas[(y * width + x) as usize] = [r, g, b];
                }
            }
            disposed = is_disposed[n].then_some((x, y, w, h));
            was_key = is_key;

            decoder.next_frame(&mut actual).unwrap();
            assert!(actual == canvas.as_flattened(), "seed {seed}, frame {n}");
        }
    }
    assert!(seen > 100, "{seen}");
}
