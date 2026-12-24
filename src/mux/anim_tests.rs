//! The animation encoder against libwebp's, with libwebp's still encoder in
//! both, so that every difference is in the choice of frames.

use std::borrow::Cow;

use libwebp_oracle::Yuva;
use libwebp_oracle::mux as oracle;
use libwebp_oracle::mux::AnimPicture;

use super::anim::refine_rect;
use super::tests::Rng;
use super::{AnimEncodeError, AnimEncoder, AnimEncoderOptions, AnimParams, Mux};
use crate::Rgba;
use crate::enc::test_util::to_libwebp;
use crate::enc::{Config, ConfigField, EncodeError, Picture};
use crate::encoder::EncodingError;

fn encode(config: &Config, picture: Cow<'_, Picture>) -> Result<Vec<u8>, EncodeError> {
    assert_eq!(picture.argb_stride, picture.width);
    let (width, height) = (picture.width as u32, picture.height as u32);
    Ok(oracle::encode_argb(&to_libwebp(config), width, height, &picture.argb).unwrap())
}

fn argb_picture(width: u32, height: u32, argb: &[u32]) -> Picture {
    Picture {
        use_argb: true,
        width: width as usize,
        height: height as usize,
        argb: argb.to_vec(),
        argb_stride: width as usize,
        ..Picture::default()
    }
}

fn yuva_picture(yuva: &Yuva) -> Picture {
    Picture {
        use_argb: false,
        width: yuva.width as usize,
        height: yuva.height as usize,
        y: yuva.y.clone(),
        u: yuva.u.clone(),
        v: yuva.v.clone(),
        y_stride: yuva.width as usize,
        uv_stride: yuva.width.div_ceil(2) as usize,
        a: yuva.a.clone().unwrap_or_default(),
        a_stride: if yuva.a.is_some() {
            yuva.width as usize
        } else {
            0
        },
        ..Picture::default()
    }
}

/// An animation, with the timestamps and configuration of its pictures.
struct Animation {
    width: u32,
    height: u32,
    frames: Vec<(Vec<u32>, u32, Option<Config>)>,
    end: Option<u32>,
}

/// Encodes with both and compares the files. Returns ours.
fn compare(name: &str, animation: &Animation, options: AnimEncoderOptions) -> Vec<u8> {
    let Animation { width, height, .. } = *animation;

    let mut theirs = oracle::anim_options();
    theirs.anim_params.bgcolor = u32::from_le_bytes(options.params.background.to_file());
    theirs.anim_params.loop_count = options.params.loop_count.into();
    theirs.minimize_size = options.minimize_size.into();
    theirs.kmin = options.kmin as i32;
    theirs.kmax = options.kmax as i32;
    theirs.allow_mixed = options.allow_mixed.into();
    let pictures: Vec<_> = animation
        .frames
        .iter()
        .map(|(argb, timestamp, config)| {
            (
                AnimPicture::Argb(argb),
                *timestamp as i32,
                config.as_ref().map(to_libwebp),
            )
        })
        .collect();
    let end = animation.end.map(|end| end as i32);
    let chunks = [(*b"EXIF", &b"metadata"[..])];
    let theirs = oracle::anim_encode(width, height, &theirs, &pictures, end, &chunks).unwrap();

    let mut encoder = AnimEncoder::new(width as usize, height as usize, options, encode).unwrap();
    for (argb, timestamp, config) in &animation.frames {
        let picture = argb_picture(width, height, argb);
        encoder
            .add(picture.clone(), *timestamp, config.as_ref())
            .unwrap();
    }
    if let Some(end) = animation.end {
        encoder.end(end).unwrap();
    }
    encoder.set_chunk(*b"EXIF", b"metadata".to_vec()).unwrap();
    assert_eq!(encoder.chunk(*b"EXIF"), Ok(&b"metadata"[..]));
    let ours = encoder.assemble().unwrap();

    let first = ours.iter().zip(&theirs).position(|(a, b)| a != b);
    assert!(
        ours == theirs,
        "{name}: {} bytes, not {}, differing first at {first:?}",
        ours.len(),
        theirs.len()
    );
    ours
}

/// What the pictures of an animation look like.
#[derive(Clone, Copy, Debug)]
enum Scene {
    /// A sprite over a still opaque background.
    Sprite,
    /// A sprite over nothing, which leaves transparent pixels behind it.
    SpriteOnTransparent,
    /// The whole picture changes, a little.
    Drift,
    /// Any of the above, at random, and cuts.
    Mixed,
}

const SCENES: [Scene; 4] = [
    Scene::Sprite,
    Scene::SpriteOnTransparent,
    Scene::Drift,
    Scene::Mixed,
];

fn animation(scene: Scene, count: u32, config: &Config, rng: &mut Rng) -> Animation {
    let (width, height) = (25 + rng.below(24), 25 + rng.below(16));
    let mut base = rng.next();
    let mut frames = Vec::new();
    let mut timestamp = rng.below(100);
    for index in 0..count {
        let kind = match scene {
            Scene::Mixed => SCENES[rng.below(3) as usize],
            scene => scene,
        };
        if matches!(scene, Scene::Mixed) && rng.below(3) == 0 {
            base = rng.next();
        }
        // Repeats the last picture now and then.
        if index > 0 && rng.below(5) == 0 {
            let last: &(Vec<u32>, u32, Option<Config>) = frames.last().unwrap();
            frames.push((last.0.clone(), timestamp, Some(config.clone())));
            timestamp += rng.below(80);
            continue;
        }
        let (left, top) = (rng.below(width - 8), rng.below(height - 8));
        let (right, bottom) = (left + 3 + rng.below(20), top + 3 + rng.below(20));
        let translucent = rng.below(3) == 0;
        let argb = (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                let background = 0xff00_0000
                    | ((x * 5 + base % 64) & 0xff) << 16
                    | ((y * 6 + (base >> 8) % 64) & 0xff) << 8
                    | ((x + y) * 2 + (base >> 16) % 64) & 0xff;
                let inside = (left..right).contains(&x) && (top..bottom).contains(&y);
                match kind {
                    Scene::Drift => background ^ (rng.below(4) << 8 | rng.below(4)),
                    _ if inside && translucent => 0x80ff_2010 + (x << 8),
                    _ if inside => 0xff20_40f0 - (y << 1),
                    Scene::SpriteOnTransparent => (x & 1) * 0x0012_3456,
                    _ => background,
                }
            })
            .collect();
        frames.push((argb, timestamp, Some(config.clone())));
        timestamp += rng.below(80);
    }
    Animation {
        width,
        height,
        frames,
        end: (rng.below(2) == 0).then_some(timestamp),
    }
}

fn lossy(quality: f32) -> Config {
    Config {
        quality,
        method: 2,
        ..Config::default()
    }
}

fn lossless() -> Config {
    Config {
        lossless: true,
        method: 2,
        quality: 40.0,
        ..Config::default()
    }
}

#[test]
fn lossless_animations_match_libwebp() {
    let mut rng = Rng(21);
    for scene in SCENES {
        for exact in [false, true] {
            let config = Config {
                exact,
                ..lossless()
            };
            for case in 0..3 {
                let animation = animation(scene, 7, &config, &mut rng);
                let name = format!("{scene:?} exact {exact} case {case}");
                compare(&name, &animation, AnimEncoderOptions::default());
            }
        }
    }
}

#[test]
fn lossy_animations_match_libwebp() {
    let mut rng = Rng(22);
    for scene in SCENES {
        for quality in [0.0, 50.0, 75.0, 100.0] {
            let config = Config {
                autofilter: quality == 50.0,
                ..lossy(quality)
            };
            let animation = animation(scene, 7, &config, &mut rng);
            let name = format!("{scene:?} quality {quality}");
            compare(&name, &animation, AnimEncoderOptions::default());
        }
    }
}

#[test]
fn mixed_and_minimized_animations_match_libwebp() {
    let mut rng = Rng(23);
    for scene in SCENES {
        for config in [lossy(60.0), lossless()] {
            for (minimize_size, allow_mixed) in [(false, true), (true, false), (true, true)] {
                let options = AnimEncoderOptions {
                    minimize_size,
                    allow_mixed,
                    ..AnimEncoderOptions::default()
                };
                let animation = animation(scene, 6, &config, &mut rng);
                let lossless = config.lossless;
                let name = format!(
                    "{scene:?} lossless {lossless} minimize {minimize_size} mixed {allow_mixed}"
                );
                compare(&name, &animation, options);
            }
        }
    }
}

#[test]
fn key_frames_match_libwebp() {
    let mut rng = Rng(24);
    // Among them limits that need correcting.
    let limits = [
        (0, 0),
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 5),
        (0, 4),
        (9, 4),
        (1, 40),
    ];
    for (kmin, kmax) in limits {
        for (scene, config, allow_mixed) in [
            (Scene::Sprite, lossless(), false),
            (Scene::Mixed, lossless(), true),
            (Scene::SpriteOnTransparent, lossy(70.0), false),
            (Scene::Mixed, lossy(70.0), false),
        ] {
            let options = AnimEncoderOptions {
                params: AnimParams {
                    background: Rgba::new(0x20, 0x30, 0x40, 0x10),
                    loop_count: 3,
                },
                kmin,
                kmax,
                allow_mixed,
                ..AnimEncoderOptions::default()
            };
            let animation = animation(scene, 14, &config, &mut rng);
            let lossless = config.lossless;
            let name = format!("kmin {kmin} kmax {kmax} {scene:?} lossless {lossless}");
            compare(&name, &animation, options);
        }
    }
}

#[test]
fn a_configuration_per_picture_matches_libwebp() {
    let mut rng = Rng(25);
    for case in 0..6 {
        let mut animation = animation(Scene::Mixed, 8, &lossless(), &mut rng);
        for (_, _, config) in &mut animation.frames {
            *config = match rng.below(3) {
                0 => None,
                1 => Some(lossless()),
                _ => Some(lossy(rng.below(101) as f32)),
            };
        }
        let options = AnimEncoderOptions {
            kmin: 2,
            kmax: 4,
            ..AnimEncoderOptions::default()
        };
        compare(&format!("case {case}"), &animation, options);
    }
}

#[test]
fn single_frames_match_libwebp() {
    let mut rng = Rng(26);
    let mut stills = 0;
    for scene in [Scene::Sprite, Scene::SpriteOnTransparent] {
        for config in [lossless(), lossy(75.0)] {
            for allow_mixed in [false, true] {
                for count in 1..=2 {
                    let mut animation = animation(scene, 1, &config, &mut rng);
                    let mut again = animation.frames[0].clone();
                    again.1 += 50;
                    animation.frames.resize(count, again);
                    animation.end = None;
                    let options = AnimEncoderOptions {
                        allow_mixed,
                        ..AnimEncoderOptions::default()
                    };
                    let lossless = config.lossless;
                    let name =
                        format!("{scene:?} lossless {lossless} mixed {allow_mixed} count {count}");
                    let file = compare(&name, &animation, options);
                    stills += u32::from(!Mux::read(&file).unwrap().features().unwrap().animation());
                }
            }
        }
    }
    assert!(stills > 0);
}

#[test]
fn an_empty_first_picture_matches_libwebp() {
    for config in [lossless(), lossy(75.0)] {
        for count in 1..=3 {
            let frames = (0..count).map(|index| {
                let pixel = if index == 2 { 0xffff_0000 } else { 0 };
                (vec![pixel; 20 * 10], index * 40, Some(config.clone()))
            });
            let animation = Animation {
                width: 20,
                height: 10,
                frames: frames.collect(),
                end: Some(200),
            };
            let name = format!("lossless {} count {count}", config.lossless);
            compare(&name, &animation, AnimEncoderOptions::default());
        }
    }
}

#[test]
fn durations_too_long_for_one_frame_match_libwebp() {
    const STEP: u32 = (1 << 24) - 1;
    let mut rng = Rng(27);
    for config in [lossless(), lossy(75.0)] {
        for allow_mixed in [false, true] {
            for (kmin, kmax) in [(8, 9), (1, 2), (0, 1)] {
                let mut animation = animation(Scene::Sprite, 3, &config, &mut rng);
                let still = animation.frames[0].0.clone();
                let next = animation.frames[2].0.clone();
                // Starts below zero, as libwebp sees it.
                animation.frames = [&still, &still, &still, &next, &still, &next]
                    .iter()
                    .enumerate()
                    .map(|(i, argb)| {
                        let timestamp = (i as u32 * STEP).wrapping_sub(3 * STEP);
                        ((*argb).clone(), timestamp, Some(config.clone()))
                    })
                    .collect();
                animation.end = Some(3 * STEP);
                let options = AnimEncoderOptions {
                    kmin,
                    kmax,
                    allow_mixed,
                    ..AnimEncoderOptions::default()
                };
                let lossless = config.lossless;
                let name = format!("lossless {lossless} mixed {allow_mixed} kmax {kmax}");
                compare(&name, &animation, options);
            }
        }
    }
}

fn random_yuva(width: u32, height: u32, alpha: bool, rng: &mut Rng) -> Yuva {
    let uv = (width.div_ceil(2) * height.div_ceil(2)) as usize;
    let mut plane = |len: usize| (0..len).map(|_| rng.below(256) as u8).collect::<Vec<_>>();
    let len = (width * height) as usize;
    Yuva {
        width,
        height,
        y: plane(len),
        u: plane(uv),
        v: plane(uv),
        a: alpha.then(|| plane(len)),
    }
}

#[test]
fn yuv_pictures_convert_as_libwebp_converts_them() {
    let mut rng = Rng(28);
    for width in 1..=9 {
        for height in 1..=6 {
            for alpha in [false, true] {
                let yuva = random_yuva(width, height, alpha, &mut rng);
                let options = AnimEncoderOptions::default();
                // Exact, so that the file holds every pixel as converted.
                let config = Config {
                    exact: true,
                    ..lossless()
                };
                let mut encoder =
                    AnimEncoder::new(width as usize, height as usize, options, encode).unwrap();
                encoder.add(yuva_picture(&yuva), 0, Some(&config)).unwrap();
                let theirs = oracle::anim_encode(
                    width,
                    height,
                    &oracle::anim_options(),
                    &[(AnimPicture::Yuva(&yuva), 0, Some(to_libwebp(&config)))],
                    None,
                    &[],
                );
                let ours = encoder.assemble().ok();
                assert!(ours == theirs, "{width}x{height} alpha {alpha}");
            }
        }
    }
}

#[test]
fn refined_rectangles_match_libwebp() {
    let mut rng = Rng(29);
    let (width, height) = (17, 13);
    let picture = |argb: &[u32]| argb_picture(width, height, argb);
    for case in 0..300 {
        let prev: Vec<u32> = (0..width * height)
            .map(|_| 0xff80_8080 + rng.below(3))
            .collect();
        let mut curr = prev.clone();
        for _ in 0..rng.below(4) {
            let at = rng.below(width * height) as usize;
            curr[at] ^= 1 << rng.below(32);
        }
        let mut side = || rng.below(20);
        let rect = (side(), side(), 1 + side(), 1 + side());
        let quality = side() as f32 * 5.0;
        for is_lossless in [true, false] {
            let theirs = oracle::refine_rect(
                (width, height),
                &prev,
                &curr,
                is_lossless,
                quality,
                (rect.0 as i32, rect.1 as i32, rect.2 as i32, rect.3 as i32),
            );
            let ours = refine_rect(
                &picture(&prev),
                &picture(&curr),
                is_lossless,
                quality,
                (
                    rect.0 as usize,
                    rect.1 as usize,
                    rect.2 as usize,
                    rect.3 as usize,
                ),
            );
            let ours = ours.map(|(x, y, w, h)| (x as i32, y as i32, w as i32, h as i32));
            assert_eq!(ours, theirs, "case {case} {rect:?} lossless {is_lossless}");
        }
    }
}

/// The largest difference that counts as none, at qualities among which are two
/// (2.25 and 30.25) where it depends on how often `31 * (1 - val) + val` is
/// rounded.
#[test]
fn the_allowed_difference_matches_libwebp() {
    for quality in [0.0, 0.25, 2.25, 6.25, 30.25, 75.0, 100.0] {
        for difference in 0..=40 {
            let prev = [0xff00_0000; 4];
            let curr = [0xff00_0000 + difference; 4];
            let theirs = oracle::refine_rect((2, 2), &prev, &curr, false, quality, (0, 0, 2, 2));
            let [prev, curr] = [prev, curr].map(|argb| argb_picture(2, 2, &argb));
            let ours = refine_rect(&prev, &curr, false, quality, (0, 0, 2, 2));
            let ours = ours.map(|(x, y, w, h)| (x as i32, y as i32, w as i32, h as i32));
            assert_eq!(ours, theirs, "{difference} at quality {quality}");
        }
    }
}

#[test]
fn misuse_is_an_error() {
    let options = AnimEncoderOptions::default();
    let new = |width, height| AnimEncoder::new(width, height, options, encode);
    assert!(matches!(new(0, 5), Err(AnimEncodeError::BadCanvas)));
    assert!(matches!(
        new(1 << 16, 1 << 16),
        Err(AnimEncodeError::BadCanvas)
    ));
    assert!(matches!(
        new(4, 4).unwrap().assemble(),
        Err(AnimEncodeError::NoFrames)
    ));

    let mut encoder = new(4, 4).unwrap();
    let picture = argb_picture(4, 4, &[0xff00_00ff; 16]);
    let small = argb_picture(4, 3, &[0; 12]);
    let mut short = picture.clone();
    short.argb.pop();
    for bad in [&small, &short] {
        assert!(matches!(
            encoder.add(bad.clone(), 0, None),
            Err(AnimEncodeError::BadPicture)
        ));
    }
    encoder.add(picture.clone(), 100, None).unwrap();
    assert!(matches!(
        encoder.add(picture.clone(), 99, None),
        Err(AnimEncodeError::BadTimestamp)
    ));
    let config = Config {
        quality: 101.0,
        ..Config::default()
    };
    assert!(matches!(
        encoder.add(picture.clone(), 100, Some(&config)),
        Err(AnimEncodeError::Encode(EncodingError::InvalidConfig(error)))
            if error.field() == ConfigField::Quality
    ));
    encoder.assemble().unwrap();
}

#[test]
fn a_picture_the_still_encoder_refuses_leaves_the_rest() {
    let blue = argb_picture(6, 6, &[0xff00_00ff; 36]);
    let red = argb_picture(6, 6, &[0xffff_0000; 36]);
    let run = |refuse: bool| {
        let failing = std::cell::Cell::new(false);
        let options = AnimEncoderOptions::default();
        let mut encoder =
            AnimEncoder::new(6, 6, options, |config: &Config, p: Cow<'_, Picture>| {
                if failing.get() {
                    return Err(EncodeError::OutOfMemory);
                }
                encode(config, p)
            })
            .unwrap();
        encoder.add(blue.clone(), 0, None).unwrap();
        if refuse {
            failing.set(true);
            assert!(matches!(
                encoder.add(red.clone(), 10, None),
                Err(AnimEncodeError::Encode(EncodingError::OutOfMemory))
            ));
            failing.set(false);
        }
        encoder.add(red.clone(), 20, None).unwrap();
        encoder.end(30).unwrap();
        encoder.assemble().unwrap()
    };
    assert_eq!(run(true).len(), run(false).len());
}
