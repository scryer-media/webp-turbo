//! Times the encoder against libwebp's. Run on its own, in release mode:
//!
//! ```sh
//! cargo test --release --locked -p webp-turbo --lib -- \
//!     --ignored --nocapture --test-threads 1 enc::vp8l::perf::speed
//! ```
//!
//! `VP8L_PERF_ONLY` limits it to the settings whose name contains its value.
//!
//! The `memory` tests do one encode each, so that the peak of a process that
//! runs one of them can be compared with that of the others.

use std::{borrow::Cow, fs, hint::black_box, path::Path, time::Instant};

use libwebp_oracle::Source;

use super::{
    encode,
    tests::{lossless, to_libwebp},
};
use crate::enc::{Config, Picture};

struct Input {
    name: String,
    width: usize,
    height: usize,
    rgba: Vec<u8>,
}

impl Input {
    fn gallery(index: usize) -> Input {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/images/gallery2/{index}_webp_ll.webp"));
        let image = libwebp_oracle::decode_rgba(&fs::read(path).unwrap()).unwrap();
        Input {
            name: format!("gallery {index}"),
            width: image.width as usize,
            height: image.height as usize,
            rgba: image.data,
        }
    }

    /// At most 64 opaque colours.
    fn palette() -> Input {
        let mut input = Input::gallery(3);
        input.name = "palette".into();
        for pixel in input.rgba.as_chunks_mut::<4>().0 {
            *pixel = [pixel[0] & 0xC0, pixel[1] & 0xC0, pixel[2] & 0xC0, 0xFF];
        }
        input
    }

    /// Windows with flat areas, sharp edges, lines of glyphs and a gradient.
    fn screenshot() -> Input {
        let (width, height) = (800, 600);
        let mut seed = 1u32;
        let mut random = |n: u32| {
            seed = (u64::from(seed) * 48271 % 2_147_483_647) as u32;
            seed % n
        };
        // The coverage of each pixel of 48 glyphs of 7 by 11.
        let glyphs: Vec<[u8; 77]> = (0..48)
            .map(|_| std::array::from_fn(|_| [0, 0, 0, 255, 255, 130][random(6) as usize]))
            .collect();
        let mut rgba = vec![0; width * height * 4];
        for (y, row) in rgba.chunks_exact_mut(width * 4).enumerate() {
            for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let (r, g, b) = match (x, y) {
                    (_, 0..24) => (40, 44, 52),
                    (0..180, _) => (230 - (y / 5) as u8, 235, 200 + (x / 6) as u8),
                    (_, 24..26) | (180..182, _) => (90, 90, 90),
                    _ if x > 600 && y > 400 => ((x / 3) as u8, (y / 4) as u8, ((x + y) / 7) as u8),
                    _ => (252, 252, 252),
                };
                *pixel = [r, g, b, 255];
            }
        }
        for line in 0..34 {
            let (top, mut left) = (30 + line * 16, 190);
            let end = left + 8 * (20 + random(28) as usize);
            while left < end {
                let glyph = random(60) as usize; // Some are spaces.
                for (i, &ink) in glyphs.get(glyph).into_iter().flatten().enumerate() {
                    let at = ((top + i / 7) * width + left + i % 7) * 4;
                    for channel in &mut rgba[at..at + 3] {
                        *channel = (u32::from(*channel) * (255 - u32::from(ink)) / 255) as u8;
                    }
                }
                left += 8;
            }
        }
        Input {
            name: "screenshot".into(),
            width,
            height,
            rgba,
        }
    }

    fn crop(&self, width: usize, height: usize) -> Input {
        let (width, height) = (width.min(self.width), height.min(self.height));
        let (left, top) = ((self.width - width) / 2, (self.height - height) / 2);
        let rows = self.rgba.chunks_exact(self.width * 4).skip(top);
        Input {
            name: self.name.clone(),
            width,
            height,
            rgba: rows
                .take(height)
                .flat_map(|row| &row[left * 4..][..width * 4])
                .copied()
                .collect(),
        }
    }

    /// Enlarged by interpolation, with noise below the last bits.
    fn enlarge(&self, scale: usize) -> Input {
        let (width, height) = (self.width * scale, self.height * scale);
        let mut rgba = Vec::with_capacity(width * height * 4);
        let at = |x: usize, y: usize, c: usize| {
            let (x, y) = (x.min(self.width - 1), y.min(self.height - 1));
            usize::from(self.rgba[(y * self.width + x) * 4 + c])
        };
        for y in 0..height {
            for x in 0..width {
                let (left, top) = (x / scale, y / scale);
                let (fx, fy) = (x % scale, y % scale);
                let noise = ((x * 7919) ^ (y * 104_729)) % (scale * scale);
                for c in 0..4 {
                    let upper = at(left, top, c) * (scale - fx) + at(left + 1, top, c) * fx;
                    let lower = at(left, top + 1, c) * (scale - fx) + at(left + 1, top + 1, c) * fx;
                    let sum = upper * (scale - fy) + lower * fy + noise;
                    rgba.push((sum / (scale * scale)) as u8);
                }
            }
        }
        Input {
            name: self.name.clone(),
            width,
            height,
            rgba,
        }
    }

    fn picture(&self) -> Picture<'static> {
        Picture {
            use_argb: true,
            width: self.width,
            height: self.height,
            argb: self
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&[r, g, b, a]| u32::from_le_bytes([b, g, r, a]))
                .collect(),
            argb_stride: self.width,
            ..Picture::default()
        }
    }

    /// Like libwebp's side, from RGBA samples to a file.
    fn ours(&self, config: &Config) -> Vec<u8> {
        encode(config, Cow::Owned(self.picture())).unwrap()
    }

    fn theirs(&self, config: &Config) -> Vec<u8> {
        libwebp_oracle::encode(
            &to_libwebp(config),
            self.width as u32,
            self.height as u32,
            Source::Rgba(&self.rgba),
        )
        .unwrap()
    }

    /// The median and the shortest time of some runs of both, in seconds.
    fn time(&self, config: &Config) -> ([f64; 2], [f64; 2]) {
        let run = |encode: &dyn Fn() -> Vec<u8>| {
            let start = Instant::now();
            let file = black_box(encode());
            (start.elapsed().as_secs_f64(), file)
        };
        let (mut ours, mut theirs) = (Vec::new(), Vec::new());
        let mut total = 0.0;
        while ours.len() < 3 || (total < 0.8 && ours.len() < 25) {
            let (our_time, our_file) = run(&|| self.ours(config));
            let (their_time, their_file) = run(&|| self.theirs(config));
            assert!(our_file == their_file, "{} with {config:?}", self.name);
            ours.push(our_time);
            theirs.push(their_time);
            total += our_time + their_time;
        }
        let summary = |mut times: Vec<f64>| {
            times.sort_by(f64::total_cmp);
            [times[times.len() / 2], times[0]]
        };
        (summary(ours), summary(theirs))
    }
}

fn inputs() -> Vec<Input> {
    let mut inputs: Vec<Input> = (1..=5).map(Input::gallery).collect();
    inputs.push(Input::palette());
    inputs.push(Input::screenshot());
    inputs
}

#[test]
#[ignore = "measurement"]
fn speed() {
    let inputs = inputs();
    let crops: Vec<Input> = inputs.iter().map(|input| input.crop(200, 160)).collect();

    println!("Millions of pixels per second from median times, and the ratios of the");
    println!("median and of the shortest times; then the latter for each image.");
    print!(
        "{:<24}{:>9}{:>9}{:>7}{:>7} |",
        "", "ours", "libwebp", "median", "best"
    );
    for input in &inputs {
        print!("{:>11}", input.name);
    }
    println!();
    let mut settings: Vec<(String, Config, &[Input])> = (0..=6)
        .map(|method| {
            let name = format!("method {method} quality 75");
            (name, lossless(method, 75.0), &inputs[..])
        })
        .collect();
    for quality in [0, 50, 100] {
        let name = format!("method 4 quality {quality}");
        settings.push((name, lossless(4, quality as f32), &inputs));
    }
    let near_lossless = Config {
        near_lossless: 60,
        ..lossless(4, 75.0)
    };
    settings.push(("near lossless 60".into(), near_lossless, &inputs));
    settings.push(("method 6 quality 100 *".into(), lossless(6, 100.0), &crops));
    let only = std::env::var("VP8L_PERF_ONLY").unwrap_or_default();
    settings.retain(|(name, ..)| name.contains(&only));
    for (name, config, inputs) in settings {
        let (mut pixels, mut ours, mut theirs) = (0, [0.0; 2], [0.0; 2]);
        let mut ratios = String::new();
        for input in inputs {
            let (our_times, their_times) = input.time(&config);
            pixels += input.width * input.height;
            for i in 0..2 {
                ours[i] += our_times[i];
                theirs[i] += their_times[i];
            }
            ratios += &format!("{:>11.2}", their_times[1] / our_times[1]);
        }
        let speed = |time: f64| pixels as f64 / 1e6 / time;
        println!(
            "{name:<24}{:>9.2}{:>9.2}{:>7.2}{:>7.2} |{ratios}",
            speed(ours[0]),
            speed(theirs[0]),
            theirs[0] / ours[0],
            theirs[1] / ours[1],
        );
    }
    println!("* parts of 200 by 160 pixels");
}

/// The settings of the tests below: a method and a quality in `VP8L_PERF`, such
/// as `4,75`.
fn chosen_config() -> Config {
    let setting = std::env::var("VP8L_PERF").unwrap_or("4,75".into());
    let (method, quality) = setting.split_once(',').unwrap();
    lossless(method.parse().unwrap(), quality.parse().unwrap())
}

/// Repeats the encoding of all inputs, or of the one numbered in
/// `VP8L_PERF_INPUT`, for a few seconds under a profiler. With
/// `VP8L_PERF_LIBWEBP` set, it is libwebp that encodes. `VP8L_PERF_RUNS` sets the
/// number of runs instead of the time, to compare the cycles of whole processes.
#[test]
#[ignore = "measurement"]
fn profile() {
    let mut inputs = inputs();
    if let Ok(index) = std::env::var("VP8L_PERF_INPUT") {
        inputs = vec![inputs.swap_remove(index.parse().unwrap())];
    }
    let libwebp = std::env::var_os("VP8L_PERF_LIBWEBP").is_some();
    let config = chosen_config();
    let runs = std::env::var("VP8L_PERF_RUNS").map(|runs| runs.parse::<usize>().unwrap());
    let start = Instant::now();
    let mut done = 0;
    while runs
        .as_ref()
        .map_or_else(|_| start.elapsed().as_secs() < 6, |&runs| done < runs)
    {
        done += 1;
        for input in &inputs {
            black_box(if libwebp {
                input.theirs(&config)
            } else {
                input.ours(&config)
            });
        }
    }
}

fn large_input() -> Input {
    Input::gallery(3).enlarge(4)
}

#[test]
#[ignore = "measurement"]
fn memory_before() {
    let input = large_input();
    black_box(input.picture());
}

#[test]
#[ignore = "measurement"]
fn memory_ours() {
    black_box(large_input().ours(&chosen_config()));
}

#[test]
#[ignore = "measurement"]
fn memory_libwebp() {
    black_box(large_input().theirs(&chosen_config()));
}
