//! Speed next to libwebp's. Nothing here asserts a speed; run it with
//!
//! ```text
//! cargo test --release --locked -p webp-turbo --lib enc::vp8::perf -- --ignored --nocapture
//! ```
//!
//! `PERF_METHOD` and `PERF_QUALITY` pick one setting, and `PERF_ROUNDS` the
//! number of runs of each encoder. `PERF_ONLY=1` leaves libwebp out, for a
//! profiler.

use std::hint::black_box;
use std::time::{Duration, Instant};

use libwebp_oracle::{Source, Yuva, decode_yuv};

use super::encode;
use super::tests::picture;
use crate::enc::Config;
use crate::enc::test_util::to_libwebp;

fn gallery() -> Vec<Yuva> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/images/gallery1");
    (1..=5)
        .map(|n| decode_yuv(&std::fs::read(format!("{dir}/{n}.webp")).unwrap()).unwrap())
        .collect()
}

fn setting<T: std::str::FromStr>(name: &str) -> Option<T> {
    std::env::var(name).ok()?.parse().ok()
}

/// The median and the shortest of the runs.
fn summary(mut times: Vec<Duration>) -> [f64; 2] {
    times.sort();
    [times[times.len() / 2], times[0]].map(|t| t.as_secs_f64())
}

#[test]
#[ignore = "measurement"]
fn speed_next_to_libwebp() {
    let images = gallery();
    let pixels: f64 = images
        .iter()
        .map(|i| f64::from(i.width) * f64::from(i.height))
        .sum();
    let rounds = setting("PERF_ROUNDS").unwrap_or(7);
    let only = setting::<u8>("PERF_ONLY").is_some();
    let mut settings: Vec<(u8, f32)> = (0..=6).map(|method| (method, 75.)).collect();
    settings.extend([20., 50., 90.].map(|quality| (4, quality)));
    if let Some(method) = setting::<u8>("PERF_METHOD") {
        settings.retain(|s| s.0 == method);
    }
    if let Some(quality) = setting::<f32>("PERF_QUALITY") {
        settings.retain(|s| s.1 == quality);
    }

    println!("method quality  webp-turbo     libwebp   ratio  ratio of the shortest runs");
    for (method, quality) in settings {
        let config = Config {
            method,
            quality,
            ..Config::default()
        };
        let reference = to_libwebp(&config);
        let theirs = |image: &Yuva| {
            libwebp_oracle::encode(&reference, image.width, image.height, Source::Yuva(image))
        };
        // Both start from the same planes and copy them into a picture.
        let ours = |image: &Yuva| encode(&config, &picture(image));
        if !only {
            for image in &images {
                assert!(ours(image).unwrap() == theirs(image).unwrap());
            }
        }

        let mut times = [Vec::new(), Vec::new()];
        for _ in 0..rounds {
            let start = Instant::now();
            for image in &images {
                black_box(ours(image).unwrap());
            }
            times[0].push(start.elapsed());
            if !only {
                let start = Instant::now();
                for image in &images {
                    black_box(theirs(image).unwrap());
                }
                times[1].push(start.elapsed());
            }
        }
        let [a, b] = times;
        let a = summary(a);
        if only {
            println!("{method:6} {quality:7} {:6.2} MP/s", pixels / a[0] / 1e6);
            continue;
        }
        let b = summary(b);
        println!(
            "{method:6} {quality:7} {:6.2} MP/s {:6.2} MP/s {:7.3} {:7.3}",
            pixels / a[0] / 1e6,
            pixels / b[0] / 1e6,
            b[0] / a[0],
            b[1] / a[1],
        );
    }
}
