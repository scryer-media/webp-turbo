//! Measures what decoding and encoding cost in a WebAssembly engine. libwebp is
//! not needed, so it builds for any target with a file system.
//!
//! ```sh
//! RUSTFLAGS="-C target-feature=+simd128" \
//!     cargo build --release --locked -p wasm-bench --target wasm32-wasip1
//! wasmtime run --dir <images> target/wasm32-wasip1/release/wasm-bench.wasm \
//!     <decode|encode> [--runs N] [settings] <files>
//! ```
//!
//! Built without `RUSTFLAGS`, or run with `--env WEBP_TURBO_CPU=portable`, it
//! has or uses the portable kernels only. Without `--target` it measures the
//! native library.
//!
//! Each file is read and decoded before the clock starts. What it prints is the
//! median time to go over all files once, after one round that does not count,
//! and in WebAssembly the size its linear memory has grown to, which never
//! shrinks. For the CPU time and the memory of the whole process, use the tools
//! of the system.

use std::hint::black_box;
use std::io::Cursor;
use std::process::ExitCode;
use std::time::Instant;
use std::{env, fs};

use webp_turbo::{ColorType, EncoderConfig, WebPDecoder, WebPEncoder};

const USAGE: &str = "\
wasm-bench <decode|encode> [--runs N] [settings] <files>

  --runs N     go over the files N times (default 5)
  --quality Q  0 to 100 (default 75)
  --method M   0 to 6 (default 4)
  --lossless   encode losslessly
  --sharp-yuv  convert to YUV the slower, sharper way";

struct Image {
    file: Vec<u8>,
    pixels: Vec<u8>,
    size: (u32, u32),
    color: ColorType,
}

fn decode(file: &[u8]) -> Result<(Vec<u8>, (u32, u32), ColorType), String> {
    let mut decoder = WebPDecoder::new(Cursor::new(file)).map_err(|e| e.to_string())?;
    let mut pixels = vec![0; decoder.output_buffer_size().ok_or("too large")?];
    decoder.read_image(&mut pixels).map_err(|e| e.to_string())?;
    let color = if decoder.has_alpha() {
        ColorType::Rgba8
    } else {
        ColorType::Rgb8
    };
    Ok((pixels, decoder.dimensions(), color))
}

fn encode(image: &Image, config: &EncoderConfig) -> Result<Vec<u8>, String> {
    let mut file = Vec::new();
    let mut encoder = WebPEncoder::new(&mut file);
    encoder.set_config(config.clone());
    encoder
        .encode(&image.pixels, image.size.0, image.size.1, image.color)
        .map_err(|e| e.to_string())?;
    Ok(file)
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let encodes = match args.next().as_deref() {
        Some("decode") => false,
        Some("encode") => true,
        _ => return Err(USAGE.into()),
    };
    let mut config = EncoderConfig::default();
    let mut runs = 5;
    let mut images = Vec::new();
    while let Some(arg) = args.next() {
        let mut number = || {
            let value = args.next().and_then(|value| value.parse::<u16>().ok());
            value.ok_or_else(|| format!("{arg} takes a number"))
        };
        match arg.as_str() {
            "--runs" => runs = number()?.max(1).into(),
            "--quality" => config.quality = number()?.into(),
            "--method" => config.method = number()?.try_into().map_err(|_| USAGE)?,
            "--lossless" => config.lossless = true,
            "--sharp-yuv" => config.use_sharp_yuv = true,
            path => {
                let file = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
                let (pixels, size, color) = decode(&file).map_err(|e| format!("{path}: {e}"))?;
                images.push(Image {
                    file,
                    pixels: if encodes { pixels } else { Vec::new() },
                    size,
                    color,
                });
            }
        }
    }
    if images.is_empty() {
        return Err(USAGE.into());
    }

    let mut times = Vec::new();
    let mut bytes = 0;
    for run in 0..=runs {
        let start = Instant::now();
        bytes = 0;
        for image in &images {
            bytes += if encodes {
                black_box(encode(image, &config)?).len()
            } else {
                black_box(decode(&image.file)?).0.len()
            };
        }
        if run > 0 {
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    times.sort_by(f64::total_cmp);
    let pixels: u64 = images
        .iter()
        .map(|image| u64::from(image.size.0) * u64::from(image.size.1))
        .sum();
    let time = times[runs / 2];
    print!(
        "{time:.2} ms, {:.2} ms per megapixel, {bytes} bytes",
        time * 1e6 / pixels as f64
    );
    #[cfg(target_arch = "wasm32")]
    print!(
        ", {:.1} MB of memory",
        std::arch::wasm32::memory_size::<0>() as f64 * 65536.0 / 1e6
    );
    println!();
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
