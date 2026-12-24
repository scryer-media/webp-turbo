//! Times decoding and encoding with this crate and with libwebp over a
//! directory of WebP files:
//!
//! ```sh
//! cargo run --release --locked -p webp-bench -- [options] <directory>
//! ```
//!
//! Each still image is decoded, then its pixels are encoded, by both, with the
//! same settings. Both work in memory on one thread, and decode to RGB, or to
//! RGBA when the file has alpha. Speeds are in millions of pixels per second,
//! from the median run. A ratio above 1 favours this crate: it is faster, or
//! its file is smaller.
//!
//! `WEBP_TURBO_CPU` limits the kernels of this crate and not those of
//! libwebp.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};
use std::{env, fs, io};

use libwebp_oracle::Source;
use webp_turbo::{ColorType, EncoderConfig, WebPDecoder, WebPEncoder};

const USAGE: &str = "\
webp-bench [options] <directory>

  --runs N       runs of each operation; the median counts (default 5)
  --quality Q    encoding quality, 0 to 100 (default 75)
  --method M     encoding method, 0 to 6 (default 4)
  --lossless     encode losslessly
  --sharp-yuv    convert to YUV the slower, sharper way
  --decode-only  do not time encoding
  --encode-only  do not time decoding";

struct Options {
    directory: PathBuf,
    runs: usize,
    quality: u8,
    method: u8,
    lossless: bool,
    sharp_yuv: bool,
    decode: bool,
    encode: bool,
}

fn parse_options(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    fn number(name: &str, value: Option<String>, max: usize) -> Result<usize, String> {
        value
            .and_then(|value| value.parse().ok())
            .filter(|&value| value <= max)
            .ok_or_else(|| format!("{name} takes a number up to {max}"))
    }

    let mut options = Options {
        directory: PathBuf::new(),
        runs: 5,
        quality: 75,
        method: 4,
        lossless: false,
        sharp_yuv: false,
        decode: true,
        encode: true,
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--runs" => options.runs = number(&arg, args.next(), 10_000)?.max(1),
            "--quality" => options.quality = number(&arg, args.next(), 100)? as u8,
            "--method" => options.method = number(&arg, args.next(), 6)? as u8,
            "--lossless" => options.lossless = true,
            "--sharp-yuv" => options.sharp_yuv = true,
            "--decode-only" => options.encode = false,
            "--encode-only" => options.decode = false,
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ if options.directory.as_os_str().is_empty() => options.directory = arg.into(),
            _ => return Err("one directory at a time".into()),
        }
    }
    if options.directory.as_os_str().is_empty() {
        return Err("no directory given".into());
    }
    if !options.decode && !options.encode {
        return Err("--decode-only and --encode-only leave nothing to time".into());
    }
    Ok(options)
}

/// The `.webp` files under a directory, sorted. Links are not followed.
fn webp_files(directory: &Path, files: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let (path, kind) = (entry.path(), entry.file_type()?);
        if kind.is_dir() {
            webp_files(&path, files)?;
        } else if kind.is_file()
            && path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("webp"))
        {
            files.push(path);
        }
    }
    files.sort();
    Ok(())
}

/// Pixels as RGB or RGBA.
struct Image {
    width: u32,
    height: u32,
    has_alpha: bool,
    data: Vec<u8>,
}

/// `None` for an animation.
fn decode(file: &[u8]) -> Result<Option<Image>, String> {
    let mut decoder = WebPDecoder::new(Cursor::new(file)).map_err(|e| e.to_string())?;
    if decoder.is_animated() {
        return Ok(None);
    }
    let (width, height) = decoder.dimensions();
    let mut data = vec![0; decoder.output_buffer_size().ok_or("too large")?];
    decoder.read_image(&mut data).map_err(|e| e.to_string())?;
    Ok(Some(Image {
        width,
        height,
        has_alpha: decoder.has_alpha(),
        data,
    }))
}

/// Decodes with libwebp to the same layout as `image`.
fn libwebp_decode(file: &[u8], image: &Image) -> Result<Vec<u8>, String> {
    let mut data = vec![0; image.data.len()];
    if !libwebp_oracle::mux::decode_into(file, image.width, image.has_alpha, &mut data) {
        return Err("libwebp cannot decode it".into());
    }
    Ok(data)
}

fn encode(image: &Image, options: &Options) -> Result<Vec<u8>, String> {
    let config = EncoderConfig {
        lossless: options.lossless,
        quality: options.quality.into(),
        method: options.method,
        use_sharp_yuv: options.sharp_yuv,
        ..EncoderConfig::default()
    };
    let color = if image.has_alpha {
        ColorType::Rgba8
    } else {
        ColorType::Rgb8
    };
    let mut file = Vec::new();
    let mut encoder = WebPEncoder::new(&mut file);
    encoder.set_config(config);
    encoder
        .encode(&image.data, image.width, image.height, color)
        .map_err(|e| e.to_string())?;
    Ok(file)
}

fn libwebp_encode(image: &Image, options: &Options) -> Result<Vec<u8>, String> {
    let mut config = libwebp_oracle::config();
    config.lossless = options.lossless.into();
    config.quality = options.quality.into();
    config.method = options.method.into();
    config.use_sharp_yuv = options.sharp_yuv.into();
    let error = |e| format!("libwebp cannot encode it: {e:?}");
    if options.sharp_yuv {
        // The conversion is part of encoding only when it starts from ARGB,
        // which is how `cwebp` calls it.
        let pixels = image.data.chunks_exact(if image.has_alpha { 4 } else { 3 });
        let argb: Vec<u32> = pixels
            .map(|p| u32::from_be_bytes([p.get(3).copied().unwrap_or(0xff), p[0], p[1], p[2]]))
            .collect();
        return libwebp_oracle::mux::encode_argb(&config, image.width, image.height, &argb)
            .map_err(error);
    }
    let source = if image.has_alpha {
        Source::Rgba(&image.data)
    } else {
        Source::Rgb(&image.data)
    };
    libwebp_oracle::encode(&config, image.width, image.height, source).map_err(error)
}

/// The result of an operation, and the median time of `runs` runs of it.
fn time<T>(
    runs: usize,
    mut operation: impl FnMut() -> Result<T, String>,
) -> Result<(T, Duration), String> {
    let mut times = Vec::with_capacity(runs);
    let mut run = || {
        let start = Instant::now();
        let result = operation();
        times.push(start.elapsed());
        result
    };
    let mut result = run()?;
    for _ in 1..runs {
        result = run()?;
    }
    times.sort_unstable();
    Ok((result, times[times.len() / 2]))
}

/// One operation over any number of images.
#[derive(Default)]
struct Tally {
    pixels: u64,
    /// This crate, then libwebp.
    times: [Duration; 2],
    /// Bytes written by each; zero when decoding.
    sizes: [u64; 2],
}

impl Tally {
    fn add(&mut self, other: &Tally) {
        self.pixels += other.pixels;
        for i in 0..2 {
            self.times[i] += other.times[i];
            self.sizes[i] += other.sizes[i];
        }
    }

    fn print(&self, operation: &str, name: &str) {
        let [ours, theirs] = self
            .times
            .map(|time| self.pixels as f64 / 1e6 / time.as_secs_f64().max(1e-9));
        let ratio = ours / theirs;
        print!("{operation:<6} {ours:>9.1} {theirs:>9.1} {ratio:>6.2}");
        let [our_size, their_size] = self.sizes;
        if their_size == 0 {
            print!(" {:>10} {:>10} {:>6}", "-", "-", "-");
        } else {
            let ratio = their_size as f64 / our_size as f64;
            print!(" {our_size:>10} {their_size:>10} {ratio:>6.3}");
        }
        println!("  {name}");
    }
}

/// What was timed for one file: decoding, then encoding.
type Timed = (Option<Tally>, Option<Tally>);

/// Times one file. `None` for an animation.
fn bench(file: &[u8], options: &Options) -> Result<Option<Timed>, String> {
    // Outside the timing, for the layout of the pixels.
    let Some(image) = decode(file)? else {
        return Ok(None);
    };
    let pixels = u64::from(image.width) * u64::from(image.height);
    let decoding = if options.decode {
        let (_, ours) = time(options.runs, || decode(file))?;
        let (_, theirs) = time(options.runs, || libwebp_decode(file, &image))?;
        Some(Tally {
            pixels,
            times: [ours, theirs],
            sizes: [0; 2],
        })
    } else {
        None
    };
    let encoding = if options.encode {
        let (our_file, ours) = time(options.runs, || encode(&image, options))?;
        let (their_file, theirs) = time(options.runs, || libwebp_encode(&image, options))?;
        Some(Tally {
            pixels,
            times: [ours, theirs],
            sizes: [our_file.len() as u64, their_file.len() as u64],
        })
    } else {
        None
    };
    Ok(Some((decoding, encoding)))
}

fn run(options: &Options) -> Result<bool, String> {
    let mut files = Vec::new();
    webp_files(&options.directory, &mut files)
        .map_err(|e| format!("{}: {e}", options.directory.display()))?;
    if files.is_empty() {
        return Err(format!("{}: no .webp files", options.directory.display()));
    }
    if cfg!(debug_assertions) {
        eprintln!("webp-bench: this is a debug build; its times mean nothing");
    }

    println!(
        "{:<6} {:>9} {:>9} {:>6} {:>10} {:>10} {:>6}",
        "", "MP/s", "libwebp", "ratio", "bytes", "libwebp", "ratio"
    );
    let (mut decoding, mut encoding) = (Tally::default(), Tally::default());
    let mut complete = true;
    for path in &files {
        let name = path.strip_prefix(&options.directory).unwrap_or(path);
        let name = name.display().to_string();
        let result = fs::read(path)
            .map_err(|e| e.to_string())
            .and_then(|file| bench(&file, options));
        match result {
            Ok(Some((decoded, encoded))) => {
                if let Some(decoded) = decoded {
                    decoded.print("decode", &name);
                    decoding.add(&decoded);
                }
                if let Some(encoded) = encoded {
                    encoded.print("encode", &name);
                    encoding.add(&encoded);
                }
            }
            Ok(None) => eprintln!("webp-bench: {name}: skipped, an animation"),
            Err(error) => {
                eprintln!("webp-bench: {name}: {error}");
                complete = false;
            }
        }
    }
    if decoding.pixels != 0 {
        decoding.print("decode", "all");
    }
    if encoding.pixels != 0 {
        encoding.print("encode", "all");
    }
    Ok(complete)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "-h" || arg == "--help") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let options = match parse_options(args.into_iter()) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("webp-bench: {error}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&options) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("webp-bench: {error}");
            ExitCode::FAILURE
        }
    }
}
