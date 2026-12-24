//! Measures what decoding and encoding animations costs with this crate or
//! with libwebp: wall time, CPU time and peak memory.
//!
//! ```sh
//! cargo run --release --locked -p webp-bench --bin webp-anim -- \
//!     decode compare [--runs N] <files>
//! cargo run --release --locked -p webp-bench --bin webp-anim -- \
//!     encode compare [--runs N] [--lossless] [--quality Q] [--method M] <files>
//! ```
//!
//! A process measures one library only, so that its peak memory is that
//! library's. `compare` starts this program again for each library and file,
//! once for the times and once, with a single run, for the peak memory.
//!
//! Decoding goes through every frame as a player would, to canvases with all
//! frames so far composed. Where nothing in the file is transparent this
//! crate gives RGB, which is less to copy than libwebp's RGBA.
//!
//! Encoding takes the canvases of an animation. libwebp decodes them for
//! both libraries, one at a time and outside the measured time; what that
//! holds, two canvases and the file, counts towards the peak of both.
//!
//! Everything is in memory and on one thread. A ratio above 1 always favours
//! this crate: it is faster, uses less CPU time, or uses less memory.

use std::hint::black_box;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};
use std::{env, fs};

use libwebp_oracle::mux as oracle;
use webp_turbo::mux::{AnimEncoder, AnimEncoderOptions};
use webp_turbo::{ColorType, EncoderConfig, WebPDecoder};

const USAGE: &str = "\
webp-anim decode --lib ours|libwebp [--runs N] <files>
webp-anim encode --lib ours|libwebp [--runs N] [encoding options] <files>
webp-anim decode|encode compare [--runs N] [encoding options] <files>
webp-anim diff <files>

  --runs N         handle each file N times; the median counts for the wall
                   time. By default, as often as fits in a second, and 3 times
                   or more
  --raw            print tab-separated numbers

  --lossless       encoding options; those of the animation, kmin and kmax
  --quality Q      among them, are libwebp's
  --method M
  --minimize-size
  --mixed
  --kmin A --kmax B

diff counts the pixels that the two libraries decode differently.";

/// The time each file gets when the number of runs is not given.
const TIME_PER_FILE: Duration = Duration::from_secs(1);
const MIN_RUNS: usize = 3;
const MAX_RUNS: usize = 10_000;

//------------------------------------------------------------------------------
// The process's use of the machine

#[cfg(unix)]
mod usage {
    use std::ffi::{c_int, c_long};
    use std::time::Duration;

    #[repr(C)]
    struct TimeVal {
        sec: c_long,
        /// 32 bits on macOS, followed by padding that `getrusage` need not
        /// write.
        #[cfg(target_vendor = "apple")]
        usec: i32,
        #[cfg(not(target_vendor = "apple"))]
        usec: c_long,
    }

    impl TimeVal {
        fn duration(&self) -> Duration {
            Duration::from_secs(self.sec as u64) + Duration::from_micros(self.usec as u64)
        }
    }

    /// `struct rusage` of 64-bit Linux and macOS.
    #[repr(C)]
    struct RUsage {
        utime: TimeVal,
        stime: TimeVal,
        maxrss: c_long,
        others: [c_long; 13],
    }

    unsafe extern "C" {
        fn getrusage(who: c_int, usage: *mut RUsage) -> c_int;
    }

    const RUSAGE_SELF: c_int = 0;

    fn get() -> RUsage {
        const ZERO: TimeVal = TimeVal { sec: 0, usec: 0 };
        let mut usage = RUsage {
            utime: ZERO,
            stime: ZERO,
            maxrss: 0,
            others: [0; 13],
        };
        // SAFETY: `usage` is a valid `struct rusage` to write to: the two times
        // and the fourteen longs that both systems define.
        let status = unsafe { getrusage(RUSAGE_SELF, &mut usage) };
        assert_eq!(status, 0, "getrusage failed");
        usage
    }

    /// User and system time used so far.
    pub fn cpu_time() -> Duration {
        let usage = get();
        usage.utime.duration() + usage.stime.duration()
    }

    /// The most memory resident at once so far, in bytes.
    pub fn peak_memory() -> u64 {
        // Bytes on macOS, kilobytes elsewhere.
        let unit = if cfg!(target_vendor = "apple") {
            1
        } else {
            1024
        };
        get().maxrss as u64 * unit
    }
}

#[cfg(not(unix))]
mod usage {
    use std::time::Duration;

    pub fn cpu_time() -> Duration {
        Duration::ZERO
    }

    pub fn peak_memory() -> u64 {
        0
    }
}

/// A clock that runs only during the operations to be measured.
#[derive(Default)]
struct Stopwatch {
    wall: Duration,
    cpu: Duration,
}

impl Stopwatch {
    fn time<T>(&mut self, operation: impl FnOnce() -> T) -> T {
        let cpu = usage::cpu_time();
        let start = Instant::now();
        let result = operation();
        self.wall += start.elapsed();
        self.cpu += usage::cpu_time().saturating_sub(cpu);
        result
    }
}

//------------------------------------------------------------------------------
// The two libraries

#[derive(Clone, Copy, PartialEq, Eq)]
enum Library {
    Ours,
    Libwebp,
}

impl Library {
    const ALL: [Library; 2] = [Library::Ours, Library::Libwebp];

    fn name(self) -> &'static str {
        match self {
            Library::Ours => "ours",
            Library::Libwebp => "libwebp",
        }
    }

    fn from_name(name: &str) -> Option<Library> {
        Library::ALL.into_iter().find(|lib| lib.name() == name)
    }
}

/// How to encode.
#[derive(Clone, Default)]
struct Encoding {
    config: EncoderConfig,
    options: AnimEncoderOptions,
}

/// What a run produced.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Outcome {
    frames: u64,
    pixels: u64,
    /// Of the encoded file. Zero when decoding.
    size: u64,
    hash: u64,
}

/// FNV-1a, to compare the files of two processes.
fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn canvas_pixels((width, height): (u32, u32)) -> u64 {
    u64::from(width) * u64::from(height)
}

fn text(error: impl ToString) -> String {
    error.to_string()
}

fn decode_ours(file: &[u8]) -> Result<Outcome, String> {
    let mut decoder = WebPDecoder::new(Cursor::new(file)).map_err(text)?;
    if !decoder.is_animated() {
        return Err("not an animation".into());
    }
    let mut canvas = vec![0; decoder.output_buffer_size().ok_or("too large")?];
    let frames = decoder.num_frames();
    for _ in 0..frames {
        decoder.read_frame(&mut canvas).map_err(text)?;
        black_box(&canvas);
    }
    Ok(Outcome {
        frames: frames.into(),
        pixels: u64::from(frames) * canvas_pixels(decoder.dimensions()),
        ..Outcome::default()
    })
}

fn decode_libwebp(file: &[u8]) -> Result<Outcome, String> {
    let mut decoder = oracle::AnimDecoder::new(file).ok_or("libwebp cannot read it")?;
    let frames = decoder.num_frames();
    for _ in 0..frames {
        black_box(
            decoder
                .next_frame()
                .ok_or("libwebp cannot decode a frame")?,
        );
    }
    Ok(Outcome {
        frames: frames.into(),
        pixels: u64::from(frames) * canvas_pixels(decoder.dimensions()),
        ..Outcome::default()
    })
}

/// Calls `add` with every canvas of an animation and the time it is shown
/// from. Gives the number of frames and the end of the last one.
fn for_each_canvas(
    decoder: &mut oracle::AnimDecoder<'_>,
    mut add: impl FnMut(&[u8], i32) -> Result<(), String>,
) -> Result<(u64, i32), String> {
    let frames = decoder.num_frames();
    let mut start = 0;
    for _ in 0..frames {
        let (canvas, end) = decoder
            .next_frame()
            .ok_or("libwebp cannot decode a frame")?;
        add(canvas, start)?;
        start = end;
    }
    Ok((frames.into(), start))
}

fn encode(
    library: Library,
    file: &[u8],
    encoding: &Encoding,
    watch: &mut Stopwatch,
) -> Result<Outcome, String> {
    let mut decoder = oracle::AnimDecoder::new(file).ok_or("libwebp cannot read it")?;
    let (width, height) = decoder.dimensions();
    let (frames, encoded) = match library {
        Library::Ours => {
            let mut encoder = watch
                .time(|| AnimEncoder::new(width, height, encoding.options))
                .map_err(text)?;
            let (frames, end) = for_each_canvas(&mut decoder, |canvas, start| {
                let (color, config) = (ColorType::Rgba8, Some(&encoding.config));
                let start = u32::try_from(start).map_err(text)?;
                watch
                    .time(|| encoder.add(canvas, color, start, config))
                    .map_err(text)
            })?;
            let end = u32::try_from(end).map_err(text)?;
            let encoded = watch.time(|| {
                encoder.end(end)?;
                encoder.assemble()
            });
            (frames, encoded.map_err(text)?)
        }
        Library::Libwebp => {
            const ERROR: &str = "libwebp cannot encode it";
            let mut config = libwebp_oracle::config();
            config.lossless = encoding.config.lossless.into();
            config.quality = encoding.config.quality;
            config.method = encoding.config.method.into();
            let mut options = oracle::anim_options();
            options.minimize_size = encoding.options.minimize_size.into();
            options.allow_mixed = encoding.options.allow_mixed.into();
            options.kmin = i32::try_from(encoding.options.kmin).map_err(text)?;
            options.kmax = i32::try_from(encoding.options.kmax).map_err(text)?;
            let mut encoder = watch
                .time(|| oracle::AnimEncoder::new(width, height, &options))
                .ok_or(ERROR)?;
            let (frames, end) = for_each_canvas(&mut decoder, |canvas, start| {
                watch
                    .time(|| encoder.add_rgba(canvas, start, Some(&config)))
                    .ok_or(ERROR.into())
            })?;
            let encoded = watch.time(|| {
                encoder.end(end)?;
                encoder.assemble()
            });
            (frames, encoded.ok_or(ERROR)?)
        }
    };
    Ok(Outcome {
        frames,
        pixels: frames * canvas_pixels((width, height)),
        size: encoded.len() as u64,
        hash: hash(&encoded),
    })
}

//------------------------------------------------------------------------------
// Measuring

#[derive(Clone, Copy, PartialEq, Eq)]
enum Task {
    Decode,
    Encode,
}

impl Task {
    fn name(self) -> &'static str {
        match self {
            Task::Decode => "decode",
            Task::Encode => "encode",
        }
    }
}

/// What handling one animation costs.
#[derive(Clone, Copy, Default)]
struct Cost {
    outcome: Outcome,
    /// Of the median run.
    wall: Duration,
    /// Of the mean run.
    cpu: Duration,
    /// Of the process so far, in bytes.
    peak: u64,
}

impl Cost {
    fn milliseconds_per_frame(&self, time: Duration) -> f64 {
        time.as_secs_f64() * 1e3 / self.outcome.frames.max(1) as f64
    }

    fn frames_per_second(&self) -> f64 {
        1e3 / self.milliseconds_per_frame(self.wall).max(1e-9)
    }

    fn megapixels_per_second(&self) -> f64 {
        self.outcome.pixels as f64 / 1e6 / self.wall.as_secs_f64().max(1e-9)
    }

    fn to_line(self) -> String {
        let Outcome {
            frames,
            pixels,
            size,
            hash,
        } = self.outcome;
        let (wall, cpu, peak) = (self.wall.as_nanos(), self.cpu.as_nanos(), self.peak);
        format!("{frames}\t{pixels}\t{size}\t{hash}\t{wall}\t{cpu}\t{peak}")
    }

    fn from_line(line: &str) -> Option<Cost> {
        let mut fields = line.trim().split('\t').map(|field| field.parse().ok());
        let mut number = || fields.next()?;
        Some(Cost {
            outcome: Outcome {
                frames: number()?,
                pixels: number()?,
                size: number()?,
                hash: number()?,
            },
            wall: Duration::from_nanos(number()?),
            cpu: Duration::from_nanos(number()?),
            peak: number()?,
        })
    }
}

fn run_once(
    library: Library,
    file: &[u8],
    settings: &Settings,
    watch: &mut Stopwatch,
) -> Result<Outcome, String> {
    let file = black_box(file);
    match (settings.task, library) {
        (Task::Decode, Library::Ours) => watch.time(|| decode_ours(file)),
        (Task::Decode, Library::Libwebp) => watch.time(|| decode_libwebp(file)),
        (Task::Encode, _) => encode(library, file, &settings.encoding, watch),
    }
}

fn measure(library: Library, file: &[u8], settings: &Settings) -> Result<Cost, String> {
    let mut first = Stopwatch::default();
    let outcome = run_once(library, file, settings, &mut first)?;
    let runs = settings.runs.unwrap_or_else(|| {
        let fitting = TIME_PER_FILE.as_nanos() / first.wall.as_nanos().max(1);
        usize::try_from(fitting)
            .unwrap_or(MAX_RUNS)
            .clamp(MIN_RUNS, MAX_RUNS)
    });
    // A single run is for the peak memory, and is not made twice. Otherwise
    // the first one is for the caches.
    let mut watches = Vec::with_capacity(runs);
    if runs == 1 {
        watches.push(first);
    } else {
        for _ in 0..runs {
            let mut watch = Stopwatch::default();
            if run_once(library, file, settings, &mut watch)? != outcome {
                return Err("two runs differ".into());
            }
            watches.push(watch);
        }
    }
    watches.sort_unstable_by_key(|watch| watch.wall);
    let cpu: Duration = watches.iter().map(|watch| watch.cpu).sum();
    Ok(Cost {
        outcome,
        wall: watches[runs / 2].wall,
        cpu: cpu / runs as u32,
        peak: usage::peak_memory(),
    })
}

//------------------------------------------------------------------------------
// Commands

struct Settings {
    task: Task,
    runs: Option<usize>,
    encoding: Encoding,
}

enum Action {
    Library(Library, Settings),
    /// With the options to pass on.
    Compare(Settings, Vec<String>),
    Diff,
}

struct Options {
    action: Action,
    raw: bool,
    paths: Vec<PathBuf>,
}

fn parse_options(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let task = match args.next().as_deref() {
        Some("decode") => Task::Decode,
        Some("encode") => Task::Encode,
        Some("diff") => {
            return Ok(Options {
                action: Action::Diff,
                raw: false,
                paths: args.map(PathBuf::from).collect(),
            });
        }
        _ => return Err("the first argument has to be decode, encode or diff".into()),
    };
    let mut settings = Settings {
        task,
        runs: None,
        encoding: Encoding::default(),
    };
    let (mut compare, mut library, mut raw) = (false, None, false);
    let (mut paths, mut passed_on) = (Vec::new(), Vec::new());

    fn value<T: std::str::FromStr>(name: &str, value: Option<&String>) -> Result<T, String> {
        value
            .and_then(|value| value.parse().ok())
            .ok_or(format!("{name} takes a number"))
    }
    while let Some(arg) = args.next() {
        let takes_value = matches!(
            arg.as_str(),
            "--lib" | "--runs" | "--quality" | "--method" | "--kmin" | "--kmax"
        );
        let given = if takes_value { args.next() } else { None };
        let encoding = &mut settings.encoding;
        match arg.as_str() {
            "compare" if paths.is_empty() => compare = true,
            "--lib" => {
                let given = given.as_deref().and_then(Library::from_name);
                library = Some(given.ok_or("--lib takes ours or libwebp")?);
            }
            "--runs" => {
                let runs = value(&arg, given.as_ref())?;
                if !(1..=MAX_RUNS).contains(&runs) {
                    return Err(format!("--runs takes 1 to {MAX_RUNS}"));
                }
                settings.runs = Some(runs);
            }
            "--raw" => raw = true,
            _ if !arg.starts_with('-') => paths.push(arg.into()),
            _ => {
                if task != Task::Encode {
                    return Err(format!("unknown option {arg}"));
                }
                match arg.as_str() {
                    "--lossless" => encoding.config.lossless = true,
                    "--quality" => encoding.config.quality = value(&arg, given.as_ref())?,
                    "--method" => encoding.config.method = value(&arg, given.as_ref())?,
                    "--minimize-size" => encoding.options.minimize_size = true,
                    "--mixed" => encoding.options.allow_mixed = true,
                    "--kmin" => encoding.options.kmin = value(&arg, given.as_ref())?,
                    "--kmax" => encoding.options.kmax = value(&arg, given.as_ref())?,
                    _ => return Err(format!("unknown option {arg}")),
                }
                passed_on.push(arg);
                passed_on.extend(given);
            }
        }
    }
    if paths.is_empty() {
        return Err("no file given".into());
    }
    let action = match (compare, library) {
        (true, None) => Action::Compare(settings, passed_on),
        (false, Some(library)) => Action::Library(library, settings),
        _ => return Err("give either --lib or compare".into()),
    };
    Ok(Options { action, raw, paths })
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The end of a path, which tells the files apart.
fn name(path: &Path) -> String {
    path.file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
}

fn megabytes(bytes: u64) -> f64 {
    bytes as f64 / 1e6
}

/// Measures with one library in this process.
fn run_library(library: Library, settings: &Settings, options: &Options) -> Result<(), String> {
    if !options.raw {
        println!(
            "{:>9} {:>9} {:>9} {:>9} {:>9}  {}",
            "frames/s",
            "MP/s",
            "CPU ms/fr",
            "bytes",
            "peak MB",
            library.name()
        );
    }
    for path in &options.paths {
        let cost = measure(library, &read(path)?, settings)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if options.raw {
            println!("{}", cost.to_line());
        } else {
            println!(
                "{:>9.1} {:>9.1} {:>9.3} {:>9} {:>9.2}  {}",
                cost.frames_per_second(),
                cost.megapixels_per_second(),
                cost.milliseconds_per_frame(cost.cpu),
                cost.outcome.size,
                megabytes(cost.peak),
                name(path)
            );
        }
    }
    Ok(())
}

/// Runs this program again for one library and file.
fn child(
    library: Library,
    settings: &Settings,
    passed_on: &[String],
    runs: Option<usize>,
    path: &Path,
) -> Result<Cost, String> {
    let program = env::current_exe().map_err(text)?;
    let mut command = Command::new(program);
    command
        .args([settings.task.name(), "--raw", "--lib", library.name()])
        .args(passed_on);
    if let Some(runs) = runs {
        command.args(["--runs", &runs.to_string()]);
    }
    let output = command.arg(path).output().map_err(text)?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_owned());
    }
    let printed = String::from_utf8_lossy(&output.stdout);
    Cost::from_line(&printed).ok_or_else(|| "cannot read the measurements".into())
}

/// Measures with both libraries, each in processes of its own. False when
/// their files differ.
fn run_comparison(
    settings: &Settings,
    passed_on: &[String],
    paths: &[PathBuf],
) -> Result<bool, String> {
    println!(
        "{:>8} {:>8} {:>6} {:>8} {:>8} {:>6} {:>8} {:>8} {:>6}",
        "ms/frame", "libwebp", "ratio", "CPU ms", "libwebp", "ratio", "peak MB", "libwebp", "ratio"
    );
    let mut same = true;
    for path in paths {
        let mut costs = [Cost::default(); 2];
        for (library, cost) in Library::ALL.into_iter().zip(&mut costs) {
            *cost = child(library, settings, passed_on, settings.runs, path)?;
            cost.peak = child(library, settings, passed_on, Some(1), path)?.peak;
        }
        let [ours, theirs] = costs;
        let times = [[ours.wall, theirs.wall], [ours.cpu, theirs.cpu]];
        for [our_time, their_time] in times {
            let our_time = ours.milliseconds_per_frame(our_time);
            let their_time = theirs.milliseconds_per_frame(their_time);
            print!(
                "{our_time:>8.3} {their_time:>8.3} {:>6.2} ",
                their_time / our_time
            );
        }
        let [our_peak, their_peak] = [ours.peak, theirs.peak].map(megabytes);
        print!(
            "{our_peak:>8.2} {their_peak:>8.2} {:>6.2}  {}",
            their_peak / our_peak,
            name(path)
        );
        if settings.task == Task::Encode {
            let identical = ours.outcome == theirs.outcome;
            same &= identical;
            let verdict = if identical { "identical" } else { "DIFFERENT" };
            print!(", {} bytes, {verdict}", ours.outcome.size);
        }
        println!(
            ", {:.0} MP/s against {:.0}",
            ours.megapixels_per_second(),
            theirs.megapixels_per_second()
        );
    }
    Ok(same)
}

/// Counts the pixels that differ between the canvases of the two libraries.
fn run_diff(paths: &[PathBuf]) -> Result<(), String> {
    println!(
        "{:>11} {:>10} {:>8} {:>8} {:>8} {:>8}",
        "pixels", "different", "percent", "max RGB", "max A", "visible"
    );
    for path in paths {
        let file = read(path)?;
        let mut ours = WebPDecoder::new(Cursor::new(&file[..])).map_err(text)?;
        let mut theirs = oracle::AnimDecoder::new(&file).ok_or("libwebp cannot read it")?;
        let channels = if ours.has_alpha() { 4 } else { 3 };
        let mut canvas = vec![0; ours.output_buffer_size().ok_or("too large")?];
        let (mut pixels, mut different) = (0u64, 0u64);
        let (mut max_color, mut max_alpha, mut max_visible) = (0, 0, 0.0f64);
        for _ in 0..ours.num_frames() {
            ours.read_frame(&mut canvas).map_err(text)?;
            let (expected, _) = theirs.next_frame().ok_or("libwebp cannot decode it")?;
            for (a, b) in canvas.chunks_exact(channels).zip(expected.chunks_exact(4)) {
                pixels += 1;
                if *a != b[..channels] {
                    different += 1;
                    // How far apart they are on black.
                    let alphas = (a.get(3).copied().unwrap_or(0xff), b[3]);
                    for (&a, &b) in a[..3].iter().zip(b) {
                        max_color = max_color.max(a.abs_diff(b));
                        let a = f64::from(a) * f64::from(alphas.0) / 255.0;
                        let b = f64::from(b) * f64::from(alphas.1) / 255.0;
                        max_visible = max_visible.max((a - b).abs());
                    }
                    if let Some(&a) = a.get(3) {
                        max_alpha = max_alpha.max(a.abs_diff(b[3]));
                    }
                }
            }
        }
        println!(
            "{pixels:>11} {different:>10} {:>8.3} {max_color:>8} {max_alpha:>8} {max_visible:>8.2}  {}",
            different as f64 * 100.0 / pixels.max(1) as f64,
            name(path)
        );
    }
    Ok(())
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
            eprintln!("webp-anim: {error}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if cfg!(debug_assertions) {
        eprintln!("webp-anim: this is a debug build; its times mean nothing");
    }
    let result = match &options.action {
        Action::Library(library, settings) => {
            run_library(*library, settings, &options).map(|()| true)
        }
        Action::Compare(settings, passed_on) => run_comparison(settings, passed_on, &options.paths),
        Action::Diff => run_diff(&options.paths).map(|()| true),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("webp-anim: {error}");
            ExitCode::FAILURE
        }
    }
}
