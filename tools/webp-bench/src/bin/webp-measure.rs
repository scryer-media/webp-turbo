//! Measures what decoding costs with this crate or with libwebp: wall time,
//! CPU time and peak memory.
//!
//! ```sh
//! cargo run --release --locked -p webp-bench --bin webp-measure -- \
//!     decode compare [--runs N] <files or directories>
//! ```
//!
//! A process decodes with one library only, so that its peak memory is that
//! library's. `decode compare` starts this program again for each library, and
//! once more for each file and library to get the peak memory of every file.
//!
//! Decoding is in memory and on one thread, to RGB, or to RGBA when the file
//! has alpha. The compressed file and the pixels are in memory as well, and
//! count towards the peak. A ratio above 1 always favours this crate: it is
//! faster, uses less CPU time, or uses less memory.
//!
//! `WEBP_TURBO_CPU` limits the kernels of this crate and not those of
//! libwebp.

use std::hint::black_box;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};
use std::{env, fs, io};

use webp_turbo::WebPDecoder;

const USAGE: &str = "\
webp-measure decode --lib ours|libwebp [--runs N] <files or directories>
webp-measure decode --lib ours|libwebp --one <file>
webp-measure decode compare [--runs N] <files or directories>

  --runs N  decode each file N times; the median counts for the wall time.
            By default, as often as fits in a fifth of a second, and 5 times
            or more
  --one     decode a single file once, for its peak memory
  --raw     print tab-separated numbers";

/// The time each file gets when the number of runs is not given.
const TIME_PER_FILE: Duration = Duration::from_millis(200);
const MIN_RUNS: usize = 5;
const MAX_RUNS: usize = 200_000;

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

//------------------------------------------------------------------------------
// Decoding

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

/// What the header of a still image says.
#[derive(Clone, Copy)]
struct Header {
    width: u32,
    height: u32,
    has_alpha: bool,
}

impl Header {
    /// `None` for an animation.
    fn read(file: &[u8]) -> Result<Option<Header>, String> {
        let decoder = WebPDecoder::new(Cursor::new(file)).map_err(|e| e.to_string())?;
        let (width, height) = decoder.dimensions();
        Ok((!decoder.is_animated()).then_some(Header {
            width,
            height,
            has_alpha: decoder.has_alpha(),
        }))
    }

    fn pixels(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }
}

fn decode(library: Library, file: &[u8], header: Header) -> Result<Vec<u8>, String> {
    match library {
        Library::Ours => {
            let mut decoder = WebPDecoder::new(Cursor::new(file)).map_err(|e| e.to_string())?;
            let mut data = vec![0; decoder.output_buffer_size().ok_or("too large")?];
            decoder.read_image(&mut data).map_err(|e| e.to_string())?;
            Ok(data)
        }
        Library::Libwebp => {
            let bytes = if header.has_alpha { 4 } else { 3 };
            let size = usize::try_from(header.pixels() * bytes).map_err(|e| e.to_string())?;
            let mut data = vec![0; size];
            if !libwebp_oracle::mux::decode_into(file, header.width, header.has_alpha, &mut data) {
                return Err("libwebp cannot decode it".into());
            }
            Ok(data)
        }
    }
}

/// What decoding one image, or several, costs.
#[derive(Clone, Copy, Default)]
struct Cost {
    pixels: u64,
    /// Of the median run.
    wall: Duration,
    /// Of the mean run.
    cpu: Duration,
}

impl Cost {
    fn add(&mut self, other: &Cost) {
        self.pixels += other.pixels;
        self.wall += other.wall;
        self.cpu += other.cpu;
    }

    fn megapixels_per_second(&self) -> f64 {
        self.pixels as f64 / 1e6 / self.wall.as_secs_f64().max(1e-9)
    }

    /// Milliseconds of CPU time per million pixels.
    fn cpu_per_megapixel(&self) -> f64 {
        self.cpu.as_secs_f64() * 1e3 / (self.pixels as f64 / 1e6)
    }
}

/// `None` for an animation.
fn measure(library: Library, file: &[u8], runs: Option<usize>) -> Result<Option<Cost>, String> {
    let Some(header) = Header::read(file)? else {
        return Ok(None);
    };
    // One run outside the measurement, for the caches and to see how long it
    // takes.
    let start = Instant::now();
    black_box(decode(library, file, header)?);
    let first = start.elapsed();
    let runs = runs.unwrap_or_else(|| {
        let fitting = TIME_PER_FILE.as_nanos() / first.as_nanos().max(1);
        usize::try_from(fitting)
            .unwrap_or(MAX_RUNS)
            .clamp(MIN_RUNS, MAX_RUNS)
    });

    let mut times = vec![Duration::ZERO; runs];
    let cpu_before = usage::cpu_time();
    for time in &mut times {
        let start = Instant::now();
        black_box(decode(library, black_box(file), header)?);
        *time = start.elapsed();
    }
    let cpu = usage::cpu_time().saturating_sub(cpu_before);
    times.sort_unstable();
    Ok(Some(Cost {
        pixels: header.pixels(),
        wall: times[runs / 2],
        cpu: Duration::from_secs_f64(cpu.as_secs_f64() / runs as f64),
    }))
}

//------------------------------------------------------------------------------
// Commands

#[derive(Default)]
struct Options {
    compare: bool,
    library: Option<Library>,
    runs: Option<usize>,
    one: bool,
    raw: bool,
    paths: Vec<PathBuf>,
}

fn parse_options(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    if args.next().as_deref() != Some("decode") {
        return Err("the first argument has to be decode".into());
    }
    let mut options = Options::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "compare" if options.paths.is_empty() => options.compare = true,
            "--lib" => {
                let library = args.next().and_then(|name| Library::from_name(&name));
                options.library = Some(library.ok_or("--lib takes ours or libwebp")?);
            }
            "--runs" => {
                let runs = args.next().and_then(|runs| runs.parse().ok());
                let runs = runs.filter(|runs| (1..=MAX_RUNS).contains(runs));
                options.runs = Some(runs.ok_or(format!("--runs takes 1 to {MAX_RUNS}"))?);
            }
            "--one" => options.one = true,
            "--raw" => options.raw = true,
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ => options.paths.push(arg.into()),
        }
    }
    if options.compare == options.library.is_some() {
        return Err("give either --lib or compare".into());
    }
    if options.paths.is_empty() {
        return Err("no file given".into());
    }
    if options.one && (options.compare || options.paths.len() != 1 || !options.paths[0].is_file()) {
        return Err("--one takes a library and one file".into());
    }
    Ok(options)
}

/// The `.webp` files under a directory. Links are not followed.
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
    Ok(())
}

/// The files named, and those in the directories named, sorted.
fn all_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    for path in paths {
        if path.is_dir() {
            let start = files.len();
            webp_files(path, &mut files).map_err(|e| format!("{}: {e}", path.display()))?;
            files[start..].sort();
        } else {
            files.push(path.clone());
        }
    }
    if files.is_empty() {
        return Err("no .webp files".into());
    }
    Ok(files)
}

fn megabytes(bytes: u64) -> f64 {
    bytes as f64 / 1e6
}

/// Measures with one library in this process.
fn run_library(options: &Options, library: Library) -> Result<bool, String> {
    if options.one {
        let path = &options.paths[0];
        let file = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let header = Header::read(&file)?.ok_or("an animation")?;
        black_box(decode(library, &file, header)?);
        let peak = usage::peak_memory();
        if options.raw {
            println!("{peak}");
        } else {
            println!("peak memory {:.2} MB", megabytes(peak));
        }
        return Ok(true);
    }

    let mut total = Cost::default();
    let mut complete = true;
    if !options.raw {
        println!("{:>9} {:>9}  {}", "MP/s", "CPU ms/MP", library.name());
    }
    for path in all_files(&options.paths)? {
        let name = path.display();
        let result = fs::read(&path)
            .map_err(|e| e.to_string())
            .and_then(|file| measure(library, &file, options.runs));
        match result {
            Ok(Some(cost)) => {
                total.add(&cost);
                if options.raw {
                    let (wall, cpu) = (cost.wall.as_nanos(), cost.cpu.as_nanos());
                    println!("{}\t{wall}\t{cpu}\t{name}", cost.pixels);
                } else {
                    print_cost(&cost, &name.to_string());
                }
            }
            Ok(None) => eprintln!("webp-measure: {name}: skipped, an animation"),
            Err(error) => {
                eprintln!("webp-measure: {name}: {error}");
                complete = false;
            }
        }
    }
    if !options.raw {
        if total.pixels != 0 {
            print_cost(&total, "all");
        }
        println!("peak memory {:.2} MB", megabytes(usage::peak_memory()));
    }
    Ok(complete)
}

fn print_cost(cost: &Cost, name: &str) {
    let (speed, cpu) = (cost.megapixels_per_second(), cost.cpu_per_megapixel());
    println!("{speed:>9.1} {cpu:>9.3}  {name}");
}

/// Runs this program again and gives what it prints.
fn child(library: Library, args: &[String], paths: &[PathBuf]) -> Result<String, String> {
    let program = env::current_exe().map_err(|e| e.to_string())?;
    let output = Command::new(program)
        .args(["decode", "--raw", "--lib", library.name()])
        .args(args)
        .args(paths)
        .output()
        .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_owned());
    }
    String::from_utf8(output.stdout).map_err(|e| e.to_string())
}

/// The costs a child printed, with the names of the files.
fn parse_costs(printed: &str) -> Option<Vec<(Cost, String)>> {
    let parse = |line: &str| {
        let mut fields = line.splitn(4, '\t');
        let mut number = || fields.next()?.parse().ok();
        let cost = Cost {
            pixels: number()?,
            wall: Duration::from_nanos(number()?),
            cpu: Duration::from_nanos(number()?),
        };
        Some((cost, fields.next()?.to_owned()))
    };
    printed.lines().map(parse).collect()
}

fn print_comparison(costs: [&Cost; 2], peaks: [u64; 2], name: &str) {
    let [ours, theirs] = costs.map(Cost::megapixels_per_second);
    print!("{ours:>8.1} {theirs:>8.1} {:>6.2}", ours / theirs);
    let [ours, theirs] = costs.map(Cost::cpu_per_megapixel);
    print!(" {ours:>9.3} {theirs:>9.3} {:>6.2}", theirs / ours);
    let [ours, theirs] = peaks.map(megabytes);
    println!(" {ours:>8.2} {theirs:>8.2} {:>6.2}  {name}", theirs / ours);
}

/// Measures with both libraries, each in processes of its own.
fn run_comparison(options: &Options) -> Result<bool, String> {
    let mut stills = Vec::new();
    for path in all_files(&options.paths)? {
        let header = fs::read(&path)
            .map_err(|e| e.to_string())
            .and_then(|file| Header::read(&file));
        match header {
            Ok(Some(_)) => stills.push(path),
            Ok(None) => eprintln!("webp-measure: {}: skipped, an animation", path.display()),
            Err(error) => return Err(format!("{}: {error}", path.display())),
        }
    }
    if stills.is_empty() {
        return Err("no still images".into());
    }

    let args = options
        .runs
        .map_or(Vec::new(), |runs| vec!["--runs".into(), runs.to_string()]);
    let costs = |library| {
        parse_costs(&child(library, &args, &stills)?)
            .filter(|costs| costs.len() == stills.len())
            .ok_or_else(|| "cannot read the measurements".to_owned())
    };
    let ours = costs(Library::Ours)?;
    let theirs = costs(Library::Libwebp)?;

    println!(
        "{:>8} {:>8} {:>6} {:>9} {:>9} {:>6} {:>8} {:>8} {:>6}",
        "MP/s", "libwebp", "ratio", "CPU ms/MP", "libwebp", "ratio", "peak MB", "libwebp", "ratio"
    );
    let mut totals = [Cost::default(); 2];
    let mut largest = [0; 2];
    for ((path, (ours, name)), (theirs, _)) in stills.iter().zip(&ours).zip(&theirs) {
        let mut peaks = [0; 2];
        for (library, (peak, largest)) in Library::ALL
            .into_iter()
            .zip(peaks.iter_mut().zip(&mut largest))
        {
            let printed = child(library, &["--one".into()], std::slice::from_ref(path))?;
            *peak = printed.trim().parse().map_err(|_| "cannot read the peak")?;
            *largest = (*largest).max(*peak);
        }
        print_comparison([ours, theirs], peaks, name);
        totals[0].add(ours);
        totals[1].add(theirs);
    }
    print_comparison([&totals[0], &totals[1]], largest, "all (largest peak)");
    Ok(true)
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
            eprintln!("webp-measure: {error}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if cfg!(debug_assertions) {
        eprintln!("webp-measure: this is a debug build; its times mean nothing");
    }
    let result = match options.library {
        Some(library) => run_library(&options, library),
        None => run_comparison(&options),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("webp-measure: {error}");
            ExitCode::FAILURE
        }
    }
}
