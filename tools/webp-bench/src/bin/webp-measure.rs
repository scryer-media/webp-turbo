//! Measures what decoding and encoding cost with this crate or with libwebp:
//! wall time, CPU time and peak memory.
//!
//! ```sh
//! cargo run --release --locked -p webp-bench --bin webp-measure -- \
//!     decode compare [--runs N] <files or directories>
//! cargo run --release --locked -p webp-bench --bin webp-measure -- \
//!     encode compare [--quality Q] [--method M] [--lossless] <files or directories>
//! ```
//!
//! A process measures one library only, so that its peak memory is that
//! library's. `compare` starts this program again for each library, and once
//! more for each file and library to get the peak memory of every file.
//!
//! With `--mt`, both libraries encode with `thread_level` on; the CPU time is
//! that of all threads.
//!
//! Decoding is in memory and on one thread, to RGB, or to RGBA when the file
//! has alpha. The compressed file and the pixels are in memory as well, and
//! count towards the peak.
//!
//! Every ratio is what libwebp takes divided by what this crate takes: wall
//! time, CPU time, peak memory or bytes written. Above 1, this crate is
//! better: faster, lighter, or its file smaller.
//!
//! Encoding starts from the RGB or RGBA pixels of the file, which libwebp
//! decodes outside the measurement, and ends with the new file in memory. With
//! `--one`, another process decodes the pixels and hands them over through a
//! pipe, so that the peak of the process that encodes is not that of a
//! decoder. Two numbers come out: the peak itself, which includes the pixels
//! and the program, and how far it is above the memory resident just before
//! encoding, which is what the encoder takes. The first is `ru_maxrss` of
//! `getrusage`; the second subtracts the `resident_size` of the task's Mach
//! information on macOS, or the second field of `/proc/self/statm` on Linux.
//!
//! `WEBP_TURBO_CPU` limits the kernels of this crate and not those of
//! libwebp. `--libwebp-c` makes libwebp use its C code only, which is what to
//! compare `WEBP_TURBO_CPU=portable` with. On 64-bit Arm that code has to be
//! compiled in, with `CFLAGS=-DWEBP_DSP_OMIT_C_CODE=0` in the environment of
//! `cargo`.

use std::hint::black_box;
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};
use std::{env, fs, io};

use libwebp_oracle::Source;
use libwebp_oracle::sys::{WebPConfig, WebPPreset};
use webp_turbo::{
    AlphaFiltering, ColorType, EncoderConfig, FilterType, Preset, WebPDecoder, WebPEncoder,
};

const USAGE: &str = "\
webp-measure decode --lib ours|libwebp [--runs N] <files or directories>
webp-measure decode --lib ours|libwebp --one <file>
webp-measure decode compare [--runs N] <files or directories>
webp-measure encode --lib ours|libwebp [--runs N] [settings] <files or directories>
webp-measure encode --lib ours|libwebp --one [settings] <file>
webp-measure encode compare [--runs N] [settings] <files or directories>

  --runs N     decode or encode each file N times; the median counts for the
               wall time. By default, as often as fits in a fifth of a second,
               and 5 times or more
  --one        decode or encode a single file once, for its peak memory
  --raw        print tab-separated numbers
  --libwebp-c  let libwebp use its C code only, and no vector code

  --quality Q  encoding quality, 0 to 100 (default 75)
  --method M   encoding method, 0 to 6 (default 4)
  --pass N     go over a lossy image N times, 1 to 10 (default 1)
  --target-size N
               look for the quality that gives a lossy file of N bytes; needs
               more than one pass
  --target-psnr N
               look for the quality that gives a PSNR of N dB, a whole number;
               needs more than one pass
  --set NAME=N set any other field of the configuration, by its name in this
               crate, as in --set segments=1; flags are 0 or 1, and preset,
               filter_type and alpha_filtering are numbered as in libwebp
  --lossless   encode losslessly
  --sharp-yuv  convert to YUV the slower, sharper way
  --mt         let the encoder use a second thread";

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

    /// The memory resident now, in bytes.
    #[cfg(target_vendor = "apple")]
    pub fn resident_memory() -> u64 {
        /// `struct mach_task_basic_info`.
        #[repr(C)]
        #[derive(Default)]
        struct TaskInfo {
            virtual_size: u64,
            resident_size: u64,
            resident_size_max: u64,
            times: [i32; 4],
            policy: i32,
            suspend_count: i32,
        }

        unsafe extern "C" {
            static mach_task_self_: u32;
            fn task_info(task: u32, flavor: u32, info: *mut TaskInfo, count: *mut u32) -> c_int;
        }

        const MACH_TASK_BASIC_INFO: u32 = 20;
        let mut info = TaskInfo::default();
        // In units of 32 bits.
        let mut count = (size_of::<TaskInfo>() / 4) as u32;
        // SAFETY: the task is this process, set up by the system before
        // `main`, and `count` says how much of `info` may be written.
        let status =
            unsafe { task_info(mach_task_self_, MACH_TASK_BASIC_INFO, &mut info, &mut count) };
        assert_eq!(status, 0, "task_info failed");
        info.resident_size
    }

    /// The memory resident now, in bytes.
    #[cfg(not(target_vendor = "apple"))]
    pub fn resident_memory() -> u64 {
        unsafe extern "C" {
            fn getpagesize() -> c_int;
        }
        let statm = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
        let pages = statm.split(' ').nth(1).and_then(|n| n.parse().ok());
        // SAFETY: takes nothing and changes nothing.
        pages.unwrap_or(0_u64) * unsafe { getpagesize() } as u64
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

    pub fn resident_memory() -> u64 {
        0
    }

    pub fn peak_memory() -> u64 {
        0
    }
}

//------------------------------------------------------------------------------
// Decoding and encoding

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Operation {
    #[default]
    Decode,
    Encode,
    /// Writes a file's size and pixels to the standard output, for `encode --one`.
    Pixels,
}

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

    /// The size of the pixels as RGB or RGBA.
    fn output_size(&self) -> Result<usize, String> {
        let bytes = if self.has_alpha { 4 } else { 3 };
        usize::try_from(self.pixels() * bytes).map_err(|e| e.to_string())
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
            let mut data = vec![0; header.output_size()?];
            if !libwebp_oracle::mux::decode_into(file, header.width, header.has_alpha, &mut data) {
                return Err("libwebp cannot decode it".into());
            }
            Ok(data)
        }
    }
}

/// A field that `--set` changes.
struct Field {
    name: &'static str,
    ours: fn(&mut EncoderConfig, u8),
    libwebp: fn(&mut WebPConfig, u8),
}

/// Fields that are numbers in both libraries, and flags in this one.
macro_rules! fields {
    ([$($number:ident)*] [$($flag:ident)*] $($other:expr),*) => {
        [
            $(Field {
                name: stringify!($number),
                ours: |config, value| config.$number = value.into(),
                libwebp: |config, value| config.$number = value.into(),
            },)*
            $(Field {
                name: stringify!($flag),
                ours: |config, value| config.$flag = value != 0,
                libwebp: |config, value| config.$flag = value.into(),
            },)*
            $($other,)*
        ]
    };
}

const PRESETS: [(Preset, WebPPreset); 6] = [
    (Preset::Default, WebPPreset::WEBP_PRESET_DEFAULT),
    (Preset::Picture, WebPPreset::WEBP_PRESET_PICTURE),
    (Preset::Photo, WebPPreset::WEBP_PRESET_PHOTO),
    (Preset::Drawing, WebPPreset::WEBP_PRESET_DRAWING),
    (Preset::Icon, WebPPreset::WEBP_PRESET_ICON),
    (Preset::Text, WebPPreset::WEBP_PRESET_TEXT),
];

static FIELDS: [Field; 20] = fields!(
    [segments sns_strength filter_strength filter_sharpness alpha_quality preprocessing
     partitions partition_limit near_lossless qmin qmax]
    [autofilter alpha_compression emulate_jpeg_size low_memory exact show_compressed]
    Field {
        name: "filter_type",
        ours: |config, value| {
            config.filter_type = [FilterType::Simple, FilterType::Strong][usize::from(value != 0)];
        },
        libwebp: |config, value| config.filter_type = value.into(),
    },
    Field {
        name: "alpha_filtering",
        ours: |config, value| {
            config.alpha_filtering = match value {
                0 => AlphaFiltering::None,
                1 => AlphaFiltering::Fast,
                _ => AlphaFiltering::Best,
            };
        },
        libwebp: |config, value| config.alpha_filtering = value.into(),
    },
    // Not a field: it changes several of them, and those set later win.
    Field {
        name: "preset",
        ours: |config, value| {
            let (preset, _) = PRESETS[usize::from(value) % PRESETS.len()];
            if let Ok(preset) = EncoderConfig::preset(preset, config.quality) {
                config.sns_strength = preset.sns_strength;
                config.filter_strength = preset.filter_strength;
                config.filter_sharpness = preset.filter_sharpness;
                config.filter_type = preset.filter_type;
                config.preprocessing = preset.preprocessing;
                config.segments = preset.segments;
            }
        },
        libwebp: |config, value| {
            let (_, preset) = PRESETS[usize::from(value) % PRESETS.len()];
            let preset = libwebp_oracle::config_preset(preset, config.quality);
            config.sns_strength = preset.sns_strength;
            config.filter_strength = preset.filter_strength;
            config.filter_sharpness = preset.filter_sharpness;
            config.filter_type = preset.filter_type;
            config.preprocessing = preset.preprocessing;
            config.segments = preset.segments;
        },
    }
);

/// The settings of an encode.
#[derive(Clone)]
struct Settings {
    quality: u8,
    method: u8,
    pass: u8,
    target_size: u32,
    target_psnr: u8,
    lossless: bool,
    sharp_yuv: bool,
    threads: bool,
    /// Other fields and their values.
    fields: Vec<(&'static Field, u8)>,
}

impl Settings {
    /// The command line that gives these settings.
    fn args(&self) -> Vec<String> {
        let mut args = vec![
            "--quality".into(),
            self.quality.to_string(),
            "--method".into(),
            self.method.to_string(),
            "--pass".into(),
            self.pass.to_string(),
            "--target-size".into(),
            self.target_size.to_string(),
            "--target-psnr".into(),
            self.target_psnr.to_string(),
        ];
        args.extend(self.lossless.then(|| "--lossless".into()));
        args.extend(self.sharp_yuv.then(|| "--sharp-yuv".into()));
        args.extend(self.threads.then(|| "--mt".into()));
        for (field, value) in &self.fields {
            args.extend(["--set".into(), format!("{}={value}", field.name)]);
        }
        args
    }
}

/// Encodes and returns the size of the file.
fn encode(
    library: Library,
    pixels: &[u8],
    header: Header,
    settings: &Settings,
) -> Result<u64, String> {
    let (width, height) = (header.width, header.height);
    match library {
        Library::Ours => {
            let mut file = Vec::new();
            let mut encoder = WebPEncoder::new(&mut file);
            let mut config = EncoderConfig {
                lossless: settings.lossless,
                quality: settings.quality.into(),
                method: settings.method,
                pass: settings.pass,
                target_size: settings.target_size,
                target_psnr: settings.target_psnr.into(),
                use_sharp_yuv: settings.sharp_yuv,
                thread_level: settings.threads,
                ..EncoderConfig::default()
            };
            for (field, value) in &settings.fields {
                (field.ours)(&mut config, *value);
            }
            encoder.set_config(config);
            let color = if header.has_alpha {
                ColorType::Rgba8
            } else {
                ColorType::Rgb8
            };
            encoder
                .encode(pixels, width, height, color)
                .map_err(|e| e.to_string())?;
            Ok(black_box(file).len() as u64)
        }
        Library::Libwebp => {
            let mut config = libwebp_oracle::config();
            config.lossless = settings.lossless.into();
            config.quality = settings.quality.into();
            config.method = settings.method.into();
            config.pass = settings.pass.into();
            config.target_size = settings.target_size as _;
            config.target_PSNR = settings.target_psnr.into();
            config.use_sharp_yuv = settings.sharp_yuv.into();
            config.thread_level = settings.threads.into();
            for (field, value) in &settings.fields {
                (field.libwebp)(&mut config, *value);
            }
            let source = if header.has_alpha {
                Source::Rgba(pixels)
            } else {
                Source::Rgb(pixels)
            };
            // The conversion to YUV is part of encoding only when that starts
            // from ARGB, which is how `cwebp` calls it. Only that one is sharp or
            // dithers.
            let special = settings.sharp_yuv || config.preprocessing & 6 != 0;
            let use_argb = settings.lossless || special;
            libwebp_oracle::picture::encode_in_place(&config, width, height, source, use_argb)
                .map(|size| size as u64)
                .map_err(|e| format!("libwebp cannot encode it: {e:?}"))
        }
    }
}

/// The pixels of a file, decoded by another process.
fn pixels_from_child(path: &Path) -> Result<(Header, Vec<u8>), String> {
    let program = env::current_exe().map_err(|e| e.to_string())?;
    let mut child = Command::new(program)
        .arg("pixels")
        .arg(path)
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let mut output = child.stdout.take().ok_or("no output to read")?;
    let mut fields = [[0; 4]; 3];
    for field in &mut fields {
        output.read_exact(field).map_err(|e| e.to_string())?;
    }
    let [width, height, has_alpha] = fields.map(u32::from_le_bytes);
    let header = Header {
        width,
        height,
        has_alpha: has_alpha != 0,
    };
    let mut pixels = vec![0; header.output_size()?];
    output.read_exact(&mut pixels).map_err(|e| e.to_string())?;
    drop(output);
    let status = child.wait().map_err(|e| e.to_string())?;
    if status.success() {
        Ok((header, pixels))
    } else {
        Err("cannot decode the pixels".into())
    }
}

/// What decoding or encoding one image, or several, costs.
#[derive(Clone, Copy, Default)]
struct Cost {
    pixels: u64,
    /// Bytes written by an encoder.
    size: u64,
    /// Of the median run.
    wall: Duration,
    /// Of the mean run.
    cpu: Duration,
}

impl Cost {
    fn add(&mut self, other: &Cost) {
        self.pixels += other.pixels;
        self.size += other.size;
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
fn measure(options: &Options, library: Library, file: &[u8]) -> Result<Option<Cost>, String> {
    let Some(header) = Header::read(file)? else {
        return Ok(None);
    };
    let mut cost = if options.operation == Operation::Encode {
        let pixels = decode(Library::Libwebp, file, header)?;
        time(options.runs, || {
            encode(library, black_box(&pixels), header, &options.settings)
        })?
    } else {
        time(options.runs, || {
            black_box(decode(library, black_box(file), header)?);
            Ok(0)
        })?
    };
    cost.pixels = header.pixels();
    Ok(Some(cost))
}

/// Times an operation that returns the bytes it wrote. The cost lacks its
/// pixels.
fn time(runs: Option<usize>, operation: impl Fn() -> Result<u64, String>) -> Result<Cost, String> {
    // One run outside the measurement, for the caches and to see how long it
    // takes.
    let start = Instant::now();
    let size = operation()?;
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
        operation()?;
        *time = start.elapsed();
    }
    let cpu = usage::cpu_time().saturating_sub(cpu_before);
    times.sort_unstable();
    Ok(Cost {
        pixels: 0,
        size,
        wall: times[runs / 2],
        cpu: Duration::from_secs_f64(cpu.as_secs_f64() / runs as f64),
    })
}

//------------------------------------------------------------------------------
// Commands

struct Options {
    operation: Operation,
    settings: Settings,
    compare: bool,
    library: Option<Library>,
    runs: Option<usize>,
    one: bool,
    raw: bool,
    libwebp_c: bool,
    paths: Vec<PathBuf>,
}

fn parse_options(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let operation = match args.next().as_deref() {
        Some("decode") => Operation::Decode,
        Some("encode") => Operation::Encode,
        Some("pixels") => Operation::Pixels,
        _ => return Err("the first argument has to be decode or encode".into()),
    };
    let mut options = Options {
        operation,
        settings: Settings {
            quality: 75,
            method: 4,
            pass: 1,
            target_size: 0,
            target_psnr: 0,
            lossless: false,
            sharp_yuv: false,
            threads: false,
            fields: Vec::new(),
        },
        compare: false,
        library: None,
        runs: None,
        one: false,
        raw: false,
        libwebp_c: false,
        paths: Vec::new(),
    };
    let encode = operation == Operation::Encode;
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
            "--quality" if encode => {
                let quality = args.next().and_then(|value| value.parse().ok());
                let quality = quality.filter(|&quality| quality <= 100);
                options.settings.quality = quality.ok_or("--quality takes 0 to 100")?;
            }
            "--method" if encode => {
                let method = args.next().and_then(|value| value.parse().ok());
                let method = method.filter(|&method| method <= 6);
                options.settings.method = method.ok_or("--method takes 0 to 6")?;
            }
            "--pass" if encode => {
                let pass = args.next().and_then(|value| value.parse().ok());
                let pass = pass.filter(|pass| (1..=10).contains(pass));
                options.settings.pass = pass.ok_or("--pass takes 1 to 10")?;
            }
            "--target-size" if encode => {
                let size = args.next().and_then(|value| value.parse().ok());
                let size = size.filter(|&size| size <= i32::MAX as u32);
                options.settings.target_size = size.ok_or("--target-size takes bytes")?;
            }
            "--target-psnr" if encode => {
                let psnr = args.next().and_then(|value| value.parse().ok());
                options.settings.target_psnr = psnr.ok_or("--target-psnr takes 0 to 255")?;
            }
            "--set" if encode => {
                let field = args.next().and_then(|arg| {
                    let (name, value) = arg.split_once('=')?;
                    let field = FIELDS.iter().find(|field| field.name == name)?;
                    Some((field, value.parse().ok()?))
                });
                let field = field.ok_or("--set takes a field and a number, as in segments=1")?;
                options.settings.fields.push(field);
            }
            "--lossless" if encode => options.settings.lossless = true,
            "--sharp-yuv" if encode => options.settings.sharp_yuv = true,
            "--mt" if encode => options.settings.threads = true,
            "--one" => options.one = true,
            "--raw" => options.raw = true,
            "--libwebp-c" => options.libwebp_c = true,
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ => options.paths.push(arg.into()),
        }
    }
    if operation == Operation::Pixels {
        return Ok(options);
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
    if options.libwebp_c && !libwebp_oracle::lossy_dec::use_c_code() {
        return Err(
            "libwebp was built without its C code; build with CFLAGS=-DWEBP_DSP_OMIT_C_CODE=0"
                .into(),
        );
    }
    if options.one {
        let path = &options.paths[0];
        let increase = if options.operation == Operation::Encode {
            // The file is not read here: its memory would still be resident
            // after it is freed.
            let (header, pixels) = pixels_from_child(path)?;
            let before = usage::resident_memory();
            encode(library, &pixels, header, &options.settings)?;
            Some(usage::peak_memory().saturating_sub(before))
        } else {
            let file = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let header = Header::read(&file)?.ok_or("an animation")?;
            black_box(decode(library, &file, header)?);
            None
        };
        let peak = usage::peak_memory();
        match increase {
            _ if options.raw => println!("{peak}\t{}", increase.unwrap_or(0)),
            Some(increase) => println!(
                "peak memory {:.2} MB, of which encoding took {:.2} MB",
                megabytes(peak),
                megabytes(increase)
            ),
            None => println!("peak memory {:.2} MB", megabytes(peak)),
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
            .and_then(|file| measure(options, library, &file));
        match result {
            Ok(Some(cost)) => {
                total.add(&cost);
                if options.raw {
                    let (wall, cpu) = (cost.wall.as_nanos(), cost.cpu.as_nanos());
                    println!("{}\t{}\t{wall}\t{cpu}\t{name}", cost.pixels, cost.size);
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
    print!("{speed:>9.1} {cpu:>9.3}  {name}");
    match cost.size {
        0 => println!(),
        size => println!(", {size} bytes"),
    }
}

/// Runs this program again and gives what it prints.
fn child(
    options: &Options,
    library: Library,
    args: &[String],
    paths: &[PathBuf],
) -> Result<String, String> {
    let (operation, settings) = match options.operation {
        Operation::Encode => ("encode", options.settings.args()),
        _ => ("decode", Vec::new()),
    };
    let program = env::current_exe().map_err(|e| e.to_string())?;
    let output = Command::new(program)
        .args([operation, "--raw", "--lib", library.name()])
        .args(settings)
        .args(options.libwebp_c.then_some("--libwebp-c"))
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
        let mut fields = line.splitn(5, '\t');
        let mut number = || fields.next()?.parse().ok();
        let cost = Cost {
            pixels: number()?,
            size: number()?,
            wall: Duration::from_nanos(number()?),
            cpu: Duration::from_nanos(number()?),
        };
        Some((cost, fields.next()?.to_owned()))
    };
    printed.lines().map(parse).collect()
}

/// Peak memory, and how much of it an encoder took.
#[derive(Clone, Copy, Default)]
struct Peak {
    total: u64,
    increase: u64,
}

fn print_comparison(costs: [&Cost; 2], peaks: [Peak; 2], name: &str) {
    let [ours, theirs] = costs.map(Cost::megapixels_per_second);
    print!("{ours:>8.1} {theirs:>8.1} {:>6.2}", ours / theirs);
    let [ours, theirs] = costs.map(Cost::cpu_per_megapixel);
    print!(" {ours:>9.3} {theirs:>9.3} {:>6.2}", theirs / ours);
    let print_memory = |values: [u64; 2]| {
        let [ours, theirs] = values.map(megabytes);
        print!(" {ours:>8.2} {theirs:>8.2} {:>6.2}", theirs / ours);
    };
    print_memory(peaks.map(|peak| peak.total));
    if costs[1].size != 0 {
        print_memory(peaks.map(|peak| peak.increase));
        let [ours, theirs] = costs.map(|cost| cost.size);
        print!(" {ours:>9} {:>6.3}", theirs as f64 / ours as f64);
    }
    println!("  {name}");
}

/// Writes the pixels of a file to the standard output.
fn write_pixels(paths: &[PathBuf]) -> Result<bool, String> {
    let [path] = paths else {
        return Err("pixels takes one file".into());
    };
    let file = fs::read(path).map_err(|e| e.to_string())?;
    let header = Header::read(&file)?.ok_or("an animation")?;
    let pixels = decode(Library::Libwebp, &file, header)?;
    let mut output = io::stdout();
    for field in [header.width, header.height, header.has_alpha.into()] {
        output
            .write_all(&field.to_le_bytes())
            .map_err(|e| e.to_string())?;
    }
    output.write_all(&pixels).map_err(|e| e.to_string())?;
    output.flush().map_err(|e| e.to_string())?;
    Ok(true)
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
        parse_costs(&child(options, library, &args, &stills)?)
            .filter(|costs| costs.len() == stills.len())
            .ok_or_else(|| "cannot read the measurements".to_owned())
    };
    let ours = costs(Library::Ours)?;
    let theirs = costs(Library::Libwebp)?;

    println!("ratio: libwebp / ours in time, memory and bytes; above 1 favours ours");
    print!(
        "{:>8} {:>8} {:>6} {:>9} {:>9} {:>6} {:>8} {:>8} {:>6}",
        "MP/s", "libwebp", "ratio", "CPU ms/MP", "libwebp", "ratio", "peak MB", "libwebp", "ratio"
    );
    if options.operation == Operation::Encode {
        print!(
            " {:>8} {:>8} {:>6} {:>9} {:>6}",
            "taken MB", "libwebp", "ratio", "bytes", "ratio"
        );
    }
    println!();
    let mut totals = [Cost::default(); 2];
    let mut largest = [Peak::default(); 2];
    for ((path, (ours, name)), (theirs, _)) in stills.iter().zip(&ours).zip(&theirs) {
        let mut peaks = [Peak::default(); 2];
        for (library, (peak, largest)) in Library::ALL
            .into_iter()
            .zip(peaks.iter_mut().zip(&mut largest))
        {
            let args = ["--one".into()];
            let printed = child(options, library, &args, std::slice::from_ref(path))?;
            let fields = printed.trim().split_once('\t');
            let number = |field: &str| field.parse().map_err(|_| "cannot read the peak");
            let (total, increase) = fields.ok_or("cannot read the peak")?;
            *peak = Peak {
                total: number(total)?,
                increase: number(increase)?,
            };
            largest.total = largest.total.max(peak.total);
            largest.increase = largest.increase.max(peak.increase);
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
        _ if options.operation == Operation::Pixels => write_pixels(&options.paths),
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
