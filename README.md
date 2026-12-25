# webp-turbo

[![ci](https://github.com/scryer-media/webp-turbo/actions/workflows/ci.yml/badge.svg)](https://github.com/scryer-media/webp-turbo/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/webp-turbo.svg)](https://crates.io/crates/webp-turbo)
[![docs.rs](https://docs.rs/webp-turbo/badge.svg)](https://docs.rs/webp-turbo)

WebP images for Rust: encode and decode, with no C in the build.

- Reads and writes lossy and lossless pictures, with or without alpha, and
  animations.
- Decodes to RGB, BGR, RGBA, BGRA or ARGB, with the colours multiplied by alpha or
  not, into a new buffer or the caller's. It can decode a part of a picture, or a
  picture whose file is still arriving.
- Takes or hands out a picture a few rows at a time, or as YUV planes.
- Encodes with a port of the encoder of
  [libwebp](https://chromium.googlesource.com/webm/libwebp), Google's library for
  the format.
- Reads and writes ICC profiles, Exif and XMP.

The reference is libwebp 1.6.0. The same pixels and settings give the same file, byte
for byte, as libwebp on one thread, and a file decodes to the same pixels.
[docs/libwebp.md](docs/libwebp.md) says what that covers and lists the differences
that are intended.

## Use

```toml
[dependencies]
webp-turbo = "0.1"
```

The build needs Rust 1.94 or newer and nothing else. There are no feature flags. A
program that only decodes has none of the encoder in it, and the other way round,
because the linker drops what is not used.

### Decode

```rust
use webp_turbo::{AlphaOutput, DecodeError, DecodeLimits, read};

fn open(file: &[u8]) -> Result<Vec<u8>, DecodeError> {
    let image = read(file, DecodeLimits::default())?;
    println!("{}x{}, alpha: {}", image.width(), image.height(), image.has_alpha());
    // Red, green, blue and alpha, row by row.
    image.to_rgba8(AlphaOutput::Straight)
}
```

`read` looks at the headers and decodes nothing, so the size, the kind of compression
and the metadata are there before any of that work is done. It takes the bytes of the
file as a slice, wherever they came from, borrows them and copies none. `decode` is
`read` and `to_rgba8` in one, and gives `DecodedPixels`: the pixels with their width,
height and format.

`DecodeOptions` asks for other pixels, and `write_pixels` puts them in a buffer of
the caller's, such as the surface of a window:

```rust
use webp_turbo::{AlphaOutput, DecodeError, DecodeOptions, Image, PixelFormat};

/// `stride` is the number of bytes from one row of the surface to the next.
fn draw(image: &Image<'_>, surface: &mut [u8], stride: usize) -> Result<(), DecodeError> {
    let options = DecodeOptions::new(PixelFormat::Bgra8)
        .with_alpha(AlphaOutput::Premultiplied)
        .with_stride(stride);
    image.write_pixels(surface, &options)
}
```

`with_crop` decodes a part of the picture. The rows below it are not decoded.

An animation gives its frames one after the other, each as a whole canvas:

```rust
use webp_turbo::{DecodeError, DecodeOptions, Image, PixelFormat};

fn play(image: &Image<'_>, mut show: impl FnMut(&[u8], u64)) -> Result<(), DecodeError> {
    let mut animation = image.animation(&DecodeOptions::new(PixelFormat::Rgba8))?;
    let mut canvas = vec![0; animation.output_size().len];
    while let Some(frame) = animation.next_frame(&mut canvas)? {
        show(&canvas, frame.duration_ms);
    }
    Ok(())
}
```

The methods for stills decode the first frame of an animation.

`decode_pixel_rows` hands out the rows of a picture a few at a time, for example to a
resize, so that the pixels are never in memory together:

```rust
use webp_turbo::{DecodeError, DecodeOptions, Image, PixelFormat};

fn each_row(image: &Image<'_>, mut take: impl FnMut(&[u8])) -> Result<(), DecodeError> {
    let options = DecodeOptions::new(PixelFormat::Rgb8);
    image.decode_pixel_rows(&options, |rows| {
        for y in rows.rows() {
            take(rows.row(y).unwrap_or_default());
        }
        Ok(())
    })
}
```

A lossy picture is stored as YUV 4:2:0: a plane of luma, two of chroma at half the
width and height, and alpha if there is any. `decode_planes` gives the planes without
converting them, and `decode_rows` a few rows of each at a time:

```rust
use webp_turbo::{DecodeError, Image};

fn planes(image: &Image<'_>) -> Result<(), DecodeError> {
    let picture = image.decode_planes()?;
    // A byte for each sample, row by row.
    println!("{} {} {}", picture.luma.len(), picture.cb.len(), picture.cr.len());
    Ok(())
}
```

A file that is not in memory is read from any `std::io::Read`. `decode_from` decodes a
still picture while it reads, and does not keep the file. `read_from` reads all of it,
which the frames of an animation and the metadata need:

```rust
use std::fs::File;
use webp_turbo::{DecodeLimits, DecodeOptions, PixelFormat, ReadError, decode_from, read_from};

fn load(path: &str) -> Result<(), ReadError> {
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    let picture = decode_from(File::open(path)?, DecodeLimits::default(), &options)?;
    println!("{}x{}, {} bytes", picture.width, picture.height, picture.pixels.len());

    let file = read_from(File::open(path)?, DecodeLimits::default())?;
    let image = file.image();
    let (icc, exif, xmp) = (image.icc_profile(), image.exif(), image.xmp());
    println!("{}", [icc, exif, xmp].into_iter().flatten().count());
    Ok(())
}
```

Metadata is handed over as it is in the file. An ICC profile or an orientation in the
Exif data is not applied to the pixels.

If the data is pushed to the program instead, `IncrementalDecoder` takes it in pieces of any
size, for a still picture. The rows that are finished can be shown before the rest is there:

```rust
use webp_turbo::{
    DecodeError, DecodeLimits, DecodeOptions, IncrementalDecoder, PixelFormat, Progress,
};

fn receive(pieces: impl Iterator<Item = Vec<u8>>) -> Result<Vec<u8>, DecodeError> {
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    let mut decoder = IncrementalDecoder::new(DecodeLimits::default(), &options);
    for piece in pieces {
        if decoder.push(&piece)? == Progress::Complete {
            return Ok(decoder.into_pixels());
        }
        // `decoder.rows()` has the first `decoder.num_rows()` rows.
    }
    // An error, unless the picture is complete.
    decoder.finish()?;
    Ok(decoder.into_pixels())
}
```

### Encode

`encode_rgba8` takes pixels as red, green, blue and alpha, row by row, and gives the bytes
of the file:

```rust
use webp_turbo::{EncodeError, EncodeOptions, Lossless, encode_rgba8};

fn save(pixels: &[u8], width: u32, height: u32) -> Result<(), EncodeError> {
    // Lossy, from quality 0, the smallest file, to 100, the best picture.
    let lossy = encode_rgba8(pixels, width, height, &EncodeOptions::lossy(80.0))?;

    // Lossless, from level 0, the fastest, to 9, the smallest file.
    let options = EncodeOptions::new(Lossless::new().with_level(6));
    let lossless = encode_rgba8(pixels, width, height, &options)?;

    println!("{} and {} bytes", lossy.len(), lossless.len());
    Ok(())
}
```

`EncodeOptions` also takes a `Lossy` with the [settings](#speed-and-quality) for lossy
files. `encode` takes `Pixels`, which can be RGB, BGR, BGRA, ARGB or grey, with or without
bytes between the rows.

`RowEncoder` takes the rows as they come, for example from a decoder or a resize, and
writes the same file. The picture is encoded once the last row is there:

```rust
use webp_turbo::{EncodeError, EncodeOptions, RowEncoder};

fn gradient(width: u32, height: u32) -> Result<Vec<u8>, EncodeError> {
    let mut encoder = RowEncoder::rgb8(width, height, &EncodeOptions::lossy(80.0))?;
    for y in 0..height {
        let row = [(y * 255 / height) as u8, 80, 120].repeat(width as usize);
        encoder.push_rows(&row)?;
    }
    encoder.finish()
}
```

`encode_planes` takes YUV 4:2:0, such as a frame of video, without a conversion to RGB. The
samples have to be those of BT.601 in limited range, the only kind that WebP has:

```rust
use webp_turbo::{EncodeError, EncodeOptions, InputPlane, PlanarImage, encode_planes};

/// A frame of even width, without bytes between its rows.
fn frame(planes: [&[u8]; 3], width: u32, height: u32) -> Result<Vec<u8>, EncodeError> {
    let [y, cb, cr] = planes;
    let stride = width as usize;
    let planes = [
        InputPlane::new(y, stride),
        InputPlane::new(cb, stride / 2),
        InputPlane::new(cr, stride / 2),
    ];
    encode_planes(&PlanarImage::new(width, height, planes), &EncodeOptions::lossy(80.0))
}
```

`AnimationEncoder` takes whole pictures and the time in milliseconds at which each one is
shown. It stores only what changes from one to the next:

```rust
use webp_turbo::{AnimationEncoder, AnimationOptions, EncodeError, Lossy, PixelFormat, Pixels};

/// Frames of RGBA, each shown for 40 milliseconds.
fn animate(frames: &[Vec<u8>], width: u32, height: u32) -> Result<Vec<u8>, EncodeError> {
    let mut encoder = AnimationEncoder::new(width, height, &AnimationOptions::new())?;
    let mut time_ms = 0;
    for frame in frames {
        let pixels = Pixels::new(frame, width, height, PixelFormat::Rgba8);
        encoder.add_frame(pixels, time_ms, Lossy::new(75.0))?;
        time_ms += 40;
    }
    // The time at which the last frame ends.
    encoder.finish(Some(time_ms))
}
```

Metadata goes into the options, for a picture as for an animation:

```rust
use webp_turbo::{EncodeError, EncodeOptions, encode_rgba8};

fn tagged(pixels: &[u8], width: u32, height: u32) -> Result<Vec<u8>, EncodeError> {
    let (icc, exif, xmp) = ([0; 128], *b"II*\0", *b"<x:xmpmeta/>");
    let options = EncodeOptions::lossy(80.0)
        .with_icc_profile(&icc)
        .with_exif(&exif)
        .with_xmp(&xmp);
    encode_rgba8(pixels, width, height, &options)
}
```

The `mux` module changes the metadata or the frames of a file without encoding it again.

## Which function to use

The functions for one kind of input give the same pixels or the same file. They differ in
how much is in memory at once. The figures are what `webp-turbo` allocates at the peak
for an opaque lossy picture of 4096x3088, whose pixels take 51 MB as RGBA.

| You have | To decode | Memory |
| --- | --- | --- |
| the file in memory | `decode`, or `read` and then `Image::to_rgba8` or `to_pixels` | 51 MB, the pixels |
| the file, and a buffer for the pixels | `Image::write_rgba8` for exactly `rgba_len()` bytes, or `write_pixels` | 0.2 MB beside your buffer |
| the file, and a use for a few rows at a time | `Image::decode_pixel_rows` | 0.6 MB |
| the file, and a use for YUV | `Image::decode_planes`, or `decode_rows` for a few rows at a time | 19 MB, or 0.2 MB |
| an animation | `Image::animation` | the canvas is yours; another one is kept if a later frame needs it |
| a `Read` | `decode_from`, `write_pixels_from` or `decode_pixel_rows_from` | about 0.5 MB more than from memory; the file is not kept |
| a `Read`, for an animation or metadata | `read_from` | the file |
| pieces of the file as they arrive | `IncrementalDecoder` | 51 MB, the pixels |

A lossless picture depends on more of what came before: `decode_pixel_rows` takes 10 MB for
one of that size.

| You have | To encode | Memory |
| --- | --- | --- |
| pixels you keep | `encode_rgba8` or `encode` with a slice | 100 MB, your pixels included |
| pixels you can give away | the same with a `Vec`, which is freed early | 70 MB, your pixels included |
| rows that arrive | `RowEncoder` | 49 MB; until `finish` it holds 1.5 bytes a pixel |
| YUV planes | `encode_planes` | 47 MB, your planes included |
| frames | `AnimationEncoder` | two pictures, and the frames that are encoded |

`Lossy::with_low_memory` lowers what an encode of an opaque picture takes beside the
pixels. At the default method it goes from 49 to 22 MB at 4096x3088, and from 3.6 to 1.7
MB at 1280x720. It takes more time, and the files are up to 0.2% larger. Transparent
pictures and lossless files take more memory than this, and the setting does not change
that. A `RowEncoder` holds another byte a pixel for alpha, and four bytes a pixel for a
lossless file.

## Speed and quality

The settings are those of libwebp and give the same files. What each one buys depends on
the picture. The figures are for photographs (posters and backdrops at original size), a
rendered page of text, drawn user interfaces, and drawings in a few flat colours. They
were measured on one thread of an Apple M5 Max that was doing other work, so ratios are
steadier than absolute times. [docs/performance.md](docs/performance.md#settings) has
the tables for every setting.

**Lossy or lossless** matters more than any setting. A lossless photograph is ten times
the size of a lossy one at quality 75. Text, user interfaces and flat colours are smaller
lossless, at 18%, 65% and 25% of the lossy size, and exact.

**Method**, `Lossy::with_method`, trades time for size at about the same quality. It
goes from 0 to 6, and 4 is the default:

| Method | Size, photographs | Size, text | Size, user interfaces | CPU ms a megapixel, webp-turbo | CPU ms a megapixel, libwebp |
| --- | --: | --: | --: | --: | --: |
| 0 | 122% | 127% | 137% | 6.8 | 15.0 |
| 2 | 104% | 103% | 104% | 10.0 | 23.1 |
| 4 | 100% | 100% | 100% | 24.9 | 50.7 |
| 5 | 95% | 99% | 101% | 28.5 | 56.3 |
| 6 | 94% | 99% | 99% | 48.5 | 97.9 |

The times are for photographs. Method 2 has most of the savings for less than half the time
of method 4.

The other settings for lossy files are methods of `Lossy`:

| Setting | Effect |
| --- | --- |
| quality, `Lossy::new` | Photographs take 73% of the size at 50 and 194% at 90, compared with 75 |
| `with_preset` | Tunes for a kind of picture. Sizes move by up to 7%, and the quality with them |
| `with_sharp_yuv` | Cleaner edges between saturated colours, for 1.3 to 1.6 times the CPU time and up to 2% larger files. Drawings in flat colours grew by 30% |
| `with_alpha_quality` | Below 100, fewer levels of alpha. At 50 pictures with alpha were 25% to 35% smaller |
| `with_exact` | Keeps the colours of fully transparent pixels. Costs from 1% to 11% in size, depending on what is hidden |
| `with_low_memory` | Less memory for more time, as above |

For lossless files, methods of `Lossless`:

| Setting | Effect |
| --- | --- |
| `with_level` | From 0 to 9, 6 by default. Sets `with_method` and `with_effort` together. Level 9 makes text, user interfaces and flat colours 7% to 14% smaller than level 6, for 20 to 65 times the CPU time. Method 0, on its own, takes a third of the CPU time of method 4 for photographs, which grow by 10%, and makes text and user interfaces 7.5 and 6.3 times the size |
| `with_near_lossless` | Below 100, changes pixels slightly. At 60 photographs took 70% of the size, for 2.3 times the CPU time. Text and flat colours gain nothing |
| `with_exact` | As above. Costs from 0.1% to 17% in size |

libwebp takes 2.0 to 2.8 times the CPU time of `webp-turbo` for lossy files over these
settings, 2.7 to 3.4 times with sharp YUV, and 3.1 to 4.1 times for lossless
photographs. The two are closest in lossless files of text, user interfaces and flat
colours, where libwebp takes 1.1 to 1.3 times the CPU time with most methods. In the
memory for a lossy file without alpha or sharp YUV they are about level.

## Threads

Encoding and decoding use one thread, the caller's. Decoding never uses another.
`EncodeOptions::with_threads(2)` allows an encode a second one, and the file is the
same. On the two machines [below](#benchmarks), that made a lossy encode with alpha 1.4
and 1.6 times faster. It did not make a lossless one at method 6 faster. More than two
threads are not used, and on WebAssembly there is only the caller's.

## Untrusted files

A file of a few bytes can declare a picture of any size the format has. `DecodeLimits`
bounds the pixels, the width and the height, and a larger picture is refused before
memory is taken for it. Every function that decodes a file asks for limits:

```rust
use webp_turbo::{AlphaOutput, DecodeError, DecodeLimits, read};

fn upload(file: &[u8]) -> Result<Vec<u8>, String> {
    let limits = DecodeLimits::new(40_000_000) // pixels
        .with_max_memory(256 << 20); // bytes
    let decoded = read(file, limits).and_then(|image| image.to_rgba8(AlphaOutput::Straight));
    decoded.map_err(|error| match error {
        DecodeError::TooLarge { width, height, .. } => format!("{width}x{height} is too large"),
        DecodeError::TooMuchMemory { .. } => "takes too much memory".into(),
        DecodeError::Truncated { .. } => "the file is not complete".into(),
        error => error.to_string(),
    })
}
```

- **Pixels.** The default is 100 million, which are 400 MB as RGBA. A still can have
  up to 16383x16383, or 268 million, and is refused by default above 100 million.
- **Memory.** There is no limit unless `with_max_memory` sets one. It holds for all
  that a decode has allocated at once, the pixels included if they are in a new
  buffer. `read` refuses a picture that is over it whatever it is decoded to.
  `Image::memory_estimate` gives an estimate from the headers before anything is
  decoded. A lossy picture without alpha, decoded from a whole file, takes less than
  1 MB beside its pixels at any size.
- **Time.** It grows with the number of pixels. For an animation it can be all the
  pixels of the canvas for each frame. `Animation::num_frames` is known before the
  first one is decoded, and the caller decides how many to ask for.

A chunk's size, an offset or a count is checked against the bytes that are there
before it is used. A damaged file gives a `DecodeError`, whose variants tell a file that
ends early from one that is malformed, unsupported or over the limits. A failed
allocation for the pixels or for decoding is an error, too.

Seven fuzz targets cover decoding, encoding and containers, and run in CI under
AddressSanitizer, a tool that reports accesses outside of allocated memory.
[SECURITY.md](SECURITY.md) says how to report a vulnerability.

### Unsafe code

The kernels are the small functions that do the work on pixels. They are in one module,
`src/dsp`, and `unsafe` is denied everywhere else. No function of the API is
`unsafe`. The kernels for each instruction set are tested against the portable ones,
which are tested against libwebp. CI runs the portable kernels under Miri, which
looks for undefined behaviour, and those for x86-64 and AArch64 under AddressSanitizer.
[docs/unsafe-validation.md](docs/unsafe-validation.md) has the rules and a list of all
kernels.

## Processors

The portable Rust code is complete on its own and runs everywhere. These processors
also have kernels made for them:

| Architecture | Instruction sets | Chosen |
| --- | --- | --- |
| x86, x86-64 | SSE2, SSE4.1, AVX2, AVX-512 | when the program runs |
| AArch64 | NEON, dot product | when the program runs |
| WebAssembly | `simd128` | when the crate is compiled |

Files and pictures are the same with all of them. On x86 and AArch64 nothing has to be
enabled for the build.

A WebAssembly module cannot ask what the machine supports, so its vector instructions
are turned on for the build:

```sh
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown
```

Without the flag the module has only the portable code, and also runs in engines
without vector instructions.

To look into a problem, the environment variable `WEBP_TURBO_CPU` limits what is
used: `portable` for no vector kernels, or the newest set to allow, which is one of
`sse2`, `sse41`, `avx2`, `avx512`, `neon`, `dotprod` and `simd128`. Any other value
limits nothing. It is read once in a process. A few kernels that every processor of the
build target can run
[are not affected](docs/unsafe-validation.md#capping-the-instruction-set).

## Benchmarks

Against libwebp 1.6.0, built from its C source with its own vector kernels. One thread,
in memory, at quality 75. The files are byte for byte the same, so the tables have no
column for their size. CPU time is for a megapixel, and peak memory is the most that
the process held for any one picture, with the pixels and the program in it. Lower is
better in both.

Intel Xeon Platinum 8488C, with AVX-512 (AWS c7i.2xlarge):

| | CPU ms, webp-turbo | CPU ms, libwebp | Peak MB, webp-turbo | Peak MB, libwebp |
| --- | --: | --: | --: | --: |
| Decode, lossy | 7.00 | 8.20 | 32.0 | 32.3 |
| Decode, lossless | 6.99 | 16.29 | 40.9 | 73.0 |
| Encode, lossy, method 0 | 8.97 | 17.01 | 43.6 | 44.0 |
| Encode, lossy, method 4 | 34.42 | 71.81 | 57.0 | 58.6 |
| Encode, lossy, method 6 | 55.85 | 135.37 | 56.3 | 58.0 |
| Encode, lossy, method 4, sharp YUV | 46.19 | 140.05 | 99.4 | 132.3 |
| Encode, lossy, method 4, with alpha | 84.94 | 158.75 | 108.4 | 190.0 |
| Encode, lossless, method 0 | 83.39 | 203.30 | 118.8 | 189.3 |
| Encode, lossless, method 4 | 209.76 | 530.54 | 119.2 | 323.1 |
| Encode, lossless, method 6 | 215.67 | 516.49 | 84.6 | 180.8 |

AWS Graviton4, AArch64 with NEON and dot product (AWS c8g.2xlarge):

| | CPU ms, webp-turbo | CPU ms, libwebp | Peak MB, webp-turbo | Peak MB, libwebp |
| --- | --: | --: | --: | --: |
| Decode, lossy | 5.76 | 7.41 | 31.1 | 31.2 |
| Decode, lossless | 5.29 | 17.03 | 39.8 | 72.1 |
| Encode, lossy, method 0 | 8.50 | 19.52 | 42.4 | 43.3 |
| Encode, lossy, method 4 | 36.59 | 99.14 | 55.7 | 58.0 |
| Encode, lossy, method 6 | 57.79 | 143.00 | 55.0 | 57.4 |
| Encode, lossy, method 4, sharp YUV | 49.12 | 152.17 | 98.6 | 131.5 |
| Encode, lossy, method 4, with alpha | 78.43 | 217.04 | 107.4 | 189.4 |
| Encode, lossless, method 0 | 75.15 | 194.13 | 118.0 | 188.5 |
| Encode, lossless, method 4 | 189.12 | 525.99 | 118.2 | 322.3 |
| Encode, lossless, method 6 | 199.53 | 542.33 | 83.9 | 180.1 |

libwebp takes 1.2 to 3.2 times the CPU time of `webp-turbo` to decode, and 1.9 to 3.1
times to encode. The smallest difference is in decoding lossy files. For memory
the two are level in decoding lossy files, and within 5% in encoding them without
sharp YUV or alpha. In the other rows libwebp takes 1.3 to 2.7 times the memory.

The pictures are 48 posters and backdrops at original size, 256 megapixels in all, for
decoding, and five of them for encoding. The rows for alpha and for lossless method 6
are of one poster each. Each process was pinned to one core, and wall time was the
same as CPU time. The figures are from 2026-12-24, before the
release of 0.1.0. The build for Graviton4 had kernels for SVE2, since removed, which
took as long as those for the dot product. The conversion for sharp YUV has taken
less memory since: on an Apple M5 Max the peak is now 56 MB, and libwebp's is 150 MB.
So has an encode with alpha: there the peak is now 95 MB, and libwebp's is 203 MB.
[docs/performance.md](docs/performance.md) has all methods, wall time, more machines
and the way it was measured. `tools/webp-bench` compares the two on a directory of
WebP files of your own:

```sh
cargo run --release --locked -p webp-bench -- <directory>
```

### WebAssembly

CPU time to go once over the test images of this repository, on an Apple M-series Mac
in Wasmtime 47.0.3, and natively for comparison:

| | CPU ms, `simd128` | CPU ms, no flag | CPU ms, native | Peak MB, `simd128` | Peak MB, native |
| --- | --: | --: | --: | --: | --: |
| Decode, lossy | 36 | 61 | 27 | 15 | 9 |
| Decode, lossless | 10 | 13 | 8 | 14 | 6 |
| Encode, lossy, method 4 | 158 | 414 | 98 | 26 | 21 |
| Encode, lossy, method 6 | 294 | 593 | 209 | 26 | 21 |
| Encode, lossless, method 4 | 268 | 388 | 187 | 34 | 41 |
| Encode, lossless, method 6 | 444 | 767 | 301 | 34 | 42 |

The machine was doing other work at the time, so the ratios are more reliable than the
milliseconds. In Node.js 26, whose engine is V8, the portable code takes 1.4 times the CPU
time of `simd128` to decode lossy files and 1.9 times to encode them at method 4, and about
the same to decode lossless ones. The most used kernels have since been written for
WebAssembly directly: the build measured above takes 1.06 to 1.27 times their CPU time for
lossy decoding, lossy encoding and sharp YUV, and 1.01 to 1.06 times for lossless files.
All of this is for engines on an ARM processor. libwebp compiled to WebAssembly was not
part of the comparison.

## Where the code comes from

`webp-turbo` is a hard fork of
**[image-webp](https://github.com/image-rs/image-webp)** by the image-rs developers
(MIT OR Apache-2.0), taken at `9a82a7f`, just after v0.2.5. It is not rebased onto
image-webp. image-webp is an independent implementation that keeps its encoder simple and
forbids `unsafe`.

The encoder, the container editing and many of the vector kernels are ported from
**[libwebp](https://chromium.googlesource.com/webm/libwebp)** 1.6.0 (BSD 3-Clause), at
commit `4fa2191`. Kernels that libwebp does not have, such as those for AVX-512, are
written here. libwebp itself is compiled for the tests and the benchmarks only, and
the published crate has no C.

The [changelog](CHANGELOG.md) records how the code differs from image-webp.

### Migrating from image-webp

A file is read from a slice, with limits, and what to decode is asked for in one call
instead of being set on the decoder first. A file is written to a `Vec<u8>`, not to a
`Write`. For decoding:

| image-webp | webp-turbo |
| --- | --- |
| `WebPDecoder::new(Cursor::new(file))` | `read(file, limits)` |
| `WebPDecoder::new(reader)` | `read_from(reader, limits)`, or `decode_from(reader, limits, &options)` for the pixels |
| `dimensions()` | `width()` and `height()` |
| `is_lossy()` | `compression()` |
| `output_buffer_size()` | `output_size(&options)?.len` |
| `read_image(&mut buf)` | `write_pixels(&mut buf, &options)`, with `DecodeOptions::new(image.native_format())` for the same pixels |
| `set_lossy_upsampling(Bilinear)`, `(Simple)` | `DecodeOptions::with_upsampling(Upsampling::Fancy)`, `(Upsampling::Nearest)` |
| `set_memory_limit(n)` | `DecodeLimits::with_max_memory(n)` |
| `icc_profile()?`, `exif_metadata()?`, `xmp_metadata()?` | `icc_profile()`, `exif()`, `xmp()`, which borrow from the file |
| `read_frame(&mut buf)` until `NoMoreFrames` | `animation(&options)?`, then `next_frame(&mut buf)?` until `None` |
| `num_frames()`, `loop_count()` | the same, on `Animation` |
| `loop_duration()`, `reset_animation()` | `duration_ms()`, `rewind()`, on `Animation` |
| `background_color_hint()`, blue first | `Animation::background()`, an `Rgba` |
| `set_background_color([r, g, b, a])` | `Animation::with_background(Rgba::new(r, g, b, a))` |
| `DecodingError` | `DecodeError` |

Pictures over 100 million pixels are refused unless the limits allow more.

For encoding:

| image-webp | webp-turbo |
| --- | --- |
| `WebPEncoder::new(writer).encode(data, w, h, ColorType::Rgba8)` | `encode_rgba8(data, w, h, &EncodeOptions::lossless())`, and write the bytes it gives |
| `ColorType::Rgb8` | `encode(Pixels::new(data, w, h, PixelFormat::Rgb8), &options)` |
| `ColorType::L8`, `ColorType::La8` | `Pixels::luma8(data, w, h)`, `Pixels::luma_alpha8(data, w, h)` |
| `EncoderParams { use_lossy: true, lossy_quality: 90, .. }` | `EncodeOptions::lossy(90.0)` |
| `EncoderParams { use_predictor_transform: false, .. }` | none; `Lossless::new().with_level(0)` is the fastest |
| `set_icc_profile(v)`, `set_exif_metadata(v)`, `set_xmp_metadata(v)` | `EncodeOptions::with_icc_profile(&v)`, `with_exif(&v)`, `with_xmp(&v)` |
| `EncodingError` | `EncodeError` |

A lossless file does not keep the colours of fully transparent pixels unless
`Lossless::with_exact(true)` is set.

## Licence

`(MIT OR Apache-2.0) AND BSD-3-Clause`.

- The code from image-webp, and the code written for this fork, is under either the
  [MIT licence](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), at your
  option.
- The code ported from libwebp is Google's, under the
  [BSD 3-Clause licence](LICENSE-BSD-3-Clause). Each file that holds such code says so
  in its header.

To use the crate you comply with both: keep the copyright notices, for the first part
pick MIT or Apache-2.0, and do not use the names of Google or of libwebp's contributors
to endorse a product. None of it is copyleft. Google's patent grant for libwebp is in
[PATENTS](PATENTS).

[CONTRIBUTORS.md](CONTRIBUTORS.md) names the people whose work this is.
