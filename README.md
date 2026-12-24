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
webp-turbo = "0.3"
```

The build needs Rust 1.94 or newer and nothing else. There are no feature flags.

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
`read` and `to_rgba8` in one.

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

`IncrementalDecoder` decodes a still picture while its file arrives. The rows that are
finished can be shown before the rest is there:

```rust
use std::error::Error;
use std::io::Read;
use webp_turbo::{DecodeLimits, DecodeOptions, IncrementalDecoder, PixelFormat, Progress};

fn receive(mut source: impl Read) -> Result<Vec<u8>, Box<dyn Error>> {
    let options = DecodeOptions::new(PixelFormat::Rgba8);
    let mut decoder = IncrementalDecoder::new(DecodeLimits::default(), &options);
    let mut piece = [0; 4096];
    loop {
        let len = source.read(&mut piece)?;
        if len == 0 {
            // An error, unless the picture is complete.
            decoder.finish()?;
            break;
        }
        if decoder.push(&piece[..len])? == Progress::Complete {
            break;
        }
        // `decoder.rows()` has the first `decoder.num_rows()` rows.
    }
    Ok(decoder.into_pixels())
}
```

### Encode

The [crate documentation](https://docs.rs/webp-turbo) describes the functions and
settings for encoding pictures and animations.

## Threads

Encoding and decoding use one thread, the caller's. Decoding never uses another. An
encode can be allowed a second one, and writes the same file with it. On the
two machines below, that made a lossy encode with alpha 1.4 and 1.6 times faster. It did
not make a lossless one at method 6 faster.

## Untrusted files

A file of a few bytes can declare a picture of any size the format has. `DecodeLimits`
bounds the pixels, the width and the height, and a larger picture is refused before
memory is taken for it. `read`, `decode` and `IncrementalDecoder` all ask for limits:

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
  buffer. `Image::memory_estimate` gives an estimate from the headers before anything
  is decoded. A lossy picture without alpha, decoded from a whole file, takes less than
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

`webp-turbo` takes 1.2 to 3.2 times less CPU time to decode than libwebp, and 1.9 to 3.1
times less to encode. The smallest difference is in decoding lossy files. For memory
the two are level in decoding lossy files, and within 5% in encoding them without
sharp YUV or alpha. In the other rows `webp-turbo` takes 1.3 to 2.7 times less.

The pictures are 48 posters and backdrops at original size, 256 megapixels in all, for
decoding, and five of them for encoding. The rows for alpha and for lossless method 6
are of one poster each. Each process was pinned to one core, and wall time was the
same as CPU time. Energy was not measured. The figures are from 2026-12-24, before the
release of 0.3.0. The build for Graviton4 had kernels for SVE2, since removed, which
took as long as those for the dot product. The conversion for sharp YUV has taken
less memory since: on an Apple M5 Max the peak is now 56 MB, and libwebp's is 150 MB.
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
milliseconds. In Node.js 26, whose engine is V8, `simd128` takes 1.4 times less CPU time to
decode lossy files and 1.9 times less to encode them at method 4, and makes little
difference to decoding lossless ones. The figures say nothing about engines on x86-64,
nor about libwebp compiled to WebAssembly.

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
instead of being set on the decoder first. For decoding:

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
