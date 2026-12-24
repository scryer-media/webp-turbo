# webp-turbo

[![ci](https://github.com/scryer-media/webp-turbo/actions/workflows/ci.yml/badge.svg)](https://github.com/scryer-media/webp-turbo/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/webp-turbo.svg)](https://crates.io/crates/webp-turbo)
[![docs.rs](https://docs.rs/webp-turbo/badge.svg)](https://docs.rs/webp-turbo)

WebP images for Rust: decode and encode, lossy and lossless, with alpha and
animation, and no C in the build.

```toml
[dependencies]
webp-turbo = "0.3"
```

It needs Rust 1.97.1 or newer, and has no feature flags.

- **Decoder:** every WebP feature: lossy and lossless, alpha, animation, the
  simple and extended formats, and the ICC, EXIF and XMP chunks. The pixels are
  those libwebp gives, animation frames included.
- **Encoder:** a port of libwebp's, lossy and lossless, with alpha and all of
  libwebp's settings and presets. The same pixels and settings give the same
  file, byte for byte, as libwebp on one thread.
- **Animation and containers:** the `mux` module encodes animations, and takes
  WebP files apart and puts them together: frames, metadata and other chunks.

What "the same as libwebp" means exactly, and where this crate differs on
purpose, is in [docs/libwebp.md](docs/libwebp.md).

## Usage

### Decoding

```rust
use std::io::Cursor;
use webp_turbo::{DecodingError, WebPDecoder};

fn decode(file: &[u8]) -> Result<(u32, u32, Vec<u8>), DecodingError> {
    let mut decoder = WebPDecoder::new(Cursor::new(file))?;
    let (width, height) = decoder.dimensions();
    let size = decoder.output_buffer_size().ok_or(DecodingError::ImageTooLarge)?;
    // RGBA if `decoder.has_alpha()`, RGB if not.
    let mut pixels = vec![0; size];
    decoder.read_image(&mut pixels)?;
    Ok((width, height, pixels))
}
```

`set_output_format` chooses another order of the bytes: BGR, BGRA or ARGB, and
RGBA, BGRA or ARGB with the colours multiplied by alpha. `set_crop` decodes a
part of a still image. The pixels are then written that way as they are decoded:

```rust
use std::io::Cursor;
use webp_turbo::{CropRect, DecodingError, OutputFormat, WebPDecoder};

/// The left upper quarter, as a browser's or toolkit's surface needs it.
fn decode_quarter(file: &[u8]) -> Result<Vec<u8>, DecodingError> {
    let mut decoder = WebPDecoder::new(Cursor::new(file))?;
    let (width, height) = decoder.dimensions();
    decoder.set_output_format(Some(OutputFormat::BgraPremultiplied))?;
    decoder.set_crop(Some(CropRect::new(0, 0, width.div_ceil(2), height.div_ceil(2))))?;
    let size = decoder.output_buffer_size().ok_or(DecodingError::ImageTooLarge)?;
    let mut pixels = vec![0; size];
    decoder.read_image(&mut pixels)?;
    Ok(pixels)
}
```

`IncrementalDecoder` decodes a still image while its file arrives. The rows that
are finished can be shown before the rest is there:

```rust
use std::io::Read;
use webp_turbo::{DecodingError, IncrementalDecoder, IncrementalStatus};

fn decode_stream(mut source: impl Read) -> Result<Vec<u8>, DecodingError> {
    let mut decoder = IncrementalDecoder::new();
    let mut piece = [0; 4096];
    loop {
        let len = source.read(&mut piece)?;
        if len == 0 {
            // An error, unless the image is complete.
            decoder.finish()?;
            break;
        }
        if decoder.append(&piece[..len])? == IncrementalStatus::Complete {
            break;
        }
        // `decoder.rows()` has the first `decoder.num_rows()` rows.
    }
    Ok(decoder.into_pixels())
}
```

The reader of a `WebPDecoder` is anything that is `BufRead` and `Seek`. If
`decoder.is_animated()`, each call of `read_frame` gives the next canvas and
how long to show it, in milliseconds.

### Encoding

An `EncoderConfig` holds libwebp's settings, under libwebp's names. The default
is lossy at quality 75.

```rust
use webp_turbo::{ColorType, EncoderConfig, EncodingError, WebPEncoder};

fn encode_lossy(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>, EncodingError> {
    let config = EncoderConfig {
        quality: 80.0,
        method: 6,
        ..EncoderConfig::default()
    };
    let mut file = Vec::new();
    let mut encoder = WebPEncoder::new(&mut file);
    encoder.set_config(config);
    encoder.encode(rgb, width, height, ColorType::Rgb8)?;
    Ok(file)
}

fn encode_lossless(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, EncodingError> {
    let mut config = EncoderConfig::default();
    // From 0, the fastest, to 9, the smallest files.
    config.lossless_preset(6)?;
    let mut file = Vec::new();
    let mut encoder = WebPEncoder::new(&mut file);
    encoder.set_config(config);
    encoder.encode(rgba, width, height, ColorType::Rgba8)?;
    Ok(file)
}
```

`EncoderConfig::preset` starts from one of libwebp's presets for a kind of
picture, such as `Preset::Photo`. Lossless encoding leaves out the colour of
fully transparent pixels unless `exact` is set. A `WebPEncoder` without a
config is lossless.

## Speed

The kernels are chosen for the running CPU, when it is first needed: SSE2,
SSE4.1, AVX2 and AVX-512 on x86, and NEON and the dot product extension on
AArch64. Nothing has to be enabled at compile time. Every kernel has a portable
version, used on all other targets, and gives the same result on every CPU.
[docs/unsafe-validation.md](docs/unsafe-validation.md) lists the kernels and what
checks them.

For tests and comparisons, the environment variable `WEBP_TURBO_CPU` limits
what is used: `portable` for no vector kernels, or the newest set to allow,
one of `sse2`, `sse41`, `avx2`, `avx512`, `neon`, `dotprod` and `simd128`. Any other value
limits nothing. It is read once for each process.

### WebAssembly

WebAssembly has no way to ask the machine what it supports, so there the kernels
are chosen when the crate is compiled. To use the vector instructions, build with
`simd128`:

```sh
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown
```

Without the flag the module holds only the portable code, which gives the same results
and runs on engines without vector instructions.

### Measuring

`tools/webp-bench` measures this crate against libwebp on a directory of WebP
files of your own:

```sh
cargo run --release --locked -p webp-bench -- <directory>
```

[docs/performance.md](docs/performance.md) has the time and memory of both on three
CPUs.

## Why a fork?

`webp-turbo` is a fork of
**[image-webp](https://github.com/image-rs/image-webp)** by the image-rs
developers (MIT OR Apache-2.0), taken at upstream `9a82a7f`, just after
v0.2.5. It is a hard fork: it is not rebased onto image-webp, nothing is sent
back, and the two will diverge.

image-webp is an independent implementation that keeps its encoder simple and
forbids `unsafe`. The `-turbo` crates aim elsewhere: output and speed on par
with the reference implementation, here Google's
[libwebp](https://chromium.googlesource.com/webm/libwebp), by porting its
code to Rust and using architecture-specific code where it pays. Every such
path is checked against libwebp and against the portable Rust path.

### Moving from image-webp

The API started as image-webp's, so most code moves over by renaming
`image_webp::` to `webp_turbo::`. `EncoderParams` still works; `EncoderConfig`
gives all of the encoder's settings. Every difference is listed in
[CHANGELOG.md](CHANGELOG.md) under "Fork" and "0.3.0".

## Licence

`(MIT OR Apache-2.0) AND BSD-3-Clause`.

- The code from image-webp, and the code written for this fork, is under
  either the [MIT licence](LICENSE-MIT) or the
  [Apache License 2.0](LICENSE-APACHE), at your option.
- The code ported from libwebp is Google's, under the
  [BSD 3-Clause licence](LICENSE-BSD-3-Clause). Each file that holds such
  code says so in its header. Google's patent grant for libwebp is in
  [PATENTS](PATENTS).

To use the crate you comply with both: keep the copyright notices, and for
the first part pick MIT or Apache-2.0. None of it is copyleft.

[CONTRIBUTORS.md](CONTRIBUTORS.md) names the people whose work this is.
