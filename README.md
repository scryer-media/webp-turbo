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

It needs Rust 1.97.1 or newer.

## Status

- **Decoder:** every WebP feature: lossy and lossless, alpha, animation, the
  simple and extended formats, and the ICC, EXIF and XMP chunks.
- **Encoder:** lossless and lossy. Today it is image-webp's encoder, which is
  fast and basic: its files are larger than libwebp's at the same quality.
  Porting libwebp's encoder is the work this fork exists for; the
  [changelog](CHANGELOG.md) records what has landed.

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
`image_webp::` to `webp_turbo::`. Every difference is listed in
[CHANGELOG.md](CHANGELOG.md) under "Fork".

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
