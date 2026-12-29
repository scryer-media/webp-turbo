# Changelog

## Fork

How this crate differs from [image-webp](https://github.com/image-rs/image-webp)
at the commit it was taken from, `9a82a7f` (just after v0.2.5).

- The crate is named `webp-turbo` and its library `webp_turbo`.
- The licence is `(MIT OR Apache-2.0) AND BSD-3-Clause`. The crate ships
  libwebp's `LICENSE-BSD-3-Clause` and `PATENTS` beside the MIT and Apache
  texts, for the code based on libwebp.
- The minimum Rust version is 1.94, up from 1.80.1, and the edition is 2024.
- `unsafe` is no longer forbidden across the crate. It is denied everywhere
  except the `dsp` module, which holds the pixel kernels.
- The encoder is a port of libwebp's, lossy and lossless, in place of
  image-webp's own.
- Animation frames are composed as libwebp composes them.
- The public API is another one: `read` and `decode` in place of `WebPDecoder`,
  `encode_rgba8` and `encode` in place of `WebPEncoder`. "Moving from image-webp"
  below has the calls side by side.
- A file is taken as a slice, with limits (`DecodeLimits`) for its size and for
  memory that every caller states.
- Errors are values that can be compared, without strings or `std::io::Error`
  (`DecodeError`, `EncodeError`, `mux::MuxError`). Only `ReadError`, of the
  functions that take a reader, has the error of that.
- The decoder writes other layouts than RGB and RGBA, premultiplied ones among
  them, rows with padding, and a part of an image.
- `IncrementalDecoder` decodes a still image while its file arrives, and
  `decode_from` does so from a reader. `read_from` reads a whole file.
- A picture can be decoded a few rows at a time (`decode_pixel_rows`), and a lossy one
  to its planes (`decode_rows`, `decode_planes`).
- A picture can be encoded from rows that come a few at a time (`RowEncoder`).
- `AnimationEncoder` encodes animations, and the `mux` module edits containers.
- On WebAssembly, a build with `simd128` has vector kernels.
- The `_benchmarks` feature is gone. The crate has no features, and no
  dependencies. A program that only decodes has none of the encoder in it, and the
  other way round, because the linker drops what is not reached; `cargo xtask linked`
  checks that.
- The tests compare against libwebp 1.6.0 through `libwebp-sys`, in place of
  the `webp` crate and its libwebp 1.3.1.

## 0.1.1

Fixes:
 - Encoding grey or grey and alpha pixels with a stride no longer panics, or refuses
   the buffer, when the buffer goes on after the last row. This was so with sharp YUV,
   with dithering, and for grey and alpha pixels that are said to be opaque, also as
   a frame of an animation.
 - `IncrementalDecoder` counts the first partition of a lossy image against
   `DecodeLimits::max_memory` before it copies it. A file could have it hold up to
   512 KiB over the limit until the image was refused.
 - Decoding a lossless image with a palette no longer takes up to 1 KiB outside
   `DecodeLimits::max_memory` for the colours of the palette.
 - Decoding counts a buffer that grows at its old and its new size together against
   `DecodeLimits::max_memory`, and the lookup tables of a lossless image are not
   moved once they are allocated. The limit now holds with an allocator that moves a
   block when it grows, where a lossless image could take up to about 1.6 times the
   limit.

## 0.1.0

The first release. The reference is libwebp 1.6.0: the same pixels and settings give
the file libwebp writes on one thread, byte for byte, and a file decodes to the pixels
libwebp gives. `docs/libwebp.md` in the repository says what that covers and where the
two differ. What follows is measured against image-webp 0.2.5, which this crate was
forked from.

Decoding:
 - `read` gives an `Image` for the bytes of a file without decoding anything: the size,
   the kind of compression, the metadata and an estimate of the memory
   (`Image::memory_estimate`). `decode` gives the RGBA pixels at once.
 - Pixels can be RGB, BGR, RGBA, BGRA or ARGB, with the colours multiplied by alpha or
   not, in a new buffer or the caller's, with a stride, and for a part of a still image
   (`DecodeOptions`, `PixelFormat`, `AlphaOutput`, `Crop`, `Upsampling`).
 - `Image::decode_pixel_rows` hands out finished rows a few at a time, so that the
   pixels are never held as a whole. `Image::decode_rows` and `Image::decode_planes`
   give the YUV 4:2:0 planes and alpha of a lossy image.
 - `IncrementalDecoder` decodes a still image while its file arrives. Its work is in
   proportion to the file however small the pieces are.
 - `decode_from`, `read_from`, `write_pixels_from` and `decode_pixel_rows_from` take any
   `std::io::Read`.
 - `Animation`, from `Image::animation`, composes frames exactly as libwebp's
   `WebPAnimDecoder` does. Translucent frames differ slightly from image-webp, because
   the blending rounds as libwebp's does.

Encoding:
 - The lossy and lossless encoders are ports of libwebp's: all methods, presets,
   segmentation, filtering, target size and PSNR, partitions, sharp YUV conversion,
   alpha planes and near-lossless.
 - `encode_rgba8` takes pixels in the common layout, `encode` takes `Pixels` in any
   layout, and `encode_planes` takes YUV 4:2:0 planes, read in place.
 - `RowEncoder` takes the rows of a picture a few at a time and writes the file
   `encode_rgba8` writes.
 - `EncodeOptions` has the coding, the threads and the metadata. `Lossy` and `Lossless`
   are types of their own, so that a setting without effect cannot be given. A setting
   out of range is an error that names it, and is not clamped.
 - `AnimationEncoder` is a port of libwebp's `WebPAnimEncoder`.
 - An encode runs on the calling thread. `EncodeOptions::with_threads` lets it use a
   second one, as libwebp does, for the same file.

Containers:
 - `mux::Mux` reads a WebP file, changes its image, frames, animation settings and
   metadata, and writes it again without encoding anything.

Limits and errors:
 - Every decode takes `DecodeLimits`: the most pixels, columns, rows and bytes of
   memory. The default is `MAX_PIXELS`, 100 million. What would take more memory than
   the limit is refused with `DecodeError::TooMuchMemory` before it is allocated.
 - `DecodeError`, `EncodeError` and `mux::MuxError` are values that can be compared,
   with the sizes and limits they are about. `ReadError` keeps the errors of a reader
   apart from those of the decoder.
 - The decoder returns an error when the system has no memory for an image, where it
   ended the process.

Speed and memory:
 - Kernels for SSE2, SSE4.1, AVX2, AVX-512, NEON, the AArch64 dot product extension
   and WebAssembly's `simd128`, for decoding and encoding. On x86 and AArch64 they are
   chosen for the running CPU; on WebAssembly they are in a build with
   `-C target-feature=+simd128`. The portable code is complete without them.
 - `cpu_level` names the instruction set in use, and the environment variable
   `WEBP_TURBO_CPU` limits it.
 - Decoding and encoding took less CPU time than libwebp in every case measured, and
   about the same memory or less. `docs/performance.md` has the figures.

Removed:
 - image-webp's `WebPDecoder`, `WebPDecodeOptions`, `WebPEncoder`, `EncoderParams`,
   `DecodingError`, `EncodingError` and the `vp8` module, as listed below.
 - The `_benchmarks` feature. The crate has no features.
 - The dependencies on `byteorder-lite` and `quick-error`. The crate has none.

Moving from image-webp:

| image-webp | webp-turbo |
|---|---|
| `WebPDecoder::new(Cursor::new(file))` | `read(&file, limits)` |
| `WebPDecoder::new(reader)` | `read_from(reader, limits)`, or `decode_from(reader, limits, &options)` for the pixels |
| `dimensions()` | `width()`, `height()` |
| `output_buffer_size()` | `output_size(&options)?.len` |
| `read_image(&mut buf)` | `write_rgba8(&mut buf, alpha)` with `rgba_len()` bytes, or `write_pixels(&mut buf, &DecodeOptions::new(image.native_format()))` for the same layout |
| `set_lossy_upsampling(Bilinear)`, `(Simple)` | `DecodeOptions::with_upsampling(Upsampling::Fancy)`, `(Upsampling::Nearest)` |
| `set_memory_limit(n)` | `DecodeLimits::default().with_max_memory(n)` |
| `is_lossy()` | `compression()` |
| `icc_profile()?`, `exif_metadata()?`, `xmp_metadata()?` | `icc_profile()`, `exif()`, `xmp()` |
| `read_frame(&mut buf)` until `NoMoreFrames` | `animation(&options)?`, then `next_frame(&mut buf)?` until `None` |
| `num_frames()`, `loop_count()` | the same, of `Animation` |
| `loop_duration()`, `reset_animation()` | `duration_ms()`, `rewind()` |
| `background_color_hint()`, blue first | `Animation::background()`, red first |
| `set_background_color([r, g, b, a])` | `animation.with_background(Rgba::new(r, g, b, a))` |
| `WebPEncoder::new(w).encode(data, w, h, color)` | `encode(Pixels::new(data, w, h, format), &EncodeOptions::lossless())`; to keep the colours of transparent pixels, `Lossless::new().with_exact(true)` |
| `ColorType::L8`, `ColorType::La8` | `Pixels::luma8`, `Pixels::luma_alpha8` |
| `EncoderParams { use_lossy: true, lossy_quality, .. }` | `EncodeOptions::lossy(quality)` |
| `set_icc_profile`, `set_exif_metadata`, `set_xmp_metadata` | `EncodeOptions::with_icc_profile`, `with_exif`, `with_xmp` |
| `DecodingError`, `EncodingError` | `DecodeError`, `EncodeError` |
| `vp8::Vp8Decoder` | `read`, then `decode_rows` or `decode_planes`, for the planes of a WebP file |

## image-webp releases

The notes below are image-webp's own, for the versions this crate descends
from.


### Version 0.2.5

Changes:
 - Added initial support for lossy encoding via `EncoderParams` (#161, #164,
   #167, #170)
 - Made lossless encoder output deterministic when Huffman code lengths are tied
   (#201)

Bug fixes:
 - Fixed several compositing bugs for animated images (#171, #178, #214)
 - Fixed off-by-one error in alpha blending (#210)
 - Fixed `reset_animation` not resetting the full animation state (#216)
 - Fixed decoding of lossless images with a width or height of exactly 16384
   pixels (#179)

### Version 0.2.4

Changes:
 - Changed default upscaling to bilinear interpolation to match libwebp (#147)

Bug fixes:
 - Fixed all remaining divergences against libwebp in loop filtering (#148, #149)

Optimizations:
 - Optimized predictors in lossless_transform (#152)
 - Improved performance of horizontal loop filtering (#151, #156)


### Version 0.2.3

Changes:
 - Do not reject images with ICC profile bit set but missing ICCP chunk (#143)

Bug Fixes:
 - Fixed a bug that caused the last chroma macroblock in the image to be sometimes decoded incorrectly (#144)

### Version 0.2.2

Changes:
 - Do not apply background color to animated images by default to better match libwebp behavior (#135)

Bug Fixes:
 - Fixed a bug in the loop filter causing subtly but noticeably incorrect decoding of some lossy images (#140)

Optimizations:
 - Remove bounds checks from color transform hot loop (#133)
 - Optimize resolving indexed images into RGB colors (#132, #134)

### Version 0.2.1

Changes:
 - Increased the required Rust compiler version to v1.80

Optimizations:
 - Removed bounds checks from hot loops in `read_coefficients()` (#121)
 - Faster YUV -> RGBA conversion for a 7% speedup on lossy RGBA images (#122)
 - Faster alpha blending for up to 20% speedup on animated images (#123)
 - Much faster arithmetic decoding for up to 30% speedup on lossy images (#124)
 - Avoid unnecessarily cloning image data for a 4% speedup (#126)

### Version 0.2.0

Breaking Changes:
- `WebPDecoder` now requires the passed reader implement `BufRead`.

Changes:
- Add `EncoderParams` to make predictor transform optional.

Bug Fixes:
- Several bug fixes in animation compositing.
- Fix indexing for filling image regions with tivial huffman codes.
- Properly update the color cache when trivial huffman codes are used.

Optimizations:
- Substantially faster decoding of lossless images, by switching to a
  table-based Huffman decoder and a variety of smaller optimizations.

### Version 0.1.3

Changes:
- Accept files with out-of-order "unknown" chunks.
- Switched to `quick-error` crate for faster compliation.

Bug Fixes:
- Fixed decoding of animations with ALPH chunks.
- Fixed encoding bug for extended WebP files.
- Resolved compliation problem with fuzz targets.

Optimizations:
- Faster YUV to RGB conversion.
- Improved `BitReader` logic.
- In-place decoding of lossless RGBA images.

### Version 0.1.2

- Export `decoder::LoopCount`.
- Fix decode bug in `read_quantization_indices` that caused some lossy images to
  appear washed out.
- Switch to `byteorder-lite` crate for byte order conversions.

### Version 0.1.1

- Fix RIFF size calculation in encoder.

### Version 0.1.0

- Initial release
