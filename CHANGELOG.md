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

## 0.3.0 (unreleased)

The first version of the fork. The reference is libwebp 1.6.0; `docs/libwebp.md`
in the repository says what matching it means and where the two differ.

Lossy encoder:
 - New, ported from libwebp: all methods, segmentation, filtering, target size
   and PSNR, partitions, and sharp YUV conversion. Its files are those libwebp
   writes on one thread, byte for byte.

Lossless encoder:
 - Replaced by a port of libwebp's, with near-lossless encoding. Its files, too,
   are libwebp's byte for byte.

Encoding:
 - Added `encode_rgba8`, for pixels in the common layout, `encode`, for `Pixels` in
   any layout with or without padding, and `encode_planes`, for a `PlanarImage` of
   YUV 4:2:0, which is read in place. They return the bytes of the file.
 - Added `RowEncoder`, which takes the RGBA8 or RGB8 rows of a picture a few at a time
   and converts them as they come, so that its pixels are never held as a whole. The
   file is that of `encode_rgba8`. Rows that do not fit are refused
   (`EncodeError::RowLength`, `EncodeError::RowCount`), and the encoder can go on.
 - The sharp YUV conversion holds the planes it makes and a few rows, instead of
   planes of its own of 7 bytes a pixel.
 - Added `EncodeOptions`, which has the coding, the threads and the metadata. The
   settings of `Lossy` and `Lossless` coding are types of their own, so that a
   setting that has no effect cannot be given. `Preset` has libwebp's presets, and
   `Lossless::with_level` its levels.
 - Added `EncodeError`. A setting out of range is an error that names it
   (`Setting`), and is not clamped.
 - An encode runs on the calling thread. `EncodeOptions::with_threads` lets it use
   a second one, as libwebp does, for the same file.

Alpha:
 - Lossy images with transparency are written with an alpha plane, compressed
   and filtered as `Lossy` says.

Animation:
 - Added `AnimationEncoder`, a port of libwebp's `WebPAnimEncoder`, which chooses
   the rectangle, blending and disposal of each frame, key frames, and lossy or
   lossless coding with `AnimationOptions::with_mixed_coding`.
 - Animation frames are composed exactly as `WebPAnimDecoder` does. Translucent
   frames differ slightly from image-webp, because the blending rounds as
   libwebp's does. On an empty canvas, fully transparent pixels keep the colour
   stored in the file.
 - Background colours are of the new type `Rgba`, in that order.
 - If a frame is damaged, the buffer given to `Animation::next_frame` holds the
   canvas as it was before that frame.

Containers:
 - Added `mux::Mux`, which reads a WebP file, changes its image, frames,
   animation settings and metadata, and writes it again. A change that is refused
   leaves the container as it was, with a `mux::MuxError` that says why. For a file
   that cannot be read, that is the chunk it ends in or the rule it breaks, as in
   `DecodeError`.

Decoding:
 - Added `read`, which gives an `Image` for the bytes of a file, and `decode`,
   which gives its RGBA pixels at once (`DecodedPixels`, with the width, the height
   and the format). The size, the kind of compression, the metadata, the length of its RGBA pixels (`Image::rgba_len`) and an
   estimate of the memory (`Image::memory_estimate`, for each `DecodeOutput`) are
   known before anything is decoded. An animation is decoded to its
   first frame.
 - Pixels can be RGB, BGR, RGBA, BGRA or ARGB, and those with alpha multiplied by
   it. Images are converted straight to the layout, and animations composed in it.
   ARGB is for still images only.
 - A part of a still image can be decoded (`Crop`). Rows below it are not decoded,
   and what is around it is not converted.
 - Added `DecodeLimits`, which both take: the most pixels, columns, rows and
   bytes of memory. The default is `MAX_PIXELS`, 100 million.
 - Added `DecodeOptions` with `PixelFormat`, `AlphaOutput`, `Crop` and
   `Upsampling`, and a stride: rows can be written into a larger buffer, whose
   padding is left alone.
 - Added `Image::write_rgba8`, for a buffer of exactly `Image::rgba_len` bytes, and
   `Image::write_pixels`, for one of at least the `len` that `Image::output_size` gives.
 - Added `Animation`, from `Image::animation`: each frame is written as a whole
   canvas, with its number, time and duration (`FrameInfo`). Times are in milliseconds,
   as `u64`, wherever they are given or taken.
 - Added `IncrementalDecoder` and `Progress`: a still image is decoded while its
   file arrives, in pieces (`push`) or in a buffer that grows (`update`), and the
   rows that are finished can be used at once. It takes the limits and options of
   an `Image`, and gives the same pixels. Animations are refused.
   Decoding takes a time in proportion to the file however small the pieces are:
   what could not be decoded yet is tried again once there is an eighth more of it.
 - Added `decode_from`, which decodes from any `std::io::Read` and gives
   `DecodedPixels` in the format that the options ask for: a still image while it is
   read, in pieces of 16 KiB, and an animation to its first frame once all of it is there.
   `read_from` reads a whole file and gives an `OwnedImage`, for the
   frames of an animation and metadata. Both hold what they read to the limit for
   memory. `ReadError` keeps the errors of the reader apart from those of the decoder.
 - Added `Image::decode_pixel_rows`, which hands out finished rows a few at a time, so
   that the pixels are never held as a whole. `decode_pixel_rows_from` does so from a
   reader, without holding the file either.
 - Added `Image::decode_rows`, which hands out rows of the YUV 4:2:0 planes and alpha
   of a lossy image as they are in the file (`CodedRows`, `PlaneRows`), the alpha
   always together with the colours of the same rows, and `Image::decode_planes`,
   which gives them whole (`PlanarPicture`), for `encode_planes` too.
 - Added `write_pixels_from`, which decodes from a reader to a buffer of the caller.
 - The blocks of a lossy macroblock are reconstructed together, and its
   vertical edges are filtered together.
 - The flags for unchanged coefficient probabilities in a lossy frame header
   are read in runs, which matters most for very small images.
 - Lossless predictors that need the pixel to the left work on several rows at
   once, and a literal pixel is read with one table lookup where the codes of
   the image allow it.
 - Most images with a palette and no other transform are decoded to their
   indices, which are then replaced by their colours in the output.

Encoding, which still writes the files libwebp writes:
 - Without rate-distortion optimisation, the lossy encoder writes the file from
   the levels it found when it gathered the statistics, instead of quantising
   again.
 - With it, a prediction mode is given up as soon as it cannot be the best one,
   and predictions that are the same are tried once.
 - The lossless encoder rejects candidates for a match earlier, and chooses how
   to look for them by the content of the image.
 - The lossless encoder chooses its transforms faster where many pixels are the
   same as the one to the left or above.
 - The portable lossy encoder and RGB to YUV kernels, which run where a CPU
   has no kernels of its own, work on many blocks at once and without
   branches.
 - The lossless encoder compares palette indices and alpha values eight at a
   time when it looks for matches, and measures a pair of histograms from
   its small groups of symbols first.
 - The lossless encoder counts and writes the symbols of a tile together, and
   passes over the pixels of long copies in flat images when it looks for the
   cheapest symbols.
 - Very small pictures are set up with smaller tables, and the costs of their
   levels are computed once for all levels with the same code.
 - The search for a filter strength compares a macroblock for all filter strengths
   together, and the source only once.
 - The tokens of small levels come from a table, and bits are written without a
   branch on their value.
 - RGBA import, dithering and the averaging of chroma by alpha work on several
   pixels at a time. Translucent pixels are converted in long runs.

Errors:
 - Added `DecodeError`, with `Malformed`, `Unsupported`, `Vp8Error` and
   `LosslessError`: values that can be compared and copied, with the sizes and
   limits they are about. The decoder works with them inside.
 - The decoder fails with an error when the system has no memory for an image,
   where it ended the process.

Memory:
 - A lossless image with alpha is decoded in the caller's buffer if that is
   aligned to four bytes. Otherwise the decoder keeps as many pixels as the
   longest copy in the image can reach back, and at least 16 rows, instead of
   up to 1048576 pixels. Most palette images need neither.
 - `decode_from` and `write_pixels_from` decode it in the output, too, while the file
   is read. `IncrementalDecoder` keeps the pixels that can be copied, so that its rows
   can be used as soon as they are finished.
 - The canvas of an animation is kept only while a later frame needs it, and
   without an alpha channel if no frame says that it has one.
 - The lossless encoder stores only the copies among its matches, sizes its
   tables by what the image needs, and transforms a picture in place when it
   can. At method 0 images with a palette take less.
 - The match search of the lossless encoder uses one table where a second one
   would hold only a few pixels, and buffers of one size for all the ways it
   tries to code an image, so that the allocator can reuse them.
 - An alpha plane that is stored uncompressed is kept in memory only once.
 - A lossless animation is encoded with one canvas less.
 - An alpha plane is compressed from its values, at one byte a pixel instead of
   four.
 - A lossless image with a palette is encoded from indices of one byte a pixel
   instead of four.

Memory limit:
 - `DecodeLimits::with_max_memory` covers images and frames. What takes more than
   the limit is refused with `DecodeError::TooMuchMemory`: a lossy image from its
   headers, by an estimate that is never too low, and lossless data and compressed
   alpha before the allocation that would exceed it. `read` and `read_from` refuse a
   picture if every way to decode it is over the limit. The buffers of the caller are
   not counted.

Hardening:
 - Lossless data that is too short for the number of Huffman code groups it
   names is refused before anything is allocated for them, and the tables of
   the groups take no more memory than libwebp's.

Speed:
 - Added kernels for SSE2, SSE4.1, AVX2, AVX-512, NEON and the AArch64 dot product
   extension, chosen for the running CPU, for decoding and encoding.
   POPCNT is used with SSE4.1 and newer, and BMI1, BMI2 and LZCNT with AVX2.
 - Added kernels for WebAssembly's `simd128`, for decoding and encoding. They are
   used in a build with `-C target-feature=+simd128`.
 - The portable loop filters and conversion from YUV have a form that the compiler
   turns into vector instructions on the targets that have them.
 - The lossy encoder compares the rows of two predictions as numbers, which is
   faster on targets without a fast `memcmp`, such as WebAssembly.
 - Added `cpu_level`, which names the instruction set in use, for diagnosis.
 - Added the environment variable `WEBP_TURBO_CPU`, which limits the kernels to
   an instruction set, or to `portable` for none.

Removed:
 - image-webp's `WebPDecoder`, `WebPDecodeOptions`, `WebPEncoder`, `EncoderParams`,
   `DecodingError`, `EncodingError` and the `vp8` module, as listed below.
 - The `_benchmarks` feature.
 - The dependencies on `byteorder-lite` and `quick-error`.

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
