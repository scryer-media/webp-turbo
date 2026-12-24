# Changelog

## Fork

How this crate differs from [image-webp](https://github.com/image-rs/image-webp)
at the commit it was taken from, `9a82a7f` (just after v0.2.5).

- The crate is named `webp-turbo` and its library `webp_turbo`.
- The licence is `(MIT OR Apache-2.0) AND BSD-3-Clause`. The crate ships
  libwebp's `LICENSE-BSD-3-Clause` and `PATENTS` beside the MIT and Apache
  texts, for the code based on libwebp.
- The minimum Rust version is 1.97.1, up from 1.80.1, and the edition is 2024.
- `unsafe` is no longer forbidden across the crate. It is denied everywhere
  except the `dsp` module, which holds the pixel kernels.
- The encoder is a port of libwebp's, lossy and lossless, in place of
  image-webp's own.
- Animation frames are composed as libwebp composes them.
- `WebPDecoder::set_memory_limit` also covers decoding an image or an animation
  frame. In image-webp it covers metadata only.
- The decoder writes other layouts than RGB and RGBA, premultiplied ones among
  them (`OutputFormat`).
- The decoder can decode a part of an image (`CropRect`).
- `read` and `decode` take a file as a slice, with limits (`DecodeLimits`) that
  every caller states, and report errors as values that can be compared
  (`DecodeError`).
- `IncrementalDecoder` decodes a still image while its file arrives.
- The `mux` module encodes animations and edits containers.
- The `_benchmarks` feature is gone. The crate has no features.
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

Settings:
 - Added `EncoderConfig` with libwebp's settings, set with
   `WebPEncoder::set_config`. `EncoderConfig::preset` and
   `EncoderConfig::lossless_preset` give libwebp's presets, and `validate` checks
   the values.
 - Added `Preset`, `FilterType`, `AlphaFiltering`, `ImageHint`, `ConfigField` and
   `InvalidConfig`.
 - `EncoderParams` still works and is encoded by the new encoder, so its files
   differ from before. `use_predictor_transform` no longer has an effect. Without
   any settings an image is still encoded losslessly, with the colour of
   transparent pixels kept.
 - Added variants to `EncodingError`: `InvalidConfig`, `Unsupported`,
   `OutOfMemory`, `Partition0Overflow`, `PartitionOverflow`, `FileTooBig` and
   `Container`.
 - An encode runs on the calling thread. With `EncoderConfig::thread_level` it
   may use a second one, as libwebp does, and writes the same file.

Alpha:
 - Lossy images with transparency are written with an alpha plane, compressed
   and filtered as `EncoderConfig` says.

Animation:
 - Added `mux::AnimEncoder`, a port of libwebp's `WebPAnimEncoder`, which chooses
   the rectangle, blending and disposal of each frame, key frames, and lossy or
   lossless encoding if `allow_mixed` is set.
 - Animation frames are composed exactly as `WebPAnimDecoder` does. Translucent
   frames differ slightly from image-webp, because the blending rounds as
   libwebp's does. On an empty canvas, fully transparent pixels keep the colour
   stored in the file.
 - Background colours are of the new type `Rgba`, in that order, for decoding and
   for encoding. `WebPDecoder::background_color_hint` gave the bytes as they are in
   the file, which is blue first. It and `set_background_color` are for animations
   only.
 - If a frame is damaged, the buffer given to `read_frame` holds the canvas as it
   was before that frame.

Containers:
 - Added `mux::Mux`, which reads a WebP file, changes its image, frames,
   animation settings and chunks, and writes it again. A change that is refused
   leaves the container as it was.

Decoding:
 - Added `OutputFormat`, `WebPDecoder::set_output_format` and
   `WebPDecodeOptions::output_format`: pixels as BGR, BGRA or ARGB, and as RGBA,
   BGRA or ARGB multiplied by alpha. Images are converted straight to the
   layout, and animations composed in it. ARGB is for still images only.
 - Added `CropRect`, `WebPDecoder::set_crop`, `WebPDecoder::output_dimensions`
   and `WebPDecodeOptions::crop`, which decode a part of a still image. Rows
   below it are not decoded, and what is around it is not converted.
 - Added `read`, which gives an `Image` for the bytes of a file, and `decode`,
   which gives its RGBA pixels at once. The size, the kind of compression, the
   metadata and an estimate of the memory (`Image::memory_estimate`) are known
   before anything is decoded. An animation is decoded to its first frame.
 - Added `DecodeLimits`, which both take: the most pixels, columns, rows and
   bytes of memory. The default is 100 million pixels.
 - Added `DecodeOptions` with `PixelFormat`, `AlphaOutput`, `Crop` and
   `Upsampling`, and a stride: rows can be written into a larger buffer, whose
   padding is left alone.
 - Added `Animation`, from `Image::animation`: each frame is written as a whole
   canvas, with its number, time and duration (`FrameInfo`).
 - Added `IncrementalDecoder` and `Progress`: a still image is decoded while its
   file arrives, in pieces (`push`) or in a buffer that grows (`update`), and the
   rows that are finished can be used at once. It takes the limits and options of
   an `Image`, and gives the same pixels. Animations are refused.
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
 - `EncoderConfig::autofilter` compares a macroblock for all filter strengths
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
 - The canvas of an animation is kept only while a later frame needs it, and
   without an alpha channel if no frame says that it has one.
 - The lossless encoder stores only the copies among its matches, sizes its
   tables by what the image needs, and transforms a picture in place when it
   can. At method 0 images with a palette take less.
 - An alpha plane that is stored uncompressed is kept in memory only once.
 - A lossless animation is encoded with one canvas less.

Memory limit:
 - `WebPDecoder::set_memory_limit` now covers `read_image` and `read_frame`.
   What takes more than the limit is refused with
   `DecodingError::MemoryLimitExceeded`: a lossy image from its headers, by an
   estimate that is never too low, and lossless data and compressed alpha
   before the allocation that would exceed it. The buffers of the caller are
   not counted. Without a limit nothing is refused.
 - After a refusal `read_image` leaves the buffer as it was, unless the image
   is animated or it is the alpha of a lossy image that was refused.
   `read_frame` leaves it as it was, or with the canvas from before the frame,
   or blank if the limit is too low for decoding that canvas again. The frame
   can be read after the limit is raised.

Hardening:
 - Lossless data that is too short for the number of Huffman code groups it
   names is refused before anything is allocated for them, and the tables of
   the groups take no more memory than libwebp's.

Speed:
 - Added kernels for SSE2, SSE4.1, AVX2, AVX-512, NEON and the AArch64 dot product
   extension, chosen for the running CPU, for decoding and encoding.
   POPCNT is used with SSE4.1 and newer, and BMI1, BMI2 and LZCNT with AVX2.
 - The portable loop filters and conversion from YUV have a form that the compiler
   turns into vector instructions on the targets that have them.
 - Added the environment variable `WEBP_TURBO_CPU`, which limits the kernels to
   an instruction set, or to `portable` for none.

Removed:
 - The `_benchmarks` feature.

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
