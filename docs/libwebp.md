# The libwebp this crate is ported from

Code ported from libwebp is taken from, and compared against, one version:

| | |
|---|---|
| Version | 1.6.0 |
| Tag | `v1.6.0` |
| Commit | `4fa21912338357f89e4fd51cf2368325b59e9bd9` |
| Source | <https://chromium.googlesource.com/webm/libwebp> |

The tests link the same version: `tools/libwebp-oracle` depends on
`libwebp-sys` 0.14.5, which builds libwebp 1.6.0 from source, and has a test
that fails if the linked version is any other.

## Moving the pin

A port from a newer libwebp moves the pin for the whole crate in one change:
this table, the `libwebp-sys` version in `tools/libwebp-oracle/Cargo.toml`,
`LICENSE-BSD-3-Clause` and `PATENTS` if their upstream text changed, and every
ported file whose libwebp source changed between the two versions.

## What "matches libwebp" means

- **Decoding** produces the pixels libwebp produces, for every file libwebp
  accepts, but for the differences listed below.
- **Animation frames** are composed as `WebPAnimDecoder` composes them: the
  canvas after each frame has the same bytes. That includes the rounding of
  its blending, and the colour of transparent pixels, which are kept as stored
  where a frame starts from an empty canvas.
- **Encoding** with the same settings and the same input produces the bytes
  libwebp produces. An encode runs on the calling thread unless
  `EncodeOptions::with_threads` lets it use a second one; the bytes are the same
  either way. libwebp here is an optimised build of it: on AArch64 the logarithms
  of its lossless encoder depend on whether the C compiler fuses a multiplication
  and an addition, which GCC does from `-O2` on.
  Where a platform's floating point makes a match impossible, the difference is
  named in the test that allows it.
- **A vector kernel** produces exactly what the portable kernel produces.

## Intentional differences

Decoding:

- An animation can be written as RGB and BGR too; `WebPAnimDecoder` always gives
  four bytes a pixel.
- The functions that decode one image, such as `decode` and `Image::to_pixels`,
  give the first frame of an animation, on its canvas. libwebp's refuse the file.
- A lossy frame whose colour space bit is set is refused with
  `Vp8Error::ColorSpace`. libwebp ignores the bit.
- A file that is shorter than its RIFF header says is decoded if the bytes
  that are missing are ones nothing depends on. libwebp refuses it.
- A damaged lossy file can hold coefficients far outside the range an encoder
  writes. libwebp's result for them depends on the CPU: the inverse transforms of
  its C code carry 32 bits, those for NEON saturate at 16 and those for SSE2 wrap
  at 16. This crate gives the pixels of the C code on every CPU.
- An image whose data goes on after the end of its chunk is refused. libwebp
  reads on: in a still image through whatever follows, up to the end of the RIFF
  data, and in an animation frame into the chunk's padding byte.
- An animation frame whose `ANMF` chunk gives another size than the image in it
  is refused. libwebp takes the image's size.
- The alpha chunk of a lossy image is not read if the output format has no
  alpha, so damage in it is not found. libwebp decodes it for a still image and
  leaves it out afterwards.
- libwebp gives a part of an image another alpha than the whole image if the
  alpha is compressed with a palette of up to 16 values and the horizontal
  filter, and the part does not start at the top: `ExtractPalettedAlphaRows`
  passes over the rows above, the last of which the first row of the part is
  predicted from. This crate gives the alpha of the whole image. The test that
  shows it is `every_part_matches_libwebp`.
- `Animation::with_background` puts a colour under an animation. Without it
  the canvas starts out transparent, as in libwebp.

Encoding:

- A quality or an effort that is not a number is an error. libwebp's check lets it
  through.
- libwebp's `show_compressed` and `image_hint` have no counterpart: they do not
  change the file.
- A file too large for the container's 32-bit sizes is an error, where libwebp
  has an assertion.

Containers:

- Setting metadata to nothing, as in `Mux::set_exif(&[])`, removes it.
  `WebPMuxSetChunk` writes an empty chunk.
- A still image among the frames of an animation is an error when the container
  is written. libwebp does not handle such a file.

## Kernels libwebp does not have

libwebp 1.6.0 has SSE2, SSE4.1 and NEON kernels for most of its pixel work, and
AVX2 kernels for lossless only. It has no AVX-512, BMI2 or dot product code.
The kernels written here fill in:

- **AVX2** for lossy decoding and encoding, YUV conversion in both directions,
  animation and the alpha, filter, rescaling and sharp YUV kernels, and more of
  lossless encoding;
- **BMI1, BMI2 and LZCNT**, on a CPU with AVX2, for reading the modes and
  coefficients of lossy images, which is the same code compiled again;
- **AVX-512** for YUV conversion in both directions, animation, lossless
  decoding and encoding, and the alpha, filter, rescaling and sharp YUV
  kernels;
- **the AArch64 dot product** for the squared errors and means of the lossy
  encoder;
- **SSE2, SSE4.1 and NEON** where libwebp has only C for them, such as the
  blending of animation frames and the entropy estimates of lossless encoding.

A kernel with no libwebp counterpart is written here, not ported: its file
carries this crate's licence and no libwebp header, it is added only where a
measurement on a named corpus shows it pays, and it is held to the same rule
as every other vector kernel. [unsafe-validation.md](unsafe-validation.md) lists
the kernels.

The dot product kernels are written in inline assembly (`core::arch::asm!`)
inside functions marked with `#[target_feature]`: Rust 1.97.1 has the intrinsics
only behind an unstable feature. The NEON kernels use assembly in three places:
a prefetch, one instruction of a lossless predictor, and an empty template that
keeps the compiler from rewriting a constant.

## Header for a ported file

```rust
// Ported from libwebp 1.6.0 (4fa2191): src/enc/quant_enc.c, src/enc/cost_enc.c
//
// Copyright 2011 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust; <what else differs>.
```

Use the copyright year of the libwebp file the code came from.
