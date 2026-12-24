# Performance against libwebp

Time and memory for decoding and encoding with this crate and with libwebp 1.6.0,
on 2026-12-24. Every file that this crate wrote had the size of libwebp's.

- **Source:** version 0.3.0 before its release, git tree
  `f933c63a4ed7fce4ff168b842f94703d907b0b06` on the Intel machine and
  `4e10665f9c37db54304783b6ad8c2575493a5798` on the others. The Graviton4 build
  still had SVE2 kernels, removed since, which performed the same as the dot product
  kernels used now.
- **Sharp YUV:** the conversion has taken less memory since. Its peak memory on the
  Apple M5 Max is that of git tree `eb2f6888f1848ba1ccbdbf73ee8227c282cb0914`. Its rows for
  the two AWS machines are from before, as is its time on all three.
- **libwebp:** built from the source in `libwebp-sys`, optimised. It chooses its own
  best kernels for the CPU.
- **Compiler:** Rust 1.97.1
- **Threads:** one, except where a row says two

## Reading the tables

- **Wall MP/s** is megapixels for a second of wall time. Higher is better.
- **CPU ms/MP** is processor time for a megapixel. Lower is better.
- **Peak MB** is the most memory that the process had for any one file, with the
  pixels and the program in it. Lower is better.
- **Ratios** are above 1 where this crate is faster or takes less.

## Intel Xeon Platinum 8488C

Sapphire Rapids, with AVX-512: a c7i.2xlarge of AWS, Amazon Linux 2023. The process
was pinned to one core, except with two threads.

| | wall MP/s | libwebp | ratio | CPU ms/MP | libwebp | ratio | peak MB | libwebp | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode, lossy | 142.8 | 122.0 | 1.17 | 7.0 | 8.2 | 1.17 | 32 | 32 | 1.01 |
| Decode, lossless | 143.1 | 61.4 | 2.33 | 7.0 | 16.3 | 2.33 | 41 | 73 | 1.79 |
| Encode, lossy, method 0 | 111.6 | 58.8 | 1.90 | 9.0 | 17.0 | 1.90 | 44 | 44 | 1.01 |
| Encode, lossy, method 2 | 73.4 | 33.8 | 2.17 | 13.6 | 29.6 | 2.17 | 42 | 44 | 1.02 |
| Encode, lossy, method 4 | 29.1 | 13.9 | 2.09 | 34.4 | 71.8 | 2.09 | 57 | 59 | 1.03 |
| Encode, lossy, method 6 | 17.9 | 7.4 | 2.43 | 55.9 | 135.4 | 2.42 | 56 | 58 | 1.03 |
| Encode, lossy, method 4, sharp YUV | 21.7 | 7.1 | 3.03 | 46.2 | 140.1 | 3.03 | 99 | 132 | 1.33 |
| Encode, lossy, method 4, with alpha | 11.8 | 6.3 | 1.87 | 84.9 | 158.8 | 1.87 | 108 | 190 | 1.75 |
| The same, two threads | 16.9 | 9.4 | 1.79 | 92.1 | 169.6 | 1.84 | 110 | 190 | 1.72 |
| Encode, lossless, method 0 | 12.0 | 4.9 | 2.44 | 83.4 | 203.3 | 2.44 | 119 | 189 | 1.59 |
| Encode, lossless, method 4 | 4.8 | 1.9 | 2.53 | 209.8 | 530.5 | 2.53 | 119 | 323 | 2.71 |
| Encode, lossless, method 6 | 4.6 | 1.9 | 2.39 | 215.7 | 516.5 | 2.39 | 85 | 181 | 2.14 |

## AWS Graviton4

Neoverse V2, with NEON and dot product: a c8g.2xlarge, Amazon Linux 2023, pinned in
the same way.

| | wall MP/s | libwebp | ratio | CPU ms/MP | libwebp | ratio | peak MB | libwebp | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode, lossy | 173.7 | 135.1 | 1.29 | 5.8 | 7.4 | 1.29 | 31 | 31 | 1.00 |
| Decode, lossless | 188.9 | 58.7 | 3.22 | 5.3 | 17.0 | 3.22 | 40 | 72 | 1.81 |
| Encode, lossy, method 0 | 117.7 | 51.2 | 2.30 | 8.5 | 19.5 | 2.30 | 42 | 43 | 1.02 |
| Encode, lossy, method 2 | 78.1 | 28.7 | 2.72 | 12.8 | 34.8 | 2.72 | 41 | 43 | 1.04 |
| Encode, lossy, method 4 | 27.3 | 10.1 | 2.71 | 36.6 | 99.1 | 2.71 | 56 | 58 | 1.04 |
| Encode, lossy, method 6 | 17.3 | 7.0 | 2.47 | 57.8 | 143.0 | 2.47 | 55 | 57 | 1.04 |
| Encode, lossy, method 4, sharp YUV | 20.4 | 6.6 | 3.10 | 49.1 | 152.2 | 3.10 | 99 | 132 | 1.33 |
| Encode, lossy, method 4, with alpha | 12.8 | 4.6 | 2.76 | 78.4 | 217.0 | 2.77 | 107 | 189 | 1.76 |
| The same, two threads | 20.4 | 7.3 | 2.81 | 81.5 | 221.3 | 2.72 | 109 | 190 | 1.74 |
| Encode, lossless, method 0 | 13.3 | 5.2 | 2.58 | 75.2 | 194.1 | 2.58 | 118 | 188 | 1.60 |
| Encode, lossless, method 4 | 5.3 | 1.9 | 2.78 | 189.1 | 526.0 | 2.78 | 118 | 322 | 2.73 |
| Encode, lossless, method 6 | 5.0 | 1.8 | 2.72 | 199.5 | 542.3 | 2.72 | 84 | 180 | 2.15 |

## Apple M5 Max

macOS 27.2.1. Other programs were running.

| | CPU ms/MP | libwebp | ratio | peak MB | libwebp | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode, lossy | 3.9 | 4.6 | 1.19 | 31 | 31 | 1.00 |
| Decode, lossless | 3.9 | 10.8 | 2.73 | 40 | 72 | 1.81 |
| Encode, lossy, method 0 | 4.7 | 10.5 | 2.23 | 43 | 43 | 1.00 |
| Encode, lossy, method 2 | 6.8 | 17.7 | 2.59 | 41 | 43 | 1.04 |
| Encode, lossy, method 4 | 17.0 | 37.3 | 2.19 | 55 | 59 | 1.07 |
| Encode, lossy, method 6 | 31.2 | 71.4 | 2.29 | 56 | 60 | 1.08 |
| Encode, lossy, method 4, sharp YUV | 26.1 | 69.4 | 2.66 | 56 | 150 | 2.69 |
| Encode, lossy, method 4, with alpha | 47.0 | 105.9 | 2.26 | 113 | 204 | 1.80 |
| Encode, lossless, method 0 | 43.8 | 147.3 | 3.36 | 145 | 205 | 1.41 |
| Encode, lossless, method 4 | 116.3 | 401.7 | 3.45 | 150 | 344 | 2.29 |
| Encode, lossless, method 6 | 148.2 | 418.7 | 2.83 | 150 | 344 | 2.30 |

## With the portable kernels only

On the Apple M5 Max. `WEBP_TURBO_CPU=portable` limits this crate, and
`webp-measure --libwebp-c` makes libwebp use its C code. On AArch64 that code exists
only if `CFLAGS` has `-DWEBP_DSP_OMIT_C_CODE=0`. Both compilers still use NEON for
plain code on this CPU, and so do the few kernels of the lossless encoder that the
[build target chooses](unsafe-validation.md#capping-the-instruction-set).

| | CPU ms/MP | libwebp C | ratio | peak MB | libwebp C | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode, lossy | 6.2 | 8.2 | 1.33 | 31 | 31 | 1.00 |
| Decode, lossless | 10.5 | 11.7 | 1.11 | 40 | 72 | 1.81 |
| Encode, lossy, method 0 | 11.3 | 13.7 | 1.21 | 43 | 43 | 1.00 |
| Encode, lossy, method 2 | 16.8 | 22.6 | 1.35 | 41 | 43 | 1.05 |
| Encode, lossy, method 4 | 59.6 | 60.8 | 1.02 | 55 | 59 | 1.07 |
| Encode, lossy, method 6 | 60.1 | 77.1 | 1.28 | 55 | 59 | 1.08 |
| Encode, lossy, method 4, sharp YUV | 73.4 | 107.0 | 1.46 | 56 | 144 | 2.58 |
| Encode, lossy, method 4, with alpha | 97.5 | 141.7 | 1.45 | 111 | 203 | 1.82 |
| Encode, lossless, method 0 | 51.7 | 178.5 | 3.46 | 145 | 205 | 1.41 |
| Encode, lossless, method 4 | 121.6 | 333.3 | 2.74 | 149 | 342 | 2.29 |
| Encode, lossless, method 6 | 141.9 | 399.3 | 2.81 | 150 | 344 | 2.30 |

## Corpus

48 posters and backdrops at original size, 256 megapixels in all. They may not be
redistributed and are not in this repository.

- **Decoding:** all 48 images, as lossy files of quality 75 and as lossless files.
- **Encoding:** five of them, two backdrops and three posters, 32 megapixels, at
  quality 75. On the two AWS machines, lossless method 6 is one poster.
- **Alpha:** one poster of 2000x3000 pixels that fades out towards the corners.

## Method

`webp-measure` of `tools/webp-bench`, in memory. Reading files, and decoding the
pixels that are encoded, are not measured. Times are totals over the files. For each
file, that is the average of two rounds on the AWS machines, each the median of one
to nine runs, and the median of up to five runs on the Apple one. Memory is measured
in a process that handles one file once.
