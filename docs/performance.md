# Performance against libwebp

Time and memory for decoding and encoding with this crate and with libwebp 1.6.0,
on 2026-12-24. Every file that this crate wrote had the size of libwebp's.

- **Source:** version 0.1.0 before its release, git tree
  `f933c63a4ed7fce4ff168b842f94703d907b0b06` on the Intel machine and
  `4e10665f9c37db54304783b6ad8c2575493a5798` on the others. The Graviton4 build
  still had SVE2 kernels, removed since, which performed the same as the dot product
  kernels used now.
- **Sharp YUV:** the conversion has taken less memory since. Its peak memory on the
  Apple M5 Max is that of git tree `eb2f6888f1848ba1ccbdbf73ee8227c282cb0914`. Its rows for
  the two AWS machines are from before, as is its time on all three.
- **Alpha:** a lossy encode with alpha has taken less memory since. Its peak memory on
  the Apple M5 Max is that of git tree `cf54c7047da40eb8c8aa8bb87da5781b87e7ccc9`. Its rows
  for the two AWS machines are from before, as is its time on all three.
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
| Encode, lossy, method 4, with alpha | 47.0 | 105.9 | 2.26 | 95 | 203 | 2.14 |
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
| Encode, lossy, method 4, with alpha | 97.5 | 141.7 | 1.45 | 93 | 203 | 2.18 |
| Encode, lossless, method 0 | 51.7 | 178.5 | 3.46 | 145 | 205 | 1.41 |
| Encode, lossless, method 4 | 121.6 | 333.3 | 2.74 | 149 | 342 | 2.29 |
| Encode, lossless, method 6 | 141.9 | 399.3 | 2.81 | 150 | 344 | 2.30 |

## Settings

What each setting costs and gains, on the Apple M5 Max, with the source at git tree
`2aea728724b654ae191e3dc8a856080a36d07112`. The pictures are of several kinds:

- **Photographs:** three posters and backdrops at original size, 3.4 to 8.3 megapixels.
- **Text:** a rendered page of text.
- **UI:** a drawn application window and a line chart.
- **Palette:** two drawings in a few flat colours, without smooth edges.
- **With alpha:** five small pictures, and a poster cut out with a soft edge.

Sizes are a percentage of the file at method 4 and quality 75. CPU time is for a megapixel,
the median of three runs. Peak memory is the higher of two runs, for the picture that
takes the most. Where a cell has two numbers, the first is `webp-turbo` and the second
libwebp. Differences of a few percent are noise.

### Lossy or lossless

| Pictures | Megapixels | Lossy, bytes | Lossless, bytes | Lossless against lossy |
| --- | --: | --: | --: | --: |
| Photographs | 17.7 | 1,606,212 | 15,905,728 | 990% |
| Text | 3.2 | 297,830 | 54,874 | 18% |
| UI | 3.9 | 114,416 | 74,524 | 65% |
| Palette | 2.9 | 84,258 | 20,776 | 25% |
| Small, with alpha | 0.9 | 130,902 | 410,212 | 313% |
| Cutout, with alpha | 6.0 | 663,204 | 5,389,036 | 813% |

This choice matters more than any setting below. A photograph is ten times larger
lossless. Text, UI and flat colours are smaller lossless, and exact.

### Lossy

**Method** (`Lossy::with_method`) trades time for size, at about the same quality.

| Method | Size, photographs | Size, text | Size, UI | Size, palette | CPU ms, photographs | Peak MB, photographs |
| --- | --: | --: | --: | --: | --: | --: |
| 0 | 121.9% | 126.8% | 136.9% | 140.5% | 6.8 / 15.0 | 43.5 / 43.4 |
| 1 | 119.6% | 126.0% | 129.3% | 130.2% | 7.8 / 18.3 | 41.1 / 44.5 |
| 2 | 103.7% | 102.6% | 103.6% | 109.4% | 10.0 / 23.1 | 42.1 / 42.9 |
| 3 | 99.9% | 99.9% | 100.0% | 99.9% | 24.7 / 50.5 | 55.6 / 59.1 |
| 4 | 100.0% | 100.0% | 100.0% | 100.0% | 24.9 / 50.7 | 55.6 / 60.0 |
| 5 | 95.2% | 99.3% | 100.6% | 98.8% | 28.5 / 56.3 | 55.0 / 59.6 |
| 6 | 94.0% | 98.7% | 98.6% | 98.2% | 48.5 / 97.9 | 54.8 / 60.7 |

Method 2 has most of the savings for less than half the time of method 4. Methods 5
and 6 take another 5% to 6% off photographs, and 2% or less off the rest.

**Quality** (`Lossy::new`) is the setting for size. PSNR, the peak signal-to-noise
ratio, measures how close a picture is to the original, and higher is closer. At 90 a
photograph takes about a quarter more time than at 75; the other pictures take about the
same.

| Quality | Size, photographs | Size, text | Size, UI | Size, palette | PSNR dB, photographs | PSNR dB, text | CPU ms, photographs | Peak MB, photographs |
| --- | --: | --: | --: | --: | --: | --: | --: | --: |
| 50 | 73.0% | 86.4% | 84.0% | 87.1% | 36.6 | 37.5 | 23.4 / 46.7 | 52.2 / 54.8 |
| 75 | 100.0% | 100.0% | 100.0% | 100.0% | 38.4 | 39.9 | 24.9 / 50.7 | 55.6 / 60.0 |
| 90 | 193.7% | 139.6% | 143.7% | 137.6% | 43.2 | 44.4 | 30.7 / 62.6 | 68.5 / 76.9 |

**Presets** (`Lossy::with_preset`) adjust the filter, the segments and the distribution
of bits for a kind of picture. They move the size by a few percent, and the quality with
it.

| Preset | Size, photographs | Size, text | Size, UI | Size, palette | PSNR dB, photographs | PSNR dB, text | CPU ms, photographs | Peak MB, photographs |
| --- | --: | --: | --: | --: | --: | --: | --: | --: |
| default | 100.0% | 100.0% | 100.0% | 100.0% | 38.4 | 39.9 | 24.9 / 50.7 | 55.6 / 60.0 |
| picture | 100.4% | 97.2% | 95.7% | 96.9% | 38.1 | 39.3 | 25.5 / 52.0 | 55.5 / 59.1 |
| photo | 99.9% | 97.3% | 96.6% | 99.6% | 38.1 | 39.3 | 27.1 / 55.1 | 55.7 / 92.2 |
| drawing | 102.5% | 103.2% | 104.0% | 103.9% | 38.7 | 40.4 | 25.2 / 52.1 | 56.0 / 59.6 |
| icon | 103.5% | 104.9% | 107.0% | 104.7% | 38.8 | 40.7 | 25.8 / 51.4 | 57.1 / 60.2 |
| text | 103.5% | 104.9% | 107.0% | 104.7% | 38.8 | 40.7 | 25.2 / 51.0 | 56.3 / 60.1 |

`picture` and `photo` give smaller files of text and UI than the default, at a lower PSNR.
`drawing`, `icon` and `text` keep more detail in larger files; the last two give the same
file here.

**Sharp YUV** (`Lossy::with_sharp_yuv`) computes the reduced colour planes more
carefully, for clean edges between saturated colours.

| Sharp YUV | Size, photographs | Size, text | Size, UI | Size, palette | CPU ms, photographs |
| --- | --: | --: | --: | --: | --: |
| off | 100.0% | 100.0% | 100.0% | 100.0% | 24.9 / 50.7 |
| on | 102.3% | 100.6% | 102.2% | 129.5% | 33.5 / 89.6 |

It takes about 1.3 to 1.6 times the CPU time. Its memory is that of the [table
above](#apple-m5-max). The file grows by up to about 2%. The palette pictures grew by
30% and lost 2 dB of PSNR, so it is not for those.

### Lossless

**Method** and **quality** are both effort here, and the pixels are always the same. The
API has the quality of a lossless file as `Lossless::with_effort`, and
`Lossless::with_level` sets both: level 6 is method 4 and quality 75, and level 9 is
method 6 and quality 100. The last row is of one photograph.

| Method | Size, photographs | Size, text | Size, UI | Size, palette | CPU ms, photographs | Peak MB, photographs | CPU ms, UI |
| --- | --: | --: | --: | --: | --: | --: | --: |
| 0 | 109.7% | 749.4% | 627.7% | 180.9% | 57.4 / 199 | 142 / 170 | 7.4 / 13.0 |
| 1 | 100.7% | 100.0% | 100.5% | 102.3% | 154 / 480 | 152 / 344 | 14.7 / 18.7 |
| 2 | 100.7% | 100.0% | 100.0% | 102.4% | 152 / 496 | 146 / 304 | 16.7 / 20.5 |
| 3 | 100.7% | 100.0% | 100.0% | 101.8% | 154 / 533 | 152 / 341 | 16.4 / 20.5 |
| 4 | 100.0% | 100.0% | 100.0% | 100.0% | 161 / 563 | 151 / 344 | 16.7 / 21.1 |
| 5 | 100.0% | 100.0% | 100.0% | 99.2% | 188 / 633 | 153 / 378 | 24.1 / 29.8 |
| 6 | 100.0% | 100.0% | 100.0% | 100.0% | 177 / 572 | 151 / 308 | 16.8 / 20.8 |
| 6, quality 100 | 99.9% | 89.0% | 86.5% | 92.8% | 1564 / 6402 | 240 / 438 | 331 / 833 |

Method 0 is fast, and poor for anything but photographs. From method 1 on the sizes are
nearly the same at the default quality. Method 5 takes four times as long as method 4 on
the palette pictures, for 1%. Quality 100 with method 6 makes text, UI and palette pictures
7% to 14% smaller for about 20 to 65 times the CPU time. For photographs it gains 0.1%.

**Near-lossless** (`Lossless::with_near_lossless`) changes pixels slightly so that they
compress better. 100 is off, and 0 changes the most.

| Near-lossless | Size, photographs | Size, text | Size, UI | Size, palette | PSNR dB, photographs | PSNR dB, UI | CPU ms, photographs | Peak MB, photographs |
| --- | --: | --: | --: | --: | --: | --: | --: | --: |
| 100 (off) | 100.0% | 100.0% | 100.0% | 100.0% | exact | exact | 161 / 563 | 151 / 344 |
| 60 | 70.3% | 100.2% | 94.1% | 100.0% | 50.3 | 60.7 | 364 / 725 | 135 / 270 |
| 0 | 61.6% | 110.7% | 79.2% | 100.0% | 39.9 | 44.2 | 388 / 790 | 133 / 266 |

It is for photographs and for pictures with smooth gradients. It takes 1.6 to 2.4 times
the CPU time, except on the palette pictures, where it changes nothing. The page of text
did not get smaller at 60, and grew at 0.

### With alpha

**Exact** (`with_exact`) keeps the colours of fully transparent pixels. Without it they
are replaced by ones that compress better.

| Exact | Size, small | Size, cutout | CPU ms, small | CPU ms, cutout | Peak MB, cutout |
| --- | --: | --: | --: | --: | --: |
| Lossy, off | 100.0% | 100.0% | 67.1 / 139 | 59.3 / 132 | 115 / 207 |
| Lossy, on | 100.8% | 111.4% | 67.1 / 138 | 60.3 / 135 | 116 / 208 |
| Lossless, off | 100.0% | 100.0% | 245 / 595 | 204 / 544 | 119 / 265 |
| Lossless, on | 100.1% | 117.0% | 205 / 591 | 249 / 685 | 115 / 273 |

It costs what those hidden colours take: nearly nothing in the small pictures, 11% to 17%
in the cutout. It is only needed if something later reads the colours without the alpha.

**Alpha quality** (`Lossy::with_alpha_quality`) below 100 reduces the number of alpha
levels in a lossy file. The colours stay the same.

| Alpha quality | Size, small | Size, cutout | CPU ms, small | CPU ms, cutout | Peak MB, cutout |
| --- | --: | --: | --: | --: | --: |
| 100 | 100.0% | 100.0% | 67.1 / 139 | 59.3 / 132 | 115 / 207 |
| 50 | 65.5% | 74.9% | 49.5 / 77.4 | 39.3 / 70.9 | 118 / 175 |

At 50 the files are 25% to 35% smaller, and faster to write. Soft edges have fewer steps.

### Against libwebp

The files are the same, so what differs is time and memory. How many times more libwebp
takes, over all the settings of this section:

| | CPU time | Peak memory |
| --- | --: | --: |
| Lossy | 2.0 to 2.8 | 1.0 to 1.1; 1.6 with the `photo` preset |
| Lossy, sharp YUV | 2.7 to 3.4 | 2.7 |
| Lossy, with alpha | 1.6 to 2.2 | 1.0 to 1.8 |
| Lossless, photographs | 3.1 to 4.1; 2.0 near-lossless | 1.2 to 2.5 |
| Lossless, text, UI and palette | 1.1 to 2.8 | 1.0 to 2.2 |
| Lossless, with alpha | 2.4 to 2.9 | 1.7 to 2.4 |

The two are level in the memory of a plain lossy encode, where libwebp is sometimes a little
ahead. The smallest difference in time is in lossless files of text, UI and palette pictures
at the default quality: mostly 1.1 to 1.3.

## Memory of each function

What this crate allocates at the peak, in MB, for one picture at quality 75 and method
4, with the source at git tree `cf54c7047da40eb8c8aa8bb87da5781b87e7ccc9`. The picture
is one of `tests/images/gallery1`, repeated to fill the size. Counted are allocations,
without the program, the file and the buffers of the caller. The pixels as RGBA take
50.6 MB at 4096x3088 and 3.7 MB at 1280x720.

| | 4096x3088, opaque | with alpha | 1280x720, opaque | with alpha |
| --- | --: | --: | --: | --: |
| Decode lossy, `to_pixels` | 50.8 | 50.8 | 3.7 | 4.2 |
| Decode lossy, `write_pixels` | 0.2 | 0.2 | 0.1 | 0.5 |
| Decode lossy, `decode_pixel_rows` | 0.6 | 0.7 | 0.2 | 0.7 |
| Decode lossy, `decode_pixel_rows_from` | 1.1 | 1.2 | 0.2 | 0.7 |
| Decode lossy, `decode_from` | 51.2 | 51.4 | 3.8 | 4.3 |
| Decode lossy, `IncrementalDecoder` | 51.2 | 51.3 | 3.8 | 4.3 |
| Decode lossy, `decode_planes` | 19.1 | 31.8 | 1.4 | 2.8 |
| Decode lossy, `decode_rows` | 0.2 | 0.4 | 0.1 | 0.6 |
| Decode lossless, `to_pixels` | 51.6 | 51.7 | 3.9 | 3.9 |
| Decode lossless, `write_pixels` | 1.0 | 1.1 | 0.2 | 0.2 |
| Decode lossless, `decode_pixel_rows` | 9.7 | 9.8 | 3.5 | 3.5 |
| Decode lossless, `decode_pixel_rows_from` | 10.3 | 10.8 | 3.6 | 3.6 |
| Encode lossy, `encode_rgba8` with a slice | 49.0 | 101.2 | 3.6 | 9.4 |
| The same, `with_low_memory` | 22.5 | 101.2 | 1.7 | 9.4 |
| The same, `with_sharp_yuv` | 49.4 | 101.2 | 3.7 | 9.4 |
| Encode lossy, `RowEncoder` | 49.0 | 101.2 | 3.6 | 9.4 |
| Encode lossy, `encode_planes` | 28.4 | 88.6 | 2.2 | 8.4 |
| Encode lossless, `encode_rgba8` with a slice | 163.2 | 172.3 | 25.7 | 25.7 |
| Encode lossless, `RowEncoder` | 163.2 | 172.3 | 25.7 | 25.7 |

`encode_rgba8` with a `Vec` frees the pixels once they are converted. At 4096x3088 the
peak is then 69.6 MB with the pixels, in place of 99.6 MB, for an opaque lossy file.

## Corpus

For the comparison of the three machines: 48 posters and backdrops at original size, 256
megapixels in all. They may not be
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
