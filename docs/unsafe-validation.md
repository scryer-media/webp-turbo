# Unsafe-code validation

`unsafe` is allowed in `src/dsp/` and nowhere else. The crate root denies it
(`#![deny(unsafe_code)]`) and `src/dsp/mod.rs` is the one module that lifts
the denial. Containers, bitstream parsing, entropy coding and mode decisions
are safe Rust.

The development tool `tools/libwebp-oracle` calls libwebp through its C API
and so has `unsafe` of its own. It is not part of the published crate.

## The rule for a kernel

Every kernel in `src/dsp/` has a portable version that is complete on its own
and is safe Rust, except in `lossless`, where the kernels work in place
through pointers. A version written for an instruction set follows these
rules:

- It produces exactly the portable version's output for every input the
  portable version accepts. A test compares the two.
- It is selected through `dsp::cpu::features()`, but for the few that
  [the build target chooses](#capping-the-instruction-set). It carries
  `#[target_feature]` for the instructions it uses. A body that several kernels
  share is `#[inline(always)]` without one, and is compiled as part of each.
- Its slice lengths are checked by the safe function that calls it, before
  the first pointer is formed.
- Each `unsafe` block has a `// SAFETY:` comment stating which instruction set
  was detected and why every load and store is in bounds.
- It loads and stores unaligned unless the comment shows the alignment.
- One written in assembly, as the dot product kernels are, touches no memory in
  the assembly and names every register it changes.

Some portable kernels have two forms, one for the compiler to make vector code
of and one for targets without vectors. `dsp::cpu::VECTORS` chooses, and the
tests run both on every target.

## Capping the instruction set

`WEBP_TURBO_CPU` limits what `features()` reports. It is read once per
process.

| Value | Kernels in use |
| --- | --- |
| `portable` | None but the portable ones, on every architecture |
| `sse2` | Nothing newer than SSE2; NEON off |
| `sse41` | Nothing newer than SSE4.1; NEON off. POPCNT is used where the CPU has it |
| `avx2` | Nothing newer than AVX2; NEON off. POPCNT is part of this level. BMI1, BMI2 and LZCNT are used where the CPU has all three |
| `avx512` | Nothing newer than AVX-512 (F, BW, DQ and VL); NEON off |
| `neon` | NEON without dot product; every x86 set off |
| `dotprod` | Nothing newer than the dot product extension; every x86 set off |
| `simd128` | On WebAssembly built with `simd128`, its kernels; every set of other architectures off |
| unset, or any other value | Everything the CPU has |

A cap never turns on what the CPU lacks, so a capped run needs a CPU that has
the named instructions to mean anything.

A few kernels of `dsp::lossless_enc` are chosen when the crate is compiled, not
when it runs, by what every CPU of the build target has. A cap does not reach
them, `portable` included:

- On AArch64, `closest_tag`, `find_last_tag`, `same_tags`, `combined_streaks`,
  `prefetch` and the match length (`vector_mismatch`) are the NEON ones.
- On x86-64, `same_tags`, `prefetch`, the first twelve pixels of a match length
  and the tag searches among up to sixteen tags are the SSE2 ones. Longer ones and
  `combined_streaks` are selected like any other kernel.
- In an x86 build for AVX2, `closest_tag`, `find_last_tag`, `combined_streaks` and
  the match length are the AVX2 ones.
- In a WebAssembly build with `simd128`, `closest_tag`, `find_last_tag`, `same_tags`,
  `combined_streaks` and the match length are those for `simd128`.

## WebAssembly

A WebAssembly module cannot ask what the machine it runs on supports, and one that
holds a `v128` instruction is refused by an engine without them. What it uses is
therefore fixed when it is built: with `-C target-feature=+simd128` the tables hold
the kernels for `simd128`, and without it the portable ones. The setting is for the
whole crate, so nothing that a kernel calls is compiled without the instructions,
and the kernels carry no `#[target_feature]` there.

The kernels that take the most time are written for WebAssembly, in the files named
`wasm.rs` in the [inventory](#kernel-inventory). The others are those for SSE2, SSSE3
and SSE4.1, compiled for WebAssembly: a table takes what its `wasm.rs` does not have
from its `sse41.rs` or `sse2.rs`. `src/dsp/sse_on_wasm.rs` defines the `_mm_` functions that they use with the
instructions of `simd128`, by the same names and with the same results. Kernels use
these functions by way of `dsp::sse`, which is `std::arch` on x86. Two results differ,
and are described at the functions:

- `_mm_shuffle_epi8` gives 0 for an index from 16 to 127, for which SSSE3 takes the
  index modulo 16.
- `_mm_cvttps_epi32` clamps values that no 32-bit integer holds.

A kernel that would see the difference has a form of its own for WebAssembly beside
it. Most functions of the file are safe there; those that load and store through a
pointer are not, and the rules above hold for them.

A cap works where a module has an environment, as with WASI: `portable`, and the name
of any set but `simd128`, choose the portable kernels. On `wasm32-unknown-unknown`
there is no environment to read, so nothing is capped. The portable kernels of a
build for `simd128` are not those of a build without it, since the compiler may
use the instructions in both.

The tests run under Wasmtime. The C library is not built for WebAssembly, so the tests
that call it for whole images are left out. Those of the kernels put a module
`oracle` in its place, with the same functions, that calls the portable kernels; the
builds for other targets compare these with libwebp. `tests/checksums.rs` ties whole
files and pictures to libwebp: every target must give the recorded checksums, and
the targets with the C library also compare the data itself with libwebp's.

Miri does not run the instructions of WebAssembly, and AddressSanitizer is not
available for it. The portable kernels are run by Miri. The SSE kernels are the same
code on x86-64, where AddressSanitizer checks their loads and stores. Those of the
encoder's `wasm.rs` load and store through a few functions that take slices and check
their length; those of the decoders' do so through pointers, by the promise of the
kernel's type like on any other target. The tests under Wasmtime require the output of the portable kernels from both.

## What checks what

| Lane | Scope | Platforms | What it shows |
| --- | --- | --- | --- |
| `test` | The whole workspace, no cap | Linux, macOS and Windows, each on x86-64 and AArch64 | The kernels a user of that machine gets agree with libwebp and with the portable versions |
| `cpu-cap` | The whole workspace under one cap | `portable` on the six platforms above; `sse2`, `sse41` and `avx2` on the three x86-64 ones and `avx512` on Linux; `neon` on the three AArch64 ones and `dotprod` on Linux | The older kernels, which a modern CPU would never choose, give the same results |
| `kernels` | The release library for Linux and macOS, on x86-64 and AArch64, as `cargo xtask kernels` builds it, and for `wasm32-unknown-unknown` | Linux x86-64 | The kernels above what the target always has are made of instructions of their set |
| `unsafe-address` | Library tests under `dsp`, AddressSanitizer, instrumented std | Linux x86-64 and AArch64 | Vector loads and stores stay inside their allocations |
| `wasm` | The library tests and `tests/checksums.rs` and `tests/decode.rs`, built with and without `simd128` | WebAssembly (`wasm32-wasip1`) under Wasmtime | The `simd128` kernels agree with the portable ones, and both builds give the files and pictures that native builds give |
| `unsafe-miri` | Library tests under `dsp` with `portable` in the function's name, `WEBP_TURBO_CPU=portable`, strict provenance | Linux x86-64 | The portable versions have no undefined behaviour |
| `fuzz` | Decoding, encoding and container targets | Linux x86-64 | Hostile input neither panics nor reads out of bounds, under cargo-fuzz's AddressSanitizer |

`unsafe-complete` fails if an AddressSanitizer or Miri lane fails, is
cancelled or is skipped, and `ci-complete` requires it.

The `fuzz` lane is short: a fixed seed and a number of runs that take a minute
or two. The four targets that read files, `decode_still`, `decode_incremental`,
`decode_animated` and `mux_read`, start from the images under `tests/images/` and
the tags in `fuzz/webp.dict`; random bytes do not get past the headers.
`decode_incremental` gives the file to the decoder in pieces of random sizes and
compares the result with decoding it at once. `decode_still` and
`decode_animated` decode twice: from memory, then through a reader with a small buffer, with the
other upsampling and, for two inputs in three, a memory limit and larger images.
The animations are then also put on a background color. For a longer run:

```
mkdir -p fuzz/corpus/decode_animated
cargo +nightly fuzz run decode_animated fuzz/corpus/decode_animated tests/images/animated \
    -- -max_total_time=600 -timeout=10 -max_len=65536 -rss_limit_mb=2048 -dict=fuzz/webp.dict
```

New inputs go to the first directory, which is not tracked. An input that fails
becomes a test, in `tests/robust.rs` or next to the code it is about.

AddressSanitizer reports an access outside an allocation. It does not report
one that stays inside the allocation but outside the slice, nor a read of
uninitialised memory. The comparison tests cover the first by giving a kernel
buffers cut to the exact size it needs.

### Kernels without their instructions

A function with `#[target_feature]` may have no instruction of that set, if what
it does stays in a function it calls: one of an older set that is only
`#[inline]`, or one without a set, such as the `map` of an array with a closure or
anything that takes an `FnOnce`. The results are right, so no test sees it.
`cargo xtask kernels` does. It builds the library with the compiler's LLVM IR and
assembly, finds in the IR every function compiled for more than the target always
has, and fails for one that has no instruction of its set in the assembly, or that
calls or jumps to a function without that set. There is no list of kernels to
keep. The calls that are meant, such as those for the rest of a row, are in
`xtask/src/kernels/allowed.rs`, each with a reason.

It needs no disassembler and links nothing, so with `rustup target add` it checks
any target on any host:

```sh
cargo xtask kernels --target x86_64-unknown-linux-gnu --target aarch64-unknown-linux-gnu
```

What the compiler inlines may change with any edit. `--inline-threshold 100` makes
it inline less, which shows the kernels that depend on its choice. A body that
several sets share is therefore `#[inline(always)]` and has no set of its own.
Kernels of a set that the target always has, such as NEON on AArch64, are not
checked. On `aarch64-apple-darwin`, which always has the dot product extension too,
that leaves none.

For a WebAssembly target the library is built with `simd128`. All of it then has the
instructions, so calls need no check, and the IR does not tell which functions are
kernels. They are the functions of the modules for SSE, and each has to have an
instruction on vectors.

## Naming tests

Miri cannot run libwebp, which is C, and is slow. The Miri lane therefore
selects by name:

- A test under `src/dsp/` whose function name contains `portable` runs under
  Miri; the name of its module does not count. It makes no call into
  `libwebp_oracle`, touches no file, and keeps its input to a few blocks.
- Every other test there does not contain `portable` in its function name.
- Every portable kernel, and every other function of `src/dsp/` that is `unsafe`
  inside without vector instructions, is called by a test of the first kind.

To run a lane's selection locally:

```sh
WEBP_TURBO_CPU=portable cargo nextest run --locked --workspace
WEBP_TURBO_CPU=portable \
  MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-env-forward=WEBP_TURBO_CPU" \
  cargo +nightly miri nextest run --locked -p webp-turbo --lib \
  -E 'test(/^dsp::/) & test(/portable\w*$/)'
```

## Kernel inventory

One row for each file with vector kernels, and for each other file of
`src/dsp/` that has `unsafe` for more than calling them, kept up to date in the
change that adds or removes a kernel.
**Implements** names what the file has of its own; the rest of its table comes
from the instruction set before it or from the portable version. **Equals**
names the file or function whose output it must match, and **Test** the tests
that show it. A test named after libwebp runs the portable kernels and the
vector ones the CPU has on the same input and requires libwebp's output from
each. File names are relative to the directory in the heading. AVX-512 means
its F, BW, DQ and VL extensions. A file for SSE2 or SSE4.1 is also a kernel file
for WebAssembly's `simd128`, by way of `src/dsp/sse_on_wasm.rs`, and is checked there
by the same tests, but for the kernels that a `wasm.rs` beside it has. Those of
`src/dsp/dec/blocks` and `src/dsp/dec/yuv` are for x86 only, as `wasm.rs` has all.

The `mod.rs` of each directory builds the table of kernels for the detected
CPU. Its `unsafe` calls the kernels it has selected, after the length checks.

### `src/dsp`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `alloc.rs` | None | Zeros straight from the allocator, or nothing if it has no memory (`zeroed`) | `vec![0; len]` | `portable_zeros_are_zero`, `portable_too_many_zeros_are_refused` |
| `sse_on_wasm.rs` | WebAssembly `simd128` | The functions of `std::arch` for SSE2, SSSE3 and SSE4.1 that the kernels use | Those functions, but for the two described [above](#webassembly) | Those of every directory below, on WebAssembly |

### `src/dsp/anim`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | Blending of a row (`blend_row`), `rgb_to_rgba`, `rgba_to_rgb` | `portable.rs`; for blending, `do_alpha_blending` in `src/alpha_blending.rs` | `every_pair_of_alphas_blends_as_single_pixels_do`, `a_row_is_blended_as_its_pixels`, `rounding_is_that_of_libwebp`, `alpha_is_added_and_dropped` |
| `sse2.rs` | SSE2 | The same | As above | As above |
| `sse41.rs` | SSE4.1 | `rgb_to_rgba`, `rgba_to_rgb` | `portable.rs` | `alpha_is_added_and_dropped` |
| `avx2.rs` | AVX2 | What `sse2.rs` has. `blend_row_premultiplied` is the portable one compiled for AVX2 | As for `neon.rs` | As for `neon.rs`, `premultiplied_pixels_blend_as_single_ones_do` |
| `avx512.rs` | AVX-512 | What `avx2.rs` has, with the portable `blend_row_premultiplied` compiled for AVX-512 | As for `neon.rs` | As for `avx2.rs` |

`tests/anim_dec.rs` and `tests/output.rs` compare whole composed canvases with
those of libwebp's `WebPAnimDecoder`.

### `src/dsp/dec`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | All transforms and loop filters, with those of all vertical edges in one (`h_filters16`, `h_filters8`); 16x16 and chroma prediction; 4x4 prediction modes 0, 1, 2, 4 and 6 | `portable.rs` | `vector_kernels_match_the_portable_ones`, `transforms_match_libwebp`, `transforms_agree_for_any_coefficients`, `transforms_agree_at_the_limit_of_16_bits`, `transforms_of_any_coefficients_are_those_of_libwebps_c_code`, `predictors_match_libwebp`, `loop_filters_match_libwebp`, `kernels_stay_within_the_smallest_buffers`, `filters_of_all_vertical_edges_match_those_of_each` |
| `sse2.rs` | SSE2 | All transforms (`transform_one`, `transform_two`, `transform_ac3`, `transform_dc`, `transform_wht`) and loop filters, with those of all vertical edges in one; 16x16 and chroma prediction, `he8uv` included; 4x4 prediction modes 0 (`dc4`) to 2 and 4 to 7 | `portable.rs` | As above |
| `sse41.rs` | SSE4.1 | 16x16 prediction mode 3 (`he16`) | `portable.rs` | `vector_kernels_match_the_portable_ones`, `predictors_match_libwebp`, `kernels_stay_within_the_smallest_buffers` |
| `avx2.rs` | AVX2 | `transform_one`, `transform_two` and all loop filters, which are the kernels of `sse2.rs` compiled for AVX2 | `portable.rs` | As for `sse2.rs` |
| `wasm.rs` | WebAssembly `simd128` | The loop filters but for the simple ones (`v_filter16` to `h_filter8i`), with those of all vertical edges in one | `portable.rs` | `vector_kernels_match_the_portable_ones`, `loop_filters_match_libwebp`, `kernels_stay_within_the_smallest_buffers`, `filters_of_all_vertical_edges_match_those_of_each` |
| `scalar.rs` | BMI1, BMI2 and LZCNT, on a CPU with AVX2 | No code of its own: the reading of modes and coefficients in `src/lossy`, compiled again | The same code compiled for any CPU | `tests/lossy_dec.rs`, with and without `WEBP_TURBO_CPU` |

The kernels for `transform_one` and `transform_two` work in 16 bits and equal
the portable ones for coefficients up to `MAX_COEFF_16`, 2200, either way.
`DecDsp` checks the coefficients and gives blocks with larger ones, which only a
damaged stream has, to the portable kernel.

### `src/dsp/dec/blocks`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | Prediction and inverse transforms of the sixteen 4x4 luma blocks of a macroblock (`luma4`); inverse transforms of sixteen luma blocks (`add_luma`) and of eight chroma blocks (`add_chroma`) | The predictors and transforms for single blocks in `../portable.rs`, for coefficients from -2048 to 2047. Others go to the kernels for single blocks | `blocks_of_4x4_match_the_portable_kernels`, `residuals_match_the_portable_transform`, `large_coefficients_are_left_to_the_single_kernels` |
| `sse41.rs` | SSE4.1, and compiled again for AVX2 | The same | As above | As above |
| `wasm.rs` | WebAssembly `simd128` | The same | As above | As above |

### `src/dsp/dec/yuv`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | Upsampling and sampling to RGB, RGBA, BGR, BGRA and ARGB | `upsample_line_pair` and `sample_row` in `portable.rs` | `rows_of_every_length_match_libwebp`, `every_colour_converts_as_in_libwebp` |
| `sse2.rs` | SSE2 | The same | As above | As above |
| `sse41.rs` | SSE4.1 | Upsampling and sampling to RGB and BGR | As above | As above |
| `avx2.rs` | AVX2 | What `sse2.rs` has | As above | As above |
| `avx512.rs` | AVX-512 | What `sse2.rs` has | As above | As above |
| `wasm.rs` | WebAssembly `simd128` | What `neon.rs` has | As above | As above |

### `src/dsp/enc`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | Transforms; 4x4, 16x16 and chroma prediction; squared error; spectral distortion; quantisation; what is around the trellis search (`trellis_quantize_block`); the trials of all 4x4 predictions (`transform_modes`, `quantize_modes`, `score_modes`, `sse_modes`); coefficient histogram; residual cost and last non-zero coefficient; `opaque`, an assembly template without an instruction that keeps the compiler from rewriting a constant. Miri cannot run it and does not reach it: its lane is on x86-64 and has the portable kernels only | `portable.rs`; `trellis_quantize_block` in `trellis.rs`; `get_residual_cost` and `last_non_zero` in `cost.rs` | `transforms_match_libwebp`, `forward_transforms_round_like_libwebp`, `predictions_match_libwebp`, `metrics_match_libwebp`, `quantisation_matches_libwebp`, `trellis_quantisation_matches_the_reference`, `trials_of_4x4_predictions_match_libwebp`, `residual_costs_match_libwebp`, `kernels_stay_within_the_smallest_slices` |
| `cost.rs` | Any | `residual_cost_at`, the scalar half of the residual cost in `neon.rs` and `sse2.rs`: reads of the level costs whose places the vector half has bounded | `get_residual_cost` in the same file | `residual_costs_match_libwebp`, `kernels_stay_within_the_smallest_slices` |
| `neon_dotprod.rs` | NEON with dot product, in assembly | `sse16x16`, `sse16x8`, `sse4x4`, `mean16x4` | `portable.rs` | `dotprod_kernels_match_plain_code`, `metrics_match_libwebp`, `kernels_stay_within_the_smallest_slices` |
| `sse2.rs` | SSE2 | What `neon.rs` has, with `mean16x4`, `ssim_get` and `accumulate_sse` | As for `neon.rs`; `ssim_get` and `accumulate_sse` in `ssim.rs` | As for `neon.rs` |
| `sse41.rs` | SSE4.1 | 4x4 prediction (`intra4_preds`); spectral distortion; quantisation; `trellis_quantize_block`; `quantize_modes` and `score_modes`; coefficient histogram. `bound_modes` is the portable one compiled for SSE4.1 | `portable.rs`; `trellis_quantize_block` in `trellis.rs` | `predictions_match_libwebp`, `metrics_match_libwebp`, `quantisation_matches_libwebp`, `trellis_quantisation_matches_the_reference`, `trials_of_4x4_predictions_match_libwebp`, `kernels_stay_within_the_smallest_slices` |
| `avx2.rs` | AVX2 | What `sse2.rs` has, but for `quantize_modes` and `collect_histogram`, which are those of `sse41.rs`; the bounds of the scores of the 4x4 modes (`bound_modes`); the other kernels that gain nothing from the width, `intra4_preds` among them, are those of `sse2.rs` and `sse41.rs` compiled for AVX2 | As for `sse2.rs` | As for `sse2.rs`, `avx2_quantises_the_full_range`, `bounds_of_4x4_modes_match_a_plain_loop` |
| `wasm.rs` | WebAssembly `simd128` | Transforms of two blocks (`itransform`, `ftransform2`); chroma prediction; `sse16x16`, `sse16x8`; `tdisto16x16`; quantisation; the trials of all 4x4 predictions (`transform_modes`, `quantize_modes`, `score_modes`, `sse_modes`); coefficient histogram | `portable.rs` | `transforms_match_libwebp`, `forward_transforms_round_like_libwebp`, `predictions_match_libwebp`, `metrics_match_libwebp`, `quantisation_matches_libwebp`, `trials_of_4x4_predictions_match_libwebp`, `kernels_stay_within_the_smallest_slices` |

### `src/dsp/lossless`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `mod.rs` | None | The loops over rows, blocks of rows and tiles of the inverse transforms, colour indexing among them, through pointers; aligned bytes as pixels (`as_pixels`), RGBA output to pixels and the calls that give each byte its colour | libwebp; for the output, `convert_bgra_to_rgba` | `row_transforms_match_libwebp`, `predictors_in_blocks_match_libwebp`, `color_indexing_matches_libwebp`, `palettes_match_two_steps_of_libwebp`, `the_portable_kernels_give_known_pixels`, `pixel_kernels_match_libwebp`, `bytes_are_pixels_if_they_are_aligned` |
| `portable.rs` | None | Predictors 0 to 13, subtract-green and colour transform inverses, RGB, BGR and RGBA output, the colour of 3 or 4 bytes of each byte, all through pointers | libwebp | `predictors_match_libwebp`, `pixel_kernels_match_libwebp`, `row_transforms_match_libwebp`, `palettes_match_two_steps_of_libwebp`, `the_portable_kernels_give_known_pixels` |
| `neon.rs` | NEON | What `portable.rs` has, with colours looked up only among up to 128, and predictors 6, 7 and 11 to 13 for blocks of 4, 8 and 16 rows. The sum of absolute differences in predictor 11 is one instruction in assembly, without memory | `portable.rs`; the blocks, the same predictors row by row | `predictors_match_libwebp`, `pixel_kernels_match_libwebp`, `row_transforms_match_libwebp`, `predictors_in_blocks_match_libwebp`, `colours_are_looked_up_as_by_the_portable_kernel` |
| `sse2.rs` | SSE2 | What `portable.rs` has, but for looking up colours. Predictors 5 to 7 and 10 to 13 are used at every x86 level. Predictors 6, 7 and 11 to 13 for blocks of 4 and 8 rows | `portable.rs`; the blocks, the same predictors row by row | As above, `predictors_12_and_13_work_on_bytes`, `averages_work_on_inverted_bytes` |
| `sse41.rs` | SSE4.1 | Colour transform inverse, RGB and BGR output, the RGB or RGBA colour of each byte among up to 64 | `portable.rs` | `pixel_kernels_match_libwebp`, `row_transforms_match_libwebp`, `colours_are_looked_up_as_by_the_portable_kernel` |
| `avx2.rs` | AVX2 | Predictors 0 to 4, 8 and 9, subtract-green and colour transform inverses, RGBA output; the RGB or RGBA colour of each byte among up to 64 and predictors 6, 7 and 11 to 13 for blocks of 8 and 16 rows, both used with AVX-512 too | `portable.rs`; the blocks, the same predictors row by row | `predictors_match_libwebp`, `pixel_kernels_match_libwebp`, `row_transforms_match_libwebp`, `predictors_in_blocks_match_libwebp`, `colours_are_looked_up_as_by_the_portable_kernel` |
| `avx512.rs` | AVX-512 | Predictors 0 to 4, 8 and 9, subtract-green and colour transform inverses, RGB and RGBA output | `portable.rs` | As above |
| `wasm.rs` | WebAssembly `simd128` | Predictors 6, 7 and 11 to 13 for blocks of 4, 8 and 16 rows, colour transform inverse, RGB, BGR and RGBA output | `portable.rs`; the blocks, the same predictors row by row | `pixel_kernels_match_libwebp`, `row_transforms_match_libwebp`, `predictors_in_blocks_match_libwebp` |

### `src/dsp/lossless_enc`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | `subtract_green`, `transform_color` | `portable.rs` | `colour_transforms_match_libwebp`, `pixel_kernels_match_plain_code` |
| `neon_more.rs` | NEON | `collect_color_blue`, `collect_color_red`, `added_slog2`, `get_entropy_unrefined`, `get_combined_entropy_unrefined`, `vector_mismatch`, `predictors_sub`, `closest_tag`, `find_last_tag`, `same_tags`, `combined_streaks`; `prefetch`, a hint in assembly that has no output | `portable.rs` | `colour_transforms_match_libwebp`, `colour_histograms_match_plain_code`, `entropies_match_libwebp`, `entropies_match_plain_code`, `vector_helpers_match_libwebp`, `vector_helpers_match_plain_code`, `predictors_match_libwebp`, `pixel_kernels_match_plain_code`, `tag_searches_match_plain_code`, `combined_streaks_match_plain_code` |
| `sse2.rs` | SSE2 | `subtract_green`, `transform_color`, `collect_color_blue`, `collect_color_red`, `add_vector`, `add_vector_eq`, `added_slog2`, `vector_mismatch`, `bundle_color_map`, `predictors_sub` | `portable.rs` | As above |
| `sse2_more.rs` | SSE2, and POPCNT for one of two versions of `combined_streaks` | `get_entropy_unrefined`, `get_combined_entropy_unrefined`, `closest_tag`, `find_last_tag`, `same_tags`, `combined_streaks`; the start of a match length (`short_mismatch`), with the kernel of `sse2.rs`; `prefetch`, a hint that has no output | `portable.rs` | `entropies_match_libwebp`, `entropies_match_plain_code`, `vector_helpers_match_libwebp`, `tag_searches_match_plain_code`, `combined_streaks_match_plain_code` |
| `sse41.rs` | SSE4.1 | `extra_cost`, `subtract_green`, `collect_color_blue`, `collect_color_red` | `portable.rs` | `entropies_match_libwebp`, `entropies_match_plain_code`, `colour_transforms_match_libwebp`, `pixel_kernels_match_plain_code`, `colour_histograms_match_plain_code` |
| `avx2.rs` | AVX2 | What `sse2.rs` has | `portable.rs` | As for `sse2.rs` |
| `avx2_more.rs` | AVX2, and POPCNT for `combined_streaks` | What `sse2_more.rs` has, less `prefetch`, `same_tags` and `short_mismatch` | `portable.rs` | As for `sse2_more.rs` |
| `avx512.rs` | AVX-512 | What `sse2.rs` has, with `get_entropy_unrefined`, `get_combined_entropy_unrefined` and `shannon_entropy` | `portable.rs` | As for `sse2.rs` |
| `wasm.rs` | WebAssembly `simd128` | `vector_mismatch`, `closest_tag`, `get_combined_entropy_unrefined`, the predictors 5, 10, 11 and 13 of `predictors_sub` | `portable.rs` | `vector_helpers_match_libwebp`, `vector_helpers_match_plain_code`, `tag_searches_match_plain_code`, `entropies_match_libwebp`, `entropies_match_plain_code`, `predictors_match_libwebp`, `pixel_kernels_match_plain_code` |

### `src/dsp/picture`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `mod.rs` | None | Zeroed buffers whose allocation can fail, and views of ARGB pixels as bytes | None; they compute nothing | `the_portable_buffers_and_views_hold_what_they_should`, and those of the directories below |
| `neon.rs`, `x86.rs`, `avx2.rs`, `avx512.rs` | NEON, SSE2, AVX2, AVX-512 | The bounds-checked loads and stores of the files below | None; they compute nothing | Those of the directories below |

### `src/dsp/picture/alpha`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | `apply_alpha_multiply`, `dispatch_alpha`, `dispatch_alpha_to_green`, `extract_alpha`, `extract_green`, `has_alpha_8b`, `has_alpha_32b`, `alpha_replace`, `pack_rgb24` | `portable.rs` | `every_value_and_alpha_is_multiplied_alike`, `premultiplied_output_modes_match_libwebp`, `alpha_moves_as_in_libwebp`, `green_is_extracted_as_in_libwebp`, `transparent_pixels_are_replaced_as_in_libwebp`, `packed_pixels_are_opaque_and_in_order` |
| `sse2.rs` | SSE2 | The same, with `mult_argb_row` and `mult_row` | `portable.rs` | As above, `premultiplication_matches_libwebp` |
| `sse41.rs` | SSE4.1 | `extract_alpha`, `pack_rgb24` | `portable.rs` | `alpha_moves_as_in_libwebp`, `packed_pixels_are_opaque_and_in_order` |
| `avx2.rs` | AVX2 | What `sse2.rs` has | `portable.rs` | As for `sse2.rs` |
| `avx512.rs` | AVX-512 | What `avx2.rs` has | `portable.rs` | As for `sse2.rs` |

### `src/dsp/picture/filters`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | The horizontal, vertical and gradient filters and their inverses | `portable.rs` | `filters_match_libwebp_and_can_be_undone`, `gradients_with_little_clipping_are_undone_like_libwebp_does` |
| `sse2.rs` | SSE2 | The same | `portable.rs` | As above |
| `avx2.rs` | AVX2 | The same | `portable.rs` | As above |
| `avx512.rs` | AVX-512 | The three filters and the inverse of the vertical one | `portable.rs` | As above |

### `src/dsp/picture/rescaler`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | `export_row_expand`, `export_row_shrink` | `portable.rs` | `rescaling_matches_libwebp`, `rows_shrink_by_small_ratios_as_in_the_reference` |
| `sse2.rs` | SSE2 | The same, with `import_row_expand` and `import_row_shrink` | `portable.rs` | As above |
| `avx2.rs` | AVX2 | What `sse2.rs` has | `portable.rs` | As above, `wide_exports_take_any_values` |
| `avx512.rs` | AVX-512 | `export_row_expand`, `export_row_shrink` | `portable.rs` | As for `avx2.rs` |

### `src/dsp/picture/sharpyuv`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | `update_y`, `update_rgb`, `filter_row` | `portable.rs` | `kernels_match_libwebp` |
| `sse2.rs` | SSE2 | `update_y`, `update_rgb`, `filter_row` | `portable.rs` | `kernels_match_libwebp` |
| `gray_sse2.rs` | SSE2 | `gray`, `average`, `subtract_gray` | `portable.rs` | `linear_rows_match_the_formulas` |
| `avx2.rs` | AVX2 | What `sse2.rs` and `gray_sse2.rs` have, with `import_bytes`, `luma_bytes` and `chroma_bytes` | `portable.rs` | `kernels_match_libwebp`, `linear_rows_match_the_formulas`, `bytes_are_read_and_written_as_the_formulas_say` |
| `avx512.rs` | AVX-512 | What `sse2.rs` and `gray_sse2.rs` have | `portable.rs` | `kernels_match_libwebp`, `linear_rows_match_the_formulas` |
| `wasm.rs` | WebAssembly `simd128` | `update_y`, `gray`, `average`, `subtract_gray`, `interpolate`, `import_bytes` for pixels of three and four bytes | `portable.rs` | `kernels_match_libwebp`, `linear_rows_match_the_formulas`, `values_are_interpolated_as_the_formula_says`, `bytes_are_read_and_written_as_the_formulas_say` |

### `src/dsp/picture/yuv`

`convert_rows` makes luma and gamma-corrected chroma from two rows in one pass,
and must give what the kernels for one row at a time give. `accumulate_rgba`
sums up blocks of pixels weighted by alpha.

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | Luma from RGB, BGR and ARGB; chroma from ARGB and from summed pixels; `convert_rows`; `accumulate_rgba` | `portable.rs` | `luma_rows_match_libwebp`, `chroma_rows_match_libwebp`, `accumulated_chroma_rows_match_libwebp`, `pairs_of_rows_match_single_kernels`, `sums_weighted_by_alpha_match_the_formula` |
| `sse2.rs`, `rows_sse2.rs`, `alpha_x86.rs` | SSE2 | The same; `convert_rows` is in the second file and `accumulate_rgba` in the third | `portable.rs` | As above |
| `sse41.rs`, `rows_sse41.rs`, `alpha_x86.rs` | SSE4.1 | The same | `portable.rs` | As above |
| `avx2.rs`, `rows_avx2.rs` | AVX2 | The same without `accumulate_rgba`, which is that of SSE4.1 | `portable.rs` | As above |
| `avx512.rs`, `rows_avx512.rs` | AVX-512 | The same without `accumulate_rgba`, which is that of SSE4.1 | `portable.rs` | As above |
| `wasm.rs` | WebAssembly `simd128` | `convert_rows` | `portable.rs` | `pairs_of_rows_match_single_kernels` |
