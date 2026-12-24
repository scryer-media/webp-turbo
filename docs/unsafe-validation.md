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
- It is selected through `dsp::cpu::features()`, never by a compile-time
  assumption. It carries `#[target_feature]` for the instructions it uses.
- Its slice lengths are checked by the safe function that calls it, before
  the first pointer is formed.
- Each `unsafe` block has a `// SAFETY:` comment stating which instruction set
  was detected and why every load and store is in bounds.
- It loads and stores unaligned unless the comment shows the alignment.

## Capping the instruction set

`WEBP_TURBO_CPU` limits what `features()` reports. It is read once per
process.

| Value | Kernels in use |
| --- | --- |
| `portable` | None but the portable ones, on every architecture |
| `sse2` | Nothing newer than SSE2; NEON off |
| `sse41` | Nothing newer than SSE4.1; NEON off |
| `avx2` | Nothing newer than AVX2; NEON off |
| `avx512` | Nothing newer than AVX-512; NEON off |
| `neon` | Nothing newer than NEON; every x86 set off |
| unset, or any other value | Everything the CPU has |

A cap never turns on what the CPU lacks, so a capped run needs a CPU that has
the named instructions to mean anything.

## What checks what

| Lane | Scope | Platforms | What it shows |
| --- | --- | --- | --- |
| `test` | The whole workspace, no cap | Linux, macOS and Windows, each on x86-64 and AArch64 | The kernels a user of that machine gets agree with libwebp and with the portable versions |
| `cpu-cap` | The whole workspace under one cap | `portable` on the six platforms above; `sse2` and `sse41` on the three x86-64 ones | The older kernels, which a modern CPU would never choose, give the same results |
| `unsafe-address` | Library tests under `dsp`, AddressSanitizer, instrumented std | Linux x86-64 and AArch64 | Vector loads and stores stay inside their allocations |
| `unsafe-miri` | Library tests under `dsp` with `portable` in the name, `WEBP_TURBO_CPU=portable`, strict provenance | Linux x86-64 | The portable versions have no undefined behaviour |
| `fuzz` | Decoding, encoding and container targets | Linux x86-64 | Hostile input neither panics nor reads out of bounds, under cargo-fuzz's AddressSanitizer |

`unsafe-complete` fails if an AddressSanitizer or Miri lane fails, is
cancelled or is skipped, and `ci-complete` requires it.

AddressSanitizer reports an access outside an allocation. It does not report
one that stays inside the allocation but outside the slice, nor a read of
uninitialised memory. The comparison tests cover the first by giving a kernel
buffers cut to the exact size it needs.

## Naming tests

Miri cannot run libwebp, which is C, and is slow. The Miri lane therefore
selects by name:

- A test under `src/dsp/` whose name contains `portable` runs under Miri. It
  makes no call into `libwebp_oracle`, touches no file, and keeps its input to
  a few blocks.
- Every other test there does not contain `portable` in its name.

To run a lane's selection locally:

```sh
WEBP_TURBO_CPU=portable cargo nextest run --locked --workspace
WEBP_TURBO_CPU=portable \
  MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-env-forward=WEBP_TURBO_CPU" \
  cargo +nightly miri nextest run --locked -p webp-turbo --lib \
  -E 'test(/^dsp::/) & test(/portable/)'
```

## Kernel inventory

One row for each file with vector kernels, and for a portable file that has
`unsafe`, kept up to date in the change that adds or removes a kernel.
**Implements** names what the file has of its own; the rest of its table comes
from the instruction set before it or from the portable version. **Equals**
names the file or function whose output it must match, and **Test** the tests
that show it. A test named after libwebp runs the portable kernels and the
vector ones the CPU has on the same input and requires libwebp's output from
each. File names are relative to the directory in the heading.

### `src/dsp/dec`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | All transforms and loop filters; 16x16 and chroma prediction; 4x4 prediction modes 0, 1, 2, 4 and 6 | `portable.rs` | `vector_kernels_match_the_portable_ones`; also `transforms_match_libwebp`, `predictors_match_libwebp`, `loop_filters_match_libwebp` |
| `sse2.rs` | SSE2 | `transform_one`, `transform_two`; all loop filters; 16x16 prediction; chroma prediction but for mode 3; 4x4 prediction modes 1, 2 and 4 to 7 | `portable.rs` | As above |
| `sse41.rs` | SSE4.1 | 16x16 prediction mode 3 (`he16`) | `portable.rs` | `vector_kernels_match_the_portable_ones`, `predictors_match_libwebp` |
| `yuv/neon.rs` | NEON | Upsampling and sampling to RGB, RGBA and BGRA | `upsample_line_pair` and `sample_row` in `yuv/portable.rs` | `rows_of_every_length_match_libwebp`, `every_colour_converts_as_in_libwebp` |
| `yuv/sse2.rs` | SSE2 | Upsampling and sampling to RGB, RGBA and BGRA | As above | As above |
| `yuv/sse41.rs` | SSE4.1 | Upsampling and sampling to RGB | As above | As above |

### `src/dsp/enc`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | Transforms; 4x4 and 16x16 prediction; squared error; spectral distortion; quantisation; coefficient histogram; residual cost and last non-zero coefficient | `portable.rs`; `get_residual_cost` and `last_non_zero` in `cost.rs` | `transforms_match_libwebp`, `predictions_match_libwebp`, `metrics_match_libwebp`, `quantisation_matches_libwebp`, `residual_costs_match_libwebp` |
| `sse2.rs` | SSE2 | The same, with chroma prediction, `mean16x4`, `ssim_get` and `accumulate_sse` | `portable.rs`; the same two in `cost.rs`; `ssim_get` and `accumulate_sse` in `ssim.rs` | As above |
| `sse41.rs` | SSE4.1 | Spectral distortion, quantisation, coefficient histogram | `portable.rs` | `metrics_match_libwebp`, `quantisation_matches_libwebp` |

### `src/dsp/lossless`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `portable.rs` | None | Predictors 0 to 13, subtract-green and colour transform inverses, RGB and RGBA output, all through pointers | libwebp | `predictors_match_libwebp`, `pixel_kernels_match_libwebp`, `row_transforms_match_libwebp`, `the_portable_kernels_give_known_pixels` |
| `neon.rs` | NEON | All of the above | `portable.rs` | `predictors_match_libwebp`, `pixel_kernels_match_libwebp`, `row_transforms_match_libwebp` |
| `sse2.rs` | SSE2 | All of the above | `portable.rs` | As above |
| `sse41.rs` | SSE4.1 | Colour transform inverse, RGB output | `portable.rs` | `pixel_kernels_match_libwebp`, `row_transforms_match_libwebp` |
| `avx2.rs` | AVX2 | Predictors 0 to 4 and 8 to 12, subtract-green and colour transform inverses, RGBA output | `portable.rs` | `predictors_match_libwebp`, `pixel_kernels_match_libwebp`, `row_transforms_match_libwebp` |

### `src/dsp/lossless_enc`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs` | NEON | `subtract_green`, `transform_color` | `portable.rs` | `colour_transforms_match_libwebp` |
| `sse2.rs` | SSE2 | The same, with `collect_color_blue`, `collect_color_red`, `add_vector`, `add_vector_eq`, `combined_shannon_entropy`, `vector_mismatch`, `bundle_color_map` and `predictors_sub` | `portable.rs` | `colour_transforms_match_libwebp`, `vector_helpers_match_libwebp`, `entropies_match_libwebp`, `predictors_match_libwebp` |
| `sse41.rs` | SSE4.1 | `extra_cost`, `subtract_green`, `collect_color_blue`, `collect_color_red` | `portable.rs` | `entropies_match_libwebp`, `colour_transforms_match_libwebp` |
| `avx2.rs` | AVX2 | What `sse2.rs` has | `portable.rs` | As for `sse2.rs` |

### `src/dsp/picture`

| Kernel file | Instruction set | Implements | Equals | Test |
| --- | --- | --- | --- | --- |
| `neon.rs`, `x86.rs` | NEON, SSE2 | The bounds-checked loads and stores of the files below | None; they compute nothing | Those of the files below |
| `alpha/neon.rs` | NEON | `apply_alpha_multiply`, `dispatch_alpha`, `dispatch_alpha_to_green`, `extract_alpha`, `extract_green` | `alpha/portable.rs` | `premultiplied_output_modes_match_libwebp`, `alpha_moves_as_in_libwebp`, `green_is_extracted_as_in_libwebp` |
| `alpha/sse2.rs` | SSE2 | The same, with `mult_argb_row`, `mult_row`, `has_alpha_8b`, `has_alpha_32b` and `alpha_replace` | `alpha/portable.rs` | As above, `premultiplication_matches_libwebp`, `transparent_pixels_are_replaced_as_in_libwebp` |
| `alpha/sse41.rs` | SSE4.1 | `extract_alpha` | `alpha/portable.rs` | `alpha_moves_as_in_libwebp` |
| `filters/neon.rs` | NEON | The three filters and their inverses | `filters/portable.rs` | `filters_match_libwebp_and_can_be_undone` |
| `filters/sse2.rs` | SSE2 | The three filters and their inverses | `filters/portable.rs` | As above |
| `rescaler/neon.rs` | NEON | `export_row_expand`, `export_row_shrink` | `rescaler/portable.rs` | `rescaling_matches_libwebp` |
| `rescaler/sse2.rs` | SSE2 | The same, with `import_row_expand` and `import_row_shrink` | `rescaler/portable.rs` | As above |
| `sharpyuv/neon.rs` | NEON | `update_y`, `update_rgb`, `filter_row` | `sharpyuv/portable.rs` | `kernels_match_libwebp` |
| `sharpyuv/sse2.rs` | SSE2 | `update_y`, `update_rgb`, `filter_row` | `sharpyuv/portable.rs` | As above |
| `yuv/neon.rs` | NEON | Luma from RGB, BGR and ARGB; chroma from ARGB and from summed pixels | `yuv/portable.rs` | `luma_rows_match_libwebp`, `chroma_rows_match_libwebp`, `accumulated_chroma_rows_match_libwebp` |
| `yuv/sse2.rs` | SSE2 | The same | `yuv/portable.rs` | As above |
| `yuv/sse41.rs` | SSE4.1 | The same | `yuv/portable.rs` | As above |
