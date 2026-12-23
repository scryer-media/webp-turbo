# Unsafe-code validation

`unsafe` is allowed in `src/dsp/` and nowhere else. The crate root denies it
(`#![deny(unsafe_code)]`) and `src/dsp/mod.rs` is the one module that lifts
the denial. Containers, bitstream parsing, entropy coding and mode decisions
are safe Rust.

The development tool `tools/libwebp-oracle` calls libwebp through its C API
and so has `unsafe` of its own. It is not part of the published crate.

## The rule for a kernel

Every kernel in `src/dsp/` has a portable version in safe Rust that is
complete on its own. A version written for an instruction set follows these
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

One row for each vector kernel, added in the change that adds the kernel.
**Equals** names the portable function whose output it must match, and
**Test** the test that compares them. Rows go under the heading of the file's
directory.

### `src/dsp/dec`

| Kernel file | Instruction set | Equals | Test |
| --- | --- | --- | --- |

### `src/dsp/enc`

| Kernel file | Instruction set | Equals | Test |
| --- | --- | --- | --- |

### `src/dsp/lossless`

| Kernel file | Instruction set | Equals | Test |
| --- | --- | --- | --- |

### `src/dsp/lossless_enc`

| Kernel file | Instruction set | Equals | Test |
| --- | --- | --- | --- |

### `src/dsp/picture`

| Kernel file | Instruction set | Equals | Test |
| --- | --- | --- | --- |
