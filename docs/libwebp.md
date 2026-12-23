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
  accepts.
- **Encoding** with the same settings and the same input produces the bytes
  libwebp produces, when both run on one thread. Where a platform's floating
  point makes that impossible, the difference is named in the test that
  allows it.
- **A vector kernel** produces exactly what the portable kernel produces.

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
