# Agent and contributor rules for webp-turbo

These rules apply to every automated agent and every human contributor.

## What this repository is

`webp-turbo` began as a fork of
[image-webp](https://github.com/image-rs/image-webp) by the image-rs
developers, MIT OR Apache-2.0, taken at its commit `9a82a7f` (post-v0.2.5). It
is a hard fork: it is not rebased onto image-webp, nothing is sent back there,
and the two have diverged for good. The origin is recorded for licensing and
for readers arriving from the other crate, not as a constraint. The fork was
made for two reasons:

1. **A full encoder.** image-webp's encoder is deliberately basic. This crate
   ports the encoder of Google's
   [libwebp](https://chromium.googlesource.com/webm/libwebp), lossy and
   lossless, so that files come out as small as libwebp's at the same quality.
2. **Speed.** Decoding and encoding are tuned against libwebp, with
   architecture-specific code where it pays. image-webp forbids `unsafe`;
   this crate does not, and checks what it uses (see "Unsafe code").

The Rust module paths and the public API started as image-webp's, so a
consumer's migration is `image_webp::` → `webp_turbo::` plus the new calls.
That compatibility is a courtesy this crate keeps while it costs nothing, not
a rule: an API that the work needs to change, changes, with a version bump and
a changelog entry like any other.

## Divergence rules

1. **Every change is ours to make.** There is no upstream to confine a diff
   for, no signature that is off limits, and no rebase that a reformat could
   break. Change what the work needs, where it lives.
2. **Bugs are fixed here.** A bug inherited from image-webp is a bug in this
   crate; it is fixed and released here, whether or not the other crate has
   it too.
3. **Keep the `## Fork` section of `CHANGELOG.md` honest.** It is the record
   of how this crate differs from the commit it was taken at, kept for readers
   who know the other crate. A change that adds to that difference is noted
   there in the same commit; it is a record, not a checklist to reconcile.

## Licence and provenance

The crate is `(MIT OR Apache-2.0) AND BSD-3-Clause`: image-webp's code and
this fork's own are MIT OR Apache-2.0, and everything ported from libwebp is
BSD-3-Clause, Google's. Both hold at once, so the rules are strict.

- **Only two sources.** Code comes from image-webp at the fork point, from
  libwebp at a named commit, or is written here. The format documents
  (RFC 9649, RFC 6386 and the WebP container and lossless specifications) may
  be read freely.
- **Never from a copyleft or commercial implementation.** No code, table,
  constant layout or structure is taken from an AGPL, GPL, LGPL or
  commercially licensed WebP or VP8 implementation, and none is opened as a
  reference while writing code here. `zenwebp` is one of these. A change that
  cannot show where its code came from is not merged.
- **Every ported file says so.** A file holding code ported from libwebp
  starts with a header naming the libwebp files it came from, the libwebp
  commit, Google's copyright line and `SPDX-License-Identifier: BSD-3-Clause`,
  and lists what was changed here. Keep the header when editing the file and
  add to the list. A file that only borrows a constant table or one function
  names the source at that item.
- **`LICENSE-BSD-3-Clause` and `PATENTS` are libwebp's own files**, shipped
  in the crate archive. Do not edit them; replace them whole when the pinned
  libwebp commit moves and the upstream text has changed.
- **One pinned libwebp commit.** The commit that ports are taken from and
  compared against is recorded in `docs/libwebp.md` once the first port
  lands. A port from a newer commit moves the pin for the whole crate in the
  same change.
- New dependencies must be MIT, Apache-2.0, BSD, ISC, Zlib or Unicode
  licensed. Anything else is refused.

## Codec rules

- **libwebp is the oracle.** Decoding matches libwebp's output for every
  image libwebp accepts. Where the two differ, this crate is wrong until the
  difference is shown to be a libwebp bug, and then the test says so.
- **The encoder's output is always valid for libwebp.** Every encoder change
  is covered by a test that decodes the result with libwebp and checks the
  pixels: exact for lossless, within a stated quality bound for lossy.
- libwebp appears in this repository only as a dev-dependency. The published
  crate never links C.
- The portable Rust path is complete on its own. Architecture-specific code
  is an addition selected at run time, checked against the portable path on
  the same inputs, and never the only implementation of anything.
- Thread counts default to one, everywhere. A library does not decide on its
  own to occupy every core, or to hold the memory that doing so costs; the
  consumer asks.
- A claim about speed or file size comes with a measurement against libwebp
  on a named corpus. Raw results stay outside the repository; summaries go in
  `docs/`.

## Reading hostile images

- **No allocation and no unit of work is sized by a header field without a
  limit check first.** Every number in a WebP file is attacker-chosen: the
  canvas size, chunk lengths, frame counts, Huffman code lengths, color cache
  bits, partition sizes. Before anything is reserved, walked or decoded from
  one, it is bounded by the bytes the file actually has and by the decoder's
  limits. `Vec::with_capacity(claimed)` and `vec![x; claimed]` on an unchecked
  number are the shape of the bug.
- No input panics, hangs or reads out of bounds. A crafted file that does is
  a security bug; it gets a regression test and, where it fits, a fuzz seed.
- Limits never change what a well-formed image decodes to.

## Unsafe code

The crate has no `unsafe` today. The first change that adds any also adds, in
the same change: `docs/unsafe-validation.md` with an inventory of every
`unsafe` block and what checks it, and CI lanes for Miri on the portable
invariants and sanitizers or Valgrind on the native paths. Each block carries
a written safety argument. Do not suppress a failure in one of those lanes.

## Repository hygiene

- Commits are SSH-signed. Never pass `--no-gpg-sign`.
- Never run destructive git working-tree operations (`checkout --`,
  `restore`, `reset --hard`, `clean`, `stash`) in a shared checkout.
- Branch names use gitflow prefixes: `feature/…`, `bugfix/…`, `hotfix/…`.
- Do not push. The maintainer pushes.
- The pre-commit hook (`.githooks/pre-commit`) rejects home paths, the local
  username and secrets. Keep it enabled: `git config core.hooksPath .githooks`.
- Images are tracked only under `tests/`, and `tests/CREDITS.md` records
  where each came from and that it may be redistributed. The `hygiene` CI
  lane enforces the location.
- `cargo fmt --all`, `cargo clippy --locked --workspace --all-targets -- -D warnings`,
  `cargo nextest run --locked --workspace --no-fail-fast` and
  `cargo test --doc --locked --workspace --no-fail-fast` must pass before a
  commit is proposed. The `_benchmarks` feature needs a nightly compiler and
  is left out of all of them.
- Any code change bumps the crate version, `Cargo.lock` and `CHANGELOG.md` in
  the same change. The bump is what `cargo semver-checks` says it is: the
  release workflow runs it against the published version and refuses a patch
  bump that carries a breaking change. A new public enum is
  `#[non_exhaustive]`.
- Use `cargo nextest run --no-fail-fast` for native test sweeps. Install
  `cargo-nextest` 0.9.143 as in CI. Run doctests separately with
  `cargo test --doc`.
- Keep raw benchmark data, machine-readable reports and profiling bundles
  outside the repository. Commit Markdown summaries and source identities.
