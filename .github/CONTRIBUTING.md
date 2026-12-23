# Contributing

Thanks for looking. A few things before you open a pull request:

- Read [AGENTS.md](../AGENTS.md); the fork rules there apply to humans too.
- This is a hard **fork** of
  [image-webp](https://github.com/image-rs/image-webp). It is not rebased
  onto upstream and nothing is sent back, so a fix lands here on its own
  terms.
- Code comes from image-webp, from libwebp, or from you. Never from a
  copyleft or commercially licensed WebP implementation; see "Licence and
  provenance" in [AGENTS.md](../AGENTS.md). By contributing you license your
  work as MIT OR Apache-2.0.
- Run `cargo fmt --all`,
  `cargo clippy --locked --workspace --all-targets -- -D warnings`,
  `cargo nextest run --locked --workspace --no-fail-fast`
  and `cargo test --doc --locked --workspace --no-fail-fast` locally. The
  tests build libwebp from C to compare against, so they need a C compiler.
- Record every divergence from upstream in the "Fork" section of
  [CHANGELOG.md](../CHANGELOG.md), in the same change.
- Enable the hooks once per clone: `git config core.hooksPath .githooks`.

Install the native test runner with `cargo install cargo-nextest --locked --version 0.9.143`.
Nextest runs unit and integration tests; Cargo runs doctests.
