# Publishing

Releases are published by `.github/workflows/release.yml`, run from the
Actions tab on `main`. It takes the version from `Cargo.toml`, and it waits for
the approval of the `crates-io` environment before it publishes. No local
signing or tagging is involved; the workflow creates the tag. See "Each
release" below.

`cargo xtask release` (`xtask/src/main.rs`, plain Rust with no dependencies,
so it runs wherever `cargo` does) runs the same checks on a machine, and cuts
the first release.

## One-time setup, before the first release

1. **Publish the first version from a machine with a crates.io token.**
   crates.io only lets a workflow publish a crate that already exists, so the
   first release is cut with

   ```sh
   cargo xtask release --publish
   ```

   which runs the checks, creates the signed tag, runs `cargo publish` and
   then pushes the tag. The workflow, run from the Actions tab on that commit,
   sees the version on crates.io, skips its own upload and creates the GitHub
   release.
2. **Turn on trusted publishing** at
   `https://crates.io/crates/webp-turbo/settings/new-trusted-publisher`:
   repository owner `scryer-media`, repository `webp-turbo`, workflow
   `release.yml`, environment `crates-io`.
3. **Create the `crates-io` environment** for the repository, restricted to
   the branch `main`, with the release owner as its required reviewer. No
   secrets are needed, the workflow gets a short-lived token from crates.io
   through OIDC.
4. **Set the repository variable `RELEASE_OWNER_ID`** to the numeric id of the
   release owner's GitHub account. A run started or rerun by anyone else
   skips every job, and so does every run while the variable is not set.

The release workflow needs `contents: write` to create the GitHub release,
which it requests for that job only.

## Each release

1. On `main`:
   - set `version` in `Cargo.toml` and refresh `Cargo.lock`;
   - make sure `CHANGELOG.md` has a `## <version>` heading that is not marked
     unreleased (the `## Fork` section stays where it is; it is the record of
     the divergence from image-webp, not a release note);
   - commit, signed, and push. Wait for `ci` to go green on that commit.
2. Actions → `release` → Run workflow, branch `main`, with `dry_run` left on.
   The run reads the version from `Cargo.toml`. It refuses a branch other than
   `main`, a version below the newest on crates.io, a changelog section
   missing or still marked unreleased, a tag `v<version>` at another commit, a
   commit whose `ci` run on `main` is not green, a public API change larger
   than the version bump (`cargo semver-checks`), and a crate that does not
   package.
3. Run it again with `dry_run` off, and approve the `publish to crates.io` job
   when the run asks for it. It publishes to crates.io, then creates the tag
   `v<version>` at the commit it checked and the GitHub release with the
   changelog section as its notes. A run that fails after the upload can be
   rerun: a version already on crates.io, a tag already at that commit and a
   release that already exists are all taken as done.

On a machine, after step 1, `cargo xtask release --dry-run` runs the same
checks. It works on any branch and on a dirty tree, and lists everything a
real run would refuse rather than stopping at the first. A real run
(`cargo xtask release`) refuses a dirty tree, an unsigned HEAD, a branch other
than `main`, a changelog section missing or still marked unreleased, a README
that shows neither the version nor its major.minor, and a tag that already
exists. It then runs the tests in release mode (`--skip-tests` leaves them to
CI) and a `cargo publish --dry-run`, creates the signed tag `v<version>` and
pushes it. The tag starts nothing: the workflow is still run from the Actions
tab, and takes a tag that is at the commit it runs on.
