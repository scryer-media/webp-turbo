# Publishing

Releases are published by `.github/workflows/release.yml`, run from the
Actions tab on `main`. It takes the version from `Cargo.toml`, and it waits for
the approval of the `crates-io` environment before it publishes. No local
signing or tagging is involved; the workflow creates the tag. See "Each
release" below.

Nothing is tagged, pushed or published from a releaser's machine. Only the
release owner can run the workflow: the jobs are skipped for any other
account, and for a rerun that another account starts.

## Setup

- **Trusted publishing** at
  `https://crates.io/crates/webp-turbo/settings`: repository owner
  `scryer-media`, repository `webp-turbo`, workflow `release.yml`, environment
  `crates-io`. No secrets are needed: the workflow gets a short-lived token
  from crates.io through OIDC.
- **The `crates-io` environment** of the GitHub repository allows the branch
  `main` and has the release owner as its required reviewer.
- **The repository variable `RELEASE_OWNER_ID`** holds the numeric id of the
  release owner's GitHub account. Without it no job of the workflow runs.

The release workflow needs `contents: write` to create the tag and the GitHub
release, which it requests for that job only.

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

## Checking on a machine

`cargo xtask release --dry-run` makes the checks that need no GitHub: the
branch, a clean tree, a signed HEAD, the changelog section, a README that
shows the version or its major.minor, the tests in release mode
(`--skip-tests` leaves them to CI) and a `cargo publish --dry-run`. It lists
everything it finds and changes nothing.
