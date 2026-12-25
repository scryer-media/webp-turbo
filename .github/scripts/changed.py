#!/usr/bin/env python3
"""Says whether a change touches the code or a workflow.

Prints `code=true` or `code=false`, and `readme=true` or `readme=false`.

Code is what the crate, its tests, tools, tasks and fuzz targets are built
from, the Cargo manifests and lockfiles, the toolchain and lint settings, and
the workflows with their scripts. A manifest or lockfile in which nothing but
the version of a package of this repository has changed does not count, and
neither does a Markdown file anywhere. Everything else (documents, licence
texts, `.gitignore` and other settings) is not code.

`readme` says whether `README.md` changed: its examples are doctests. When the
commit to compare with is not known, both are `true`.

Usage: changed.py <base> <head>
"""

import subprocess
import sys
import tomllib

CODE_PREFIXES = (
    "src/",
    "tests/",
    "tools/",
    "xtask/",
    "fuzz/",
    "examples/",
    "benches/",
    ".cargo/",
    ".github/workflows/",
    ".github/scripts/",
    ".github/actions/",
)
CODE_NAMES = {
    "build.rs",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain",
    "rust-toolchain.toml",
    "rustfmt.toml",
    "clippy.toml",
}


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout


def is_code_path(path: str) -> bool:
    if path.endswith(".md"):
        return False
    return path in CODE_NAMES or path.startswith(CODE_PREFIXES)


def without_versions(path: str, text: str) -> object:
    """The file's contents with the versions of this repository's packages removed."""
    data = tomllib.loads(text)
    if path.endswith("Cargo.lock"):
        for package in data.get("package", []):
            # A package of this repository has no source; a dependency has one.
            if "source" not in package:
                package.pop("version", None)
    else:
        data.get("package", {}).pop("version", None)
        data.get("workspace", {}).get("package", {}).pop("version", None)
    return data


def only_version_changed(path: str, base: str, head: str) -> bool:
    try:
        old = git("show", f"{base}:{path}")
        new = git("show", f"{head}:{path}")
        return without_versions(path, old) == without_versions(path, new)
    except (subprocess.CalledProcessError, tomllib.TOMLDecodeError):
        # Added, removed or not readable: not a version bump.
        return False


def changed(base: str, head: str) -> tuple[bool, bool]:
    """Whether the change has code in it, and whether it has the README."""
    try:
        # What the head adds to the base, not what the base has gained since.
        base = git("merge-base", base, head).strip()
        paths = git("diff", "--name-only", base, head).splitlines()
    except subprocess.CalledProcessError:
        return True, True
    return has_code(paths, base, head), "README.md" in paths


def has_code(paths: list[str], base: str, head: str) -> bool:
    for path in paths:
        if not is_code_path(path):
            continue
        name = path.rsplit("/", 1)[-1]
        if name in ("Cargo.toml", "Cargo.lock") and only_version_changed(
            path, base, head
        ):
            continue
        print(f"code: {path}", file=sys.stderr)
        return True
    return False


def main() -> None:
    base, head = sys.argv[1], sys.argv[2]
    # A push that creates a branch has no commit before it.
    known = bool(base.strip("0"))
    code, readme = changed(base, head) if known else (True, True)
    print(f"code={'true' if code else 'false'}")
    print(f"readme={'true' if readme else 'false'}")


if __name__ == "__main__":
    main()
