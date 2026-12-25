#!/usr/bin/env python3
"""Says whether a change touches anything the compiled crate is made of.

Prints `code=true` or `code=false`. The answer is `false` only when every
changed file is prose (Markdown, `docs/`, the licence texts) or a Cargo
manifest or lockfile in which nothing but the version of a package of this
repository has changed. Anything this cannot classify counts as code.

Usage: changed.py <base> <head>
"""

import subprocess
import sys
import tomllib

PROSE_NAMES = {"PATENTS"}
PROSE_PREFIXES = ("docs/", "LICENSE")


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout


def is_prose(path: str) -> bool:
    return (
        path.endswith(".md")
        or path in PROSE_NAMES
        or path.startswith(PROSE_PREFIXES)
    )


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


def is_code(base: str, head: str) -> bool:
    try:
        # What the head adds to the base, not what the base has gained since.
        base = git("merge-base", base, head).strip()
        paths = git("diff", "--name-only", base, head).splitlines()
    except subprocess.CalledProcessError:
        return True
    for path in paths:
        if is_prose(path):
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
    print(f"code={'true' if not known or is_code(base, head) else 'false'}")


if __name__ == "__main__":
    main()
