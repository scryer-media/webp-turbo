# Security policy

## Supported versions

Only the latest published release of `webp-turbo` receives fixes.

## Reporting a vulnerability

Please do not open a public issue for security problems. Report privately
through GitHub at <https://github.com/scryer-media/webp-turbo/security/advisories/new>
(the Security tab, "Report a vulnerability"); private reporting is enabled on
this repository. You will get an acknowledgement within a few days, and a
fix ships as a new release of the crate, credited to you unless you ask
otherwise.

## What counts

An image decoder's attack surface is its input, and every field in a WebP
file is attacker-controlled. Reports of panics, out-of-bounds reads,
unbounded allocation or hangs on crafted images are security reports and are
handled as such. So is an encoder that can be made to do any of these by its
input pixels or parameters. Include the image if you can.

This crate is a hard fork of
[image-webp](https://github.com/image-rs/image-webp) and is not kept in step
with it. A bug that exists there too is still fixed and released here; we do
not hold a fix for it, and we do not disclose on its behalf. A bug in code
ported from libwebp that libwebp also has should be reported to libwebp as
well.
