//! `cargo xtask linked`: whether a program that only decodes is free of the
//! encoder, and one that only encodes of the decoder.
//!
//! The crate has no features to leave either out. The linker drops what a program
//! does not reach, and one reference too many, such as a table or a structure of
//! kernels that both directions use, would bring in all that it points to. The
//! symbol table of a release build says what is there: every function and table is
//! named with its path, in the compiler's mangled form, which has each name behind its
//! length.

use std::{env, fs, process::ExitCode};

use crate::cmd;

const HELP: &str = "\
cargo xtask linked [--target TRIPLE]

Builds the examples `decode` and `encode` in release mode, prints their sizes, and
fails if one has code of the other direction. The target is the host's if there is
none, and has to be one whose programs keep their symbol table, so not Windows.";

/// Modules that only encoding needs, as symbols spell them.
const ENCODER: &[&str] = &[
    "10webp_turbo3enc",
    "10webp_turbo6encode",
    "10webp_turbo9sharpyuv",
    "10webp_turbo3dsp3enc",
    "10webp_turbo3dsp12lossless_enc",
    "10webp_turbo3dsp7picture3yuv",
    "10webp_turbo3dsp7picture8sharpyuv",
];

/// Modules that only decoding needs. Some of `dsp::dec` is the encoder's too: it
/// filters what it has coded, and converts planes to RGB.
const DECODER: &[&str] = &[
    "10webp_turbo6decode",
    "10webp_turbo5lossy3vp8",
    "10webp_turbo5lossy5frame",
    "10webp_turbo8lossless7decoder",
    "10webp_turbo8extended",
];

pub fn linked(mut args: impl Iterator<Item = String>) -> ExitCode {
    let mut target = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--target" => match args.next() {
                Some(triple) => target = Some(triple),
                None => return usage("--target needs a value"),
            },
            "-h" | "--help" => {
                println!("{HELP}");
                return ExitCode::SUCCESS;
            }
            other => return usage(&format!("unknown argument '{other}'")),
        }
    }

    let root = cmd::repo_root();
    let manifest = root.join("Cargo.toml");
    let mut build = vec!["build", "--release", "--locked", "--manifest-path"];
    build.push(manifest.to_str().expect("the path is UTF-8"));
    build.extend(["--example", "decode", "--example", "encode"]);
    if let Some(triple) = &target {
        build.extend(["--target", triple]);
    }
    if !cmd::cargo(&build) {
        return ExitCode::FAILURE;
    }

    let mut directory =
        env::var_os("CARGO_TARGET_DIR").map_or_else(|| root.join("target"), |set| root.join(set));
    directory.extend(&target);
    directory.push("release/examples");
    let extension = match &target {
        Some(triple) if triple.starts_with("wasm") => ".wasm",
        _ => "",
    };

    let mut good = true;
    for (name, own, other) in [("decode", DECODER, ENCODER), ("encode", ENCODER, DECODER)] {
        let path = directory.join(format!("{name}{extension}"));
        let program = match fs::read(&path) {
            Ok(program) => program,
            Err(error) => {
                eprintln!("xtask: {}: {error}", path.display());
                return ExitCode::FAILURE;
            }
        };
        println!("{name}: {} bytes", program.len());
        let symbols = symbols(&program);
        // Without this the check would pass once the names are spelled otherwise.
        if !own.iter().any(|module| find(&symbols, module).is_some()) {
            eprintln!("xtask: the symbols of `{name}` do not have the crate's names");
            good = false;
        }
        for module in other {
            if let Some(symbol) = find(&symbols, module) {
                eprintln!("xtask: `{name}` has {symbol}");
                good = false;
            }
        }
    }
    if good {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn usage(error: &str) -> ExitCode {
    eprintln!("xtask: {error}\n\n{HELP}");
    ExitCode::from(2)
}

/// The mangled names in a program: its runs of the characters they consist of.
fn symbols(program: &[u8]) -> Vec<&str> {
    program
        .split(|&byte| !(byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'$' | b'.')))
        .filter_map(|run| std::str::from_utf8(run).ok())
        .filter(|run| run.contains("10webp_turbo"))
        .collect()
}

fn find<'a>(symbols: &[&'a str], module: &str) -> Option<&'a str> {
    symbols.iter().find(|name| name.contains(module)).copied()
}
