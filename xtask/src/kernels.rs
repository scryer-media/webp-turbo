//! `cargo xtask kernels`: whether the vector kernels got the instructions they
//! were compiled for.
//!
//! A function with `#[target_feature]` can end up without any instruction of
//! that set: what it does may sit in a function compiled for every CPU that it
//! only calls, such as the `map` of an array or an `FnOnce`, or in the kernel of
//! an older set that the compiler chose not to inline. Nothing reports that, and
//! the output stays right.
//!
//! This builds the release library with the compiler's own assembly and LLVM IR
//! beside it. The IR says which instruction sets each function was compiled
//! for, so every kernel is found without a list of them, and the assembly what
//! it does and calls. No disassembler and no linker are needed, so any target
//! `rustup` has can be checked on any host.
//!
//! WebAssembly has no instruction sets to choose from at run time. There the whole
//! library is built for `simd128`, so what the IR says tells nothing, and nothing
//! can be called that lacks the instructions. The kernels are the functions of the
//! modules that are left out without `simd128`, and each needs an instruction on
//! vectors.

mod demangle;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    env, fs,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
};

use crate::cmd;

const HELP: &str = "\
cargo xtask kernels [--target TRIPLE]... [--manifest-path PATH]
                    [--inline-threshold N] [--list]

Builds the release library and fails if a vector kernel has no instruction of
its instruction set, or leaves work to a function that was not compiled for it.
For WebAssembly the library is built with `simd128`.

  --target TRIPLE       a target to check, more than once for several; the
                        host's if there is none. It needs `rustup target add`,
                        and nothing else: nothing is linked
  --manifest-path PATH  the Cargo.toml of another checkout to check
  --inline-threshold N  makes the compiler inline less than it does by itself,
                        225 or 325, to see which kernels would turn into calls if it
                        decided otherwise. Expect it to name helpers that a
                        normal build inlines
  --list                print every kernel";

/// A call from a kernel to a function that lacks its instructions, which is as it
/// should be. The names are paths under `webp_turbo::dsp`, without generic
/// arguments and closures. An empty `callee` allows a kernel to have no instruction
/// of its set.
struct Allowed {
    kernel: &'static str,
    callee: &'static str,
    why: &'static str,
}

const fn allowed(kernel: &'static str, callee: &'static str, why: &'static str) -> Allowed {
    Allowed {
        kernel,
        callee,
        why,
    }
}

include!("kernels/allowed.rs");

/// The instruction sets above what a target always has, best first, with what
/// shows that one is in use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Avx512,
    Avx2,
    Sse41,
    Bits,
    DotProduct,
    Simd128,
}

impl Level {
    /// The newest of some features.
    fn of(features: &BTreeSet<String>) -> Option<Level> {
        let any = |names: &[&str]| names.iter().any(|name| features.contains(*name));
        Some(if features.iter().any(|name| name.starts_with("avx512")) {
            Level::Avx512
        } else if any(&["avx", "avx2"]) {
            Level::Avx2
        } else if any(&["ssse3", "sse4.1", "sse4.2"]) {
            Level::Sse41
        } else if any(&["bmi", "bmi2", "lzcnt", "popcnt"]) {
            Level::Bits
        } else if any(&["dotprod"]) {
            Level::DotProduct
        } else {
            return None;
        })
    }

    /// That of a function in WebAssembly, by its path under `webp_turbo::dsp`.
    fn in_wasm(path: &str) -> Option<Level> {
        let path = path.strip_prefix('<').unwrap_or(path);
        let mut modules = path.split("::").take_while(|name| {
            name.starts_with(|c: char| c.is_ascii_lowercase()) && !name.contains(['<', ' '])
        });
        modules
            .any(|name| {
                let modules = ["sse2", "sse41", "wasm", "x86"];
                modules.iter().any(|of| name.contains(of))
            })
            .then_some(Level::Simd128)
    }

    fn name(self) -> &'static str {
        match self {
            Level::Avx512 => "AVX-512",
            Level::Avx2 => "AVX2",
            Level::Sse41 => "SSE4.1",
            Level::Bits => "BMI or POPCNT",
            Level::DotProduct => "dot product",
            Level::Simd128 => "simd128",
        }
    }

    /// Whether an instruction is one of this level.
    fn has(self, mnemonic: &str, operands: &str) -> bool {
        // Registers are written `%zmm3`.
        let register = |prefix: &str, from: u32| {
            operands.match_indices(prefix).any(|(at, _)| {
                let digits: String = operands[at + prefix.len()..]
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect();
                digits.parse::<u32>().is_ok_and(|n| n >= from)
            })
        };
        match self {
            Level::Avx512 => {
                register("%zmm", 0)
                    || register("%k", 0)
                    || register("%ymm", 16)
                    || register("%xmm", 16)
            }
            // The encoding with three operands, for vectors of any length.
            Level::Avx2 => mnemonic.starts_with('v') && operands.contains('%'),
            Level::Sse41 => SSE41.iter().any(|name| mnemonic.starts_with(name)),
            Level::Bits => BITS.iter().any(|name| mnemonic.starts_with(name)),
            Level::DotProduct => ["udot", "sdot", "usdot"].contains(&mnemonic),
            Level::Simd128 => mnemonic
                .split_once('.')
                .is_some_and(|(of, _)| SIMD128.contains(&of)),
        }
    }
}

/// How the instructions that SSSE3 and SSE4.1 added start.
const SSE41: &[&str] = &[
    "blend",
    "dpp",
    "extractps",
    "insertps",
    "movntdqa",
    "mpsadbw",
    "pabs",
    "packusdw",
    "palignr",
    "pblend",
    "pcmpeqq",
    "pextrb",
    "pextrd",
    "pextrq",
    "phadd",
    "phminposuw",
    "phsub",
    "pinsrb",
    "pinsrd",
    "pinsrq",
    "pmaddubsw",
    "pmaxsb",
    "pmaxsd",
    "pmaxud",
    "pmaxuw",
    "pminsb",
    "pminsd",
    "pminud",
    "pminuw",
    "pmovsx",
    "pmovzx",
    "pmuldq",
    "pmulhrsw",
    "pmulld",
    "pshufb",
    "psign",
    "ptest",
    "round",
];

/// The same for BMI1, BMI2, LZCNT and POPCNT.
const BITS: &[&str] = &[
    "andn", "bextr", "blsi", "blsmsk", "blsr", "bzhi", "lzcnt", "mulx", "pdep", "pext", "popcnt",
    "rorx", "sarx", "shlx", "shrx", "tzcnt",
];

/// What the instructions of `simd128` work on.
const SIMD128: &[&str] = &["v128", "i8x16", "i16x8", "i32x4", "i64x2", "f32x4", "f64x2"];

/// Functions of the C library that kernels call for what no instruction does.
const LIBRARY: &[&str] = &[
    "__bzero", "bcmp", "bzero", "log", "log2", "memcmp", "memcpy", "memmove", "memset",
];

/// What the IR says about a function.
#[derive(Clone, Default)]
struct Declared {
    features: BTreeSet<String>,
    /// It is `#[cold]` or never returns, so a call to it is not where the time
    /// goes.
    rare: bool,
    /// It is a table or other data: an address taken from the table of
    /// addresses, not a function to run.
    data: bool,
}

/// A function in the assembly.
#[derive(Default)]
struct Body {
    instructions: Vec<(String, String)>,
    /// The functions it calls, jumps to, or loads the address of to call it.
    callees: BTreeSet<String>,
}

pub fn kernels(args: impl Iterator<Item = String>) -> ExitCode {
    let (mut targets, mut manifest, mut list) = (Vec::new(), None, false);
    let mut threshold = None;
    let mut args = args;
    while let Some(arg) = args.next() {
        match (arg.as_str(), &mut args) {
            ("--list", _) => list = true,
            ("--target", rest) => match rest.next() {
                Some(target) => targets.push(target),
                None => return usage("--target takes a triple"),
            },
            ("--manifest-path", rest) => match rest.next() {
                Some(path) => manifest = Some(PathBuf::from(path)),
                None => return usage("--manifest-path takes a path"),
            },
            ("--inline-threshold", rest) => match rest.next().and_then(|n| n.parse().ok()) {
                Some(n) => threshold = Some(n),
                None => return usage("--inline-threshold takes a number"),
            },
            ("-h" | "--help", _) => {
                println!("{HELP}");
                return ExitCode::SUCCESS;
            }
            (other, _) => return usage(&format!("unknown argument '{other}'")),
        }
    }
    let manifest = manifest.unwrap_or_else(|| cmd::repo_root().join("Cargo.toml"));
    if targets.is_empty() {
        match host() {
            Some(host) => targets.push(host),
            None => return usage("rustc names no host; pass --target"),
        }
    }

    let mut good = true;
    for target in &targets {
        match check(target, &manifest, threshold, list) {
            Ok(passed) => good &= passed,
            Err(message) => {
                eprintln!("kernels: {target}: {message}");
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

fn usage(message: &str) -> ExitCode {
    eprintln!("kernels: {message}\n\n{HELP}");
    ExitCode::from(2)
}

fn host() -> Option<String> {
    let version = cmd::capture("rustc", &["-vV"])?;
    let line = version.lines().find_map(|l| l.strip_prefix("host: "))?;
    Some(line.to_owned())
}

/// Checks one target. Tells whether every kernel is as it should be.
fn check(
    target: &str,
    manifest: &Path,
    threshold: Option<u32>,
    list: bool,
) -> Result<bool, String> {
    let wasm = is_wasm(target);
    let always = features_of_target(target)?;
    let outputs = build(target, manifest, threshold)?;
    let (declared, bodies) = read(&outputs, target.contains("apple"))?;

    let mut kernels = BTreeMap::new();
    let mut problems = BTreeSet::new();
    let mut used = BTreeSet::new();
    for (key, body) in &bodies {
        let Some(own) = declared.get(key) else {
            continue;
        };
        let above = |features: &BTreeSet<String>| -> BTreeSet<String> {
            features.difference(&always).cloned().collect()
        };
        let needed = above(&own.features);
        let name = short(&key.1);
        let level = if wasm {
            Level::in_wasm(&name)
        } else {
            Level::of(&needed)
        };
        let Some(level) = level else {
            continue;
        };
        let count = body
            .instructions
            .iter()
            .filter(|(mnemonic, operands)| level.has(mnemonic, operands))
            .count();
        kernels.insert(
            (name.clone(), key.clone()),
            (level, body.instructions.len(), count),
        );
        let mut allow = |callee: &str| {
            let entry = ALLOWED
                .iter()
                .position(|a| a.kernel == plain(&name) && a.callee == callee);
            used.extend(entry);
            entry.is_some()
        };
        // A closure has the instruction sets of the kernel around it, whether it
        // uses them or not.
        if count == 0 && !name.contains("{closure#") && !allow("") {
            let (n, level) = (body.instructions.len(), level.name());
            problems.insert(format!("{name}: none of its {n} instructions is {level}"));
        }
        if wasm {
            continue;
        }
        for callee in &body.callees {
            // Functions private to a unit may share a name with others.
            let there = (key.0, callee.clone());
            let other = declared.get(&there).or_else(|| {
                let mut same = declared.iter().filter(|(key, _)| key.1 == *callee);
                same.next().map(|(_, other)| other)
            });
            let has_all = other.is_some_and(|other| {
                let others = above(&other.features);
                needed.is_subset(&others) || Level::of(&others) == Some(level)
            });
            let rare = other.is_some_and(|other| other.rare);
            let data = other.is_some_and(|other| other.data);
            let callee = short(callee);
            if !has_all
                && !rare
                && !data
                && !LIBRARY.contains(&callee.as_str())
                && !callee.starts_with("__rust")
                && !allow(&plain(&callee))
            {
                let level = level.name();
                problems.insert(format!("{name}: calls {callee}, which is not {level}"));
            }
        }
    }
    // Every CPU of some AArch64 targets, such as Apple's, has all the sets that
    // the kernels use. There, the NEON ones show that the IR was read.
    let has_all = always.contains("dotprod")
        && declared
            .iter()
            .any(|(key, own)| bodies.contains_key(key) && own.features.contains("neon"));
    if kernels.is_empty() && !has_all {
        return Err("found no kernel, so the check itself is broken".into());
    }

    if list {
        for exception in used.iter().map(|&i| &ALLOWED[i]) {
            let Allowed {
                kernel,
                callee,
                why,
            } = exception;
            println!("allowed: {kernel} -> {callee:?}: {why}");
        }
        for ((name, _), (level, all, own)) in &kernels {
            println!("{:14} {own:5} of {all:5}  {name}", level.name());
        }
    }
    for problem in &problems {
        println!("{target}: {problem}");
    }
    let verdict = if problems.is_empty() { "ok" } else { "FAILED" };
    println!(
        "{target}: {} kernels above the baseline, {} problems, {} of {} exceptions used: {verdict}",
        kernels.len(),
        problems.len(),
        used.len(),
        ALLOWED.len(),
    );
    Ok(problems.is_empty())
}

fn is_wasm(target: &str) -> bool {
    target.starts_with("wasm32")
}

/// The features every CPU of a target has.
fn features_of_target(target: &str) -> Result<BTreeSet<String>, String> {
    let cfg = cmd::capture("rustc", &["--print", "cfg", "--target", target])
        .ok_or("rustc does not know this target")?;
    let names = cfg.lines().filter_map(|line| {
        let name = line.strip_prefix("target_feature=\"")?;
        name.strip_suffix('"').map(llvm_name)
    });
    Ok(names.collect())
}

/// LLVM's name for a feature that Rust calls something else.
fn llvm_name(name: &str) -> String {
    match name {
        "bmi1" => "bmi",
        "pclmulqdq" => "pclmul",
        "fp16" => "fullfp16",
        other => other,
    }
    .to_owned()
}

/// Builds the library and gives the assembly and IR of each of its units.
fn build(
    target: &str,
    manifest: &Path,
    threshold: Option<u32>,
) -> Result<Vec<(PathBuf, PathBuf)>, String> {
    // Of its own, so that nothing old is in it and no other build waits for it.
    let dir = cmd::repo_root().join("target/kernels");
    let out = dir.join(target);
    if out.exists() {
        fs::remove_dir_all(&out).map_err(|e| format!("empty {}: {e}", out.display()))?;
    }
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let built = Command::new(cargo)
        .args(["rustc", "--locked", "--release", "--lib", "-p", "webp-turbo"])
        .args(["--target", target])
        .arg("--manifest-path")
        .arg(manifest)
        .arg("--target-dir")
        .arg(&dir)
        // Asked for these outputs, the compiler would make a single unit. This is
        // the number of a release build, and what it inlines depends on them.
        .args(["--", "--emit=asm,llvm-ir", "-Ccodegen-units=16"])
        .args(is_wasm(target).then_some("-Ctarget-feature=+simd128"))
        .args(threshold.map(|n| {
            // The second one is for `#[inline]` functions.
            format!("-Cllvm-args=-inline-threshold={n} -inlinehint-threshold={n}")
        }))
        // They may name a CPU, which changes what the baseline is.
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .status()
        .is_ok_and(|status| status.success());
    if !built {
        return Err("the library does not build".into());
    }
    let deps = out.join("release/deps");
    let entries = fs::read_dir(&deps).map_err(|e| format!("read {}: {e}", deps.display()))?;
    let mut outputs = Vec::new();
    for entry in entries.flatten() {
        let assembly = entry.path();
        let ours = entry
            .file_name()
            .to_string_lossy()
            .starts_with("webp_turbo-");
        if ours && assembly.extension().is_some_and(|e| e == "s") {
            outputs.push((assembly.clone(), assembly.with_extension("ll")));
        }
    }
    outputs.sort();
    Ok(outputs)
}

/// A function: the number of its unit and its symbol.
type Key = (usize, String);
type Functions = (BTreeMap<Key, Declared>, BTreeMap<Key, Body>);

fn read(outputs: &[(PathBuf, PathBuf)], apple: bool) -> Result<Functions, String> {
    let text =
        |path: &Path| fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()));
    let (mut declared, mut bodies) = (BTreeMap::new(), BTreeMap::new());
    for (unit, (assembly, ir)) in outputs.iter().enumerate() {
        for (symbol, function) in read_ir(&text(ir)?) {
            declared.insert((unit, symbol), function);
        }
        for (symbol, body) in read_assembly(&text(assembly)?, apple) {
            bodies.insert((unit, symbol), body);
        }
    }
    // A declaration does not repeat the features of a definition elsewhere.
    let defined: HashMap<String, Declared> = declared
        .iter()
        .filter(|(key, _)| bodies.contains_key(*key))
        .map(|(key, function)| (key.1.clone(), function.clone()))
        .collect();
    for (key, function) in &mut declared {
        if !bodies.contains_key(key)
            && let Some(definition) = defined.get(&key.1)
        {
            function.features.clone_from(&definition.features);
            function.rare |= definition.rare;
        }
    }
    Ok((declared, bodies))
}

fn read_ir(text: &str) -> Vec<(String, Declared)> {
    let mut groups = HashMap::new();
    for line in text.lines() {
        if let Some((group, rest)) = line
            .strip_prefix("attributes #")
            .and_then(|rest| rest.split_once(" = "))
        {
            let list = rest.split_once("\"target-features\"=\"");
            let list = list.and_then(|(_, rest)| rest.split_once('"'));
            let features = list.map_or("", |(list, _)| list).split(',');
            let features = features.filter_map(|name| name.strip_prefix('+'));
            let mut words = rest.split_whitespace();
            groups.insert(
                group.to_owned(),
                Declared {
                    features: features.map(str::to_owned).collect(),
                    rare: words.any(|word| word == "cold" || word == "noreturn"),
                    data: false,
                },
            );
        }
    }
    let mut functions = Vec::new();
    for line in text.lines() {
        // @name = external constant ..., @"name" = internal global ...
        if let Some(rest) = line.strip_prefix('@') {
            let symbol = match rest.strip_prefix('"') {
                Some(quoted) => quoted.split('"').next(),
                None => rest.split(' ').next(),
            };
            if let Some(symbol) = symbol
                && rest.contains(" = ")
            {
                let data = Declared {
                    data: true,
                    ..Declared::default()
                };
                functions.push((symbol.to_owned(), data));
            }
            continue;
        }
        if !line.starts_with("define ") && !line.starts_with("declare ") {
            continue;
        }
        let Some((_, rest)) = line.split_once('@') else {
            continue;
        };
        let symbol = match rest.strip_prefix('"') {
            Some(quoted) => quoted.split('"').next(),
            None => rest.split('(').next(),
        };
        let group = rest.rsplit(" #").next().unwrap_or("");
        let group: String = group.chars().take_while(char::is_ascii_digit).collect();
        if let Some(symbol) = symbol {
            let function = groups.get(&group).cloned().unwrap_or_default();
            functions.push((symbol.to_owned(), function));
        }
    }
    functions
}

fn read_assembly(text: &str, apple: bool) -> Vec<(String, Body)> {
    // Apple's symbols have an underscore more than those in the IR.
    let bare = |symbol: &str| -> String {
        let symbol = symbol.trim_matches('"');
        let symbol = if apple {
            symbol.strip_prefix('_').unwrap_or(symbol)
        } else {
            symbol
        };
        symbol.to_owned()
    };
    let is_local = |label: &str| {
        let label = label.trim_matches('"');
        label.starts_with(".L")
            || label.starts_with('L')
            || label.starts_with("l_")
            || label.starts_with("ltmp")
            || label.starts_with(|c: char| c.is_ascii_digit())
    };
    let mut functions: Vec<(String, Body)> = Vec::new();
    for line in text.lines() {
        if !line.starts_with(char::is_whitespace) {
            if let Some((label, _)) = line.split_once(':')
                && !is_local(label)
                && !label.starts_with([';', '#', '/', '.'])
            {
                functions.push((bare(label), Body::default()));
            }
            continue;
        }
        let line = line.trim();
        let Some((_, body)) = functions.last_mut() else {
            continue;
        };
        if line.is_empty() || line.starts_with(['.', '#', ';', '/']) {
            continue;
        }
        let (mnemonic, operands) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let operands = operands.trim();
        if let Some(callee) = callee(mnemonic, operands)
            && !is_local(callee)
        {
            body.callees.insert(bare(callee));
        }
        body.instructions
            .push((mnemonic.to_owned(), operands.to_owned()));
    }
    // A function that calls itself, and data, which has no instructions.
    functions.retain(|(_, body)| !body.instructions.is_empty());
    for (symbol, body) in &mut functions {
        body.callees.remove(symbol);
    }
    functions
}

/// The symbol an instruction jumps to, calls, or loads from the table of
/// addresses of other units and libraries.
fn callee<'a>(mnemonic: &str, operands: &'a str) -> Option<&'a str> {
    let symbol = |text: &'a str| -> Option<&'a str> {
        let end = text
            .find(|c: char| !(c.is_ascii_alphanumeric() || "_.$\"".contains(c)))
            .unwrap_or(text.len());
        let symbol = &text[..end];
        (!symbol.is_empty()).then_some(symbol)
    };
    // movq _name@GOTPCREL(%rip), %rax
    if let Some((before, _)) = operands.split_once("@GOTP") {
        let start = before.rfind([' ', '*', ',', '\t']).map_or(0, |at| at + 1);
        return symbol(&before[start..]);
    }
    // adrp x8, :got:name
    if let Some((_, after)) = operands.split_once(":got:") {
        return symbol(after);
    }
    let x86_jump = mnemonic.starts_with('j') || mnemonic.starts_with("call");
    let arm_jump = matches!(mnemonic, "b" | "bl" | "cbz" | "cbnz" | "tbz" | "tbnz")
        || mnemonic.starts_with("b.");
    if x86_jump && !operands.starts_with(['*', '%']) {
        symbol(operands)
    } else if arm_jump {
        symbol(operands.rsplit(',').next().unwrap_or("").trim())
    } else {
        None
    }
}

/// A symbol as a path, under `dsp` if it is there.
fn short(symbol: &str) -> String {
    let symbol = symbol.split(".llvm.").next().unwrap_or(symbol);
    let path = demangle::path(symbol).unwrap_or_else(|| symbol.to_owned());
    match path.strip_prefix("webp_turbo::dsp::") {
        Some(rest) => rest.to_owned(),
        None => path,
    }
}

/// A path without generic arguments and closures. A closure called through
/// `FnOnce` is the function it is in.
fn plain(path: &str) -> String {
    let path = path.strip_suffix(">::call_once").map_or(path, |of| {
        let of = of
            .split(" as core::ops::function::FnOnce")
            .next()
            .unwrap_or(of);
        let of = of.strip_prefix('<').unwrap_or(of);
        of.strip_prefix("webp_turbo::dsp::").unwrap_or(of)
    });
    let (mut out, mut depth) = (String::new(), 0);
    let mut rest = path;
    while let Some(c) = rest.chars().next() {
        if depth == 0
            && let Some(after) = rest.strip_prefix("::{closure#")
        {
            rest = after.split_once('}').map_or("", |(_, rest)| rest);
            continue;
        }
        if rest.starts_with("::<") {
            depth += 1;
            rest = &rest[3..];
            continue;
        }
        if depth > 0 {
            match c {
                '<' => depth += 1,
                '>' => depth -= 1,
                _ => {}
            }
        } else {
            out.push(c);
        }
        rest = &rest[c.len_utf8()..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbols_become_paths() {
        let filter = "_RNvNtNtNtCsgDHCe2b3NeC_10webp_turbo3dsp3dec4avx210h_filter16";
        assert_eq!(short(filter), "dec::avx2::h_filter16");
        let sub =
            "_RINvNtNtNtCsgDHCe2b3NeC_10webp_turbo3dsp12lossless_enc4avx213predictor_subKja_EB8_";
        assert_eq!(short(sub), "lossless_enc::avx2::predictor_sub::<10>");
        assert_eq!(plain(&short(sub)), "lossless_enc::avx2::predictor_sub");
        assert_eq!(short("memcpy"), "memcpy");
    }

    #[test]
    fn closures_are_what_they_are_in() {
        let once = "<webp_turbo::dsp::anim::sse2::KERNELS::{closure#0} as \
                    core::ops::function::FnOnce::<(&[u8], &mut [u8])>>::call_once";
        assert_eq!(plain(once), "anim::sse2::KERNELS");
        assert_eq!(plain("a::b::{closure#3}::c::<d::<4>, 5>"), "a::b::c");
    }

    #[test]
    fn calls_and_jumps_are_found() {
        let calls = |text: &str, apple| {
            let functions = read_assembly(text, apple);
            let all = functions
                .into_iter()
                .map(|(name, body)| (name, body.instructions.len(), Vec::from_iter(body.callees)));
            Vec::from_iter(all)
        };
        let expect = |callees: &[&str], instructions| {
            let callees = callees.iter().map(|&name| name.to_owned()).collect();
            vec![("kernel".to_owned(), instructions, callees)]
        };
        let elf = "\t.globl kernel\nkernel:\n\t.cfi_startproc\n\tjne\t.LBB0_1\n.LBB0_1:\n\
                   \tcallq\t*there@GOTPCREL(%rip)\n\tjmp\there\n.Lfunc_end0:\n";
        assert_eq!(calls(elf, false), expect(&["here", "there"], 3));
        let apple = "_kernel:\n\tcbz\tx0, LBB0_1\nLBB0_1:\n\tbl\t_there\n\tb\t_here\n";
        assert_eq!(calls(apple, true), expect(&["here", "there"], 3));
    }

    #[test]
    fn data_in_the_ir_is_not_a_function() {
        let ir = "@table = external constant [4 x i8]\n\
                  declare void @helper() #0\n\
                  attributes #0 = { cold }\n";
        let read = read_ir(ir);
        let found = |name: &str| read.iter().find(|(symbol, _)| symbol == name);
        assert!(found("table").is_some_and(|(_, declared)| declared.data));
        assert!(found("helper").is_some_and(|(_, declared)| !declared.data && declared.rare));
    }

    #[test]
    fn levels_know_their_instructions() {
        assert!(Level::Avx2.has("vpaddw", "%xmm0, %xmm1, %xmm2"));
        assert!(!Level::Avx2.has("paddw", "%xmm0, %xmm1"));
        assert!(Level::Avx512.has("vpaddw", "%ymm16, %ymm1, %ymm2"));
        assert!(!Level::Avx512.has("vpaddw", "%ymm1, %ymm1, %ymm2"));
        assert!(Level::Simd128.has("i16x8.add", ""));
        assert!(!Level::Simd128.has("i32.add", ""));
    }

    #[test]
    fn kernels_of_wasm_are_known_by_their_module() {
        for path in [
            "dec::sse41::he16",
            "enc::wasm::itransform",
            "picture::yuv::rows_sse2::convert::<3>",
        ] {
            assert_eq!(Level::in_wasm(path), Some(Level::Simd128));
        }
        assert_eq!(Level::in_wasm("dec::portable::he16"), None);
        assert_eq!(Level::in_wasm("enc::portable::sse"), None);
    }
}
