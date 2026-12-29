//! Repository tasks, run as `cargo xtask <task>`. Plain Rust with no
//! dependencies, so every task runs wherever `cargo` does.

mod cmd;
mod hooks;
mod kernels;
mod linked;
mod release;

use std::{env, process::ExitCode};

const TASKS: &str = "\
cargo xtask release     check a release; see `cargo xtask release --help`
cargo xtask kernels     check that vector kernels got their instructions
cargo xtask linked      check that a program that only decodes has no encoder
cargo xtask pre-commit  what .githooks/pre-commit runs";

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("release") => release::release(args),
        Some("kernels") => kernels::kernels(args),
        Some("linked") => linked::linked(args),
        Some("pre-commit") => hooks::pre_commit(),
        Some("-h" | "--help") | None => {
            println!("{TASKS}");
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("xtask: unknown task '{other}'\n\n{TASKS}");
            ExitCode::from(2)
        }
    }
}
