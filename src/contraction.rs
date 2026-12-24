//! Multiply-adds as the C compiler that builds libwebp computes them.
//!
//! C lets a compiler contract `a * b + c` within an expression: to round once,
//! after the addition, where the source rounds twice. What libwebp computes
//! therefore depends on its build. The reference is an optimised build by GCC
//! or Clang, and both contract wherever the baseline CPU of the target has the
//! instruction, as on AArch64. Baseline x86 has none, and MSVC does not
//! contract unless asked to with `/fp:contract` or `/fp:fast`.
//!
//! Rust never contracts by itself, so an expression that a C compiler may
//! contract goes through these functions, with the operand type it has in C.

/// Whether the C compiler contracts on this target.
const CONTRACTS: bool = cfg!(all(target_arch = "aarch64", not(target_env = "msvc")));

/// `a * b + c` for C's `double`.
#[inline]
pub(crate) fn mul_add_f64(a: f64, b: f64, c: f64) -> f64 {
    if CONTRACTS {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `a * b + c` for C's `float`.
#[inline]
pub(crate) fn mul_add_f32(a: f32, b: f32, c: f32) -> f32 {
    if CONTRACTS {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}
