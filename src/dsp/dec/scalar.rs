//! Scalar code compiled for newer instructions.
//!
//! What the lossy decoder spends most of its time on, reading bits whose
//! probabilities it knows, is a chain of a multiplication, a count of leading
//! zeros and shifts by a variable. x86-64 has better forms of the last two than
//! its first processors had: BMI2 shifts that take the count from any register
//! and leave the flags alone, and `lzcnt`. The code is the same; it is compiled
//! twice.

use super::DecDsp;

impl DecDsp {
    /// Calls `work` with `args`, compiled for the CPU if `work` is a function that
    /// is `#[inline(always)]`.
    #[inline(always)]
    pub(crate) fn run_scalar<A, R>(&self, work: impl FnOnce(A) -> R, args: A) -> R {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if self.bmi2 {
                // SAFETY: `bmi2` is set only when the CPU has the three extensions.
                return unsafe { with_bmi2(work, args) };
            }
        }
        plain(work, args)
    }
}

/// Whether the CPU has what [`with_bmi2`] is compiled for.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) fn has_bmi2() -> bool {
    std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt")
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
fn with_bmi2<A, R>(work: impl FnOnce(A) -> R, args: A) -> R {
    work(args)
}

#[inline(never)]
fn plain<A, R>(work: impl FnOnce(A) -> R, args: A) -> R {
    work(args)
}
