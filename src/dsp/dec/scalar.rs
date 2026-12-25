//! Scalar code compiled for newer instructions.
//!
//! What the lossy decoder spends most of its time on, reading bits whose
//! probabilities it knows, is a chain of a multiplication, a count of leading
//! zeros and shifts by a variable. x86-64 has better forms of the last two than
//! its first processors had: BMI2 shifts that take the count from any register
//! and leave the flags alone, and `lzcnt`. The code is the same; it is compiled
//! twice.

use super::DecDsp;

/// Work to compile for several CPUs, with what it works on.
///
/// A trait of its own because a function or a closure is called through a
/// `call_once` that the compiler writes, that cannot be marked to be inlined, and
/// that is compiled for no CPU in particular when it is not.
pub(crate) trait ScalarWork {
    type Output;

    /// Does the work. An implementation is `#[inline(always)]`, and so is what it
    /// calls, or else is not compiled for the CPU.
    fn run(self) -> Self::Output;
}

impl DecDsp {
    /// Does `work` with the code compiled for the CPU.
    #[inline(always)]
    pub(crate) fn run_scalar<W: ScalarWork>(&self, work: W) -> W::Output {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if self.bmi2 {
                // SAFETY: `bmi2` is set only when the CPU has the three extensions.
                return unsafe { with_bmi2(work) };
            }
        }
        plain(work)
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
fn with_bmi2<W: ScalarWork>(work: W) -> W::Output {
    work.run()
}

#[inline(never)]
fn plain<W: ScalarWork>(work: W) -> W::Output {
    work.run()
}
