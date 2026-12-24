//! Zeros from the allocator, or nothing if there is no memory.

use std::alloc::{Layout, alloc_zeroed};

/// A type whose value with no bit set is its zero.
///
/// # Safety
///
/// All bits zero has to be a value of the type.
pub(crate) unsafe trait Zeroable: Copy {}

// SAFETY: every pattern of bits is an integer.
unsafe impl Zeroable for u8 {}
// SAFETY: as above.
unsafe impl Zeroable for u16 {}
// SAFETY: as above.
unsafe impl Zeroable for u32 {}

/// `len` zeros. `None` if they cannot be allocated.
///
/// As with `vec![0; len]`, large ones are pages that the system has not
/// provided yet and does not have to clear twice. The standard library has that
/// only in a form that aborts.
pub(crate) fn zeroed<T: Zeroable>(len: usize) -> Option<Vec<T>> {
    let layout = Layout::array::<T>(len).ok()?;
    if layout.size() == 0 {
        return Some(Vec::new());
    }
    // SAFETY: the size of the layout is not 0.
    let start = unsafe { alloc_zeroed(layout) }.cast::<T>();
    if start.is_null() {
        return None;
    }
    // SAFETY: the global allocator, which `Vec` uses, gave this for the layout of
    // an array of `len` values, which is that of a `Vec` with this capacity. All
    // its bytes are zero, and that makes a value of any `Zeroable` type.
    Some(unsafe { Vec::from_raw_parts(start, len, len) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_zeros_are_zero() {
        for len in [0, 1, 7, 4096, 100_000] {
            let mut zeros = zeroed::<u32>(len).unwrap();
            assert_eq!(zeros.capacity(), len);
            assert!(zeros == vec![0; len]);
            // It is a vector like any other.
            zeros.push(1);
            zeros.shrink_to_fit();
        }
        assert_eq!(zeroed::<u8>(3).unwrap(), [0; 3]);
        assert_eq!(zeroed::<u16>(3).unwrap(), [0; 3]);
    }

    #[test]
    fn portable_too_many_zeros_are_refused() {
        assert!(zeroed::<u32>(usize::MAX).is_none());
        assert!(zeroed::<u32>(isize::MAX as usize / 4 + 1).is_none());
        if !cfg!(any(miri, target_pointer_width = "32")) {
            assert!(zeroed::<u8>(isize::MAX as usize).is_none());
        }
    }
}
