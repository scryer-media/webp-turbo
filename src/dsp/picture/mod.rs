//! Picture kernels shared by encoding and decoding: RGB to YUV conversion,
//! rescaling, alpha premultiplication and extraction, the alpha plane's
//! prediction filters, and the inner loops of the sharp RGB to YUV
//! conversion. Ported from libwebp's `src/dsp/yuv*.c` (the RGB to YUV half),
//! `rescaler*.c`, `alpha_processing*.c`, `filters*.c` and
//! `sharpyuv/sharpyuv_dsp.c` with its vector versions.
//!
//! Each group is a table of functions chosen once for the running CPU. The
//! functions take slices and check every length they rely on, so all of them
//! are safe to call. Row widths are the length of the slice the kernel writes,
//! or of the one named in its documentation.

/// `[a, b].map(|x| body)`, written out: `each!(x in [a, b] => body)`.
///
/// A closure takes on the target features of the kernel it is in, and `map` is
/// compiled without them, so the compiler cannot inline the one into the other.
/// What is left is a call for each element, with the vectors passed through
/// memory.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! each {
    ($x:pat in [$($value:expr),+ $(,)?] => $body:expr) => {
        [$({
            let $x = $value;
            $body
        }),+]
    };
}

pub(crate) mod alpha;
pub(crate) mod filters;
pub(crate) mod rescaler;
pub(crate) mod sharpyuv;
pub(crate) mod yuv;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod x86;

#[cfg(test)]
#[cfg_attr(target_family = "wasm", allow(dead_code, unused_imports))]
pub(crate) mod test_util;

/// Values for which zero bytes are a valid zero.
///
/// # Safety
///
/// Every bit pattern of all zeros must be a valid value of the type, and the
/// type must not have a size of zero.
pub(crate) unsafe trait Zeroable: Copy {}
// SAFETY: these are plain integers.
unsafe impl Zeroable for u8 {}
// SAFETY: as above.
unsafe impl Zeroable for i16 {}
// SAFETY: as above.
unsafe impl Zeroable for u16 {}
// SAFETY: as above.
unsafe impl Zeroable for u32 {}

/// A buffer of `len` zeros, or `None` if the memory is refused. A large one
/// comes zeroed from the system, so its pages are first touched when used.
pub(crate) fn zeroed<T: Zeroable>(len: usize) -> Option<Vec<T>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let layout = std::alloc::Layout::array::<T>(len).ok()?;
    // SAFETY: the layout has a size above zero, as neither `len` nor the size
    // of a `Zeroable` type is zero.
    let buffer = unsafe { std::alloc::alloc_zeroed(layout) };
    if buffer.is_null() {
        return None;
    }
    // SAFETY: the global allocator gave this memory for the layout of an array
    // of `len` values, which is the one `Vec` frees it with, and zero bytes
    // are valid values of the type.
    Some(unsafe { Vec::from_raw_parts(buffer.cast(), len, len) })
}

/// Where the bytes of an `0xAARRGGBB` value are in memory: the offset of the
/// alpha byte in the output of [`argb_as_bytes`].
pub(crate) const ARGB_ALPHA_OFFSET: usize = if cfg!(target_endian = "little") { 3 } else { 0 };

/// The bytes of ARGB pixels, in memory order.
pub(crate) fn argb_as_bytes(argb: &[u32]) -> &[u8] {
    // SAFETY: the pointer and length cover exactly the memory of `argb`, `u8`
    // has no alignment to break and no invalid values, and the result borrows
    // `argb`, so the memory stays valid and unchanged for its lifetime.
    unsafe { std::slice::from_raw_parts(argb.as_ptr().cast(), size_of_val(argb)) }
}

/// The bytes of ARGB pixels, in memory order, to change in place.
pub(crate) fn argb_as_bytes_mut(argb: &mut [u32]) -> &mut [u8] {
    // SAFETY: as in `argb_as_bytes`; the result borrows `argb` mutably, so
    // nothing else reaches the memory, and any bytes make a valid `u32`.
    unsafe { std::slice::from_raw_parts_mut(argb.as_mut_ptr().cast(), size_of_val(argb)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_portable_buffers_and_views_hold_what_they_should() {
        fn check<T: Zeroable + Default + PartialEq + std::fmt::Debug>() {
            assert_eq!(zeroed::<T>(0), Some(Vec::new()));
            // The vector grows and is freed like any other.
            let mut buffer = zeroed::<T>(5).unwrap();
            assert_eq!(buffer, [T::default(); 5]);
            buffer.extend_from_within(..);
            assert_eq!(buffer, [T::default(); 10]);
            // More than an allocation can be.
            assert_eq!(zeroed::<T>(usize::MAX), None);
        }
        check::<u8>();
        check::<i16>();
        check::<u16>();
        check::<u32>();

        let mut argb = [0x1122_3344, 0x5566_7788];
        assert_eq!(
            argb_as_bytes(&argb),
            argb.map(u32::to_ne_bytes).as_flattened()
        );
        assert_eq!(argb_as_bytes(&argb)[4 + ARGB_ALPHA_OFFSET], 0x55);
        argb_as_bytes_mut(&mut argb)[ARGB_ALPHA_OFFSET] = 0xFF;
        assert_eq!(argb, [0xFF22_3344, 0x5566_7788]);
        assert!(argb_as_bytes_mut(&mut []).is_empty());
    }
}
