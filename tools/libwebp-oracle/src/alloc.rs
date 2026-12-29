//! An allocator that counts, for tests that bound the memory of a decoder.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
    static MOVING: Cell<bool> = const { Cell::new(false) };
}

/// The system's allocator, with a count of what each thread has allocated. To
/// be a test's `#[global_allocator]`. What libwebp allocates is not counted.
pub struct Counting;

fn count(change: isize) {
    // The thread can be ending, and its count gone.
    let _ = LIVE.try_with(|live| {
        live.set(live.get() + change);
        let _ = PEAK.try_with(|peak| peak.set(peak.get().max(live.get())));
    });
}

// SAFETY: every call goes to the system's allocator as it is. The counters are
// constant-initialised cells that need no memory of their own.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        // SAFETY: the caller's promises are those `System` asks for.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        // SAFETY: as in `alloc`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        // SAFETY: as in `alloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if MOVING.try_with(Cell::get).unwrap_or(false) {
            // As an allocator that cannot grow a block where it is: the old one
            // is there until the new one has its contents.
            // SAFETY: the caller promises that `new_size` is valid for the alignment,
            // that `ptr` is a block of `layout`, and both blocks have room for what
            // is copied.
            return unsafe {
                let new = self.alloc(Layout::from_size_align_unchecked(new_size, layout.align()));
                if !new.is_null() {
                    std::ptr::copy_nonoverlapping(ptr, new, layout.size().min(new_size));
                    self.dealloc(ptr, layout);
                }
                new
            };
        }
        count(new_size as isize - layout.size() as isize);
        // SAFETY: as in `alloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// Runs `f` and returns the most bytes this thread had allocated during it over
/// what it had before. Always 0 unless [`Counting`] is the allocator.
pub fn peak<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = LIVE.get();
    PEAK.set(before);
    let result = f();
    (result, (PEAK.get() - before) as usize)
}

/// As [`peak`], with every block that grows on this thread moved to a new place,
/// so that the old and the new one are both counted while it is copied.
pub fn peak_moving<T>(f: impl FnOnce() -> T) -> (T, usize) {
    MOVING.set(true);
    let result = peak(f);
    MOVING.set(false);
    result
}
