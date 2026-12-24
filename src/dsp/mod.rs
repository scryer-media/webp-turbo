//! Pixel kernels: the inner loops of decoding and encoding, each with a
//! portable implementation and, where it pays, ones written for a CPU's
//! vector instructions.
//!
//! This is the only part of the crate that may contain `unsafe`. Every kernel
//! has a portable version that is complete on its own; a vector version is
//! selected at run time from [`cpu::features`] and must produce exactly the
//! portable version's output. For WebAssembly the choice is made when the crate is
//! compiled.

#![allow(unsafe_code)]
// A function compiled for certain instructions may only be called where the CPU
// has them, which takes an `unsafe` block. The same function for WebAssembly has
// those of the whole crate, and needs none.
#![cfg_attr(target_arch = "wasm32", allow(unused_unsafe))]

pub(crate) mod alloc;
pub(crate) mod anim;
pub(crate) mod cpu;
pub(crate) mod dec;
pub(crate) mod enc;
pub(crate) mod lossless;
// `right_shift_round` has no caller.
#[allow(dead_code)]
pub(crate) mod lossless_enc;
// The rescaler, premultiplication and the shared loads and stores serve
// picture operations that the public API does not reach.
#[allow(dead_code)]
pub(crate) mod picture;

/// The instructions of the SSE2 and SSE4.1 kernels, which are also those for
/// WebAssembly.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod sse {
    #[cfg(target_arch = "x86")]
    pub(super) use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    pub(super) use std::arch::x86_64::*;

    #[cfg(target_arch = "wasm32")]
    pub(super) use super::sse_on_wasm::*;
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod sse_on_wasm;
