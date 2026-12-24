//! Pixel kernels: the inner loops of decoding and encoding, each with a
//! portable implementation and, where it pays, ones written for a CPU's
//! vector instructions.
//!
//! This is the only part of the crate that may contain `unsafe`. Every kernel
//! has a portable version that is complete on its own; a vector version is
//! selected at run time from [`cpu::features`] and must produce exactly the
//! portable version's output.

#![allow(unsafe_code)]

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
