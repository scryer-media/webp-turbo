//! Counts what incremental decoding does, for tests that bound it.

use std::cell::Cell;

/// What was done on this thread.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Work {
    /// Bytes that were read from tokens and headers which may not be complete, or
    /// moved within the decoder.
    pub(crate) bytes: usize,
    /// Pixels of lossless images, of those with alpha and of those in headers too.
    pub(crate) pixels: usize,
}

thread_local! {
    static WORK: Cell<Work> = const { Cell::new(Work { bytes: 0, pixels: 0 }) };
}

pub(crate) fn add_bytes(bytes: usize) {
    let work = WORK.get();
    WORK.set(Work {
        bytes: work.bytes + bytes,
        ..work
    });
}

pub(crate) fn add_pixels(pixels: usize) {
    let work = WORK.get();
    WORK.set(Work {
        pixels: work.pixels + pixels,
        ..work
    });
}

/// What `f` does.
#[cfg(not(target_family = "wasm"))]
fn count(f: impl FnOnce()) -> Work {
    WORK.take();
    f();
    WORK.take()
}

// The pictures come from the encoder's test helpers, which are not built for WebAssembly.
#[cfg(not(target_family = "wasm"))]
mod tests {
    use super::*;
    use crate::decode::{DecodeLimits, DecodeOptions, IncrementalDecoder, Progress};
    use crate::enc::test_util::{Alpha, rgba};
    use crate::pixel::PixelFormat;
    use crate::{Coding, EncodeOptions, Lossless, Lossy, encode_rgba8};

    #[test]
    fn small_pieces_take_no_more_than_a_few_times_the_work() {
        const SIZE: (u32, u32) = (120, 100);
        let lossy = Lossy::new(100.0);
        let codings: [(&str, Coding, Alpha); 5] = [
            ("lossy", lossy.into(), Alpha::Opaque),
            ("partitions", lossy.with_partitions(8).into(), Alpha::Opaque),
            ("alpha", lossy.into(), Alpha::Holes),
            ("lossless", Lossless::new().into(), Alpha::Opaque),
            ("lossless alpha", Lossless::new().into(), Alpha::Holes),
        ];
        for (name, coding, alpha) in codings {
            let pixels = rgba(SIZE, alpha);
            let file = encode_rgba8(&pixels, SIZE.0, SIZE.1, &EncodeOptions::new(coding)).unwrap();
            let decoder = || {
                let options = DecodeOptions::new(PixelFormat::Rgba8);
                IncrementalDecoder::new(DecodeLimits::default(), &options)
            };
            let push = |size: usize| {
                count(|| {
                    let mut decoder = decoder();
                    let mut progress = Progress::NeedsData;
                    for piece in file.chunks(size) {
                        progress = decoder.push(piece).unwrap();
                    }
                    assert_eq!(progress, Progress::Complete);
                })
            };
            let update = count(|| {
                let mut decoder = decoder();
                for len in 0..=file.len() {
                    decoder.update(&file[..len]).unwrap();
                }
                decoder.finish().unwrap();
            });
            let whole = push(file.len());
            for (how, work) in [
                ("push", push(1)),
                ("push 100", push(100)),
                ("update", update),
            ] {
                let what = format!("{name}, {} bytes, {how}: {work:?}, {whole:?}", file.len());
                // Each new try has an eighth more data than the one before, so that
                // all of them together have about nine times what the last one has.
                assert!(work.bytes <= 12 * file.len(), "{what}");
                // The headers of a lossless image are tried again, its pixels are not.
                assert!(work.pixels <= 2 * whole.pixels, "{what}");
            }
        }
    }
}
