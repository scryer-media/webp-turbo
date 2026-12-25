//! Deterministic inputs for the picture tests.

/// A small generator with a fixed sequence for each seed (SplitMix64).
pub(crate) struct Random(u64);

impl Random {
    pub(crate) fn new(seed: u64) -> Self {
        Random(seed)
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in `0..bound`.
    pub(crate) fn below(&mut self, bound: u32) -> u32 {
        (self.next() % u64::from(bound)) as u32
    }

    /// Bytes that often sit at the ends of the range, where kernels clip.
    pub(crate) fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len)
            .map(|_| match self.below(8) {
                0 => 0,
                1 => 255,
                _ => self.next() as u8,
            })
            .collect()
    }

    /// Pixels whose alpha is often fully transparent or fully opaque.
    pub(crate) fn argb(&mut self, len: usize) -> Vec<u32> {
        self.bytes(4 * len)
            .chunks_exact(4)
            .map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]]))
            .collect()
    }
}

/// Row widths with every remainder of every block size the vector kernels use,
/// up to 64, both with and without a full block before it. The last two are
/// for steps of three blocks.
pub(crate) const WIDTHS: &[usize] = &{
    let mut widths = [0; 132];
    let mut i = 0;
    while i < 130 {
        widths[i] = i + 1;
        i += 1;
    }
    widths[130] = 193;
    widths[131] = 255;
    widths
};
