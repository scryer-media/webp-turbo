//! Counts runs of equal values from bits that tell which values are the same as
//! the one before them. The vector kernels find those bits.

use super::Streaks;

/// The runs of the sums of two populations, as
/// [`portable::combined_streaks`](super::portable::combined_streaks) counts
/// them.
///
/// `compare` tells which of 64 sums are the same as the one before them, and
/// which are not zero, the first one in the lowest bit. It keeps what it needs
/// of a block for the next one in its last argument, which starts as `last`.
/// This is always inlined, so that it uses the instructions of the kernel.
#[inline(always)]
pub(super) fn streaks_of_sums<Last>(
    x: &[u32],
    y: &[u32],
    mut last: Last,
    compare: impl Fn(&[u32; 64], &[u32; 64], &mut Last) -> (u64, u64),
) -> Streaks {
    let len = x.len().min(y.len());
    let (x, y) = (&x[..len], &y[..len]);
    let mut runs = RunCounter::default();
    let (blocks_x, rest_x) = x.as_chunks::<64>();
    let (blocks_y, rest_y) = y.as_chunks::<64>();
    for (i, (x, y)) in blocks_x.iter().zip(blocks_y).enumerate() {
        let (same, nonzero) = compare(x, y, &mut last);
        // The first one has none before it.
        runs.add(if i == 0 { same & !1 } else { same }, nonzero);
    }
    if !rest_x.is_empty() {
        let (mut x, mut y) = ([0; 64], [0; 64]);
        x[..rest_x.len()].copy_from_slice(rest_x);
        y[..rest_y.len()].copy_from_slice(rest_y);
        let (same, nonzero) = compare(&x, &y, &mut last);
        let first = u64::from(blocks_x.is_empty());
        let same = same & !first & ((1 << rest_x.len()) - 1);
        runs.add(same, nonzero);
    }
    runs.add(0, 0);
    let nonzeros = (runs.nonzeros + runs.long_nonzeros) as usize;
    let zeros = len - nonzeros - runs.long_zeros as usize;
    Streaks {
        counts: runs.counts.map(|count| count as i32),
        streaks: [
            [zeros as i32, runs.long_zeros as i32],
            [runs.nonzeros as i32, runs.long_nonzeros as i32],
        ],
    }
}

/// Counts runs of the same value and the values in them, from bits that tell
/// which values are the same as the one before them. The runs of more than three
/// are the long ones.
#[derive(Default)]
struct RunCounter {
    /// The last block, which is counted with the next one.
    same: u64,
    nonzero: u64,
    /// Where four of the same value start, in the block before that, one place
    /// on.
    long: u64,
    /// The number of long runs of zeros, and of others.
    counts: [u32; 2],
    long_zeros: u32,
    nonzeros: u32,
    long_nonzeros: u32,
}

impl RunCounter {
    /// Always inlined for the same reason as [`streaks_of_sums`].
    #[inline(always)]
    fn add(&mut self, next_same: u64, next_nonzero: u64) {
        let same = self.same;
        let at = |n: u32| same >> n | next_same << (64 - n);
        let long = same & at(1) & at(2);
        let next_long = next_same & next_same >> 1 & next_same >> 2;
        // Each of those bits stands for the value before it, itself, and the two
        // after it.
        let in_long = (long >> 1 | next_long << 63)
            | long
            | (long << 1 | self.long >> 63)
            | (long << 2 | self.long >> 62);
        let first_of_long = !same & at(1) & at(2) & at(3);
        self.counts[0] += (first_of_long & !self.nonzero).count_ones();
        self.counts[1] += (first_of_long & self.nonzero).count_ones();
        self.long_zeros += (in_long & !self.nonzero).count_ones();
        self.long_nonzeros += (in_long & self.nonzero).count_ones();
        self.nonzeros += (self.nonzero & !in_long).count_ones();
        self.same = next_same;
        self.nonzero = next_nonzero;
        self.long = long;
    }
}
