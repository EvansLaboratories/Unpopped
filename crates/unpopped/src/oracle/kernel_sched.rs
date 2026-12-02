// SPDX-License-Identifier: MIT OR Apache-2.0
//! The seeded choice of which resident block runs next (ROADMAP U76).

/// A SplitMix64 generator: the whole interleaving follows from the seed.
pub(super) struct Seeded(u64);

impl Seeded {
    pub(super) const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// One of the blocks that has not stopped (`None` in `stops`), or `None` when all have.
    pub(super) fn pick<T>(&mut self, stops: &[Option<T>]) -> Option<usize> {
        let ready = stops.iter().filter(|s| s.is_none()).count();
        if ready == 0 {
            return None;
        }
        let nth = (self.next() % ready as u64) as usize;
        stops
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_none())
            .nth(nth)
            .map(|(i, _)| i)
    }
}
