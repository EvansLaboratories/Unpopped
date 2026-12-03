// SPDX-License-Identifier: MIT OR Apache-2.0
//! The seeded choice of which resident block runs next (ROADMAP U76), and the watch that notices when no choice can help.

/// The yields each unfinished block makes between two looks at the launch's state.
const WINDOW: u32 = 1024;

/// Finds a launch that has stopped changing: once every unfinished block has yielded `WINDOW` times, the state is compared
/// with the one seen a window ago. Equal states mean no progress. A state that changed, even a loop counter, is never
/// called stuck, so such a wait still ends at the step limit.
#[derive(Default)]
pub(super) struct Watch {
    yields: Vec<u32>,
    seen: Option<String>,
}

impl Watch {
    /// Block `i` yielded; whether the launch is stuck. `running[j]` says block `j` has not stopped, and `state` renders
    /// everything a thread can read, called once per window.
    pub(super) fn stuck(
        &mut self,
        i: usize,
        running: &[bool],
        state: impl FnOnce() -> String,
    ) -> bool {
        self.yields.resize(running.len(), 0);
        self.yields[i] = self.yields[i].saturating_add(1);
        if running
            .iter()
            .zip(&self.yields)
            .any(|(&r, &n)| r && n < WINDOW)
        {
            return false;
        }
        self.yields.fill(0);
        let now = state();
        let same = self.seen.as_ref() == Some(&now);
        self.seen = Some(now);
        same
    }
}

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
