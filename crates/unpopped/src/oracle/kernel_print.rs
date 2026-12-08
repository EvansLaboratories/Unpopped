// SPDX-License-Identifier: MIT OR Apache-2.0
//! The captured output channel of `Stmt::Print` (ROADMAP U48(d)). The oracle records **values**, not formatted text, so a
//! test of another implementation compares numbers and does not depend on any formatter. A thread-local sink serves every
//! `run_*` entry point without changing its signature: the oracle runs a launch on the calling thread.

use std::cell::RefCell;

/// One part of an executed `Stmt::Print`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Printed {
    /// Literal text.
    Text(String),
    /// An integer value (a `bool` is `0` or `1`).
    Int(i128),
    /// A floating-point value, widened to `f64`.
    Float(f64),
}

thread_local! {
    static SINK: RefCell<Option<Vec<Vec<Printed>>>> = const { RefCell::new(None) };
}

/// Run `run` and return what it returned with every `Stmt::Print` the oracle executed in it, one record per execution,
/// in the order the oracle ran them. That order across threads is the oracle's own: a device specifies none. The records
/// made before a trap are kept. A print outside a capture is discarded (its operands are still evaluated, so it traps as
/// it would inside one). A nested capture takes its own records.
pub fn capture_prints<T>(run: impl FnOnce() -> T) -> (T, Vec<Vec<Printed>>) {
    /// Puts the outer capture back even if `run` panics.
    struct Restore(Option<Vec<Vec<Printed>>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SINK.set(self.0.take());
        }
    }
    let restore = Restore(SINK.replace(Some(Vec::new())));
    let out = run();
    let records = SINK.take().unwrap_or_default();
    drop(restore);
    (out, records)
}

pub(super) fn record(parts: Vec<Printed>) {
    SINK.with_borrow_mut(|sink| {
        if let Some(records) = sink {
            records.push(parts);
        }
    });
}
