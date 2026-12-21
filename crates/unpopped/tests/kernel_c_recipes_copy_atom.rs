// SPDX-License-Identifier: MIT OR Apache-2.0
//! **CuTe 40, the copy atom, as an authored recipe**: a copy atom is a pair of layouts the program writes down (which element
//! each thread starts at, and how its values step), applied as ordinary index arithmetic. Nothing derives the atom's layouts from
//! a target, and no pass splits a tile into sub-tiles: the author names them. Each atom's result is compared with a
//! hand-written element formula (never another layout call), and each has a mutant that changes the value.

#[path = "c_recipes/harness.rs"]
mod harness;
use harness::*;

/// An authored atom: `thr` places a thread, `vals` steps its values; thread `t`'s `j`-th element is at `thr(t) + vals(j)`.
struct Atom {
    thr: &'static str,
    vals: &'static str,
}

fn copy_with(atom: &Atom, threads: u32, per_thread: u32) -> unpopped::kernel::KernelFn {
    let (thr, vals) = (lay(atom.thr), lay(atom.vals));
    recipe(threads, 1, per_thread, &move |j| {
        add(lay_expr(&thr, tid()), lay_expr(&vals, u(i64::from(j))))
    })
}

#[test]
fn a_row_atom_gives_each_thread_a_contiguous_run() {
    // four threads, each a row of four: thread t starts at 4t, its values step by one
    let atom = Atom {
        thr: "(4):(4)",
        vals: "(4):(1)",
    };
    let want: Vec<u32> = (0..4)
        .flat_map(|t| (0..4).map(move |j| val(4 * t + j)))
        .collect();
    assert_eq!(run64(&copy_with(&atom, 4, 4), 16), want);
    // mutant: the thread and value layouts swapped makes each thread a column
    let swapped = Atom {
        thr: "(4):(1)",
        vals: "(4):(4)",
    };
    assert_ne!(
        run64(&copy_with(&swapped, 4, 4), 16),
        want,
        "mutant: thread and value layouts swapped"
    );
}

#[test]
fn a_strided_atom_interleaves_two_threads_over_a_run() {
    // two threads share a row of eight: thread t starts at t, its values step by two
    let atom = Atom {
        thr: "(2):(1)",
        vals: "(4):(2)",
    };
    let want: Vec<u32> = (0..2)
        .flat_map(|t| (0..4).map(move |j| val(t + 2 * j)))
        .collect();
    assert_eq!(run64(&copy_with(&atom, 2, 4), 8), want);
    let contiguous = Atom {
        thr: "(2):(1)",
        vals: "(4):(1)",
    };
    assert_ne!(
        run64(&copy_with(&contiguous, 2, 4), 8),
        want,
        "mutant: values step by one instead of two"
    );
}
