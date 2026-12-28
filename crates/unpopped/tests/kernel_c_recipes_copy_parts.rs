// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The rest of CuTe 40 as recipes**: `copy_if`, `clear` and `axpby`, written with statements the IR has. The copy atom is
//! in `kernel_c_recipes_copy_atom`, `autovec_copy` and `fill` in `kernel_c_recipes_tiled`, `TiledCopy` in
//! `kernel_partition_copy`. Each result is compared with a hand-written element formula and has a mutant that changes it.

#[path = "c_recipes/harness.rs"]
mod harness;
use harness::*;
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{KernelFn, Stmt};
use unpopped_vocab::ElementKind::U32;

const N: i64 = 64;

/// `shape` over two shared arrays of `N`: allocation 0 is the source `x`, allocation 1 the destination `y`.
fn two_arrays(mid: Vec<Stmt>) -> KernelFn {
    let shape = Shape {
        threads: 64,
        blocks: 1,
        total: N,
        locals: vec![U32; 4],
        allocs: vec![shared(64), shared(64)],
    };
    kernel(shape, vec![], mid)
}

/// Store local 2 of each thread's `y` element to the output.
fn read_back() -> Vec<Stmt> {
    let mut mid = load_all(3, 1, &|_| sh(1, tid()));
    mid.extend(store_all(tid(), 1, &|_| l(3)));
    mid
}

/// `y = 0`, then `copy_if(x, y, t % 3 == 0)`. `every` drops the predicate (the mutant).
fn copy_if_kernel(every: bool) -> KernelFn {
    let third = ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(rem(tid(), 3)), Box::new(u(0)));
    let mut mid = vec![Stmt::Store {
        place: sh(1, tid()),
        value: u(0),
    }];
    mid.extend(load_all(2, 1, &|_| sh(0, tid())));
    mid.push(if every {
        Stmt::Store {
            place: sh(1, tid()),
            value: l(2),
        }
    } else {
        Stmt::MaskedStore {
            place: sh(1, tid()),
            value: l(2),
            mask: third,
        }
    });
    mid.extend(read_back());
    two_arrays(mid)
}

#[test]
fn cute_40_copy_if_writes_only_where_the_predicate_holds() {
    let want: Vec<u32> = (0..N)
        .map(|t| if t % 3 == 0 { val(t) } else { 0 })
        .collect();
    assert_eq!(run64(&copy_if_kernel(false), 64), want);
    assert_ne!(
        run64(&copy_if_kernel(true), 64),
        want,
        "mutant: no predicate"
    );
}

/// `y = x`, then `clear(y)`. `keep` skips the clear (the mutant).
fn clear_kernel(keep: bool) -> KernelFn {
    let mut mid = load_all(2, 1, &|_| sh(0, tid()));
    mid.push(Stmt::Store {
        place: sh(1, tid()),
        value: l(2),
    });
    if !keep {
        mid.push(Stmt::Store {
            place: sh(1, tid()),
            value: u(0),
        });
    }
    mid.extend(read_back());
    two_arrays(mid)
}

#[test]
fn cute_40_clear_zeroes_a_filled_tensor() {
    assert_eq!(run64(&clear_kernel(false), 64), vec![0; 64]);
    assert_ne!(
        run64(&clear_kernel(true), 64),
        vec![0; 64],
        "mutant: not cleared"
    );
}

/// `y = t`, then `y = a x + b y`.
fn axpby_kernel(a: i64, b: i64) -> KernelFn {
    let mut mid = vec![Stmt::Store {
        place: sh(1, tid()),
        value: tid(),
    }];
    mid.extend(load_all(2, 1, &|_| sh(0, tid())));
    mid.extend(load_all(3, 1, &|_| sh(1, tid())));
    mid.extend(store_all(tid(), 1, &|_| {
        add(mul(u(a), l(2)), mul(u(b), l(3)))
    }));
    two_arrays(mid)
}

#[test]
fn cute_40_axpby_scales_both_operands() {
    let want: Vec<u32> = (0..N).map(|t| 3 * val(t) + 2 * t as u32).collect();
    assert_eq!(run64(&axpby_kernel(3, 2), 64), want);
    assert_ne!(
        run64(&axpby_kernel(2, 3), 64),
        want,
        "mutant: coefficients swapped"
    );
}
