// SPDX-License-Identifier: MIT OR Apache-2.0
//! `TiledMma` and `TiledCopy` (union rows CuTe 26 and 30, CUTLASS 87), checked element by element against hand-written
//! formulas, never against another layout call.

use unpopped_vocab::layout_algebra::{Layout, LayoutError, TiledCopy, TiledMma};

fn lay(s: &str) -> Layout {
    s.parse().expect("a layout")
}

/// The elements thread `t` holds, in value order.
fn held(p: (Layout, i64)) -> Vec<i64> {
    (0..p.0.size())
        .map(|v| p.1 + p.0.call(v).expect("a value"))
        .collect()
}

/// One thread, one value per operand: the FMA atom.
fn fma() -> TiledMma {
    let one = || lay("(1,1):(0,0)");
    TiledMma::new([1, 1, 1], one(), one(), one()).expect("an atom")
}

#[test]
fn a_grid_of_fma_atoms_partitions_every_operand() {
    // A 2 x 2 x 1 grid of atoms, repeated to a 2 x 2 x 4 tile per thread by hand below: thread = m + 2 n.
    let tiled = fma().repeat([2, 2, 1]).expect("a grid");
    assert_eq!((tiled.tile(), tiled.threads()), ([2, 2, 1], 4));
    let (a, b, c) = (
        lay("(2,1):(5,7)"),
        lay("(2,1):(11,13)"),
        lay("(2,2):(1,100)"),
    );
    for t in 0..4i64 {
        let (tm, tn) = (t % 2, t / 2);
        assert_eq!(held(tiled.partition_a(&a, t).unwrap()), vec![5 * tm]);
        assert_eq!(held(tiled.partition_b(&b, t).unwrap()), vec![11 * tn]);
        assert_eq!(held(tiled.partition_c(&c, t).unwrap()), vec![tm + 100 * tn]);
    }
}

#[test]
fn a_repeated_multi_value_atom_keeps_its_values_and_shifts_them() {
    // A two-thread atom over a 4 x 2 x 2 tile: thread `t` holds rows `2 t .. 2 t + 2` of A over both k, all of B, and
    // rows `2 t .. 2 t + 2` of C.
    let atom = TiledMma::new(
        [4, 2, 2],
        lay("(2,(2,2)):(2,(1,4))"),
        lay("(2,(2,2)):(0,(1,2))"),
        lay("(2,(2,2)):(2,(1,4))"),
    )
    .expect("an atom");
    let tiled = atom.repeat([2, 1, 3]).expect("a grid");
    assert_eq!((tiled.tile(), tiled.threads()), ([8, 2, 6], 12));
    let a = Layout::col_major(unpopped_vocab::layout_algebra::IntTuple::ints([8, 6])).unwrap();
    let b = lay("(2,6):(100,1)");
    let c = lay("(8,2):(1,1000)");
    for t in 0..12i64 {
        let (at, pm, pk) = (t % 2, (t / 2) % 2, t / 4);
        let want =
            |f: &dyn Fn(i64, i64) -> i64| (0..4i64).map(|v| f(v % 2, v / 2)).collect::<Vec<_>>();
        let row = 2 * at + 4 * pm;
        assert_eq!(
            held(tiled.partition_a(&a, t).unwrap()),
            want(&|i, k| (row + i) + 8 * (k + 2 * pk))
        );
        assert_eq!(
            held(tiled.partition_b(&b, t).unwrap()),
            want(&|j, k| 100 * j + (k + 2 * pk))
        );
        assert_eq!(
            held(tiled.partition_c(&c, t).unwrap()),
            want(&|i, j| (row + i) + 1000 * j)
        );
    }
}

#[test]
fn a_tiled_copy_partitions_source_and_destination() {
    // Four threads each move a 2 x 2 share of a 4 x 4 tile; the destination takes the values transposed.
    let copy = TiledCopy::new(
        16,
        lay("((2,2),(2,2)):((1,4),(2,8))"),
        lay("((2,2),(2,2)):((1,4),(8,2))"),
    )
    .expect("a copy");
    assert_eq!((copy.len(), copy.threads()), (16, 4));
    let src = lay("(4,4):(1,4)");
    let dst = lay("(4,4):(4,1)");
    for t in 0..4i64 {
        let base = t % 2 + 4 * (t / 2);
        assert_eq!(
            held(copy.partition_s(&src, t).unwrap()),
            [0, 2, 8, 10].map(|o| base + o).to_vec()
        );
        let lin = |x: i64| 4 * (x % 4) + x / 4;
        assert_eq!(
            held(copy.partition_d(&dst, t).unwrap()),
            [0, 8, 2, 10].map(|o| lin(base + o)).to_vec()
        );
    }
}

#[test]
fn malformed_objects_and_bindings_are_refused_by_name() {
    let one = || lay("(1,1):(0,0)");
    assert_eq!(
        TiledMma::new([1, 1, 1], lay("1:0"), one(), one()),
        Err(LayoutError::ProfileMismatch)
    );
    assert_eq!(
        TiledMma::new([1, 1, 1], lay("(2,1):(0,0)"), one(), one()),
        Err(LayoutError::ProfileMismatch)
    );
    assert_eq!(
        TiledMma::new([1, 1, 1], lay("(1,2):(0,1)"), one(), one()),
        Err(LayoutError::ExceedsExtent)
    );
    assert_eq!(
        TiledMma::new([0, 1, 1], one(), one(), one()),
        Err(LayoutError::NonPositiveShape(0))
    );
    assert_eq!(
        fma().partition_a(&lay("2:1"), 0),
        Err(LayoutError::ProfileMismatch)
    );
    assert_eq!(
        fma().partition_a(&lay("1:1"), 1),
        Err(LayoutError::OutOfRange)
    );
    assert_eq!(
        TiledCopy::new(4, lay("(2,2):(1,2)"), lay("(4,1):(1,0)")),
        Err(LayoutError::ProfileMismatch)
    );
}
