// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Shape operations on a view** (Triton 2, Mojo 38 and 39): a slice, a reshape and a view of a view, each read back
//! from a 4 by 6 row-major matrix holding its own flat index.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::kernel_view::ViewDecl;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::I32;
use unpopped_vocab::layout_algebra::{IntTuple, Layout, SliceCrd};

const ROWS: i64 = 4;
const COLS: i64 = 6;

fn c(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
        CastSpec {
            to: I32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

/// The whole matrix, coordinates `(col, row)`.
fn matrix() -> ViewDecl {
    let layout = Layout::new(IntTuple::ints([COLS, ROWS]), IntTuple::ints([1, COLS])).expect("ok");
    ViewDecl::new("matrix", 0, layout, c(0))
}

/// Fill the matrix, then thread `t` reads element `index(view)` of `view` into `out[t]`.
fn kernel(view: ViewDecl, index: impl Fn(&ViewDecl) -> ScalarExpr) -> KernelFn {
    let threads = u32::try_from(view.layout.size()).expect("small");
    let at = |index| Place::Alloc { alloc: 0, index };
    let mut body = Vec::new();
    for base in (0..ROWS * COLS).step_by(threads as usize) {
        let i = ScalarExpr::Add(Box::new(c(base)), Box::new(tid()));
        body.push(Stmt::Store {
            place: at(i.clone()),
            value: i,
        });
    }
    body.push(Stmt::barrier(Scope::Block));
    body.push(Stmt::Load {
        local: 0,
        place: Place::View {
            view: 0,
            index: index(&view),
        },
    });
    body.push(Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![tid()],
        },
        value: ScalarExpr::Local(0),
    });
    let mut k = KernelFn::new(
        "shape",
        I32,
        vec![Param::buffer("out", I32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(I32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([threads, 1, 1], [1, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "matrix",
        MemorySpace::Shared,
        I32,
        Extent::Static((ROWS * COLS) as u32),
    )]);
    k.views = vec![view];
    k
}

/// Read `view`'s elements `0..threads`, one a thread, into `out`.
fn run(view: ViewDecl, index: impl Fn(&ViewDecl) -> ScalarExpr) -> Vec<i32> {
    let k = kernel(view, index);
    let threads = k.launch.expect("launch").block[0];
    check_kernel(&k).expect("legal");
    let out = TypedBuffer::new(
        I32,
        vec![i64::from(threads)],
        vec![1],
        vec![0; 4 * threads as usize],
    );
    let mut args = [KernelArg::Buffer(out)];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[0] else {
        unreachable!("a buffer")
    };
    out.raw_bytes()
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[test]
fn a_slice_fixes_a_row_or_a_column() {
    let row = matrix()
        .slice(
            "row",
            &SliceCrd::Tuple(vec![SliceCrd::All, SliceCrd::At(2)]),
        )
        .expect("in range");
    assert_eq!(run(row, |_| tid()), vec![12, 13, 14, 15, 16, 17]);
    let col = matrix()
        .slice(
            "col",
            &SliceCrd::Tuple(vec![SliceCrd::At(5), SliceCrd::All]),
        )
        .expect("in range");
    assert_eq!(run(col, |_| tid()), vec![5, 11, 17, 23]);
}

#[test]
fn a_reshaped_view_is_addressed_by_its_new_coordinates() {
    // coordinates (a, b) over shape (8, 3): element a + 8 b of the matrix
    let shaped = matrix()
        .reshape("shaped", IntTuple::ints([8, 3]))
        .expect("contiguous");
    let out = run(shaped, |v| {
        let third = ScalarExpr::Div(Box::new(tid()), Box::new(c(3)));
        let rest = ScalarExpr::Sub(
            Box::new(tid()),
            Box::new(ScalarExpr::Mul(Box::new(third.clone()), Box::new(c(3)))),
        );
        v.index_of(&[third, rest]).expect("two coordinates")
    });
    let want: Vec<i32> = (0..24).map(|t| t / 3 + 8 * (t % 3)).collect();
    assert_eq!(out, want);
}

#[test]
fn a_view_of_a_view_composes_and_may_not_reach_past_it() {
    let row = matrix()
        .slice(
            "row",
            &SliceCrd::Tuple(vec![SliceCrd::All, SliceCrd::At(1)]),
        )
        .expect("in range");
    let evens = Layout::new(IntTuple::ints([3]), IntTuple::ints([2])).expect("ok");
    assert_eq!(
        run(row.view("evens", &evens).expect("inside"), |_| tid()),
        vec![6, 8, 10]
    );
    let beyond = Layout::new(IntTuple::ints([4]), IntTuple::ints([2])).expect("ok");
    assert!(row.view("beyond", &beyond).is_err());
    assert!(matrix().index_of(&[tid()]).is_none());
}
