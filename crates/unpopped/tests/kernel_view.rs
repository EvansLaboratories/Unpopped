// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Tile values as non-owning views** (`docs/design-tile-values-views.md`): `local_tile` and a partition of the layout
//! algebra name a sub-tile of a `Shared` allocation, and `Place::View` is an element of it.

use unpopped::effects::{Storage, effects};
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::kernel_view::ViewDecl;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::I32;
use unpopped_vocab::layout_algebra::{IntTuple, Layout};

const SIDE: i64 = 4;

fn c(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn id(e: ExecId) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(ScalarExpr::Exec(e)),
        CastSpec {
            to: I32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

/// The 2 by 2 tile `(row, col)` of a row-major 4 by 4 matrix: its layout and static offset.
fn tile(row: i64, col: i64) -> (Layout, i64) {
    let matrix =
        Layout::new(IntTuple::ints([SIDE, SIDE]), IntTuple::ints([SIDE, 1])).expect("a layout");
    let pair = || Layout::col_major(IntTuple::ints([2])).expect("a tiler");
    matrix
        .local_tile(&[pair(), pair()], &[row, col])
        .expect("tiles that divide")
}

/// Thread `t` of four reads element `t` of the view and writes it to `out[t]`; `out[t]` is then tile `(1, col)`.
fn kernel(col: i64) -> KernelFn {
    let (layout, offset) = tile(1, col);
    let t = || id(ExecId::ThreadIdx(0));
    let at = |index| Place::Alloc { alloc: 0, index };
    let mut body = Vec::new();
    // the matrix holds 0..16, four elements a thread
    for row in 0..SIDE {
        let i = ScalarExpr::Add(Box::new(c(row * SIDE)), Box::new(t()));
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
            index: t(),
        },
    });
    body.push(Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![t()],
        },
        value: ScalarExpr::Local(0),
    });
    let mut k = KernelFn::new(
        "view",
        I32,
        vec![Param::buffer("out", I32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(I32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "matrix",
        MemorySpace::Shared,
        I32,
        Extent::Static(16),
    )]);
    k.views = vec![ViewDecl::new("tile", 0, layout, c(offset))];
    k
}

fn run(k: &KernelFn) -> Vec<i32> {
    let out = TypedBuffer::new(I32, vec![4], vec![1], vec![0; 16]);
    let mut args = [KernelArg::Buffer(out)];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().expect("four bytes")))
        .collect()
}

#[test]
fn a_local_tile_is_read_through_its_view() {
    // the tile's own order is the matrix's modes within it: columns fastest for a row-major parent
    for col in 0..2 {
        let (layout, offset) = tile(1, col);
        let want: Vec<i32> = (0..4)
            .map(|i| i32::try_from(offset + layout.call(i).expect("in the tile")).expect("small"))
            .collect();
        assert_eq!(run(&kernel(col)), want, "column {col}");
    }
}

#[test]
fn the_effects_of_a_view_are_those_of_its_allocation() {
    assert!(effects(&kernel(0)).reads.contains(&Storage::Alloc(0)));
}

#[test]
fn a_missing_view_is_refused() {
    let mut k = kernel(0);
    k.views.clear();
    assert!(check_kernel(&k).is_err());
}

#[test]
fn a_view_survives_the_document() {
    let k = kernel(1);
    let text = serde_json::to_string(&k).expect("serializes");
    let back: KernelFn = serde_json::from_str(&text).expect("parses");
    assert_eq!(back.views, k.views);
}

/// Each of four threads fills its own `Private` array of eight with `100 t + i`, then reads element `t` of the view of
/// its odd elements.
fn private_view_kernel() -> KernelFn {
    let odd = Layout::new(IntTuple::ints([4]), IntTuple::ints([2])).expect("a layout");
    let t = || id(ExecId::ThreadIdx(0));
    let mut body: Vec<Stmt> = (0..8)
        .map(|i| Stmt::Store {
            place: Place::Alloc {
                alloc: 0,
                index: c(i),
            },
            value: ScalarExpr::Add(
                Box::new(ScalarExpr::Mul(Box::new(t()), Box::new(c(100)))),
                Box::new(c(i)),
            ),
        })
        .collect();
    body.push(Stmt::Load {
        local: 0,
        place: Place::View {
            view: 0,
            index: t(),
        },
    });
    body.push(Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![t()],
        },
        value: ScalarExpr::Local(0),
    });
    let mut k = KernelFn::new(
        "private_view",
        I32,
        vec![Param::buffer("out", I32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(I32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "tile",
        MemorySpace::Private,
        I32,
        Extent::Static(8),
    )]);
    k.views = vec![ViewDecl::new("odd", 0, odd, c(1))];
    k
}

#[test]
fn a_view_over_a_private_allocation_reads_the_threads_own_elements() {
    assert_eq!(run(&private_view_kernel()), vec![1, 103, 205, 307]);
}
