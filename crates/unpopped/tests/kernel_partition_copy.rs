// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A partition copy as a loop over views** (union row CuTe 27, `docs/design-tile-values-views.md`):
//! `TiledCopy::exact` divides an 8-element tile among 4 threads, and each thread moves its values through a view.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::kernel_view::ViewDecl;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::I32;
use unpopped_vocab::layout_algebra::{IntTuple, Layout, TiledCopy};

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

/// `(thread, value)` of a tile of `threads * values`, the values of a thread `step` apart.
fn tv(threads: i64, values: i64, thread_stride: i64, step: i64) -> Layout {
    Layout::new(
        IntTuple::ints([threads, values]),
        IntTuple::ints([thread_stride, step]),
    )
    .expect("a thread-value layout")
}

/// Fill `src` with 0..8, move each thread's partition to `dst` through views 0 and 1, and store `dst` out.
fn body() -> Vec<Stmt> {
    let at = |alloc, index| Place::Alloc { alloc, index };
    let view = |view, index| Place::View { view, index };
    let mut body = Vec::new();
    for i in 0..2 {
        let element = ScalarExpr::Add(Box::new(c(i * 4)), Box::new(tid()));
        body.push(Stmt::Store {
            place: at(0, element.clone()),
            value: element,
        });
    }
    body.push(Stmt::barrier(Scope::Block));
    for v in 0..2 {
        body.push(Stmt::Load {
            local: v as u32,
            place: view(0, c(v)),
        });
        body.push(Stmt::Store {
            place: view(1, c(v)),
            value: ScalarExpr::Local(v as u32),
        });
    }
    body.push(Stmt::barrier(Scope::Block));
    for i in 0..2 {
        let element = ScalarExpr::Add(Box::new(c(i * 4)), Box::new(tid()));
        body.push(Stmt::Load {
            local: 2 + i as u32,
            place: at(1, element.clone()),
        });
        body.push(Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![element],
            },
            value: ScalarExpr::Local(2 + i as u32),
        });
    }
    body
}

/// Run the copy. `as_source` reads the destination through the source's layout (the mutant).
fn copied(as_source: bool) -> Vec<i32> {
    // the source holds a thread's two values 4 apart, the destination holds them side by side
    let copy = TiledCopy::exact(8, tv(4, 2, 1, 4), tv(4, 2, 2, 1)).expect("an exact fit");
    let row = Layout::col_major(IntTuple::ints([8])).expect("a layout");
    let (src, first) = copy.partition_s(&row, 0).expect("thread 0");
    assert_eq!(first, 0);
    let (dst, _) = copy.partition_d(&row, 0).expect("thread 0");

    let body = body();
    let shared = |name| AllocDecl::new(name, MemorySpace::Shared, I32, Extent::Static(8));
    let mut k = KernelFn::new(
        "partition_copy",
        I32,
        vec![Param::buffer("out", I32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(I32); 4],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
    .with_allocs(vec![shared("src"), shared("dst")]);
    // thread `t` starts at `t` in the source and at `2t` in the destination
    let double = ScalarExpr::Mul(Box::new(tid()), Box::new(c(2)));
    let to = if as_source {
        ViewDecl::new("d", 1, src.clone(), tid())
    } else {
        ViewDecl::new("d", 1, dst, double)
    };
    k.views = vec![ViewDecl::new("s", 0, src, tid()), to];

    let out = TypedBuffer::new(I32, vec![8], vec![1], vec![0; 32]);
    let mut args = [KernelArg::Buffer(out)];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().expect("four bytes")))
        .collect()
}

#[test]
fn each_thread_moves_its_partition() {
    let want = [0, 4, 1, 5, 2, 6, 3, 7];
    assert_eq!(copied(false), want);
    assert_ne!(
        copied(true),
        want,
        "mutant: the source's layout on both sides"
    );
}

#[test]
fn a_tile_the_threads_do_not_divide_is_refused() {
    // 4 threads of 2 values do not cover 10 elements; two threads holding one element cover nothing twice
    let fits = tv(4, 2, 2, 1);
    assert!(TiledCopy::exact(10, fits.clone(), fits.clone()).is_err());
    assert!(TiledCopy::exact(8, tv(4, 2, 1, 1), fits.clone()).is_err());
    assert!(TiledCopy::exact(8, fits.clone(), fits).is_ok());
}
