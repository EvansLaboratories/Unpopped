// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A view read as another element type** (CuTe 22's `recast`): an `I32` `Shared` allocation read as `U8` and `I16`
//! elements, little end first, and an `I16` recast back to `I32`; and the recasts that are refused.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::kernel_view::ViewDecl;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, B1, I16, I32, U8};
use unpopped_vocab::layout_algebra::{IntTuple, Layout};

const WORDS: [i32; 2] = [0x0403_0201, 0x0807_0605];

fn c(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn cast(x: ScalarExpr, to: ElementKind) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(x),
        CastSpec {
            to,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

fn words() -> AllocDecl {
    AllocDecl::new("words", MemorySpace::Shared, I32, Extent::Static(2))
}

fn view() -> ViewDecl {
    let layout = Layout::col_major(IntTuple::ints([2])).expect("a layout");
    ViewDecl::new("words", 0, layout, c(0))
}

/// Thread 0 writes the two words.
fn fill() -> Stmt {
    let stores = (0..2)
        .map(|i| Stmt::Store {
            place: Place::Alloc {
                alloc: 0,
                index: c(i),
            },
            value: c(WORDS[i as usize].into()),
        })
        .collect();
    let first = ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(cast(ScalarExpr::Exec(ExecId::ThreadIdx(0)), I32)),
        Box::new(c(0)),
    );
    Stmt::If {
        cond: first,
        then: Block(stores),
        els: Block::default(),
    }
}

/// Thread `t` of `threads` reads element `t` of `view`, as `elem`, and writes it to `out[t]` as `I32`.
fn read(view: ViewDecl, elem: ElementKind, threads: u32) -> Vec<i32> {
    let t = || cast(ScalarExpr::Exec(ExecId::ThreadIdx(0)), I32);
    let mut body = vec![fill()];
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
        value: cast(ScalarExpr::Local(0), I32),
    });
    let mut k = KernelFn::new(
        "recast",
        I32,
        vec![Param::buffer("out", I32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(elem)],
        Block(body),
    )
    .with_launch(LaunchShape::new([threads, 1, 1], [1, 1, 1]))
    .with_allocs(vec![words()]);
    k.views = vec![view];
    check_kernel(&k).expect("legal");
    let n = threads as usize;
    let out = TypedBuffer::new(I32, vec![n as i64], vec![1], vec![0; 4 * n]);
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
fn a_narrower_recast_reads_the_bytes_little_end_first() {
    let bytes = view().recast("bytes", &words(), U8).expect("narrows");
    assert_eq!(read(bytes, U8, 8), vec![1, 2, 3, 4, 5, 6, 7, 8]);
    let halves = view().recast("halves", &words(), I16).expect("narrows");
    assert_eq!(read(halves, I16, 4), vec![0x0201, 0x0403, 0x0605, 0x0807]);
}

#[test]
fn a_recast_back_reads_the_words_again() {
    let halves = view().recast("halves", &words(), I16).expect("narrows");
    let again = halves.recast("again", &words(), I32).expect("widens");
    assert_eq!(read(again, I32, 2), WORDS.to_vec());
}

#[test]
fn a_recast_that_cannot_be_placed_is_refused() {
    let halves = view().recast("halves", &words(), I16).expect("narrows");
    let mut odd = halves.clone();
    odd.origin = c(1);
    assert!(odd.recast("odd", &words(), I32).is_err());
    let mut late = halves;
    late.origin = ScalarExpr::Local(0);
    assert!(late.recast("late", &words(), I32).is_err());
    assert!(view().recast("bits", &words(), B1).is_err());
}
