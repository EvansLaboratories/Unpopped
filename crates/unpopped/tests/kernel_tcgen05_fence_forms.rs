// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::Tcgen05Fence` among other statements** (companion of `kernel_tcgen05_fence.rs`): an ordering statement that changes no
//! state, so a kernel with fences in a branch that only some threads take, in a loop, or between 2-byte stores computes exactly what
//! the kernel without them computes. The control for each is the same kernel with the fences taken out.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const F16: ElementKind = ElementKind::F16;
const I32: ElementKind = ElementKind::I32;

fn warp() -> LaunchShape {
    LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32)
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

fn i(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn half(v: f64) -> ScalarExpr {
    ScalarExpr::Const(v)
}

fn out(index: ScalarExpr) -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![index],
    }
}

fn fence(after: bool, on: bool) -> Vec<Stmt> {
    if on {
        vec![Stmt::Tcgen05Fence { after }]
    } else {
        vec![]
    }
}

/// Each of 32 threads stores a half at `out[tid]`; the stores sit among the fences `on` says, one inside a branch only the
/// first 16 threads take and one inside a two-trip loop.
fn kernel(on: bool) -> KernelFn {
    let mut branch = fence(false, on);
    branch.push(Stmt::Store {
        place: out(tid()),
        value: half(1.5),
    });
    let mut body = fence(true, on);
    body.push(Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(tid()), Box::new(i(16))),
        then: Block(branch),
        els: Block(vec![Stmt::Store {
            place: out(tid()),
            value: half(-0.25),
        }]),
    });
    let mut lp = fence(true, on);
    lp.push(Stmt::Store {
        place: out(tid()),
        value: half(0.5),
    });
    body.push(Stmt::For {
        local: 0,
        start: i(0),
        end: i(2),
        step: i(1),
        body: Block(lp),
        unroll: unpopped::kernel::Unroll::None,
    });
    KernelFn::new(
        "fences",
        F16,
        vec![Param::buffer("out", F16, BufferRole::ReadWrite, Some(1))],
        vec![unpopped::kernel::LocalDecl::scalar(I32)],
        Block(body),
    )
    .with_launch(warp())
}

fn run(on: bool) -> Vec<u8> {
    let k = kernel(on);
    check_kernel(&k).expect("checks");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::new(
        F16,
        vec![32],
        vec![1],
        vec![0xEE; 64],
    ))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    b.bytes.clone()
}

#[test]
fn fences_in_a_divergent_branch_and_a_loop_change_no_half_store() {
    let with = run(true);
    assert_eq!(with, run(false), "the fences change nothing");
    // thread 0 ends at the loop's 0.5 (0x3800); the else threads hold the loop's 0.5 as well, so every element is 0.5
    assert_eq!(with, [0x00, 0x38].repeat(32));
}
