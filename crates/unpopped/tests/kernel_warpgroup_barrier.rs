// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A written `Barrier` of `Warpgroup` scope is refused** (union row ThunderKittens 12). The oracle knows the scope (a `Wgmma`
//! waits on it), but `check_kernel` admits no `Barrier` of it. Beside the refusal, the control: the same 256-thread kernel
//! with a `Block` barrier runs, and without any barrier it does not. When the checker admits the scope, the first test
//! fails and the row's kernel can be written.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::I32;

const THREADS: i64 = 256;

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
fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}
fn sub(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Sub(Box::new(a), Box::new(b))
}
fn shared(index: ScalarExpr) -> Place {
    Place::Alloc { alloc: 0, index }
}

/// Publish `tid + 1`, optionally wait, read the mirror slot `255 - tid`, store it to `out[tid]`.
fn kernel(barrier: Option<Scope>) -> KernelFn {
    let mut body = vec![Stmt::Store {
        place: shared(tid()),
        value: add(tid(), c(1)),
    }];
    if let Some(scope) = barrier {
        body.push(Stmt::barrier(scope));
    }
    body.push(Stmt::Load {
        local: 0,
        place: shared(sub(c(THREADS - 1), tid())),
    });
    body.push(Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![tid()],
        },
        value: ScalarExpr::Local(0),
    });
    KernelFn::new(
        "warpgroup_barrier",
        I32,
        vec![Param::buffer("out", I32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(I32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([THREADS as u32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
    .with_allocs(vec![AllocDecl::new(
        "slots",
        MemorySpace::Shared,
        I32,
        Extent::Static(THREADS as u32),
    )])
}

fn run(k: &KernelFn) -> Result<Vec<i32>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::new(
        I32,
        vec![THREADS],
        vec![1],
        vec![0; 4 * THREADS as usize],
    ))];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    Ok(b.bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect())
}

#[test]
fn a_warpgroup_barrier_is_refused_by_name() {
    let k = kernel(Some(Scope::Warpgroup));
    assert_eq!(check_kernel(&k), Err(KernelError::BadBarrierScope));
}

#[test]
fn the_control_a_block_barrier_orders_the_threads_and_no_barrier_does_not() {
    let want: Vec<i32> = (1..=256).rev().collect();
    assert_eq!(run(&kernel(Some(Scope::Block))), Ok(want));
    assert!(run(&kernel(None)).is_err());
}
