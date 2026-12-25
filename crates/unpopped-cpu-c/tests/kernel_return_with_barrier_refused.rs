// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The serial C refuses a `Return` in a kernel that has a barrier or a collective** (ROADMAP U41, this emitter's
//! decision): ending one thread would have to skip the barrier sites after it, which the split thread loops cannot
//! spell. The checker admits these kernels, so each refusal is asserted on a kernel that passes `check_kernel`, and the
//! control is the same kernel without the `Return`, which lowers.

use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, ReduceOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

const I32: ElementKind = ElementKind::I32;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn store() -> Stmt {
    Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![tid()],
        },
        value: ScalarExpr::Local(0),
    }
}

/// `if (false) return;` when `with_return`, then `site`, then a store.
fn kernel(site: Stmt, with_return: bool) -> KernelFn {
    let never = ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(ScalarExpr::ConstInt(0, I32)),
        Box::new(ScalarExpr::ConstInt(1, I32)),
    );
    let mut body = vec![Stmt::Let {
        local: 0,
        init: ScalarExpr::ConstInt(1, I32),
    }];
    if with_return {
        body.push(Stmt::If {
            cond: never,
            then: Block(vec![Stmt::Return]),
            els: Block(vec![]),
        });
    }
    body.push(site);
    body.push(store());
    KernelFn::new(
        "early",
        I32,
        vec![Param::buffer("out", I32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(I32), LocalDecl::scalar(I32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([8, 1, 1], [1, 1, 1]).with_subgroup(4, 4))
}

fn assert_refused_only_with_a_return(site: Stmt) {
    let with = kernel(site.clone(), true);
    let without = kernel(site, false);
    assert_eq!(check_kernel(&with), Ok(()), "the checker admits it");
    let err = CpuC.lower_kernel(&with).expect_err("cpu-c refuses it");
    assert!(
        format!("{err:?}").contains("a Return in a kernel that has a Barrier"),
        "the refusal names it: {err:?}"
    );
    let control = CpuC.lower_kernel(&without);
    assert!(control.is_ok(), "the control lowers: {control:?}");
}

#[test]
fn a_return_before_a_block_barrier_is_refused() {
    assert_refused_only_with_a_return(Stmt::barrier(Scope::Block));
}

#[test]
fn a_return_before_a_subgroup_collective_is_refused() {
    assert_refused_only_with_a_return(Stmt::Collective {
        kind: CollectiveKind::Reduce(ReduceOp::Sum),
        value: ScalarExpr::Local(0),
        result: 1,
        scope: Scope::Subgroup,
    });
}

/// One kernel, three answers (ROADMAP U41): threads below 3 `Return`, then every thread meets a block barrier and stores.
fn divergent_return_then_barrier(returning: bool) -> KernelFn {
    let mut body = Vec::new();
    if returning {
        body.push(Stmt::If {
            cond: ScalarExpr::Binary(
                BinaryOp::CmpLt,
                Box::new(tid()),
                Box::new(ScalarExpr::ConstInt(3, ElementKind::U32)),
            ),
            then: Block(vec![Stmt::Return]),
            els: Block(vec![]),
        });
    }
    body.push(Stmt::barrier(Scope::Block));
    body.push(Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![tid()],
        },
        value: ScalarExpr::ConstInt(1, I32),
    });
    KernelFn::new(
        "divergent_return",
        I32,
        vec![Param::buffer("out", I32, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
}

fn out_args() -> Vec<KernelArg> {
    vec![KernelArg::Buffer(TypedBuffer::new(
        I32,
        vec![4],
        vec![1],
        vec![0; 16],
    ))]
}

#[test]
fn the_checker_admits_the_oracle_traps_and_the_serial_c_refuses_one_divergent_return() {
    let with = divergent_return_then_barrier(true);
    let without = divergent_return_then_barrier(false);
    // the checker admits both
    assert_eq!(check_kernel(&with), Ok(()));
    assert_eq!(check_kernel(&without), Ok(()));
    // the oracle: the control runs; the returned threads strand their peers at the barrier
    run_launch(&without, &mut out_args()).expect("control: every thread arrives");
    assert_eq!(
        run_launch(&with, &mut out_args()),
        Err(KernelTrap::BarrierMismatch)
    );
    // the serial C: the control lowers; the return is refused by name
    assert!(CpuC.lower_kernel(&without).is_ok());
    let err = CpuC.lower_kernel(&with).expect_err("refused");
    assert!(
        format!("{err:?}").contains("a Return in a kernel that has a Barrier"),
        "{err:?}"
    );
}
