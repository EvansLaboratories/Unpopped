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
