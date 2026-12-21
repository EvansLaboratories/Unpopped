// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Warp roles** (`ExecId::WarpRole`, `docs/design-warp-role.md`): a region only the named subgroups of one block run. The
//! checker admits roles inside the block's subgroups that do not overlap, nest or hold a block-wide barrier, and each refusal
//! has an accepted control beside it. Only an NVIDIA emitter lowers a role, so the interpreter refuses it by name.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{I32, U32};

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}
fn role(first: u8, warps: u8) -> ScalarExpr {
    ScalarExpr::Exec(ExecId::WarpRole { first, warps })
}
fn body() -> Vec<Stmt> {
    vec![Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![u(0)],
        },
        value: u(1),
    }]
}
fn when(cond: ScalarExpr, then: Vec<Stmt>, els: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond,
        then: Block(then),
        els: Block(els),
    }
}
fn kernel(stmts: Vec<Stmt>, shape: LaunchShape) -> KernelFn {
    KernelFn::new(
        "roles",
        I32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(stmts),
    )
    .with_launch(shape)
}
/// Four subgroups of 32 lanes.
fn four_warps() -> LaunchShape {
    LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32)
}
fn check(stmts: Vec<Stmt>) -> Result<(), KernelError> {
    check_kernel(&kernel(stmts, four_warps()))
}
fn refused(r: Result<(), KernelError>) -> bool {
    matches!(r, Err(KernelError::WarpRoleUnsupported { .. }))
}

#[test]
fn two_disjoint_roles_check_and_the_interpreter_refuses_them_by_name() {
    let stmts = vec![
        when(role(0, 1), body(), vec![]),
        when(role(1, 3), body(), vec![]),
    ];
    assert_eq!(check(stmts.clone()), Ok(()));
    let k = kernel(stmts, four_warps());
    let mut args = vec![KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![1],
        vec![1],
        vec![0; 4],
    ))];
    let got = run_launch(&k, &mut args);
    assert!(
        matches!(&got, Err(KernelTrap::Unsupported(w)) if w.contains("warp role")),
        "{got:?}"
    );
}

#[test]
fn the_checker_refuses_what_a_role_cannot_be() {
    // controls: the same shapes, well formed
    assert_eq!(check(vec![when(role(3, 1), body(), vec![])]), Ok(()));
    // past the block's four subgroups, and an empty role
    assert!(refused(check(vec![when(role(3, 2), body(), vec![])])));
    assert!(refused(check(vec![when(role(0, 0), body(), vec![])])));
    // overlap
    assert!(refused(check(vec![
        when(role(0, 2), body(), vec![]),
        when(role(1, 2), body(), vec![]),
    ])));
    // nesting
    assert!(refused(check(vec![when(
        role(0, 4),
        vec![when(role(1, 1), body(), vec![])],
        vec![]
    )])));
    // an else
    assert!(refused(check(vec![when(role(0, 1), body(), body())])));
    // the leaf inside a larger condition
    let and = ScalarExpr::Binary(BinaryOp::LogicalAnd, Box::new(role(0, 1)), Box::new(u(1)));
    assert!(refused(check(vec![when(and, body(), vec![])])));
}

#[test]
fn a_block_wide_barrier_is_refused_inside_a_role_and_a_named_one_is_not() {
    let full = Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::Full,
    };
    assert_eq!(check(vec![full.clone()]), Ok(()), "control: outside a role");
    assert!(refused(check(vec![when(role(0, 1), vec![full], vec![])])));
    let named = Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::Named { id: 1, count: 64 },
    };
    assert_eq!(check(vec![when(role(0, 2), vec![named], vec![])]), Ok(()));
}

#[test]
fn a_role_needs_a_single_subgroup_size() {
    let ranged = LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(16, 32);
    let k = kernel(vec![when(role(0, 1), body(), vec![])], ranged);
    assert!(refused(check_kernel(&k)));
}
