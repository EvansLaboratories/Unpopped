// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::ReleaseAsyncGlobal`: an asynchronous store (one, two or four values) or add to a global buffer element with
//! release ordering at device or system scope. Only an NVIDIA emitter lowers it. These tests pin what the checker admits and
//! refuses, that effects see the access also under a branch and a loop, and that the interpreter and `run_launch` refuse it
//! by name. Each refusal has an admitted control.

use unpopped::effects::{Storage, effects};
use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, ReleaseAsyncKind, Stmt,
    Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap, run_kernel};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, I32, U32, U64};

fn cu(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at() -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![cu(0)],
    }
}

fn kernel(elem: ElementKind, role: BufferRole, body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "release_async",
        elem,
        vec![Param::buffer("b", elem, role, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn op(kind: ReleaseAsyncKind, n: usize, scope: Scope) -> Stmt {
    Stmt::ReleaseAsyncGlobal {
        kind,
        place: at(),
        value: vec![cu(1); n],
        scope,
    }
}

fn args() -> Vec<KernelArg> {
    vec![KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![1],
        vec![1],
        vec![0u8; 4],
    ))]
}

fn refused(r: Result<(), KernelError>) -> bool {
    matches!(r, Err(KernelError::TypeMismatch { .. }))
}

#[test]
fn a_store_of_one_two_or_four_32_bit_values_and_an_add_are_admitted_at_both_scopes() {
    for scope in [Scope::Device, Scope::System] {
        for n in [1, 2, 4] {
            let k = kernel(
                U32,
                BufferRole::Write,
                vec![op(ReleaseAsyncKind::Store, n, scope)],
            );
            assert_eq!(check_kernel(&k), Ok(()), "store {n} {scope:?}");
        }
        let add = kernel(
            U32,
            BufferRole::ReadWrite,
            vec![op(ReleaseAsyncKind::Add, 1, scope)],
        );
        assert_eq!(check_kernel(&add), Ok(()), "add {scope:?}");
    }
}

#[test]
fn widths_scopes_roles_and_element_types_are_held_to_what_each_form_takes() {
    // four 64-bit values are not a store (a 64-bit element takes one or two)
    let wide = KernelFn::new(
        "w",
        U64,
        vec![Param::buffer("b", U64, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![Stmt::ReleaseAsyncGlobal {
            kind: ReleaseAsyncKind::Store,
            place: at(),
            value: vec![ScalarExpr::ConstInt(1, U64); 4],
            scope: Scope::Device,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert!(refused(check_kernel(&wide)));
    // control: two 64-bit values are
    let two = KernelFn::new(
        "w2",
        U64,
        vec![Param::buffer("b", U64, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![Stmt::ReleaseAsyncGlobal {
            kind: ReleaseAsyncKind::Store,
            place: at(),
            value: vec![ScalarExpr::ConstInt(1, U64); 2],
            scope: Scope::Device,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&two), Ok(()));
    refused_forms();
}

fn refused_forms() {
    // a block scope, a read-only buffer, an add with two values, a store of three values
    assert!(refused(check_kernel(&kernel(
        U32,
        BufferRole::Write,
        vec![op(ReleaseAsyncKind::Store, 1, Scope::Block)]
    ))));
    assert!(refused(check_kernel(&kernel(
        U32,
        BufferRole::Read,
        vec![op(ReleaseAsyncKind::Store, 1, Scope::Device)]
    ))));
    assert!(refused(check_kernel(&kernel(
        U32,
        BufferRole::ReadWrite,
        vec![op(ReleaseAsyncKind::Add, 2, Scope::Device)]
    ))));
    assert!(refused(check_kernel(&kernel(
        U32,
        BufferRole::Write,
        vec![op(ReleaseAsyncKind::Store, 3, Scope::Device)]
    ))));
    // an add needs a ReadWrite buffer
    assert!(refused(check_kernel(&kernel(
        U32,
        BufferRole::Write,
        vec![op(ReleaseAsyncKind::Add, 1, Scope::Device)]
    ))));
    add_element_types();
}

fn add_element_types() {
    // an add on a signed 32-bit element is admitted; on a float it is not
    let signed = KernelFn::new(
        "s",
        I32,
        vec![Param::buffer("b", I32, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(vec![Stmt::ReleaseAsyncGlobal {
            kind: ReleaseAsyncKind::Add,
            place: at(),
            value: vec![ScalarExpr::ConstInt(1, I32)],
            scope: Scope::Device,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&signed), Ok(()));
    let float = KernelFn::new(
        "f",
        ElementKind::F32,
        vec![Param::buffer(
            "b",
            ElementKind::F32,
            BufferRole::ReadWrite,
            Some(1),
        )],
        vec![],
        Block(vec![Stmt::ReleaseAsyncGlobal {
            kind: ReleaseAsyncKind::Add,
            place: at(),
            value: vec![ScalarExpr::Const(1.0)],
            scope: Scope::Device,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert!(refused(check_kernel(&float)));
}

#[test]
fn effects_see_the_access_also_under_a_branch_and_a_loop() {
    let direct = op(ReleaseAsyncKind::Add, 1, Scope::Device);
    let nested = Stmt::If {
        cond: cu(1),
        then: Block(vec![Stmt::For {
            local: 0,
            start: cu(0),
            end: cu(1),
            step: cu(1),
            unroll: Unroll::None,
            body: Block(vec![direct.clone()]),
        }]),
        els: Block(vec![]),
    };
    for body in [vec![direct], vec![nested]] {
        let e = effects(&kernel(U32, BufferRole::ReadWrite, body));
        assert_eq!(
            e.writes.into_iter().collect::<Vec<_>>(),
            [Storage::Buffer(0)]
        );
    }
    assert!(
        effects(&kernel(U32, BufferRole::ReadWrite, vec![]))
            .writes
            .is_empty()
    );
}

#[test]
fn the_interpreter_refuses_it_by_name_alone_and_launched() {
    let k = kernel(
        U32,
        BufferRole::ReadWrite,
        vec![op(ReleaseAsyncKind::Add, 1, Scope::Device)],
    );
    let mut alone = k.clone();
    alone.launch = None;
    let named = |r: Result<(), KernelTrap>| matches!(r, Err(KernelTrap::Unsupported(m)) if m.contains("ReleaseAsyncGlobal"));
    assert!(named(run_kernel(&alone, &mut args())));
    assert!(named(run_launch(&k, &mut args())));
    // control: the plain atomic add on the same buffer runs
    let plain = kernel(
        U32,
        BufferRole::ReadWrite,
        vec![Stmt::atomic_rmw(
            unpopped::kernel::AtomicOp::Add,
            at(),
            cu(1),
        )],
    );
    assert_eq!(run_launch(&plain, &mut args()), Ok(()));
}
