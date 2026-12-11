// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Changing a tensor map, and its fences** (`Stmt::TensorMapReplace`, `Stmt::TensorMapFence`,
//! `Stmt::TensorMapCopyFence`, ROADMAP U82): the checker's rules, each with the form that breaks it beside one that is
//! admitted, the effects, and the interpreter's refusal by name. Only an NVIDIA emitter lowers the statements, so
//! there is no result to compare.

use unpopped::effects::{Storage, effects};
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, Param, Place, Stmt, TensorMapField, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, U32, U64};

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn wide() -> ScalarExpr {
    ScalarExpr::ConstInt(0, U64)
}

fn at(alloc: u32) -> Place {
    Place::Alloc { alloc, index: u(0) }
}

fn global(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(0)],
    }
}

/// Buffers: a writable map (0, `U64`), a read-only one (1), a 32-bit buffer (2). Allocations: a shared map (0), a
/// private one (1), a `U32` shared array (2).
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let buffer = |name, elem, role| Param::buffer(name, elem, role, Some(1));
    let decl =
        |name, space, elem: ElementKind| AllocDecl::new(name, space, elem, Extent::Static(16));
    KernelFn::new(
        "tensor_map",
        F32,
        vec![
            buffer("map", U64, BufferRole::ReadWrite),
            buffer("fixed", U64, BufferRole::Read),
            buffer("narrow", U32, BufferRole::ReadWrite),
        ],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [32, 1, 1]))
    .with_allocs(vec![
        decl("shared", MemorySpace::Shared, U64),
        decl("private", MemorySpace::Private, U64),
        decl("words", MemorySpace::Shared, U32),
    ])
}

fn checked(s: Stmt) -> Result<(), KernelError> {
    check_kernel(&kernel(vec![s]))
}

fn change(map: Place, field: TensorMapField) -> Stmt {
    Stmt::TensorMapReplace { map, field }
}

fn fence(scope: Scope, acquire: Option<Place>) -> Stmt {
    Stmt::TensorMapFence { scope, acquire }
}

fn publish(dst: Place, src: Place) -> Stmt {
    Stmt::TensorMapCopyFence {
        dst,
        src,
        scope: Scope::Device,
    }
}

#[test]
fn each_field_is_admitted_with_a_value_of_its_width_and_range() {
    use TensorMapField as F;
    let right = [
        F::Rank(u(1)),
        F::BoxDim {
            ord: 4,
            value: u(8),
        },
        F::GlobalDim {
            ord: 0,
            value: u(8),
        },
        F::ElementStride {
            ord: 0,
            value: u(1),
        },
        F::GlobalStride {
            ord: 4,
            value: wide(),
        },
        F::GlobalAddress {
            buffer: 2,
            offset: u(0),
        },
        F::ElemType(15),
        F::InterleaveLayout(2),
        F::SwizzleMode(4),
        F::SwizzleAtomicity(3),
        F::FillMode(1),
    ];
    for field in right {
        assert_eq!(
            checked(change(global(0), field.clone())),
            Ok(()),
            "{field:?}"
        );
    }
}

#[test]
fn a_value_of_another_width_or_out_of_range_is_refused() {
    use TensorMapField as F;
    let wrong = [
        F::Rank(wide()),
        F::BoxDim {
            ord: 5,
            value: u(8),
        },
        F::GlobalDim {
            ord: 0,
            value: wide(),
        },
        F::ElementStride {
            ord: 0,
            value: ScalarExpr::Const(1.0),
        },
        F::GlobalStride {
            ord: 0,
            value: u(1),
        },
        F::GlobalAddress {
            buffer: 9,
            offset: u(0),
        },
        F::ElemType(16),
        F::InterleaveLayout(3),
        F::SwizzleMode(5),
        F::SwizzleAtomicity(4),
        F::FillMode(2),
    ];
    for field in wrong {
        assert!(
            checked(change(global(0), field.clone())).is_err(),
            "{field:?}"
        );
    }
}

#[test]
fn a_change_needs_a_writable_global_or_a_shared_map_of_64_bit_elements() {
    let f = || TensorMapField::FillMode(0);
    assert_eq!(checked(change(global(0), f())), Ok(()), "global");
    assert_eq!(checked(change(at(0), f())), Ok(()), "shared");
    for (what, map) in [
        ("read-only", global(1)),
        ("32-bit global", global(2)),
        ("private", at(1)),
        ("32-bit shared", at(2)),
    ] {
        assert!(checked(change(map, f())).is_err(), "{what} is admitted");
    }
}

#[test]
fn a_fence_takes_the_scopes_ptx_has_and_acquires_a_global_map() {
    assert_eq!(checked(fence(Scope::Block, None)), Ok(()));
    assert_eq!(checked(fence(Scope::Device, None)), Ok(()));
    assert_eq!(checked(fence(Scope::Device, Some(global(1)))), Ok(()));
    for scope in [Scope::Thread, Scope::Subgroup, Scope::Warpgroup] {
        assert!(checked(fence(scope, None)).is_err(), "{scope:?}");
    }
    // this launch has no cluster dimensions and one device
    for scope in [Scope::Cluster, Scope::System] {
        assert!(checked(fence(scope, None)).is_err(), "{scope:?}");
    }
    assert!(
        checked(fence(Scope::Device, Some(at(0)))).is_err(),
        "shared"
    );
}

#[test]
fn a_copy_and_fence_goes_from_shared_to_a_writable_global_map() {
    assert_eq!(checked(publish(global(0), at(0))), Ok(()), "the control");
    for (what, s) in [
        ("a read-only destination", publish(global(1), at(0))),
        ("a shared destination", publish(at(0), at(0))),
        ("a global source", publish(global(0), global(1))),
        ("a private source", publish(global(0), at(1))),
        ("a 32-bit source", publish(global(0), at(2))),
    ] {
        assert!(checked(s).is_err(), "{what} is admitted");
    }
}

#[test]
fn a_copy_and_fence_may_not_sit_under_thread_dependent_control_and_a_fence_may() {
    let under_thread = |s| Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
            Box::new(u(0)),
        ),
        then: Block(vec![s]),
        els: Block(vec![]),
    };
    assert_eq!(checked(under_thread(fence(Scope::Device, None))), Ok(()));
    assert_eq!(
        checked(under_thread(publish(global(0), at(0)))),
        Err(KernelError::BarrierDivergent)
    );
}

#[test]
fn the_effects_write_the_changed_map_and_a_fence_orders() {
    let e = effects(&kernel(vec![change(
        global(0),
        TensorMapField::FillMode(0),
    )]));
    assert!(e.writes.contains(&Storage::Buffer(0)));
    assert!(!e.ordering);
    assert!(effects(&kernel(vec![fence(Scope::Device, None)])).ordering);
    let e = effects(&kernel(vec![publish(global(0), at(0))]));
    assert!(e.reads.contains(&Storage::Alloc(0)));
    assert!(e.writes.contains(&Storage::Buffer(0)));
    assert!(e.ordering);
}

#[test]
fn the_interpreter_refuses_all_three_by_name() {
    for (s, name) in [
        (
            change(global(0), TensorMapField::FillMode(0)),
            "TensorMapReplace",
        ),
        (fence(Scope::Device, None), "TensorMapFence"),
        (publish(global(0), at(0)), "TensorMapCopyFence"),
    ] {
        let k = kernel(vec![s]);
        assert_eq!(check_kernel(&k), Ok(()));
        let mut args: Vec<KernelArg> = [U64, U64, U32]
            .into_iter()
            .map(|elem| {
                let bytes = vec![0; 16 * if elem == U64 { 8 } else { 4 }];
                KernelArg::Buffer(TypedBuffer::new(elem, vec![16], vec![1], bytes))
            })
            .collect();
        match run_launch(&k, &mut args) {
            Err(KernelTrap::Unsupported(why)) => assert!(why.starts_with(name), "{why}"),
            other => panic!("{name} ran: {other:?}"),
        }
    }
}
