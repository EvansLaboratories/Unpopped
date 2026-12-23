// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::SurfaceStore`: a store to a surface (an image buffer) with a boundary mode. Only an NVIDIA emitter lowers it, so
//! these tests pin what the checker admits, what the analyses see (also under a branch and a loop), and that the interpreter and
//! `run_launch` refuse it by name. Each claim has a control.

use unpopped::effects::{Storage, effects};
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Stmt, SurfaceBoundary, Unroll,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap, run_kernel};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn cu(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn kernel(role: BufferRole, rank: u8, body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "surface",
        U32,
        vec![Param::buffer("img", U32, role, Some(rank))],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
}

fn store(
    coords: Vec<ScalarExpr>,
    layer: Option<ScalarExpr>,
    value: Vec<ScalarExpr>,
    b: SurfaceBoundary,
) -> Stmt {
    Stmt::SurfaceStore {
        buffer: 0,
        coords,
        layer,
        value,
        boundary: b,
    }
}

fn one(b: SurfaceBoundary) -> Stmt {
    store(vec![cu(0)], None, vec![cu(7)], b)
}

fn args() -> Vec<KernelArg> {
    vec![KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![1],
        vec![1],
        vec![0u8; 4],
    ))]
}

fn names(r: Result<(), KernelTrap>) -> bool {
    matches!(r, Err(KernelTrap::Unsupported(m)) if m.contains("SurfaceStore"))
}

#[test]
fn every_boundary_mode_and_one_two_or_four_values_are_admitted() {
    for b in [
        SurfaceBoundary::Trap,
        SurfaceBoundary::Clamp,
        SurfaceBoundary::Zero,
    ] {
        assert_eq!(
            check_kernel(&kernel(BufferRole::Write, 1, vec![one(b)])),
            Ok(()),
            "{b:?}"
        );
    }
    for n in [1usize, 2, 4] {
        let st = store(vec![cu(0)], None, vec![cu(1); n], SurfaceBoundary::Clamp);
        assert_eq!(
            check_kernel(&kernel(BufferRole::ReadWrite, 1, vec![st])),
            Ok(()),
            "{n} values"
        );
    }
    // controls: three values, and no value, are refused
    for n in [0usize, 3] {
        let st = store(vec![cu(0)], None, vec![cu(1); n], SurfaceBoundary::Clamp);
        let r = check_kernel(&kernel(BufferRole::Write, 1, vec![st]));
        assert!(
            matches!(r, Err(KernelError::TypeMismatch { .. })),
            "{n} values: {r:?}"
        );
    }
}

#[test]
fn a_read_only_buffer_a_wrong_coordinate_count_and_a_non_integer_are_refused() {
    let bad = |k: KernelFn| matches!(check_kernel(&k), Err(KernelError::TypeMismatch { .. }));
    assert!(bad(kernel(
        BufferRole::Read,
        1,
        vec![one(SurfaceBoundary::Trap)]
    )));
    let two = store(vec![cu(0), cu(0)], None, vec![cu(1)], SurfaceBoundary::Trap);
    assert!(bad(kernel(BufferRole::Write, 1, vec![two])));
    let float = store(
        vec![ScalarExpr::Const(0.5)],
        None,
        vec![cu(1)],
        SurfaceBoundary::Trap,
    );
    assert!(check_kernel(&kernel(BufferRole::Write, 1, vec![float])).is_err());
    // a layered store counts the layer as the first dimension: rank 2 = one coordinate plus a layer
    let layered = store(vec![cu(0)], Some(cu(0)), vec![cu(1)], SurfaceBoundary::Zero);
    assert_eq!(
        check_kernel(&kernel(BufferRole::Write, 2, vec![layered.clone()])),
        Ok(())
    );
    assert!(bad(kernel(BufferRole::Write, 1, vec![layered])));
}

#[test]
fn effects_see_the_write_also_under_a_branch_and_a_loop() {
    let direct = one(SurfaceBoundary::Clamp);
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
        let e = effects(&kernel(BufferRole::Write, 1, body));
        assert_eq!(
            e.writes.into_iter().collect::<Vec<_>>(),
            [Storage::Buffer(0)]
        );
        assert!(e.reads.is_empty());
    }
    assert!(
        effects(&kernel(BufferRole::Write, 1, vec![]))
            .writes
            .is_empty()
    );
}

#[test]
fn the_interpreter_refuses_it_by_name_alone_and_launched() {
    let k = kernel(BufferRole::Write, 1, vec![one(SurfaceBoundary::Zero)]);
    assert!(names(run_kernel(&k, &mut args())));
    let launched = k.with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]));
    assert!(names(run_launch(&launched, &mut args())));
    // control: the plain store of the same element runs
    let plain = kernel(
        BufferRole::Write,
        1,
        vec![Stmt::Store {
            place: unpopped::kernel::Place::Logical {
                buffer: 0,
                coords: vec![cu(0)],
            },
            value: cu(7),
        }],
    );
    assert_eq!(run_kernel(&plain, &mut args()), Ok(()));
}
