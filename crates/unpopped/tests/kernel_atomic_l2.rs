// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::AtomicRmwL2`: an atomic read-modify-write with an L2 eviction priority the program supplies. Only an NVIDIA emitter
//! lowers it. These tests pin what the checker admits, what the analyses see (also under a branch and a loop), and that the
//! interpreter and `run_launch` refuse it by name. Each claim has a control.

use unpopped::effects::{Storage, effects};
use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelError, KernelFn, L2Eviction, LocalDecl, MemoryOrder, Param,
    Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap, run_kernel};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn cu(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at() -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![cu(0)],
    }
}

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "atomic_l2",
        U32,
        vec![Param::buffer("b", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]))
}

fn rmw(old: Option<u32>, order: MemoryOrder, l2: L2Eviction) -> Stmt {
    Stmt::AtomicRmwL2 {
        op: AtomicOp::Add,
        place: at(),
        value: cu(1),
        old,
        order,
        scope: Scope::Device,
        l2: l2.into(),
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

fn names(r: Result<(), KernelTrap>) -> bool {
    matches!(r, Err(KernelTrap::Unsupported(m)) if m.contains("AtomicRmwL2"))
}

#[test]
fn every_priority_is_admitted_on_a_buffer_element() {
    for l2 in [
        L2Eviction::Normal,
        L2Eviction::Unchanged,
        L2Eviction::First,
        L2Eviction::Last,
    ] {
        let k = kernel(vec![rmw(None, MemoryOrder::Relaxed, l2)]);
        assert_eq!(check_kernel(&k), Ok(()), "{l2:?}");
    }
    // a form that returns the old value takes acquire and acq_rel too
    for order in [
        MemoryOrder::Relaxed,
        MemoryOrder::Acquire,
        MemoryOrder::Release,
        MemoryOrder::AcqRel,
    ] {
        assert_eq!(
            check_kernel(&kernel(vec![rmw(Some(0), order, L2Eviction::First)])),
            Ok(()),
            "{order:?}"
        );
    }
}

#[test]
fn orders_a_form_does_not_take_are_refused() {
    let refused =
        |k: KernelFn| matches!(check_kernel(&k), Err(KernelError::AtomicUnsupported { .. }));
    // no old value (a reduction): acquire and acq_rel are not taken
    assert!(refused(kernel(vec![rmw(
        None,
        MemoryOrder::Acquire,
        L2Eviction::First
    )])));
    assert!(refused(kernel(vec![rmw(
        None,
        MemoryOrder::AcqRel,
        L2Eviction::First
    )])));
    // seq_cst is not an order of either form
    assert!(refused(kernel(vec![rmw(
        Some(0),
        MemoryOrder::SeqCst,
        L2Eviction::First
    )])));
    // control: the plain atomic with the same operands is admitted
    let plain = Stmt::atomic_rmw(AtomicOp::Add, at(), cu(1));
    assert_eq!(check_kernel(&kernel(vec![plain])), Ok(()));
}

#[test]
fn effects_see_a_read_and_write_also_under_a_branch_and_a_loop() {
    let direct = rmw(None, MemoryOrder::Relaxed, L2Eviction::Last);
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
        let e = effects(&kernel(body));
        assert_eq!(
            e.writes.into_iter().collect::<Vec<_>>(),
            [Storage::Buffer(0)]
        );
    }
    assert!(effects(&kernel(vec![])).writes.is_empty());
}

#[test]
fn the_interpreter_refuses_it_by_name_alone_and_launched() {
    let k = kernel(vec![rmw(None, MemoryOrder::Relaxed, L2Eviction::Normal)]);
    let mut alone = k.clone();
    alone.launch = None;
    assert!(names(run_kernel(&alone, &mut args())));
    assert!(names(run_launch(&k, &mut args())));
    // control: the plain atomic runs
    let plain = kernel(vec![Stmt::atomic_rmw(AtomicOp::Add, at(), cu(1))]);
    assert_eq!(run_launch(&plain, &mut args()), Ok(()));
}
