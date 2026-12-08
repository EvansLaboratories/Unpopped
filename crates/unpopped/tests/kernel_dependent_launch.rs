// SPDX-License-Identifier: MIT OR Apache-2.0
//! U17: two launches, the second depending on the first. The dependent grid must `GridDepWait` (or learn of a thread
//! that did) before it touches what the prerequisite grid touched.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    AtomicOp, BarrierKind, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_pdl::{GridLaunch, run_dependent_launch};
use unpopped_vocab::ElementKind;

const I32: ElementKind = ElementKind::I32;
const N: u32 = 4;

fn tid() -> ScalarExpr {
    let spec = CastSpec {
        to: I32,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    ScalarExpr::Cast(Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))), spec)
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![tid()],
    }
}

fn kernel(body: Vec<Stmt>) -> KernelFn {
    let buf = |name| Param::buffer(name, I32, BufferRole::ReadWrite, Some(1));
    let params = vec![buf("a"), buf("b")];
    let locals = vec![LocalDecl::scalar(I32)];
    KernelFn::new("pdl", I32, params, locals, Block(body))
        .with_launch(LaunchShape::new([N, 1, 1], [1, 1, 1]))
}

/// `to[tid] = from[tid]`.
fn copy(from: u32, to: u32) -> [Stmt; 2] {
    [
        Stmt::Load {
            local: 0,
            place: at(from),
        },
        Stmt::Store {
            place: at(to),
            value: ScalarExpr::Local(0),
        },
    ]
}

fn store_tid(to: u32) -> Stmt {
    Stmt::Store {
        place: at(to),
        value: tid(),
    }
}

fn zeros() -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_i32(&[i64::from(N)], &[0; N as usize]))
}

/// The primary stores into `a`; the dependent runs `body` with the same `a`.
fn after_store(body: Vec<Stmt>) -> (Result<(), KernelTrap>, Vec<KernelArg>) {
    let (first, then) = (kernel(vec![store_tid(0)]), kernel(body));
    let mut a = vec![zeros(), zeros()];
    let mut b = vec![zeros(), zeros()];
    let ran = run_dependent_launch(
        GridLaunch {
            kernel: &first,
            args: &mut a,
        },
        GridLaunch {
            kernel: &then,
            args: &mut b,
        },
        &[(0, 0), (1, 1)],
    );
    (ran, a)
}

#[test]
fn a_dependent_that_waits_reads_what_the_primary_wrote() {
    let (ran, args) = after_store([vec![Stmt::GridDepWait], copy(0, 1).into()].concat());
    ran.unwrap();
    let KernelArg::Buffer(out) = &args[1] else {
        panic!("buffer");
    };
    assert_eq!(out.to_i128_vec(), vec![0, 1, 2, 3]);
}

#[test]
fn a_read_or_write_before_the_wait_is_a_race() {
    for body in [
        [copy(0, 1).into(), vec![Stmt::GridDepWait]].concat(),
        copy(0, 1).into(),
        vec![store_tid(0), Stmt::GridDepWait],
        [vec![Stmt::GridDepLaunchDependents], copy(0, 1).into()].concat(),
    ] {
        assert_eq!(after_store(body).0, Err(KernelTrap::DataRace));
    }
}

#[test]
fn an_element_the_primary_never_touched_needs_no_wait() {
    after_store(vec![store_tid(1)]).0.unwrap();
}

#[test]
fn a_barrier_passes_one_threads_wait_to_its_block() {
    let wait_if_first = Stmt::If {
        cond: ScalarExpr::Exec(ExecId::ThreadIdx(0)),
        then: Block(vec![]),
        els: Block(vec![Stmt::GridDepWait]),
    };
    let barrier = Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::Full,
    };
    let body = [vec![wait_if_first.clone(), barrier], copy(0, 1).into()].concat();
    after_store(body).0.unwrap();
    let without = [vec![wait_if_first], copy(0, 1).into()].concat();
    assert_eq!(after_store(without).0, Err(KernelTrap::DataRace));
}

fn add_one(scope: Scope) -> Stmt {
    Stmt::AtomicRmw {
        op: AtomicOp::Add,
        place: at(0),
        value: ScalarExpr::ConstInt(1, I32),
        old: None,
        order: MemoryOrder::Relaxed,
        scope,
    }
}

#[test]
fn both_grids_may_add_atomically_at_device_scope_without_a_wait() {
    let run = |first: Scope, then: Vec<Stmt>| {
        let (first, then) = (kernel(vec![add_one(first)]), kernel(then));
        let (mut a, mut b) = (vec![zeros(), zeros()], vec![zeros(), zeros()]);
        let first = GridLaunch {
            kernel: &first,
            args: &mut a,
        };
        let then = GridLaunch {
            kernel: &then,
            args: &mut b,
        };
        run_dependent_launch(first, then, &[(0, 0)])
    };
    run(Scope::Device, vec![add_one(Scope::Device)]).unwrap();
    // an atomic too narrow to cover the other grid needs the wait, and is fine after it
    let narrow = vec![add_one(Scope::Block)];
    assert_eq!(run(Scope::Device, narrow), Err(KernelTrap::DataRace));
    let waited = vec![Stmt::GridDepWait, add_one(Scope::Block)];
    run(Scope::Block, waited).unwrap();
    // a plain read of the primary's atomic still needs it
    let read = copy(0, 1).into();
    assert_eq!(run(Scope::Device, read), Err(KernelTrap::DataRace));
}

#[test]
fn a_bad_shared_pair_is_refused() {
    let k = kernel(vec![]);
    let (mut a, mut b) = (vec![zeros(), zeros()], vec![zeros(), zeros()]);
    for shared in [&[(0, 2)][..], &[(0, 0), (0, 1)][..]] {
        let first = GridLaunch {
            kernel: &k,
            args: &mut a,
        };
        let then = GridLaunch {
            kernel: &k,
            args: &mut b,
        };
        let ran = run_dependent_launch(first, then, shared);
        assert!(matches!(ran, Err(KernelTrap::ArgMismatch(_))));
    }
}
