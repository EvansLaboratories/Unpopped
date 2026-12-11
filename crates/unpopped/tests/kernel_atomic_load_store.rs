// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::AtomicLoad` and `Stmt::AtomicStore`, an atomic read or write with a memory order. Only an NVIDIA emitter lowers
//! them, so these tests pin what the checker admits, what the analyses see, and that the reference interpreter refuses each
//! by name. Each claim has a control.

use unpopped::effects::{Storage, effects};
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const ORDERS: [MemoryOrder; 5] = [
    MemoryOrder::Relaxed,
    MemoryOrder::Acquire,
    MemoryOrder::Release,
    MemoryOrder::AcqRel,
    MemoryOrder::SeqCst,
];

fn cu(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![cu(0)],
    }
}

fn element() -> Place {
    Place::Alloc {
        alloc: 0,
        index: cu(0),
    }
}

/// Buffer 0 is read-only, buffer 1 write-only; local 0 is a `U32`; allocation 0 is in `space`.
fn kernel_in(space: MemorySpace, body: Vec<Stmt>) -> KernelFn {
    let mut k = KernelFn::new(
        "ordered",
        U32,
        vec![
            Param::buffer("in", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]));
    k.allocs = vec![AllocDecl::new("s", space, U32, Extent::Static(1))];
    k
}

fn kernel(body: Vec<Stmt>) -> KernelFn {
    kernel_in(MemorySpace::Shared, body)
}

fn load(place: Place, order: MemoryOrder) -> Stmt {
    Stmt::AtomicLoad {
        local: 0,
        place,
        order,
        scope: Scope::Device,
    }
}

fn store(place: Place, order: MemoryOrder) -> Stmt {
    Stmt::AtomicStore {
        place,
        value: cu(1),
        order,
        scope: Scope::Device,
    }
}

fn refused(r: Result<(), KernelError>, part: &str) -> bool {
    matches!(r, Err(KernelError::AtomicUnsupported { what }) if what.contains(part))
}

#[test]
fn a_load_takes_the_acquire_orders_and_a_store_the_release_orders() {
    use MemoryOrder::{Acquire, Relaxed, Release, SeqCst};
    for order in ORDERS {
        let l = check_kernel(&kernel(vec![load(at(0), order)]));
        if matches!(order, Relaxed | Acquire | SeqCst) {
            assert_eq!(l, Ok(()), "{order:?}");
        } else {
            assert!(refused(l, "an AtomicLoad with an order"), "{order:?}");
        }
        let s = check_kernel(&kernel(vec![store(at(1), order)]));
        if matches!(order, Relaxed | Release | SeqCst) {
            assert_eq!(s, Ok(()), "{order:?}");
        } else {
            assert!(refused(s, "an AtomicStore with an order"), "{order:?}");
        }
    }
}

#[test]
fn a_shared_element_is_admitted_and_a_private_one_is_not() {
    let body = || {
        vec![
            store(element(), MemoryOrder::Release),
            load(element(), MemoryOrder::Acquire),
        ]
    };
    assert_eq!(check_kernel(&kernel(body())), Ok(()));
    let private = check_kernel(&kernel_in(MemorySpace::Private, body()));
    assert!(refused(
        private,
        "outside a buffer element or a Shared element"
    ));
}

#[test]
fn the_buffer_roles_hold() {
    assert_eq!(
        check_kernel(&kernel(vec![store(at(0), MemoryOrder::Relaxed)])),
        Err(KernelError::WriteToReadOnly { buffer: 0 })
    );
    assert_eq!(
        check_kernel(&kernel(vec![load(at(1), MemoryOrder::Relaxed)])),
        Err(KernelError::ReadFromWriteOnly { buffer: 1 })
    );
}

#[test]
fn a_thread_scope_is_refused() {
    let k = kernel(vec![Stmt::AtomicLoad {
        local: 0,
        place: at(0),
        order: MemoryOrder::Relaxed,
        scope: Scope::Thread,
    }]);
    assert!(refused(check_kernel(&k), "an atomic scope"));
}

#[test]
fn effects_count_each_as_an_atomic_read_or_write() {
    let e = effects(&kernel(vec![
        load(at(0), MemoryOrder::Acquire),
        store(at(1), MemoryOrder::Release),
    ]));
    assert_eq!(
        e.reads.into_iter().collect::<Vec<_>>(),
        [Storage::Buffer(0)]
    );
    assert_eq!(
        e.writes.into_iter().collect::<Vec<_>>(),
        [Storage::Buffer(1)]
    );
    assert_eq!(
        e.atomics.into_iter().collect::<Vec<_>>(),
        [Storage::Buffer(0), Storage::Buffer(1)]
    );
}

#[test]
fn an_atomic_load_is_thread_divergent() {
    let branch = |first: Stmt| {
        kernel(vec![
            first,
            Stmt::If {
                cond: ScalarExpr::Binary(
                    BinaryOp::CmpLt,
                    Box::new(ScalarExpr::Local(0)),
                    Box::new(cu(1)),
                ),
                then: Block(vec![Stmt::barrier(Scope::Block)]),
                els: Block(vec![]),
            },
        ])
    };
    let plain = branch(Stmt::Load {
        local: 0,
        place: at(0),
    });
    assert_eq!(check_kernel(&plain), Ok(()));
    assert_eq!(
        check_kernel(&branch(load(at(0), MemoryOrder::Acquire))),
        Err(KernelError::BarrierDivergent)
    );
}

#[test]
fn the_interpreter_refuses_each_by_name_and_runs_the_plain_form() {
    let run = |st: Stmt| {
        let one = || KernelArg::Buffer(TypedBuffer::new(U32, vec![1], vec![1], vec![0; 4]));
        let k = kernel(vec![st]).with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
        run_launch(&k, &mut [one(), one()])
    };
    let names = |r: Result<(), KernelTrap>, what: &str| matches!(r, Err(KernelTrap::Unsupported(w)) if w == format!("an {what} is lowered only by an NVIDIA emitter"));
    assert!(names(run(load(at(0), MemoryOrder::Acquire)), "AtomicLoad"));
    assert!(names(
        run(store(at(1), MemoryOrder::Release)),
        "AtomicStore"
    ));
    let plain = Stmt::Store {
        place: at(1),
        value: cu(1),
    };
    assert_eq!(run(plain), Ok(()));
}
