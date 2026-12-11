// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::MarkedLoad` and `Stmt::MarkedStore` (a volatile or coherent access). Only an NVIDIA emitter lowers them, so these
//! tests pin what the checker admits, what the analyses see, and that the reference interpreter refuses each by name. Each
//! claim has a control.

use unpopped::effects::{Storage, effects};
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    AccessMark, Block, BufferRole, CacheOperator, KernelError, KernelFn, L1Eviction, LocalDecl,
    Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap, run_kernel};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const MARKS: [AccessMark; 2] = [AccessMark::Volatile, AccessMark::Coherent];

fn cu(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![cu(0)],
    }
}

fn element(alloc: u32) -> Place {
    Place::Alloc {
        alloc,
        index: cu(0),
    }
}

/// Buffer 0 is read-only, buffer 1 write-only; local 0 is a `U32`.
fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "marked",
        U32,
        vec![
            Param::buffer("in", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
}

fn load(place: Place, mark: AccessMark) -> Stmt {
    Stmt::MarkedLoad {
        local: 0,
        place,
        mark,
    }
}

fn store(place: Place, mark: AccessMark) -> Stmt {
    Stmt::MarkedStore {
        place,
        value: cu(1),
        mark,
    }
}

fn with_alloc(space: MemorySpace, body: Vec<Stmt>) -> KernelFn {
    let mut k = kernel(body).with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]));
    k.allocs = vec![AllocDecl::new("s", space, U32, Extent::Static(1))];
    k
}

fn refused_place(r: Result<(), KernelError>) -> bool {
    matches!(r, Err(KernelError::TypeMismatch { what }) if what.starts_with("a marked access through"))
}

#[test]
fn both_marks_are_admitted_on_a_buffer_and_the_buffer_roles_still_hold() {
    for mark in MARKS {
        assert_eq!(
            check_kernel(&kernel(vec![load(at(0), mark), store(at(1), mark)])),
            Ok(())
        );
        assert_eq!(
            check_kernel(&kernel(vec![store(at(0), mark)])),
            Err(KernelError::WriteToReadOnly { buffer: 0 })
        );
        assert_eq!(
            check_kernel(&kernel(vec![load(at(1), mark)])),
            Err(KernelError::ReadFromWriteOnly { buffer: 1 })
        );
    }
}

#[test]
fn a_shared_element_takes_volatile_only_and_a_private_one_neither() {
    let body = |mark| vec![store(element(0), mark), load(element(0), mark)];
    let shared = |mark| check_kernel(&with_alloc(MemorySpace::Shared, body(mark)));
    assert_eq!(shared(AccessMark::Volatile), Ok(()));
    assert!(refused_place(shared(AccessMark::Coherent)));
    for mark in MARKS {
        let private = with_alloc(MemorySpace::Private, body(mark));
        assert!(refused_place(check_kernel(&private)), "{mark:?}");
    }
}

#[test]
fn a_marked_store_of_another_type_is_refused() {
    let k = kernel(vec![Stmt::MarkedStore {
        place: at(1),
        value: ScalarExpr::ConstInt(1, ElementKind::I32),
        mark: AccessMark::Volatile,
    }]);
    assert!(check_kernel(&k).is_err());
}

#[test]
fn effects_count_a_marked_access_as_the_read_or_write_it_is() {
    let k = kernel(vec![
        load(at(0), AccessMark::Volatile),
        store(at(1), AccessMark::Coherent),
    ]);
    let e = effects(&k);
    assert_eq!(
        e.reads.into_iter().collect::<Vec<_>>(),
        [Storage::Buffer(0)]
    );
    assert_eq!(
        e.writes.into_iter().collect::<Vec<_>>(),
        [Storage::Buffer(1)]
    );
}

/// A marked load of a read-only buffer may still differ between threads, so a barrier under a branch on it is refused;
/// the plain load of the same element is uniform.
#[test]
fn a_marked_load_is_thread_divergent_where_the_plain_load_is_not() {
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
        .with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]))
    };
    let plain = branch(Stmt::Load {
        local: 0,
        place: at(0),
    });
    assert_eq!(check_kernel(&plain), Ok(()));
    let marked = branch(load(at(0), AccessMark::Volatile));
    assert!(matches!(
        check_kernel(&marked),
        Err(KernelError::BarrierDivergent)
    ));
}

fn words() -> Vec<KernelArg> {
    let one = || KernelArg::Buffer(TypedBuffer::new(U32, vec![1], vec![1], vec![0; 4]));
    vec![one(), one()]
}

fn names(r: Result<(), KernelTrap>, what: &str) -> bool {
    matches!(r, Err(KernelTrap::Unsupported(w)) if w == format!("a {what} is lowered only by an NVIDIA emitter"))
}

#[test]
fn the_interpreter_refuses_each_by_name_and_runs_the_plain_form() {
    for mark in MARKS {
        let k = kernel(vec![load(at(0), mark)]);
        assert!(names(run_kernel(&k, &mut words()), "MarkedLoad"));
        let k = kernel(vec![store(at(1), mark)]);
        assert!(names(run_kernel(&k, &mut words()), "MarkedStore"));
    }
    let plain = kernel(vec![Stmt::Store {
        place: at(1),
        value: cu(1),
    }]);
    assert_eq!(run_kernel(&plain, &mut words()), Ok(()));
}

#[test]
fn a_launched_run_refuses_by_name_too() {
    let k = kernel(vec![store(at(1), AccessMark::Coherent)])
        .with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]));
    let refused = run_launch(&k, &mut words());
    assert!(names(refused, "MarkedStore"));
}

const OPERATORS: [CacheOperator; 7] = [
    CacheOperator::All,
    CacheOperator::Global,
    CacheOperator::Streaming,
    CacheOperator::LastUse,
    CacheOperator::Reload,
    CacheOperator::WriteBack,
    CacheOperator::WriteThrough,
];

const EVICTIONS: [L1Eviction; 5] = [
    L1Eviction::Normal,
    L1Eviction::Unchanged,
    L1Eviction::First,
    L1Eviction::Last,
    L1Eviction::NoAllocate,
];

/// PTX ISA 9.5: a load takes `.ca .cg .cs .lu .cv`, a store `.wb .cg .cs .wt`.
#[test]
fn a_load_and_a_store_take_their_own_cache_operators() {
    use CacheOperator::{All, Global, LastUse, Reload, Streaming, WriteBack, WriteThrough};
    for op in OPERATORS {
        let mark = AccessMark::Cache(op);
        let loads = check_kernel(&kernel(vec![load(at(0), mark)])).is_ok();
        let stores = check_kernel(&kernel(vec![store(at(1), mark)])).is_ok();
        assert_eq!(
            loads,
            [All, Global, Streaming, LastUse, Reload].contains(&op),
            "load {op:?}"
        );
        assert_eq!(
            stores,
            [WriteBack, Global, Streaming, WriteThrough].contains(&op),
            "store {op:?}"
        );
    }
}

#[test]
fn a_load_and_a_store_take_every_eviction_priority() {
    for priority in EVICTIONS {
        let mark = AccessMark::Evict(priority);
        let k = kernel(vec![load(at(0), mark), store(at(1), mark)]);
        assert_eq!(check_kernel(&k), Ok(()), "{priority:?}");
    }
}

#[test]
fn a_cache_hint_is_for_a_buffer_element_only() {
    let hints = [
        AccessMark::Cache(CacheOperator::Global),
        AccessMark::Evict(L1Eviction::First),
    ];
    for mark in hints {
        for space in [MemorySpace::Shared, MemorySpace::Private] {
            let k = with_alloc(space, vec![load(element(0), mark)]);
            assert!(refused_place(check_kernel(&k)), "{mark:?} {space:?}");
        }
    }
}
