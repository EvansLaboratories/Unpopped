// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::MarkedMaskedLoad`: a predicated read carrying a cache operator or an L1 eviction priority the program supplies.
//! Only an NVIDIA emitter lowers it. These tests pin what the checker admits, what the analyses see (also under a branch and
//! a loop, where a wildcard walker would skip a new statement), and that the interpreter refuses it by name. Each claim has
//! a control.

use unpopped::effects::{Storage, effects};
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AccessMark, Block, BufferRole, CacheOperator, KernelError, KernelFn, L1Eviction, LocalDecl,
    Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap, run_kernel};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn cu(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![cu(0)],
    }
}

/// Buffer 0 is read-only, buffer 1 write-only; local 0 is a `U32`.
fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "marked_masked",
        U32,
        vec![
            Param::buffer("in", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
}

fn marked(place: Place, mark: AccessMark) -> Stmt {
    Stmt::MarkedMaskedLoad {
        local: 0,
        place,
        mask: cu(1),
        fill: cu(0),
        mark,
    }
}

fn words() -> Vec<KernelArg> {
    vec![
        KernelArg::Buffer(TypedBuffer::new(
            U32,
            vec![1],
            vec![1],
            vec![5u32.to_le_bytes().to_vec()].concat(),
        )),
        KernelArg::Buffer(TypedBuffer::new(U32, vec![1], vec![1], vec![0u8; 4])),
    ]
}

fn names(r: Result<(), KernelTrap>, what: &str) -> bool {
    matches!(r, Err(KernelTrap::Unsupported(m)) if m.contains(what))
}

#[test]
fn a_load_cache_operator_and_every_eviction_priority_are_admitted() {
    use CacheOperator::{All, Global, LastUse, Reload, Streaming, WriteBack, WriteThrough};
    for op in [
        All,
        Global,
        Streaming,
        LastUse,
        Reload,
        WriteBack,
        WriteThrough,
    ] {
        let ok = check_kernel(&kernel(vec![marked(at(0), AccessMark::Cache(op))])).is_ok();
        assert_eq!(
            ok,
            [All, Global, Streaming, LastUse, Reload].contains(&op),
            "{op:?}"
        );
    }
    for e in [
        L1Eviction::Normal,
        L1Eviction::Unchanged,
        L1Eviction::First,
        L1Eviction::Last,
        L1Eviction::NoAllocate,
    ] {
        assert_eq!(
            check_kernel(&kernel(vec![marked(at(0), AccessMark::Evict(e))])),
            Ok(()),
            "{e:?}"
        );
    }
}

#[test]
fn a_volatile_or_coherent_mark_and_a_non_buffer_place_are_refused() {
    for mark in [AccessMark::Volatile, AccessMark::Coherent] {
        let r = check_kernel(&kernel(vec![marked(at(0), mark)]));
        assert!(
            matches!(r, Err(KernelError::TypeMismatch { .. })),
            "{mark:?}: {r:?}"
        );
    }
    let alloc = Place::Alloc {
        alloc: 0,
        index: cu(0),
    };
    let r = check_kernel(&kernel(vec![marked(
        alloc,
        AccessMark::Evict(L1Eviction::First),
    )]));
    assert!(r.is_err(), "{r:?}");
    // control: the plain masked load of the same buffer element is admitted
    let plain = Stmt::MaskedLoad {
        local: 0,
        place: at(0),
        mask: cu(1),
        fill: cu(0),
    };
    assert_eq!(check_kernel(&kernel(vec![plain])), Ok(()));
}

#[test]
fn a_fill_of_another_type_is_refused() {
    let st = Stmt::MarkedMaskedLoad {
        local: 0,
        place: at(0),
        mask: cu(1),
        fill: ScalarExpr::ConstInt(0, ElementKind::U16),
        mark: AccessMark::Evict(L1Eviction::First),
    };
    assert!(check_kernel(&kernel(vec![st])).is_err());
}

#[test]
fn effects_see_the_read_also_under_a_branch_and_a_loop() {
    let direct = marked(at(0), AccessMark::Evict(L1Eviction::First));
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
            e.reads.into_iter().collect::<Vec<_>>(),
            [Storage::Buffer(0)]
        );
    }
    // control: with no access there is no read
    assert!(effects(&kernel(vec![])).reads.is_empty());
}

#[test]
fn the_interpreter_refuses_it_by_name_alone_and_launched() {
    let k = kernel(vec![marked(
        at(0),
        AccessMark::Cache(CacheOperator::Global),
    )]);
    assert!(names(run_kernel(&k, &mut words()), "MarkedMaskedLoad"));
    let launched = k.with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]));
    assert!(names(
        run_launch(&launched, &mut words()),
        "MarkedMaskedLoad"
    ));
    // control: the plain masked load runs
    let plain = kernel(vec![Stmt::MaskedLoad {
        local: 0,
        place: at(0),
        mask: cu(1),
        fill: cu(0),
    }]);
    assert_eq!(run_kernel(&plain, &mut words()), Ok(()));
}
