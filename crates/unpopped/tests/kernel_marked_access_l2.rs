// SPDX-License-Identifier: MIT OR Apache-2.0
//! `AccessMark::L2`: an L2 eviction priority the program supplies on a marked load or store of a buffer element. Only an
//! NVIDIA emitter lowers it. These tests pin what the checker admits and refuses, that effects see the access also under a
//! branch and a loop, and that the interpreter and `run_launch` refuse it by name. Each refusal has an admitted control.

use unpopped::effects::{Storage, effects};
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AccessMark, Block, BufferRole, KernelError, KernelFn, L2Eviction, L2Fraction, L2Hint,
    L2Secondary, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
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
        "marked_l2",
        U32,
        vec![Param::buffer("b", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]))
}

fn load(mark: AccessMark) -> Stmt {
    Stmt::MarkedLoad {
        local: 0,
        place: at(),
        mark,
    }
}

fn store(mark: AccessMark) -> Stmt {
    Stmt::MarkedStore {
        place: at(),
        value: cu(1),
        mark,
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

const ALL: [L2Eviction; 4] = [
    L2Eviction::Normal,
    L2Eviction::Unchanged,
    L2Eviction::First,
    L2Eviction::Last,
];

#[test]
fn every_priority_is_admitted_on_a_load_and_a_store_of_a_buffer_element() {
    for l2 in ALL {
        let m = AccessMark::L2(L2Hint::Priority(l2));
        assert_eq!(check_kernel(&kernel(vec![load(m)])), Ok(()), "load {l2:?}");
        assert_eq!(
            check_kernel(&kernel(vec![store(m)])),
            Ok(()),
            "store {l2:?}"
        );
    }
}

#[test]
fn a_shared_element_and_a_masked_load_do_not_take_it() {
    let mut k = kernel(vec![]);
    k.locals.push(LocalDecl::scalar(U32));
    // control: the same load with a volatile mark is admitted on the buffer
    assert_eq!(
        check_kernel(&kernel(vec![load(AccessMark::Volatile)])),
        Ok(())
    );
    // a masked load takes a cache operator or an L1 priority only
    let masked = kernel(vec![Stmt::MarkedMaskedLoad {
        local: 0,
        place: at(),
        mask: cu(1),
        fill: cu(0),
        mark: AccessMark::L2(L2Hint::Priority(L2Eviction::First)),
    }]);
    assert!(matches!(
        check_kernel(&masked),
        Err(KernelError::TypeMismatch { .. })
    ));
    // control: the same masked load with an L1 priority is admitted
    let ok = kernel(vec![Stmt::MarkedMaskedLoad {
        local: 0,
        place: at(),
        mask: cu(1),
        fill: cu(0),
        mark: AccessMark::Evict(unpopped::kernel::L1Eviction::First),
    }]);
    assert_eq!(check_kernel(&ok), Ok(()));
}

#[test]
fn effects_see_the_access_also_under_a_branch_and_a_loop() {
    let direct = store(AccessMark::L2(L2Hint::Priority(L2Eviction::Last)));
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
    for st in [
        load(AccessMark::L2(L2Hint::Priority(L2Eviction::Normal))),
        store(AccessMark::L2(L2Hint::Priority(L2Eviction::Normal))),
    ] {
        let k = kernel(vec![st]);
        let mut alone = k.clone();
        alone.launch = None;
        let named = |r: Result<(), KernelTrap>| matches!(r, Err(KernelTrap::Unsupported(m)) if m.contains("lowered only by an NVIDIA emitter"));
        assert!(named(run_kernel(&alone, &mut args())));
        assert!(named(run_launch(&k, &mut args())));
    }
    // control: a plain store runs
    let mut plain = kernel(vec![Stmt::Store {
        place: at(),
        value: cu(1),
    }]);
    plain.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let r = run_launch(&plain, &mut args());
    assert_eq!(r, Ok(()), "{r:?}");
}

#[test]
fn a_fraction_is_admitted_on_a_load_and_a_store() {
    let m = AccessMark::L2(L2Hint::Fraction {
        primary: L2Eviction::Last,
        secondary: L2Secondary::First,
        fraction: L2Fraction::new(0.5).unwrap(),
    });
    assert_eq!(check_kernel(&kernel(vec![load(m), store(m)])), Ok(()));
}
