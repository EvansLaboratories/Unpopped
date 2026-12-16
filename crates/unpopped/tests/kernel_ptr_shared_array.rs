// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A pointer array in `Shared` memory** (`KernelFn::shared_pointer_arrays`, `docs/design-pointer-group.md` piece 4a). The
//! array is one per block, so a thread reads an element another wrote once a barrier orders them; without one the access is a
//! data race, as for any `Shared` element. The array states the space its pointers are declared in (never `Generic`).

use unpopped::exec::{ExecId, LaunchShape, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Module, Param, Place, PtrBase, PtrExpr,
    Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const G: MemorySpace = MemorySpace::Global;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn n(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn barrier() -> Stmt {
    Stmt::Barrier {
        scope: Scope::Block,
        kind: unpopped::kernel::BarrierKind::Full,
    }
}

/// Four threads. Local 0 is the shared pointer array (4 elements), 1 and 2 are pointers. Thread `t` stores a pointer to `x[t]` in
/// element `t`, then (after a barrier when `fenced`) reads element `3 - t` and writes `100 + t` through it.
fn kernel(fenced: bool, space: MemorySpace) -> KernelFn {
    let mut body = vec![
        Stmt::SetPtr {
            local: 1,
            value: PtrExpr::Base {
                base: PtrBase::Buffer(0),
                index: tid(),
            },
        },
        Stmt::StorePtr {
            array: 0,
            index: tid(),
            from: 1,
        },
    ];
    if fenced {
        body.push(barrier());
    }
    body.push(Stmt::SetPtr {
        local: 2,
        value: PtrExpr::Element {
            array: 0,
            // fenced: the mirror element; unfenced: element 0, which thread 0 wrote and no barrier orders for the others
            index: if fenced {
                ScalarExpr::Sub(Box::new(n(3)), Box::new(tid()))
            } else {
                n(0)
            },
        },
    });
    // the unfenced variant stops at the read of the element, so the only access two threads can race on is the array's own
    if fenced {
        body.push(Stmt::Store {
            place: Place::Ptr {
                local: 2,
                offset: n(0),
            },
            value: ScalarExpr::Add(Box::new(n(100)), Box::new(tid())),
        });
    }
    wrap(body, space)
}

/// The launch around `body`: buffer `x`, the shared pointer array (local 0) and two pointers.
fn wrap(body: Vec<Stmt>, space: MemorySpace) -> KernelFn {
    KernelFn::new(
        "main",
        U32,
        vec![Param::buffer("x", U32, BufferRole::ReadWrite, Some(1))],
        vec![
            LocalDecl::pointer_array(U32, space, 4),
            LocalDecl::pointer(U32, space),
            LocalDecl::pointer(U32, space),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
    .with_shared_pointer_array(0)
}

fn run(k: &KernelFn) -> Result<Vec<f64>, KernelTrap> {
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_u32(&[4], &[0; 4]))];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(x) = &args[0] else {
        unreachable!()
    };
    Ok(x.to_f64_vec())
}

#[test]
fn a_thread_reads_the_element_another_wrote_after_a_barrier() {
    let out = run(&kernel(true, G)).expect("runs");
    // thread t wrote through element 3 - t, which names x[3 - t]
    assert_eq!(out, [103.0, 102.0, 101.0, 100.0]);
}

#[test]
fn without_a_barrier_the_pair_is_a_data_race() {
    let err = run(&kernel(false, G)).expect_err("races");
    assert!(matches!(err, KernelTrap::DataRace), "{err:?}");
}

#[test]
fn without_the_shared_listing_the_array_is_per_thread() {
    // every thread has its own array, so element 3 - t was never stored by this thread
    let mut k = kernel(true, G);
    k.shared_pointer_arrays.clear();
    let err = run(&k).expect_err("per-thread arrays are empty for another index");
    assert!(matches!(err, KernelTrap::Unsupported(_)), "{err:?}");
}

#[test]
fn a_generic_or_private_shared_array_is_refused_by_name() {
    for space in [MemorySpace::Generic, MemorySpace::Private] {
        let err = check_kernel(&kernel(true, space)).expect_err("refused");
        assert!(
            matches!(err, KernelError::Pointer { .. }),
            "{space:?}: {err:?}"
        );
    }
}

#[test]
fn a_called_function_may_not_use_a_shared_array() {
    let callee = KernelFn::new(
        "g",
        U32,
        vec![],
        vec![
            LocalDecl::pointer_array(U32, G, 4),
            LocalDecl::pointer(U32, G),
        ],
        Block(vec![Stmt::SetPtr {
            local: 1,
            value: PtrExpr::Element {
                array: 0,
                index: n(0),
            },
        }]),
    )
    .with_shared_pointer_array(0);
    let mut entry = kernel(true, G);
    entry.body.0.push(Stmt::Call {
        callee: 1,
        args: vec![],
        result: None,
    });
    let m = Module::new(vec![entry, callee]);
    let err = unpopped::kernel::check_module(&m, 0).expect_err("refused");
    assert!(matches!(err, KernelError::Pointer { .. }), "{err:?}");
}

fn names(k: &KernelFn, fragment: &str) {
    match check_kernel(k) {
        Err(KernelError::Pointer { why, .. }) => {
            assert!(why.contains(fragment), "{why:?} lacks {fragment:?}");
        }
        other => panic!("expected a pointer error naming {fragment:?}, got {other:?}"),
    }
}

/// Each rule of the shared-array listing refuses in its own words, beside the listing that checks.
#[test]
fn each_listing_rule_names_itself() {
    assert_eq!(check_kernel(&wrap(vec![], G)), Ok(()));
    names(&wrap(vec![], MemorySpace::Generic), "Generic");
    names(&wrap(vec![], MemorySpace::Private), "Private pointers");
    names(
        &wrap(vec![], G).with_shared_pointer_array(0),
        "listed twice",
    );
    names(
        &wrap(vec![], G).with_shared_pointer_array(1),
        "not a pointer array",
    );
}
