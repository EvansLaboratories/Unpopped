// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Pointer parameters of a called function** (`CallArg::Ptr`, `ParamKind::Pointer`, `docs/design-pointer-group.md` piece 2a). The
//! parameter states its element type, the space the pointer is declared in and what the callee does through it; a call checks that
//! the argument's local matches and that every base it may name allows that role. Nothing is rewritten by the check.

use unpopped::effects::module_effects;
use unpopped::exec::{ExecId, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelError, KernelFn, LocalDecl, Module, Param, Place, PtrBase,
    PtrCompareOp, PtrExpr, Stmt, check_module,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch_module;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const G: MemorySpace = MemorySpace::Global;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn ptr(local: u32, buffer: u32) -> Stmt {
    Stmt::SetPtr {
        local,
        value: PtrExpr::Base {
            base: PtrBase::Buffer(buffer),
            index: tid(),
        },
    }
}

fn via(local: u32) -> Place {
    Place::Ptr {
        local,
        offset: ScalarExpr::ConstInt(0, ElementKind::I32),
    }
}

/// The entry: four threads, buffer `x` (ReadWrite) and `r` (Read); pointer local 0 into `x`, 1 into `r`.
fn entry(role_of_x: BufferRole, body: Vec<Stmt>) -> KernelFn {
    let p = LocalDecl::pointer(U32, G);
    KernelFn::new(
        "main",
        U32,
        vec![
            Param::buffer("x", U32, role_of_x, Some(1)),
            Param::buffer("r", U32, BufferRole::Read, Some(1)),
        ],
        vec![p, p],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
}

fn call(args: Vec<CallArg>) -> Stmt {
    Stmt::Call {
        callee: 1,
        args,
        result: None,
    }
}

/// `put(p)`: `*p = 7`, a pointer parameter with the given role and space.
fn put(role: BufferRole, space: MemorySpace) -> KernelFn {
    KernelFn::new(
        "put",
        U32,
        vec![Param::pointer("p", (U32, space), role, 0)],
        vec![LocalDecl::pointer(U32, space)],
        Block(vec![Stmt::Store {
            place: via(0),
            value: ScalarExpr::ConstInt(7, U32),
        }]),
    )
}

fn words(vals: &[u32]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_u32(&[vals.len() as i64], vals))
}

#[test]
fn a_callee_writes_through_the_callers_pointer() {
    let m = Module::new(vec![
        entry(
            BufferRole::ReadWrite,
            vec![ptr(0, 0), call(vec![CallArg::Ptr(0)])],
        ),
        put(BufferRole::ReadWrite, G),
    ]);
    let mut args = vec![words(&[0; 4]), words(&[1; 4])];
    run_launch_module(&m, 0, &mut args).expect("runs");
    let KernelArg::Buffer(x) = &args[0] else {
        unreachable!()
    };
    assert_eq!(
        x.to_f64_vec(),
        [7.0; 4],
        "each thread wrote its own element"
    );
}

#[test]
fn the_effects_of_a_callee_land_on_what_the_pointer_names() {
    let m = Module::new(vec![
        entry(
            BufferRole::ReadWrite,
            vec![ptr(0, 0), call(vec![CallArg::Ptr(0)])],
        ),
        put(BufferRole::ReadWrite, G),
    ]);
    let e = module_effects(&m, 0).expect("effects");
    let writes: Vec<_> = e.writes.iter().collect();
    assert_eq!(writes.len(), 1, "{writes:?}");
    assert!(e.reads.is_empty(), "{:?}", e.reads);
}

#[test]
fn a_pointer_into_a_read_only_buffer_cannot_be_passed_to_a_writing_callee() {
    // the pointer names `r` (Read) and the callee writes through it
    let m = Module::new(vec![
        entry(
            BufferRole::ReadWrite,
            vec![ptr(0, 1), call(vec![CallArg::Ptr(0)])],
        ),
        put(BufferRole::ReadWrite, G),
    ]);
    assert!(
        matches!(
            check_module(&m, 0),
            Err(KernelError::CallArgMismatch { .. })
        ),
        "{:?}",
        check_module(&m, 0)
    );
    // and a reading callee takes it
    let m = Module::new(vec![
        entry(
            BufferRole::ReadWrite,
            vec![ptr(0, 1), call(vec![CallArg::Ptr(0)])],
        ),
        put(BufferRole::Read, G),
    ]);
    assert!(check_module(&m, 0).is_err(), "a Read pointer cannot store");
}

#[test]
fn a_call_checks_the_space_the_element_type_and_that_the_local_is_set() {
    // another written space
    let m = Module::new(vec![
        entry(
            BufferRole::ReadWrite,
            vec![ptr(0, 0), call(vec![CallArg::Ptr(0)])],
        ),
        put(BufferRole::ReadWrite, MemorySpace::Shared),
    ]);
    assert!(check_module(&m, 0).is_err());
    // a pointer local that is never set
    let m = Module::new(vec![
        entry(BufferRole::ReadWrite, vec![call(vec![CallArg::Ptr(1)])]),
        put(BufferRole::ReadWrite, G),
    ]);
    assert!(check_module(&m, 0).is_err());
    // a scalar passed to a pointer parameter
    let m = Module::new(vec![
        entry(
            BufferRole::ReadWrite,
            vec![call(vec![CallArg::Scalar(tid())])],
        ),
        put(BufferRole::ReadWrite, G),
    ]);
    assert!(check_module(&m, 0).is_err());
}

#[test]
fn a_pointer_parameter_is_never_set() {
    // a launched entry takes a stated-space pointer too (bound at launch, `kernel_entry_pointer.rs`); Generic stays refused
    assert!(unpopped::kernel::check_kernel(&put(BufferRole::ReadWrite, G)).is_ok());
    assert!(
        unpopped::kernel::check_kernel(&put(BufferRole::ReadWrite, MemorySpace::Generic)).is_err()
    );
    // the callee sets its own pointer parameter
    let mut set = put(BufferRole::ReadWrite, G);
    set.body.0.insert(
        0,
        Stmt::SetPtr {
            local: 0,
            value: PtrExpr::Offset {
                from: 0,
                by: ScalarExpr::ConstInt(1, ElementKind::I32),
            },
        },
    );
    let m = Module::new(vec![
        entry(
            BufferRole::ReadWrite,
            vec![ptr(0, 0), call(vec![CallArg::Ptr(0)])],
        ),
        set,
    ]);
    assert!(check_module(&m, 0).is_err());
}

#[test]
fn two_pointer_parameters_into_one_buffer_compare_equal() {
    // `same(p, q)`: `*p = (p == q) ? 1 : 0`, called with the one pointer twice
    let p = LocalDecl::pointer(U32, G);
    let same = KernelFn::new(
        "same",
        U32,
        vec![
            Param::pointer("p", (U32, G), BufferRole::ReadWrite, 0),
            Param::pointer("q", (U32, G), BufferRole::ReadWrite, 1),
        ],
        vec![p, p, LocalDecl::scalar(ElementKind::Bool)],
        Block(vec![
            Stmt::PtrCompare {
                local: 2,
                op: PtrCompareOp::Eq,
                lhs: 0,
                rhs: 1,
            },
            Stmt::If {
                cond: ScalarExpr::Local(2),
                then: Block(vec![Stmt::Store {
                    place: via(0),
                    value: ScalarExpr::ConstInt(1, U32),
                }]),
                els: Block(vec![]),
            },
        ]),
    );
    let m = Module::new(vec![
        entry(
            BufferRole::ReadWrite,
            vec![ptr(0, 0), call(vec![CallArg::Ptr(0), CallArg::Ptr(0)])],
        ),
        same,
    ]);
    let mut args = vec![words(&[0; 4]), words(&[0; 4])];
    run_launch_module(&m, 0, &mut args).expect("runs");
    let KernelArg::Buffer(x) = &args[0] else {
        unreachable!()
    };
    assert_eq!(x.to_f64_vec(), [1.0; 4]);
    let _ = KernelTrap::DataRace;
}
