// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Pointer locals, `SetPtr` and `Place::Ptr`** (ROADMAP U9c slices 1 and 2, `docs/design-u9c-place-ptr.md`). Every base holds
//! distinct values (`a[i] = 10 + i`, `b[i] = 100 + i`), so a wrong base or a wrong offset shows in the value read.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, PtrBase, PtrExpr, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const I32: ElementKind = ElementKind::I32;

fn n(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn base(buffer: u32, index: i64) -> PtrExpr {
    PtrExpr::Base {
        base: PtrBase::Buffer(buffer),
        index: n(index),
    }
}

fn set(local: u32, value: PtrExpr) -> Stmt {
    Stmt::SetPtr { local, value }
}

fn via(local: u32, offset: i64) -> Place {
    Place::Ptr {
        local,
        offset: n(offset),
    }
}

fn out(i: i64) -> Place {
    Place::Logical {
        buffer: 2,
        coords: vec![n(i)],
    }
}

/// `*out(i) = ptr[offset]`, through the value local 3.
fn read_to(i: i64, local: u32, offset: i64) -> Stmt {
    // its own block, so local 3 can be declared again by the next read
    Stmt::If {
        cond: n(1),
        then: Block(vec![
            Stmt::Load {
                local: 3,
                place: via(local, offset),
            },
            Stmt::Store {
                place: out(i),
                value: ScalarExpr::Local(3),
            },
        ]),
        els: Block(vec![]),
    }
}

/// Parameters `a` (Read), `b` (Read), `out` (ReadWrite); pointer locals 0..=2 and a `u32` value local 3.
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let p = LocalDecl::pointer(U32, MemorySpace::Global);
    KernelFn::new(
        "ptr",
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::Read, Some(1)),
            Param::buffer("b", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![p, p, p, LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn) -> Result<Vec<u8>, KernelTrap> {
    check_kernel(k).map_err(KernelTrap::Malformed)?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_u32(&[4], &[10, 11, 12, 13])),
        KernelArg::Buffer(TypedBuffer::from_u32(&[4], &[100, 101, 102, 103])),
        KernelArg::Buffer(TypedBuffer::from_u32(&[3], &[0, 0, 0])),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(o) = &args[2] else {
        unreachable!("a buffer")
    };
    Ok(o.bytes.clone())
}

fn words(w: [u32; 3]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn base_offset_and_select_reach_the_right_element() {
    let select = |cond: i64| PtrExpr::Select {
        cond: n(cond),
        then: 0,
        els: 1,
    };
    let mut body = vec![set(0, base(0, 1)), set(1, base(1, 2))];
    // out of the base's bounds in between is not an error
    body.push(set(0, PtrExpr::Offset { from: 0, by: n(40) }));
    body.push(set(
        0,
        PtrExpr::Offset {
            from: 0,
            by: n(-39),
        },
    ));
    body.push(set(2, select(1)));
    body.push(read_to(0, 2, 1)); // a[2 + 1]
    body.push(set(2, select(0)));
    body.push(read_to(1, 2, -1)); // b[2 - 1]
    body.push(read_to(2, 0, -2)); // a[2 - 2]
    assert_eq!(run(&kernel(body)).unwrap(), words([13, 101, 10]));
}

#[test]
fn a_store_through_a_pointer_in_a_branch_reassigns_it() {
    let body = vec![
        set(0, base(2, 0)),
        Stmt::If {
            cond: n(1),
            then: Block(vec![set(0, base(2, 2))]),
            els: Block(vec![]),
        },
        Stmt::Store {
            place: via(0, 0),
            value: ScalarExpr::ConstInt(7, U32),
        },
    ];
    assert_eq!(run(&kernel(body)).unwrap(), words([0, 0, 7]));
}

#[test]
fn a_dereference_outside_the_base_traps() {
    for off in [-1, 4] {
        let mut body = vec![set(0, base(0, 0))];
        body.push(read_to(0, 0, off));
        assert!(run(&kernel(body)).is_err(), "offset {off}");
    }
}

fn refusal(body: Vec<Stmt>) -> KernelError {
    check_kernel(&kernel(body)).expect_err("refused")
}

#[test]
fn the_checker_refuses_misuse() {
    let store = |local| Stmt::Store {
        place: via(local, 0),
        value: ScalarExpr::ConstInt(1, U32),
    };
    // a store through a pointer that may name a Read buffer, whatever the control flow
    let may_read = vec![
        set(0, base(2, 0)),
        Stmt::If {
            cond: n(0),
            then: Block(vec![set(0, base(0, 0))]),
            els: Block(vec![]),
        },
        store(0),
    ];
    assert!(matches!(
        refusal(may_read),
        KernelError::Pointer { local: 0, .. }
    ));
    // control: the same store with only the writable base
    check_kernel(&kernel(vec![set(0, base(2, 0)), store(0)])).unwrap();
    // used before it is set
    assert!(matches!(
        refusal(vec![store(0)]),
        KernelError::UseBeforeLet { local: 0 }
    ));
    // a pointer is not a value
    let as_value = vec![
        set(0, base(0, 0)),
        Stmt::Store {
            place: out(0),
            value: ScalarExpr::Local(0),
        },
    ];
    assert!(matches!(
        refusal(as_value),
        KernelError::Pointer { local: 0, .. }
    ));
    // a value local is not a pointer
    assert!(matches!(
        refusal(vec![set(3, base(0, 0))]),
        KernelError::Pointer { local: 3, .. }
    ));
}

#[test]
fn a_pointer_into_a_private_array() {
    let mut body = vec![
        Stmt::Store {
            place: Place::Alloc {
                alloc: 0,
                index: n(2),
            },
            value: ScalarExpr::ConstInt(55, U32),
        },
        set(
            0,
            PtrExpr::Base {
                base: PtrBase::Alloc(0),
                index: n(1),
            },
        ),
    ];
    body.push(read_to(1, 0, 1));
    let mut k = kernel(body);
    k.locals[0] = LocalDecl::pointer(U32, MemorySpace::Private);
    k.allocs = vec![AllocDecl::new(
        "t",
        MemorySpace::Private,
        U32,
        Extent::Static(4),
    )];
    assert_eq!(run(&k).unwrap(), words([0, 55, 0]));
    // the same base with a pointer declared Global is refused: the space is written, never inferred
    k.locals[0] = LocalDecl::pointer(U32, MemorySpace::Global);
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::Pointer { local: 0, .. })
    ));
}
