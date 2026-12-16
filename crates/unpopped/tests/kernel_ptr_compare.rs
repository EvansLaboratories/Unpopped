// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Pointer comparison** (`Stmt::PtrCompare`, `docs/design-pointer-group.md` piece 1). Two pointers into one memory compare by
//! element offset; `==` of two different memories is false and `<` of two different memories traps. The result is a `Bool`
//! local and says nothing about a space.

use unpopped::exec::{LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, PtrBase, PtrCompareOp,
    PtrExpr, Stmt, check_kernel,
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

fn set(local: u32, buffer: u32, index: i64) -> Stmt {
    Stmt::SetPtr {
        local,
        value: PtrExpr::Base {
            base: PtrBase::Buffer(buffer),
            index: n(index),
        },
    }
}

fn compare(local: u32, op: PtrCompareOp, lhs: u32, rhs: u32) -> Stmt {
    Stmt::PtrCompare {
        local,
        op,
        lhs,
        rhs,
    }
}

/// `out[i] = 1` when the `Bool` local is true.
fn flag(i: i64, local: u32) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Local(local),
        then: Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 2,
                coords: vec![n(i)],
            },
            value: ScalarExpr::ConstInt(1, U32),
        }]),
        els: Block(vec![]),
    }
}

/// Buffers `a`, `b` (`u32`) and `out`; pointer locals 0..=2 over `u32`, `Bool` locals 3..=7.
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let p = LocalDecl::pointer(U32, MemorySpace::Global);
    let mut locals = vec![p, p, p];
    locals.extend((0..5).map(|_| LocalDecl::scalar(ElementKind::Bool)));
    KernelFn::new(
        "ptr_compare",
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::Read, Some(1)),
            Param::buffer("b", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
        ],
        locals,
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn) -> Result<Vec<u32>, KernelTrap> {
    check_kernel(k).map_err(KernelTrap::Malformed)?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_u32(&[4], &[10, 11, 12, 13])),
        KernelArg::Buffer(TypedBuffer::from_u32(&[4], &[100, 101, 102, 103])),
        KernelArg::Buffer(TypedBuffer::from_u32(&[5], &[0; 5])),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(o) = &args[2] else {
        unreachable!("a buffer")
    };
    Ok(o.bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

#[test]
fn pointers_into_one_memory_compare_by_element() {
    use PtrCompareOp::{Eq, Lt};
    let body = vec![
        set(0, 0, 1),
        set(1, 0, 3),
        set(2, 0, 1),
        compare(3, Eq, 0, 2),
        compare(4, Eq, 0, 1),
        compare(5, Lt, 0, 1),
        compare(6, Lt, 1, 0),
        compare(7, Lt, 0, 2),
        flag(0, 3),
        flag(1, 4),
        flag(2, 5),
        flag(3, 6),
        flag(4, 7),
    ];
    assert_eq!(run(&kernel(body)).unwrap(), [1, 0, 1, 0, 0]);
}

#[test]
fn equality_of_two_memories_is_false_and_their_order_traps() {
    let eq = vec![
        set(0, 0, 1),
        set(1, 1, 1),
        compare(3, PtrCompareOp::Eq, 0, 1),
        flag(0, 3),
    ];
    assert_eq!(run(&kernel(eq)).unwrap(), [0; 5]);
    let lt = vec![
        set(0, 0, 1),
        set(1, 1, 1),
        compare(3, PtrCompareOp::Lt, 0, 1),
    ];
    assert!(run(&kernel(lt)).is_err());
}

#[test]
fn a_comparison_needs_two_set_pointers_of_one_element_type() {
    // not a pointer
    let k = kernel(vec![set(0, 0, 0), compare(3, PtrCompareOp::Eq, 0, 3)]);
    assert!(
        matches!(check_kernel(&k), Err(KernelError::Pointer { .. })),
        "{:?}",
        check_kernel(&k)
    );
    // another element type
    let mut k = kernel(vec![set(0, 0, 0), compare(3, PtrCompareOp::Eq, 0, 2)]);
    k.locals[2] = LocalDecl::pointer(ElementKind::F32, MemorySpace::Global);
    assert!(check_kernel(&k).is_err());
    // read before it is set
    let k = kernel(vec![set(0, 0, 0), compare(3, PtrCompareOp::Eq, 0, 1)]);
    assert!(check_kernel(&k).is_err());
}

/// Each refusal in its own words: the element types, and either side not yet set (the left one is as much a read as the
/// right one).
#[test]
fn each_comparison_rule_refuses_in_its_own_words() {
    let mut k = kernel(vec![set(0, 0, 0), compare(3, PtrCompareOp::Eq, 0, 2)]);
    k.locals[2] = LocalDecl::pointer(ElementKind::F32, MemorySpace::Global);
    assert!(
        matches!(
            check_kernel(&k),
            Err(KernelError::Pointer { local: 2, why }) if why.contains("another element type")
        ),
        "{:?}",
        check_kernel(&k)
    );
    let unset_left = kernel(vec![set(0, 0, 0), compare(3, PtrCompareOp::Eq, 1, 0)]);
    assert_eq!(
        check_kernel(&unset_left),
        Err(KernelError::UseBeforeLet { local: 1 })
    );
    let unset_right = kernel(vec![set(0, 0, 0), compare(3, PtrCompareOp::Eq, 0, 1)]);
    assert_eq!(
        check_kernel(&unset_right),
        Err(KernelError::UseBeforeLet { local: 1 })
    );
}

/// Pointers into two allocations never compare equal, at any offset; into one, by offset.
#[test]
fn pointers_into_two_allocations_are_not_equal() {
    use unpopped::exec::{AllocDecl, Extent};
    use unpopped::kernel::{PtrBase as B, PtrExpr as E};
    let at_alloc = |local, alloc| Stmt::SetPtr {
        local,
        value: E::Base {
            base: B::Alloc(alloc),
            index: n(0),
        },
    };
    let body = vec![
        at_alloc(0, 0),
        at_alloc(1, 1),
        at_alloc(2, 0),
        compare(3, PtrCompareOp::Eq, 0, 1),
        compare(4, PtrCompareOp::Eq, 0, 2),
        flag(0, 3),
        flag(1, 4),
    ];
    let mut k = kernel(body);
    for l in 0..3 {
        k.locals[l] = LocalDecl::pointer(U32, MemorySpace::Shared);
    }
    k.allocs = vec![
        AllocDecl::new("a", MemorySpace::Shared, U32, Extent::Static(4)),
        AllocDecl::new("b", MemorySpace::Shared, U32, Extent::Static(4)),
    ];
    assert_eq!(run(&k), Ok(vec![0, 1, 0, 0, 0]));
}
