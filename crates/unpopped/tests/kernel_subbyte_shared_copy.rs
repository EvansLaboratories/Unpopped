// SPDX-License-Identifier: MIT OR Apache-2.0
//! A copy into a `Shared` allocation of a sub-byte element (ROADMAP U9e): `CopyAsync` and `CopyBulk` move whole bytes, so their
//! first destination element must start a byte, or two copies could share one. The checker takes an index that is, by its form, a
//! multiple of the elements in a byte (a constant, a product with such a multiple, a sum of two) and refuses any other, each with
//! an accepted control beside it.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, CacheHint, KernelError, KernelFn, Param, Place, Stmt, check_kernel,
};
use unpopped_vocab::ElementKind::{self, B1, I4, I32, U32, U64};

fn cu(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn alloc(index: ScalarExpr, a: u32) -> Place {
    Place::Alloc { alloc: a, index }
}

fn src() -> Place {
    src_at(cu(0))
}

fn src_at(index: ScalarExpr) -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![index],
    }
}

/// `k(src: elem read)` with a 256-element `Shared` array of `elem` (alloc 0) and a 64-bit barrier word (alloc 1).
fn kernel(elem: ElementKind, st: Stmt) -> KernelFn {
    KernelFn::new(
        "k",
        I32,
        vec![Param::buffer("src", elem, BufferRole::Read, Some(1))],
        vec![],
        Block(vec![st]),
    )
    .with_allocs(vec![
        AllocDecl::new("s", MemorySpace::Shared, elem, Extent::Static(256)),
        AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
    ])
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
}

fn async_copy(elem: ElementKind, index: ScalarExpr, elems: u32) -> Result<(), KernelError> {
    let st = Stmt::CopyAsync {
        valid: None,
        cache: CacheHint::Auto,
        l2_prefetch: None,
        dst: alloc(index, 0),
        src: src(),
        elems,
    };
    check_kernel(&kernel(elem, st))
}

fn bulk_copy(elem: ElementKind, index: ScalarExpr, elems: u32) -> Result<(), KernelError> {
    let st = Stmt::CopyBulk {
        dst: alloc(index, 0),
        src: src(),
        elems,
        bar: alloc(cu(0), 1),
    };
    check_kernel(&kernel(elem, st))
}

fn mid_byte(r: &Result<(), KernelError>) -> bool {
    matches!(r, Err(KernelError::AsyncUnsupported { what }) if what.contains("whole byte"))
        || matches!(r, Err(e) if format!("{e:?}").contains("whole byte"))
}

#[test]
fn an_async_copy_into_a_sub_byte_array_must_start_a_byte() {
    // I4: two elements to a byte; eight of them are four bytes
    assert_eq!(async_copy(I4, cu(0), 8), Ok(()));
    assert_eq!(async_copy(I4, cu(2), 8), Ok(()));
    assert!(mid_byte(&async_copy(I4, cu(1), 8)));
    assert!(mid_byte(&async_copy(I4, cu(7), 8)));
    // B1: eight to a byte; thirty-two of them are four bytes
    assert_eq!(async_copy(B1, cu(8), 32), Ok(()));
    assert!(mid_byte(&async_copy(B1, cu(4), 32)));
    // by form: a thread's own row of eight elements starts a byte, a bare thread index does not
    assert_eq!(async_copy(I4, mul(tid(), cu(8)), 8), Ok(()));
    assert_eq!(async_copy(I4, add(mul(tid(), cu(8)), cu(2)), 8), Ok(()));
    assert!(mid_byte(&async_copy(I4, tid(), 8)));
    assert!(mid_byte(&async_copy(I4, add(mul(tid(), cu(8)), cu(1)), 8)));
}

#[test]
fn a_whole_byte_element_has_no_such_rule() {
    // control: the same odd index into an element of 8 bits or more is not a shared byte
    assert_eq!(async_copy(ElementKind::U8, cu(1), 4), Ok(()));
    assert_eq!(async_copy(I32, tid(), 1), Ok(()));
}

#[test]
fn a_bulk_copy_into_a_sub_byte_array_must_start_a_byte() {
    // sixteen bytes: 32 elements of I4
    assert_eq!(bulk_copy(I4, cu(0), 32), Ok(()));
    assert_eq!(bulk_copy(I4, mul(tid(), cu(32)), 32), Ok(()));
    assert!(mid_byte(&bulk_copy(I4, cu(1), 32)));
    assert!(mid_byte(&bulk_copy(I4, tid(), 32)));
}

fn async_from(elem: ElementKind, source: Place, elems: u32) -> Result<(), KernelError> {
    let st = Stmt::CopyAsync {
        valid: None,
        cache: CacheHint::Auto,
        l2_prefetch: None,
        dst: alloc(cu(0), 0),
        src: source,
        elems,
    };
    check_kernel(&kernel(elem, st))
}

fn bulk_from(elem: ElementKind, source: Place, elems: u32) -> Result<(), KernelError> {
    let st = Stmt::CopyBulk {
        dst: alloc(cu(0), 0),
        src: source,
        elems,
        bar: alloc(cu(0), 1),
    };
    check_kernel(&kernel(elem, st))
}

#[test]
fn a_copy_out_of_a_sub_byte_buffer_must_start_a_byte() {
    // source index 1, destination index 0
    assert!(mid_byte(&async_from(I4, src_at(cu(1)), 8)));
    assert!(mid_byte(&async_from(I4, src_at(tid()), 8)));
    assert!(mid_byte(&async_from(B1, src_at(cu(4)), 32)));
    assert!(mid_byte(&bulk_from(I4, src_at(cu(1)), 32)));
    assert!(mid_byte(&bulk_from(I4, src_at(tid()), 32)));
    // controls: a source that starts a byte
    assert_eq!(async_from(I4, src_at(cu(2)), 8), Ok(()));
    assert_eq!(async_from(I4, src_at(mul(tid(), cu(8))), 8), Ok(()));
    assert_eq!(async_from(B1, src_at(cu(8)), 32), Ok(()));
    assert_eq!(bulk_from(I4, src_at(mul(tid(), cu(32))), 32), Ok(()));
    // an element of 8 bits or more has no such rule
    assert_eq!(async_from(ElementKind::U8, src_at(cu(1)), 4), Ok(()));
}
