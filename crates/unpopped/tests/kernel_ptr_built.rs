// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Pointers built inside a kernel** (ROADMAP U104, `docs/design-u9c-place-ptr.md` section 13): a per-thread array of
//! pointers, and pointer and integer conversion. `a[i] = 10 + i` and `b[i] = 100 + i`, so a wrong base or a wrong
//! offset shows in the value read.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, PtrBase,
    PtrExpr, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const I32: ElementKind = ElementKind::I32;
const U64: ElementKind = ElementKind::U64;
const SPACE: MemorySpace = MemorySpace::Global;

/// Locals: pointers 0..=2, a two-element pointer array 3, `u64` values 4..=6, a `u32` value 7.
const ARRAY: u32 = 3;
const ADDR: u32 = 4;
const OTHER: u32 = 5;
const DIFF: u32 = 6;
const VALUE: u32 = 7;

fn n(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn wide(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U64)
}

fn local(l: u32) -> ScalarExpr {
    ScalarExpr::Local(l)
}

fn set(local: u32, value: PtrExpr) -> Stmt {
    Stmt::SetPtr { local, value }
}

fn base(local: u32, buffer: u32, index: i64) -> Stmt {
    set(
        local,
        PtrExpr::Base {
            base: PtrBase::Buffer(buffer),
            index: n(index),
        },
    )
}

fn keep(index: i64, from: u32) -> Stmt {
    Stmt::StorePtr {
        array: ARRAY,
        index: n(index),
        from,
    }
}

fn take(local: u32, index: i64) -> Stmt {
    set(
        local,
        PtrExpr::Element {
            array: ARRAY,
            index: n(index),
        },
    )
}

fn to_int(into: u32, from: u32) -> Stmt {
    Stmt::PtrToInt { local: into, from }
}

fn from_int(local: u32, value: ScalarExpr) -> Stmt {
    set(local, PtrExpr::FromInt { value })
}

fn plus(a: ScalarExpr, b: i128) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(wide(b)))
}

fn out(i: i64) -> Place {
    Place::Logical {
        buffer: 2,
        coords: vec![n(i)],
    }
}

fn via(local: u32) -> Place {
    Place::Ptr {
        local,
        offset: n(0),
    }
}

/// `out(i) = *ptr`, in its own block so the value local can be declared again.
fn read_to(i: i64, ptr: u32) -> Stmt {
    Stmt::If {
        cond: n(1),
        then: Block(vec![
            Stmt::Load {
                local: VALUE,
                place: via(ptr),
            },
            Stmt::Store {
                place: out(i),
                value: local(VALUE),
            },
        ]),
        els: Block(vec![]),
    }
}

/// Parameters `a` (Read), `b` (Read), `out` (ReadWrite).
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let p = LocalDecl::pointer(U32, SPACE);
    let w = LocalDecl::scalar(U64);
    KernelFn::new(
        "built",
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::Read, Some(1)),
            Param::buffer("b", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![
            p,
            p,
            p,
            LocalDecl::pointer_array(U32, SPACE, 2),
            w,
            w,
            w,
            LocalDecl::scalar(U32),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn) -> Result<Vec<u32>, KernelTrap> {
    check_kernel(k).map_err(KernelTrap::Malformed)?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_u32(&[4], &[10, 11, 12, 13])),
        KernelArg::Buffer(TypedBuffer::from_u32(&[4], &[100, 101, 102, 103])),
        KernelArg::Buffer(TypedBuffer::from_u32(&[4], &[0, 0, 0, 0])),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(o) = &args[2] else {
        unreachable!("a buffer")
    };
    Ok(o.bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn trap_of(body: Vec<Stmt>) -> String {
    format!("{:?}", run(&kernel(body)).expect_err("must trap"))
}

fn refusal(k: &KernelFn) -> String {
    match check_kernel(k) {
        Err(KernelError::Pointer { why, .. }) => why.to_string(),
        other => panic!("expected a pointer refusal, got {other:?}"),
    }
}

#[test]
fn an_array_element_keeps_its_own_base_and_offset_across_a_barrier() {
    let body = vec![
        base(0, 0, 2),
        base(1, 1, 1),
        keep(0, 0),
        keep(1, 1),
        // moving the source afterwards does not move the stored pointer
        set(0, PtrExpr::Offset { from: 0, by: n(1) }),
        Stmt::Barrier {
            scope: Scope::Block,
            kind: BarrierKind::Full,
        },
        take(2, 1),
        read_to(0, 2),
        take(2, 0),
        read_to(1, 2),
        read_to(2, 0),
    ];
    assert_eq!(run(&kernel(body)), Ok(vec![101, 12, 13, 0]));
}

#[test]
fn an_address_moves_by_bytes_and_differs_by_the_byte_distance() {
    let body = vec![
        base(0, 0, 1),
        base(1, 0, 3),
        to_int(ADDR, 0),
        to_int(OTHER, 1),
        Stmt::Let {
            local: DIFF,
            init: ScalarExpr::Sub(Box::new(local(OTHER)), Box::new(local(ADDR))),
        },
        // the distance between `a + 3` and `a + 1`, added back to the first, names `a + 3`
        from_int(
            2,
            ScalarExpr::Add(Box::new(local(ADDR)), Box::new(local(DIFF))),
        ),
        read_to(0, 2),
        from_int(2, plus(local(ADDR), 8)),
        read_to(1, 2),
    ];
    assert_eq!(run(&kernel(body)), Ok(vec![13, 13, 0, 0]));
}

#[test]
fn an_element_never_stored_or_out_of_range_traps() {
    let unset = trap_of(vec![take(0, 1)]);
    assert!(unset.contains("read before it is stored"), "{unset}");
    for i in [-1, 2] {
        let t = trap_of(vec![base(0, 0, 0), keep(i, 0)]);
        assert!(t.contains("out of its length"), "{i}: {t}");
    }
}

#[test]
fn an_integer_that_names_nothing_or_splits_an_element_traps() {
    let zero = trap_of(vec![from_int(0, wide(0))]);
    assert!(zero.contains("names no memory"), "{zero}");
    let split = trap_of(vec![
        base(0, 0, 0),
        to_int(ADDR, 0),
        from_int(1, plus(local(ADDR), 2)),
    ]);
    assert!(split.contains("not a multiple"), "{split}");
}

#[test]
fn a_pointer_from_an_integer_keeps_its_buffers_role() {
    // the checker cannot know which buffer the integer names, so the interpreter applies the role
    let t = trap_of(vec![
        base(0, 0, 0),
        to_int(ADDR, 0),
        from_int(1, local(ADDR)),
        Stmt::Store {
            place: via(1),
            value: ScalarExpr::ConstInt(7, U32),
        },
    ]);
    assert!(t.contains("does not allow"), "{t}");
}

fn shared_slot() -> Place {
    Place::Alloc {
        alloc: 1,
        index: n(0),
    }
}

/// Convert the published address and copy the element behind it to `out(0)`.
fn read_published() -> Vec<Stmt> {
    vec![
        Stmt::Load {
            local: OTHER,
            place: shared_slot(),
        },
        from_int(1, local(OTHER)),
        Stmt::Load {
            local: VALUE,
            place: via(1),
        },
        Stmt::Store {
            place: out(0),
            value: local(VALUE),
        },
    ]
}

/// Store a value in this thread's `Private` element and take its address into `ADDR`.
fn own_private_address() -> Vec<Stmt> {
    vec![
        Stmt::Store {
            place: Place::Alloc {
                alloc: 0,
                index: n(0),
            },
            value: ScalarExpr::ConstInt(5, U32),
        },
        set(
            0,
            PtrExpr::Base {
                base: PtrBase::Alloc(0),
                index: n(0),
            },
        ),
        to_int(ADDR, 0),
    ]
}

/// Thread 0 publishes the address of its own `Private` element; thread `reader` converts it after the barrier.
fn publishing_kernel(reader: i64) -> KernelFn {
    let id = ScalarExpr::Exec(unpopped::exec::ExecId::ThreadIdx(0));
    let mut body = own_private_address();
    body.extend([
        // thread 0 takes the `els` arm of an `If` on the thread id
        Stmt::If {
            cond: id.clone(),
            then: Block(vec![]),
            els: Block(vec![Stmt::Store {
                place: shared_slot(),
                value: local(ADDR),
            }]),
        },
        Stmt::Barrier {
            scope: Scope::Block,
            kind: BarrierKind::Full,
        },
        Stmt::If {
            cond: id.clone(),
            then: Block(if reader == 1 {
                read_published()
            } else {
                vec![]
            }),
            els: Block(if reader == 0 {
                read_published()
            } else {
                vec![]
            }),
        },
    ]);
    let p = LocalDecl::pointer(U32, MemorySpace::Private);
    let mut k = kernel(body)
        .with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]))
        .with_allocs(vec![
            AllocDecl::new("t", MemorySpace::Private, U32, Extent::Static(1)),
            AllocDecl::new("s", MemorySpace::Shared, U64, Extent::Static(1)),
        ]);
    k.locals[0] = p;
    k.locals[1] = p;
    k
}

#[test]
fn another_threads_private_memory_is_not_named_by_its_address() {
    assert_eq!(run(&publishing_kernel(0)), Ok(vec![5, 0, 0, 0]));
    let other = format!("{:?}", run(&publishing_kernel(1)).expect_err("must trap"));
    assert!(other.contains("names no memory"), "{other}");
}

#[test]
fn the_checker_refuses_an_array_used_as_a_pointer_and_the_reverse() {
    let as_pointer = kernel(vec![read_to(0, ARRAY)]);
    assert!(
        refusal(&as_pointer).contains("used as one pointer"),
        "{}",
        refusal(&as_pointer)
    );
    let into_scalar_pointer = kernel(vec![
        base(0, 0, 0),
        Stmt::StorePtr {
            array: 1,
            index: n(0),
            from: 0,
        },
    ]);
    assert!(refusal(&into_scalar_pointer).contains("not declared as a pointer array"));
}

#[test]
fn an_array_takes_only_pointers_of_its_pointee_and_space() {
    let mut k = kernel(vec![base(0, 0, 0), keep(0, 0)]);
    k.locals[ARRAY as usize] = LocalDecl::pointer_array(I32, SPACE, 2);
    assert!(refusal(&k).contains("another pointee element or memory space"));
    k.locals[ARRAY as usize] = LocalDecl::pointer_array(U32, MemorySpace::Shared, 2);
    assert!(refusal(&k).contains("another pointee element or memory space"));
    k.locals[ARRAY as usize] = LocalDecl::pointer_array(U32, MemorySpace::Generic, 2);
    assert_eq!(check_kernel(&k), Ok(()));
    // and a `Global` pointer does not take a `Generic` element
    k.body.0.push(take(1, 0));
    assert!(refusal(&k).contains("another pointee element or memory space"));
}

#[test]
fn a_store_through_an_element_that_may_be_read_only_is_refused() {
    let k = kernel(vec![
        base(0, 0, 0),
        base(1, 2, 0),
        keep(0, 0),
        keep(1, 1),
        take(2, 1),
        Stmt::Store {
            place: via(2),
            value: ScalarExpr::ConstInt(7, U32),
        },
    ]);
    assert!(
        check_kernel(&k).is_err(),
        "element 0 may be the Read buffer"
    );
}
