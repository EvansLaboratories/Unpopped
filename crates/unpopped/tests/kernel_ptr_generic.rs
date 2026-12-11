// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A pointer whose memory kind is decided at run time** (ROADMAP U87): a `MemorySpace::Generic` pointer local. The
//! buffer holds `10 + i` and the shared array `200 + i`, so reading the wrong memory shows in the value.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, PtrBase, PtrExpr, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const I32: ElementKind = ElementKind::I32;

fn n(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn set(local: u32, value: PtrExpr) -> Stmt {
    Stmt::SetPtr { local, value }
}

fn base(base: PtrBase) -> PtrExpr {
    PtrExpr::Base { base, index: n(0) }
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![tid()],
    }
}

fn mine(local: u32) -> Place {
    Place::Ptr {
        local,
        offset: tid(),
    }
}

/// Fill `shared[tid] = 200 + tid`; thread 0 then points local 2 at `shared`, every other thread at the buffer `a`;
/// `out[tid] = *(p + tid)`.
fn kernel() -> KernelFn {
    let value = LocalDecl::scalar(U32);
    KernelFn::new(
        "generic",
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::Read, Some(1)),
            Param::buffer("seed", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![
            LocalDecl::pointer(U32, MemorySpace::Global),
            LocalDecl::pointer(U32, MemorySpace::Shared),
            LocalDecl::pointer(U32, MemorySpace::Generic),
            value,
            value,
        ],
        Block(body()),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "t",
        MemorySpace::Shared,
        U32,
        Extent::Static(4),
    )])
}

fn body() -> Vec<Stmt> {
    let fill = Stmt::Store {
        place: Place::Alloc {
            alloc: 0,
            index: tid(),
        },
        value: ScalarExpr::Local(4),
    };
    vec![
        Stmt::Load {
            local: 4,
            place: at(1),
        },
        fill,
        Stmt::barrier(Scope::Block),
        set(0, base(PtrBase::Buffer(0))),
        set(1, base(PtrBase::Alloc(0))),
        set(
            2,
            PtrExpr::Select {
                cond: tid(),
                then: 0,
                els: 1,
            },
        ),
        Stmt::Load {
            local: 3,
            place: mine(2),
        },
        Stmt::Store {
            place: at(2),
            value: ScalarExpr::Local(3),
        },
    ]
}

fn run(k: &KernelFn) -> Vec<u8> {
    check_kernel(k).unwrap();
    let buf = |v: &[u32]| KernelArg::Buffer(TypedBuffer::from_u32(&[4], v));
    let mut args = vec![
        buf(&[10, 11, 12, 13]),
        buf(&[200, 201, 202, 203]),
        buf(&[0; 4]),
    ];
    run_launch(k, &mut args).unwrap();
    let KernelArg::Buffer(o) = &args[2] else {
        unreachable!("a buffer")
    };
    o.bytes.clone()
}

fn words(w: [u32; 4]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn each_thread_reads_the_memory_its_pointer_landed_in() {
    assert_eq!(run(&kernel()), words([200, 11, 12, 13]));
}

#[test]
fn swapping_the_arms_changes_every_value() {
    let mut k = kernel();
    k.body.0[5] = set(
        2,
        PtrExpr::Select {
            cond: tid(),
            then: 1,
            els: 0,
        },
    );
    assert_eq!(run(&k), words([10, 201, 202, 203]));
}

#[test]
fn a_generic_pointer_is_also_set_straight_from_a_base() {
    let mut k = kernel();
    k.body.0[5] = set(2, base(PtrBase::Alloc(0)));
    assert_eq!(run(&k), words([200, 201, 202, 203]));
}

#[test]
fn a_pointer_of_one_space_is_not_set_from_a_generic_one() {
    let mut k = kernel();
    k.body
        .0
        .insert(6, set(0, PtrExpr::Offset { from: 2, by: n(0) }));
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::Pointer { local: 0, .. })
    ));
}

#[test]
fn a_store_is_refused_if_any_memory_it_may_reach_is_read_only() {
    let mut k = kernel();
    k.body.0.push(Stmt::Store {
        place: mine(2),
        value: ScalarExpr::ConstInt(1, U32),
    });
    // local 2 may name `a`, which is Read
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::Pointer { local: 2, .. })
    ));
}

#[test]
fn nothing_is_allocated_in_the_generic_space() {
    let mut k = kernel();
    k.allocs.push(AllocDecl::new(
        "g",
        MemorySpace::Generic,
        U32,
        Extent::Static(4),
    ));
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::AllocSpace { alloc: 1 })
    ));
}
