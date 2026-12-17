// SPDX-License-Identifier: MIT OR Apache-2.0
//! **What a pointer comparison calls "the same memory"** (`Stmt::PtrCompare`, `docs/design-pointer-group.md` piece 1, and the
//! memory key the cluster-shared space added): two buffer parameters passed the same caller buffer name one memory; a pointer into
//! another block's copy of an allocation is neither the allocation itself, nor the copy of another rank, nor the copy of another
//! allocation. `==` over any pair of different memories is false at the same offset; over one memory it is true.

#[allow(
    dead_code,
    reason = "the shared fixture also holds the kernels of other tests"
)]
#[path = "support/cluster_peer.rs"]
mod fixture;

use fixture::{I32, N, at, c, cluster_barrier, gid, kernel, launch, rank, store, thread};
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, PtrBase, PtrCompareOp,
    PtrExpr, Stmt,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::{run_launch, run_launch_module};
use unpopped_vocab::ElementKind;

const SH: MemorySpace = MemorySpace::Shared;
const CL: MemorySpace = MemorySpace::ClusterShared;

fn buffer(vals: &[i32]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(
        I32,
        vec![vals.len() as i64],
        vec![1],
        vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    ))
}

fn words(a: &KernelArg) -> Vec<i32> {
    let KernelArg::Buffer(b) = a else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn flag_store(place: Place, flag: u32) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Local(flag),
        then: Block(vec![store(place, c(1))]),
        els: Block(vec![]),
    }
}

/// A pointer local `local` at `sh[threadIdx]` of allocation `alloc` of this block.
fn here(local: u32, alloc: u32) -> Stmt {
    Stmt::SetPtr {
        local,
        value: PtrExpr::Base {
            base: PtrBase::Alloc(alloc),
            index: thread(),
        },
    }
}

/// A cluster-shared pointer `local` at the same element in the block of cluster rank `rank`, from the `Shared` pointer `from`.
fn there(local: u32, from: u32, rank: ScalarExpr) -> Stmt {
    Stmt::SetPtr {
        local,
        value: PtrExpr::Peer { from, rank },
    }
}

/// Run `setup`, then `out[gid] = 1` when `Eq` of pointer locals `lhs` and `rhs` holds. Locals: 0 and 1 `Shared` pointers (allocations 0
/// and 1), 2, 3 and 4 `ClusterShared` pointers, 5 the `Bool`.
fn eq_of(setup: Vec<Stmt>, lhs: u32, rhs: u32) -> Vec<i32> {
    let mut body = setup;
    body.push(cluster_barrier());
    body.push(Stmt::PtrCompare {
        local: 5,
        op: PtrCompareOp::Eq,
        lhs,
        rhs,
    });
    body.push(flag_store(at(1, gid()), 5));
    let mut k = kernel("ptr_keys", launch(), 0, body);
    k.locals = vec![
        LocalDecl::pointer(I32, SH),
        LocalDecl::pointer(I32, SH),
        LocalDecl::pointer(I32, CL),
        LocalDecl::pointer(I32, CL),
        LocalDecl::pointer(I32, CL),
        LocalDecl::scalar(ElementKind::Bool),
    ];
    k.allocs
        .push(AllocDecl::new("sh2", SH, I32, Extent::Static(4)));
    let mut args = vec![buffer(&[0; N]), buffer(&[0; N])];
    run_launch(&k, &mut args).expect("runs");
    words(&args[1])
}

#[test]
fn a_pointer_into_a_peer_copy_is_not_the_allocation_itself_even_for_the_blocks_own_rank() {
    // local 2 is the copy of the rank this block has: still the cluster-shared view, not the allocation
    let own = eq_of(vec![here(0, 0), there(2, 0, rank())], 0, 2);
    assert_eq!(own, vec![0; N]);
}

#[test]
fn peer_pointers_of_different_ranks_or_different_allocations_are_different_memories() {
    // the same allocation and offset in rank 0 and in rank 1
    let ranks = eq_of(vec![here(0, 0), there(2, 0, c(0)), there(3, 0, c(1))], 2, 3);
    assert_eq!(ranks, vec![0; N]);
    // the same rank and offset in allocation 0 and in allocation 1
    let allocs = eq_of(
        vec![here(0, 0), here(1, 1), there(2, 0, c(0)), there(3, 1, c(0))],
        2,
        3,
    );
    assert_eq!(allocs, vec![0; N]);
    // the control: rank 0 of allocation 0 twice is one memory at one offset
    let same = eq_of(vec![here(0, 0), there(2, 0, c(0)), there(3, 0, c(0))], 2, 3);
    assert_eq!(same, vec![1; N]);
}

/// `cmp(a, b, o)`: pointers at element 0 of `a` and of `b` compared for `==`; `o[0] = 1` when they are equal.
fn cmp_callee() -> KernelFn {
    let p = LocalDecl::pointer(I32, MemorySpace::Global);
    let at0 = |local, buffer| Stmt::SetPtr {
        local,
        value: PtrExpr::Base {
            base: PtrBase::Buffer(buffer),
            index: c(0),
        },
    };
    KernelFn::new(
        "cmp",
        I32,
        vec![
            Param::buffer("a", I32, BufferRole::Read, Some(1)),
            Param::buffer("b", I32, BufferRole::Read, Some(1)),
            Param::buffer("o", I32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![p, p, LocalDecl::scalar(ElementKind::Bool)],
        Block(vec![
            at0(0, 0),
            at0(1, 1),
            Stmt::PtrCompare {
                local: 2,
                op: PtrCompareOp::Eq,
                lhs: 0,
                rhs: 1,
            },
            flag_store(at(2, c(0)), 2),
        ]),
    )
}

/// The entry passes `x` (buffer 0) and `y` (buffer 1) to `cmp` as `a` and `b`, and `out` (buffer 2).
fn compared(a: u32, b: u32) -> i32 {
    let entry = KernelFn::new(
        "main",
        I32,
        vec![
            Param::buffer("x", I32, BufferRole::Read, Some(1)),
            Param::buffer("y", I32, BufferRole::Read, Some(1)),
            Param::buffer("out", I32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![],
        Block(vec![Stmt::Call {
            callee: 1,
            args: vec![CallArg::Buffer(a), CallArg::Buffer(b), CallArg::Buffer(2)],
            result: None,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let m = Module::new(vec![entry, cmp_callee()]);
    let mut args = vec![buffer(&[5, 6]), buffer(&[5, 6]), buffer(&[0])];
    run_launch_module(&m, 0, &mut args).expect("runs");
    words(&args[2])[0]
}

#[test]
fn two_parameters_passed_the_same_buffer_compare_equal_and_two_buffers_do_not() {
    assert_eq!(compared(0, 0), 1, "one buffer under two names");
    assert_eq!(compared(1, 1), 1, "the other buffer under two names");
    assert_eq!(compared(0, 1), 0, "two buffers with the same contents");
}

/// `out[0..4]` = `<` of offsets (1, 3), (3, 1), `==` of (2, 2) and (1, 2), over a buffer of element type `t`.
fn offsets_over(t: ElementKind) -> Result<Vec<i32>, String> {
    let ptr = |local, index: i64| Stmt::SetPtr {
        local,
        value: PtrExpr::Base {
            base: PtrBase::Buffer(0),
            index: c(index),
        },
    };
    let cmp = |local, op, lhs, rhs| Stmt::PtrCompare {
        local,
        op,
        lhs,
        rhs,
    };
    let at_out = |i: i64| at(1, c(i));
    let mut body = vec![ptr(0, 1), ptr(1, 3), ptr(2, 2), ptr(3, 2), ptr(4, 1)];
    body.extend([
        cmp(5, PtrCompareOp::Lt, 0, 1),
        cmp(6, PtrCompareOp::Lt, 1, 0),
        cmp(7, PtrCompareOp::Eq, 2, 3),
        cmp(8, PtrCompareOp::Eq, 4, 2),
    ]);
    body.extend((0..4).map(|i| flag_store(at_out(i), 5 + i as u32)));
    let mut locals: Vec<_> = (0..5)
        .map(|_| LocalDecl::pointer(t, MemorySpace::Global))
        .collect();
    locals.extend((0..4).map(|_| LocalDecl::scalar(ElementKind::Bool)));
    let k = KernelFn::new(
        "offsets",
        I32,
        vec![
            Param::buffer("x", t, BufferRole::Read, Some(1)),
            Param::buffer("out", I32, BufferRole::ReadWrite, Some(1)),
        ],
        locals,
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    unpopped::kernel::check_kernel(&k).map_err(|e| format!("{e:?}"))?;
    let x = TypedBuffer::new(t, vec![8], vec![1], vec![0; 8]);
    let mut args = vec![KernelArg::Buffer(x), buffer(&[0; 4])];
    run_launch(&k, &mut args).map_err(|e| format!("{e:?}"))?;
    Ok(words(&args[1]))
}

#[test]
fn pointers_to_two_byte_elements_compare_by_element_not_by_byte() {
    // 1 < 3 and not 3 < 1, 2 == 2, 1 != 2: the element offset, whatever the element's width
    for t in [
        ElementKind::F16,
        ElementKind::Bf16,
        ElementKind::U16,
        ElementKind::I16,
    ] {
        assert_eq!(offsets_over(t), Ok(vec![1, 0, 1, 0]), "{t:?}");
    }
}

#[test]
fn pointers_to_one_byte_elements_compare_by_element_and_four_bit_ones_are_refused_by_name() {
    for t in [ElementKind::U8, ElementKind::I8] {
        assert_eq!(offsets_over(t), Ok(vec![1, 0, 1, 0]), "{t:?}");
    }
    // a sub-byte element has no pointer to compare: the checker refuses it by name
    for t in [ElementKind::U4, ElementKind::I4] {
        let e = offsets_over(t).expect_err("a sub-byte pointee");
        assert!(
            e.contains("a scalar of a whole number of bytes"),
            "{t:?}: {e}"
        );
    }
}
