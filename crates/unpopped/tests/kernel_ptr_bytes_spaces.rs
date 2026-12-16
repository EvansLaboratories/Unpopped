// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Place::PtrBytes` in the spaces other than a global buffer** (ROADMAP U107): a pointer into a `Shared` allocation reads at
//! its own position scaled by its pointee, plus the byte offset as written; a pointer into another block's shared memory is
//! refused by name rather than read. The expected values are computed from the byte layout, not from the oracle.

#[allow(
    dead_code,
    reason = "the shared fixture also holds the kernels of other tests"
)]
#[path = "support/cluster_peer.rs"]
mod fixture;

use fixture::{
    I32, N, at, cluster_barrier, gid, kernel, launch, load, local, other, sh, store, thread,
};
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, PtrBase, PtrExpr, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, U16, U32};

fn k(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, ElementKind::I64)
}

/// One thread: `t[0] = 0xDDDDCCCC; t[1] = 0xBBBBAAAA`, a `U32` pointer at `t[start]`, a `U16` read `byte_offset` bytes past
/// it, written to `out[0]`.
fn shared_kernel(start: i128, byte_offset: i128) -> KernelFn {
    let mut kernel = KernelFn::new(
        "ptr_bytes_shared",
        U32,
        vec![Param::buffer("out", U16, BufferRole::Write, Some(1))],
        vec![
            LocalDecl::pointer(U32, MemorySpace::Shared),
            LocalDecl::scalar(U16),
        ],
        Block(shared_body(start, byte_offset)),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    kernel.allocs = vec![AllocDecl::new(
        "t",
        MemorySpace::Shared,
        U32,
        Extent::Static(4),
    )];
    kernel
}

fn shared_body(start: i128, byte_offset: i128) -> Vec<Stmt> {
    let word = |i: i128, v: i128| Stmt::Store {
        place: Place::Alloc {
            alloc: 0,
            index: ScalarExpr::ConstInt(i, U32),
        },
        value: ScalarExpr::ConstInt(v, U32),
    };
    vec![
        word(0, 0xDDDD_CCCC),
        word(1, 0xBBBB_AAAA),
        Stmt::SetPtr {
            local: 0,
            value: PtrExpr::Base {
                base: PtrBase::Alloc(0),
                index: k(start),
            },
        },
        Stmt::Load {
            local: 1,
            place: Place::PtrBytes {
                local: 0,
                byte_offset: k(byte_offset),
                elem: U16,
            },
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![k(0)],
            },
            value: ScalarExpr::Local(1),
        },
    ]
}

fn run_shared(start: i128, byte_offset: i128) -> Result<u32, KernelTrap> {
    let kernel = shared_kernel(start, byte_offset);
    assert_eq!(check_kernel(&kernel), Ok(()));
    let mut args = [KernelArg::Buffer(TypedBuffer::new(
        U16,
        vec![1],
        vec![1],
        vec![0; 2],
    ))];
    run_launch(&kernel, &mut args)?;
    let KernelArg::Buffer(o) = &args[0] else {
        unreachable!("a buffer")
    };
    Ok(u32::from(u16::from_le_bytes(
        o.bytes[..2].try_into().unwrap(),
    )))
}

#[test]
fn a_shared_pointer_reads_at_its_scaled_position_plus_the_byte_offset() {
    // `t` is the bytes CC CC DD DD AA AA BB BB; a `U32` pointer at element 1 is at byte 4
    assert_eq!(run_shared(1, 2).unwrap(), 0xBBBB, "byte 4 + 2");
    assert_eq!(run_shared(1, 0).unwrap(), 0xAAAA, "byte 4 + 0");
    assert_eq!(run_shared(0, 2).unwrap(), 0xDDDD, "byte 0 + 2");
    assert_eq!(run_shared(0, 0).unwrap(), 0xCCCC, "byte 0 + 0");
}

#[test]
fn a_shared_read_past_the_allocation_or_misaligned_is_a_trap() {
    assert!(run_shared(1, 12).is_err(), "bytes 16..18 of 16");
    assert!(run_shared(0, 1).is_err(), "a 2-byte read at byte 1");
}

/// A cluster-shared pointer names another block's memory: a byte read through it is refused by name, never read as this block's.
#[test]
fn a_byte_read_through_a_cluster_shared_pointer_is_refused_by_name() {
    let mut body = vec![load(0, at(0, gid())), store(sh(thread()), local(0))];
    body.push(Stmt::SetPtr {
        local: 2,
        value: PtrExpr::Base {
            base: PtrBase::Alloc(0),
            index: thread(),
        },
    });
    body.push(Stmt::SetPtr {
        local: 3,
        value: PtrExpr::Peer {
            from: 2,
            rank: other(),
        },
    });
    body.push(cluster_barrier());
    body.push(Stmt::Load {
        local: 1,
        place: Place::PtrBytes {
            local: 3,
            byte_offset: k(0),
            elem: I32,
        },
    });
    body.push(store(at(1, gid()), local(1)));
    let mut kernel = kernel("peer_bytes", launch(), 2, body);
    kernel
        .locals
        .push(LocalDecl::pointer(I32, MemorySpace::Shared));
    kernel
        .locals
        .push(LocalDecl::pointer(I32, MemorySpace::ClusterShared));
    let inp: Vec<u8> = (1..=N as i32).flat_map(|v| v.to_le_bytes()).collect();
    let buffer =
        |bytes: Vec<u8>| KernelArg::Buffer(TypedBuffer::new(I32, vec![N as i64], vec![1], bytes));
    let mut args = [buffer(inp), buffer(vec![0; N * 4])];
    match check_kernel(&kernel) {
        Err(e) => panic!("the checker refuses it first, and the oracle arm is behind it: {e:?}"),
        Ok(()) => match run_launch(&kernel, &mut args) {
            Err(KernelTrap::Unsupported(what)) => {
                assert!(what.contains("another block's memory"), "{what}");
            }
            other => panic!("want a refusal by name, got {other:?}"),
        },
    }
}
