// SPDX-License-Identifier: MIT OR Apache-2.0
//! **What the bulk-peer statements report and refuse at their edges** (ROADMAP U94, `Stmt::CopyBulkReduce`,
//! `Stmt::CopyBulkCluster`): the exact `effects` sets (a reducing copy is a read-modify-write of its destination, a plain
//! one a write, the completion barrier word a read-modify-write, and a cluster copy orders), the two reduction ops no
//! table row lists, and a reduction into a peer device's write-only buffer.

use std::collections::BTreeSet;

use unpopped::effects::{Storage, effects};
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelError, KernelFn, Param, Place, Stmt, check_kernel,
};
use unpopped_vocab::ElementKind::{F32, U32, U64};

fn int(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn alloc(a: u32) -> Place {
    Place::Alloc {
        alloc: a,
        index: int(0),
    }
}

fn remote(a: u32) -> Place {
    Place::ClusterPeer {
        alloc: a,
        block: int(1),
        index: int(0),
    }
}

fn set(v: &[Storage]) -> BTreeSet<Storage> {
    v.iter().copied().collect()
}

/// `st` over a tile (alloc 0), a barrier word (1) and the other block's tile (2), and a `u32` buffer 0.
fn kernel(st: Stmt, role: BufferRole, launch: LaunchShape) -> KernelFn {
    KernelFn::new(
        "k",
        F32,
        vec![Param::buffer("g", U32, role, Some(1))],
        vec![],
        Block(vec![st]),
    )
    .with_launch(launch)
    .with_allocs(vec![
        AllocDecl::new("tile", MemorySpace::Shared, U32, Extent::Static(4)),
        AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
        AllocDecl::new("far", MemorySpace::Shared, U32, Extent::Static(4)),
    ])
}

fn cluster_stmt(op: Option<AtomicOp>) -> Stmt {
    Stmt::CopyBulkCluster {
        dst: remote(2),
        src: alloc(0),
        elems: 4,
        op,
        bar: alloc(1),
    }
}

fn global() -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![int(0)],
    }
}

#[test]
fn a_reducing_copy_into_global_reads_writes_and_atomically_updates_its_destination() {
    let st = Stmt::CopyBulkReduce {
        dst: global(),
        src: alloc(0),
        elems: 4,
        op: AtomicOp::Add,
    };
    let e = effects(&kernel(
        st,
        BufferRole::ReadWrite,
        LaunchShape::new([1; 3], [1; 3]),
    ));
    assert_eq!(e.reads, set(&[Storage::Alloc(0), Storage::Buffer(0)]));
    assert_eq!(e.writes, set(&[Storage::Buffer(0)]));
    assert_eq!(e.atomics, set(&[Storage::Buffer(0)]));
    assert!(!e.ordering);
}

#[test]
fn a_plain_cluster_copy_writes_the_far_tile_and_updates_the_barrier_word() {
    let e = effects(&kernel(
        cluster_stmt(None),
        BufferRole::Read,
        LaunchShape::new([1; 3], [1; 3]),
    ));
    assert_eq!(e.reads, set(&[Storage::Alloc(0), Storage::Alloc(1)]));
    assert_eq!(e.writes, set(&[Storage::Alloc(1), Storage::Alloc(2)]));
    // the barrier word is atomic, the far tile is not
    assert_eq!(e.atomics, set(&[Storage::Alloc(1)]));
    assert!(e.ordering, "a cluster copy orders");
}

#[test]
fn a_reducing_cluster_copy_also_reads_and_atomically_updates_the_far_tile() {
    let e = effects(&kernel(
        cluster_stmt(Some(AtomicOp::Add)),
        BufferRole::Read,
        LaunchShape::new([1; 3], [1; 3]),
    ));
    assert_eq!(
        e.reads,
        set(&[Storage::Alloc(0), Storage::Alloc(1), Storage::Alloc(2)])
    );
    assert_eq!(e.writes, set(&[Storage::Alloc(1), Storage::Alloc(2)]));
    assert_eq!(e.atomics, set(&[Storage::Alloc(1), Storage::Alloc(2)]));
    assert!(e.ordering);
}

/// `AddFtz` and `Exchange` are in no row of either table, for any element type that has other rows.
#[test]
fn a_flush_to_zero_add_and_an_exchange_are_reductions_of_neither_table() {
    let launch = LaunchShape::new([1, 1, 1], [2, 1, 1]).with_cluster([2, 1, 1]);
    for op in [AtomicOp::AddFtz, AtomicOp::Exchange] {
        let global = Stmt::CopyBulkReduce {
            dst: global(),
            src: alloc(0),
            elems: 4,
            op,
        };
        assert!(
            check_kernel(&kernel(global, BufferRole::ReadWrite, launch)).is_err(),
            "{op:?} into global"
        );
        assert!(
            check_kernel(&kernel(cluster_stmt(Some(op)), BufferRole::Read, launch)).is_err(),
            "{op:?} into another block"
        );
    }
    // the control: the same statements with `Add` are admitted
    assert_eq!(
        check_kernel(&kernel(
            cluster_stmt(Some(AtomicOp::Add)),
            BufferRole::Read,
            launch
        )),
        Ok(())
    );
}

#[test]
fn a_reduction_into_a_peer_devices_write_only_buffer_is_refused_like_a_global_one() {
    let peer = Place::Peer {
        buffer: 0,
        device: int(1),
        coords: vec![int(0)],
    };
    let launch = LaunchShape::new([1, 1, 1], [1, 1, 1]).with_devices(2);
    let st = |dst: Place| Stmt::CopyBulkReduce {
        dst,
        src: alloc(0),
        elems: 4,
        op: AtomicOp::Add,
    };
    assert_eq!(
        check_kernel(&kernel(st(peer.clone()), BufferRole::Write, launch)),
        Err(KernelError::ReadFromWriteOnly { buffer: 0 })
    );
    // the control: a readable peer buffer is admitted
    assert_eq!(
        check_kernel(&kernel(st(peer), BufferRole::ReadWrite, launch)),
        Ok(())
    );
}

#[test]
fn a_cluster_copy_reads_only_a_shared_allocation_not_a_private_or_a_global_one() {
    let launch = LaunchShape::new([1, 1, 1], [2, 1, 1]).with_cluster([2, 1, 1]);
    for space in [
        MemorySpace::Private,
        MemorySpace::Global,
        MemorySpace::Constant,
    ] {
        let mut k = kernel(cluster_stmt(None), BufferRole::Read, launch);
        k.allocs[0] = AllocDecl::new("tile", space, U32, Extent::Static(4));
        let r = check_kernel(&k);
        assert!(
            matches!(&r, Err(e) if format!("{e:?}").contains("Shared allocation")),
            "{space:?}: {r:?}"
        );
    }
    // the control: the same kernel with a Shared source is admitted
    assert_eq!(
        check_kernel(&kernel(cluster_stmt(None), BufferRole::Read, launch)),
        Ok(())
    );
}
