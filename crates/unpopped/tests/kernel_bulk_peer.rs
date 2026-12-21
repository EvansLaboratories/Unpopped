// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Bulk copies into another block's or a peer's memory, and their reduce-on-store forms** (`Stmt::CopyBulkReduce`,
//! `Stmt::CopyBulkCluster`, a `Place::Peer` destination of `Stmt::CopyBulkStore`; ROADMAP U94): the checker's rules,
//! each with the form that breaks it beside one that is admitted, and the interpreter's refusal by name. Only an NVIDIA
//! emitter lowers them, so there is no result to compare.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelError, KernelFn, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, F64, I32, I64, U32, U64};

fn int(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn at(alloc: u32) -> Place {
    Place::Alloc {
        alloc,
        index: int(0),
    }
}

fn global() -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![int(0)],
    }
}

fn peer_device() -> Place {
    Place::Peer {
        buffer: 0,
        device: int(1),
        coords: vec![int(0)],
    }
}

fn peer_block() -> Place {
    Place::ClusterPeer {
        alloc: 0,
        block: int(1),
        index: int(0),
    }
}

fn clustered() -> LaunchShape {
    LaunchShape::new([1, 1, 1], [2, 1, 1]).with_cluster([2, 1, 1])
}

fn two_devices() -> LaunchShape {
    LaunchShape::new([1, 1, 1], [1, 1, 1]).with_devices(2)
}

/// `st` over a 16-byte `Shared` tile (0) and an `mbarrier` word (1), both of element type `t`, and a buffer of `t`.
fn kernel(st: Stmt, t: ElementKind, role: BufferRole, launch: LaunchShape) -> KernelFn {
    KernelFn::new(
        "bulk_peer",
        F32,
        vec![Param::buffer("dst", t, role, Some(1))],
        vec![],
        Block(vec![st]),
    )
    .with_launch(launch)
    .with_allocs(vec![
        AllocDecl::new("tile", MemorySpace::Shared, t, Extent::Static(elems(t))),
        AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
    ])
}

/// How many elements of `t` make 16 bytes.
fn elems(t: ElementKind) -> u32 {
    match t {
        F16 | Bf16 => 8,
        I64 | U64 | F64 => 2,
        _ => 4,
    }
}

fn reduce(dst: Place, t: ElementKind, op: AtomicOp) -> Stmt {
    Stmt::CopyBulkReduce {
        dst,
        src: at(0),
        elems: elems(t),
        op,
    }
}

fn cluster(dst: Place, t: ElementKind, op: Option<AtomicOp>) -> Stmt {
    Stmt::CopyBulkCluster {
        dst,
        src: at(0),
        elems: elems(t),
        op,
        bar: at(1),
    }
}

fn store_to_peer() -> Stmt {
    Stmt::CopyBulkStore {
        dst: peer_device(),
        src: at(0),
        elems: 4,
        byte_mask: None,
    }
}

const TYPES: [ElementKind; 8] = [U32, I32, U64, I64, F16, Bf16, F32, F64];
const OPS: [AtomicOp; 9] = [
    AtomicOp::Add,
    AtomicOp::Min,
    AtomicOp::Max,
    AtomicOp::Inc,
    AtomicOp::Dec,
    AtomicOp::And,
    AtomicOp::Or,
    AtomicOp::Xor,
    AtomicOp::Exchange,
];

/// The types PTX ISA 9.5 9.7.10.28.4.2 lists for `op` into global memory.
fn global_types(op: AtomicOp) -> &'static [ElementKind] {
    match op {
        AtomicOp::Add => &[U32, I32, U64, F32, F64, F16, Bf16],
        AtomicOp::Min | AtomicOp::Max => &[U32, I32, U64, I64, F16, Bf16],
        AtomicOp::Inc | AtomicOp::Dec => &[U32],
        AtomicOp::And | AtomicOp::Or | AtomicOp::Xor => &[U32, I32, U64, I64],
        _ => &[],
    }
}

/// The same for another block's `Shared` memory.
fn cluster_types(op: AtomicOp) -> &'static [ElementKind] {
    match op {
        AtomicOp::Add => &[U32, I32, U64],
        AtomicOp::Min | AtomicOp::Max | AtomicOp::And | AtomicOp::Or | AtomicOp::Xor => &[U32, I32],
        AtomicOp::Inc | AtomicOp::Dec => &[U32],
        _ => &[],
    }
}

#[test]
fn a_global_reduction_takes_exactly_the_listed_types() {
    for op in OPS {
        for t in TYPES {
            let k = kernel(
                reduce(global(), t, op),
                t,
                BufferRole::ReadWrite,
                clustered(),
            );
            assert_eq!(
                check_kernel(&k).is_ok(),
                global_types(op).contains(&t),
                "{op:?} {t:?}"
            );
        }
    }
}

#[test]
fn a_cluster_reduction_takes_exactly_the_listed_types() {
    for op in OPS {
        for t in TYPES {
            let k = kernel(
                cluster(peer_block(), t, Some(op)),
                t,
                BufferRole::Read,
                clustered(),
            );
            assert_eq!(
                check_kernel(&k).is_ok(),
                cluster_types(op).contains(&t),
                "{op:?} {t:?}"
            );
        }
    }
}

#[test]
fn a_plain_cluster_copy_takes_any_of_them() {
    for t in TYPES {
        let k = kernel(
            cluster(peer_block(), t, None),
            t,
            BufferRole::Read,
            clustered(),
        );
        assert_eq!(check_kernel(&k), Ok(()), "{t:?}");
    }
}

#[test]
fn a_peer_device_takes_a_plain_and_a_reducing_store() {
    for st in [store_to_peer(), reduce(peer_device(), U32, AtomicOp::Add)] {
        let k = kernel(st.clone(), U32, BufferRole::ReadWrite, two_devices());
        assert_eq!(check_kernel(&k), Ok(()), "{st:?}");
        let one = kernel(st, U32, BufferRole::ReadWrite, clustered());
        assert!(matches!(
            check_kernel(&one),
            Err(KernelError::PeerUnsupported { .. })
        ));
    }
}

#[test]
fn a_reduction_reads_its_destination() {
    let k = kernel(
        reduce(global(), U32, AtomicOp::Add),
        U32,
        BufferRole::Write,
        clustered(),
    );
    assert_eq!(
        check_kernel(&k),
        Err(KernelError::ReadFromWriteOnly { buffer: 0 })
    );
}

fn refused(st: Stmt, launch: LaunchShape) {
    let k = kernel(st.clone(), U32, BufferRole::ReadWrite, launch);
    assert!(
        matches!(
            check_kernel(&k),
            Err(KernelError::BulkCopyUnsupported { .. })
        ),
        "{st:?}: {:?}",
        check_kernel(&k)
    );
}

#[test]
fn a_cluster_copy_needs_a_cluster_a_peer_block_and_sixteen_bytes() {
    refused(
        cluster(peer_block(), U32, None),
        LaunchShape::new([1, 1, 1], [2, 1, 1]),
    );
    refused(cluster(at(0), U32, None), clustered());
    refused(cluster(global(), U32, None), clustered());
    let mut short = cluster(peer_block(), U32, None);
    if let Stmt::CopyBulkCluster { elems, .. } = &mut short {
        *elems = 3;
    }
    refused(short, clustered());
    let mut from_global = cluster(peer_block(), U32, None);
    if let Stmt::CopyBulkCluster { src, .. } = &mut from_global {
        *src = global();
    }
    refused(from_global, clustered());
}

#[test]
fn a_cluster_copy_completes_on_a_barrier_word() {
    let mut st = cluster(peer_block(), U32, None);
    if let Stmt::CopyBulkCluster { bar, .. } = &mut st {
        *bar = at(0);
    }
    let k = kernel(st, U32, BufferRole::Read, clustered());
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::MbarrierUnsupported { .. })
    ));
}

fn buffer() -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(U32, vec![4], vec![1], vec![0; 16]))
}

#[test]
fn the_interpreter_refuses_each_by_name() {
    let cases = [
        (
            reduce(global(), U32, AtomicOp::Add),
            clustered(),
            "CopyBulkReduce",
        ),
        (
            cluster(peer_block(), U32, None),
            clustered(),
            "CopyBulkCluster",
        ),
        (store_to_peer(), two_devices(), "peer device"),
    ];
    for (st, launch, name) in cases {
        let k = kernel(st, U32, BufferRole::ReadWrite, launch);
        assert_eq!(check_kernel(&k), Ok(()), "{name}");
        // One argument per parameter for every device of the launch.
        let devices = k.launch.map_or(1, |l| l.devices);
        let mut args: Vec<KernelArg> = (0..devices).map(|_| buffer()).collect();
        match run_launch(&k, &mut args) {
            Err(KernelTrap::Unsupported(why)) => assert!(why.contains(name), "{why}"),
            other => panic!("{name}: {other:?}"),
        }
    }
}

/// A cluster copy whose source (`Shared`, element type `src_t`, 8 elements) and `ClusterPeer` destination (element type
/// `U32`, allocation 2) are chosen by the caller.
fn cluster_between(src_t: ElementKind, elems: u32) -> KernelFn {
    let st = Stmt::CopyBulkCluster {
        dst: Place::ClusterPeer {
            alloc: 2,
            block: int(1),
            index: int(0),
        },
        src: at(0),
        elems,
        op: None,
        bar: at(1),
    };
    KernelFn::new(
        "bulk_peer",
        F32,
        vec![Param::buffer("dst", U32, BufferRole::Read, Some(1))],
        vec![],
        Block(vec![st]),
    )
    .with_launch(clustered())
    .with_allocs(vec![
        AllocDecl::new("tile", MemorySpace::Shared, src_t, Extent::Static(8)),
        AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
        AllocDecl::new("peer", MemorySpace::Shared, U32, Extent::Static(8)),
    ])
}

/// The size is a multiple of 16 bytes and not empty: 8 `U32` are 32 bytes (admitted), 4 are 16 (admitted), 2 are 8 and 0
/// are none (refused).
#[test]
fn a_cluster_copy_is_a_whole_number_of_sixteen_bytes_and_not_empty() {
    for (elems, ok) in [(8, true), (4, true), (2, false), (6, false), (0, false)] {
        let k = cluster_between(U32, elems);
        assert_eq!(check_kernel(&k).is_ok(), ok, "{elems} elements");
        if !ok {
            assert!(matches!(
                check_kernel(&k),
                Err(KernelError::BulkCopyUnsupported { .. })
            ));
        }
    }
}

/// The source and the destination hold the same element type.
#[test]
fn a_cluster_copy_needs_one_element_type_on_both_sides() {
    assert_eq!(check_kernel(&cluster_between(U32, 4)), Ok(()));
    assert!(matches!(
        check_kernel(&cluster_between(F32, 4)),
        Err(KernelError::TypeMismatch { .. })
    ));
}
