// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The cluster-shared pointer space** (`MemorySpace::ClusterShared`, `PtrExpr::Peer`, `docs/design-pointer-group.md` piece 5a). A
//! pointer in that space names the `Shared` memory of another block of the launch's cluster. The checker keeps the allocation and
//! no rank; the interpreter keeps the rank beside the base and offset. There is no integer address of such a pointer, no
//! allocation is declared in the space, and a `Generic` pointer never takes it.

#[allow(
    dead_code,
    reason = "the shared fixture also holds the kernels of other tests"
)]
#[path = "support/cluster_peer.rs"]
mod fixture;

use fixture::{
    I32, N, at, c, cluster_barrier, gid, kernel, launch, load, local, other, sh, store, thread,
};
use unpopped::exec::{AllocDecl, Extent, MemorySpace};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelError, KernelFn, LocalDecl, Module, Param, Place, PtrBase,
    PtrExpr, Stmt, check_kernel, check_module,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::{run_launch, run_launch_module};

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

fn out_of(args: &[KernelArg]) -> Vec<i32> {
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!()
    };
    out.bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn inputs() -> Vec<KernelArg> {
    let inp: Vec<i32> = (1..=N as i32).collect();
    vec![buffer(&inp), buffer(&[0; N])]
}

/// Local 2 points at this block's `sh[threadIdx]`, local 3 at the same element in the block of cluster rank `rank`.
fn peer_pointers(rank: unpopped::ir::ScalarExpr) -> Vec<Stmt> {
    vec![
        Stmt::SetPtr {
            local: 2,
            value: PtrExpr::Base {
                base: PtrBase::Alloc(0),
                index: thread(),
            },
        },
        Stmt::SetPtr {
            local: 3,
            value: PtrExpr::Peer { from: 2, rank },
        },
    ]
}

fn with_pointers(mut k: KernelFn) -> KernelFn {
    k.locals.push(LocalDecl::pointer(I32, SH));
    k.locals.push(LocalDecl::pointer(I32, CL));
    k
}

fn via(local: u32) -> Place {
    Place::Ptr {
        local,
        offset: c(0),
    }
}

/// Each thread publishes `inp[gid]` in `sh[threadIdx]`, the cluster meets, and each reads the other block's element through a
/// cluster-shared pointer.
fn read_through_peer(rank: unpopped::ir::ScalarExpr) -> KernelFn {
    let mut body = vec![load(0, at(0, gid())), store(sh(thread()), local(0))];
    body.extend(peer_pointers(rank));
    body.push(cluster_barrier());
    body.push(load(1, via(3)));
    body.push(store(at(1, gid()), local(1)));
    with_pointers(kernel("peer_ptr", launch(), 2, body))
}

#[test]
fn a_cluster_shared_pointer_reads_the_other_blocks_element() {
    let k = read_through_peer(other());
    assert_eq!(check_kernel(&k), Ok(()));
    let mut args = inputs();
    run_launch(&k, &mut args).expect("runs");
    assert_eq!(
        out_of(&args),
        [5, 6, 7, 8, 1, 2, 3, 4, 13, 14, 15, 16, 9, 10, 11, 12]
    );
}

#[test]
fn a_rank_outside_the_cluster_traps_when_the_pointer_is_used() {
    let k = read_through_peer(c(5));
    let mut args = inputs();
    let err = run_launch(&k, &mut args).expect_err("traps");
    assert!(
        matches!(err, KernelTrap::ClusterRankOutOfRange { .. }),
        "{err:?}"
    );
}

#[test]
fn a_callee_writes_through_a_cluster_shared_pointer_parameter() {
    use unpopped::kernel::Param as P;
    let mut body = vec![store(sh(thread()), c(0))];
    body.extend(peer_pointers(other()));
    body.push(cluster_barrier());
    body.push(Stmt::Call {
        callee: 1,
        args: vec![CallArg::Ptr(3)],
        result: None,
    });
    body.push(cluster_barrier());
    body.push(load(1, sh(thread())));
    body.push(store(at(1, gid()), local(1)));
    let entry = with_pointers(kernel("main", launch(), 2, body));
    let put = KernelFn::new(
        "put",
        I32,
        vec![P::pointer("p", (I32, CL), BufferRole::ReadWrite, 0)],
        vec![LocalDecl::pointer(I32, CL)],
        Block(vec![Stmt::Store {
            place: via(0),
            value: c(7),
        }]),
    );
    let m = Module::new(vec![entry, put]);
    assert_eq!(check_module(&m, 0), Ok(()));
    let mut args = inputs();
    run_launch_module(&m, 0, &mut args).expect("runs");
    // every block's elements were written by the other block's threads
    assert_eq!(out_of(&args), [7; N]);
}

fn refused(k: &KernelFn) -> KernelError {
    check_kernel(k).expect_err(&format!("refused {}", k.name))
}

#[test]
fn a_cluster_shared_pointer_has_no_integer_address() {
    let mut body = peer_pointers(other());
    body.push(Stmt::PtrToInt { local: 4, from: 3 });
    let mut k = with_pointers(kernel("addr", launch(), 2, body));
    k.locals
        .push(LocalDecl::scalar(unpopped_vocab::ElementKind::U64));
    assert!(matches!(refused(&k), KernelError::Pointer { .. }));
}

#[test]
fn a_generic_pointer_does_not_take_the_cluster_shared_space() {
    let mut body = peer_pointers(other());
    body.push(Stmt::SetPtr {
        local: 4,
        value: PtrExpr::Offset { from: 3, by: c(0) },
    });
    let mut k = with_pointers(kernel("generic", launch(), 2, body));
    k.locals.push(LocalDecl::pointer(I32, MemorySpace::Generic));
    assert!(matches!(refused(&k), KernelError::Pointer { .. }));
}

#[test]
fn a_peer_needs_cluster_dimensions_and_a_shared_source() {
    let no_cluster = unpopped::exec::LaunchShape::new([4, 1, 1], [4, 1, 1]);
    let k = with_pointers(kernel("flat", no_cluster, 2, peer_pointers(other())));
    assert!(matches!(
        refused(&k),
        KernelError::ClusterPeerUnsupported { .. }
    ));
    // a pointer into a Constant allocation, or a Global buffer, is not a Shared pointer
    let mut g = with_pointers(kernel("from_global", launch(), 2, peer_pointers(other())));
    g.locals[2] = LocalDecl::pointer(I32, MemorySpace::Global);
    assert!(matches!(refused(&g), KernelError::Pointer { .. }));
}

#[test]
fn no_allocation_is_declared_in_the_space() {
    let mut k = kernel("alloc", launch(), 2, vec![]);
    k.allocs
        .push(AllocDecl::new("c", CL, I32, Extent::Static(4)));
    assert!(matches!(refused(&k), KernelError::AllocSpace { .. }));
}

#[test]
fn the_pointer_param_alone_is_not_a_launch_argument() {
    // a function nothing calls may not take a cluster-shared pointer, as for any pointer parameter
    let put = KernelFn::new(
        "put",
        I32,
        vec![Param::pointer("p", (I32, CL), BufferRole::ReadWrite, 0)],
        vec![LocalDecl::pointer(I32, CL)],
        Block(vec![]),
    );
    assert!(check_module(&Module::new(vec![put]), 0).is_err());
}

fn peer_pointer_error(k: &KernelFn, fragment: &str) {
    match refused(k) {
        KernelError::Pointer { why, .. } => {
            assert!(why.contains(fragment), "{why:?} lacks {fragment:?}");
        }
        other => panic!("expected a pointer error naming {fragment:?}, got {other:?}"),
    }
}

/// Each rule of a `Peer` expression refuses in its own words, on a kernel that is otherwise the one that checks.
#[test]
fn each_peer_rule_names_itself() {
    let control = with_pointers(kernel("peer", launch(), 2, peer_pointers(other())));
    assert_eq!(check_kernel(&control), Ok(()));
    // the target pointer is not cluster-shared
    let mut k = control.clone();
    k.locals[3] = LocalDecl::pointer(I32, SH);
    peer_pointer_error(&k, "not in the ClusterShared space");
    // the source pointer is into Global memory, not Shared (a valid pointer of its own)
    let mut body = vec![
        Stmt::SetPtr {
            local: 2,
            value: PtrExpr::Base {
                base: PtrBase::Buffer(0),
                index: thread(),
            },
        },
        Stmt::SetPtr {
            local: 3,
            value: PtrExpr::Peer {
                from: 2,
                rank: other(),
            },
        },
    ];
    let mut k = with_pointers(kernel(
        "from_global",
        launch(),
        2,
        std::mem::take(&mut body),
    ));
    k.locals[2] = LocalDecl::pointer(I32, MemorySpace::Global);
    peer_pointer_error(&k, "not into Shared memory");
}

/// The source pointer must be set, and the rank an integer.
#[test]
fn a_peer_needs_a_set_source_and_an_integer_rank() {
    // the source pointer was never set
    let unset = vec![Stmt::SetPtr {
        local: 3,
        value: PtrExpr::Peer {
            from: 2,
            rank: other(),
        },
    }];
    let k = with_pointers(kernel("unset", launch(), 2, unset));
    assert_eq!(refused(&k), KernelError::UseBeforeLet { local: 2 });
    // the rank is not an integer
    let mut body = peer_pointers(other());
    body[1] = Stmt::SetPtr {
        local: 3,
        value: PtrExpr::Peer {
            from: 2,
            rank: unpopped::ir::ScalarExpr::Bitcast(
                Box::new(c(1)),
                unpopped_vocab::ElementKind::F32,
            ),
        },
    };
    let k = with_pointers(kernel("float_rank", launch(), 2, body));
    peer_pointer_error(&k, "not an integer");
}

/// Two cluster-shared pointers at one offset compare equal only when they name the same block.
#[test]
fn peer_pointers_of_different_blocks_are_not_equal() {
    let equal = |rank_b: i64| {
        let mut body = peer_pointers(c(0));
        body.push(Stmt::SetPtr {
            local: 4,
            value: PtrExpr::Peer {
                from: 2,
                rank: c(rank_b),
            },
        });
        body.push(Stmt::PtrCompare {
            local: 5,
            op: unpopped::kernel::PtrCompareOp::Eq,
            lhs: 3,
            rhs: 4,
        });
        body.push(Stmt::If {
            cond: unpopped::ir::ScalarExpr::Local(5),
            then: Block(vec![store(at(1, gid()), c(1))]),
            els: Block(vec![store(at(1, gid()), c(0))]),
        });
        let mut k = with_pointers(kernel("peer_eq", launch(), 2, body));
        k.locals.push(LocalDecl::pointer(I32, CL));
        k.locals
            .push(LocalDecl::scalar(unpopped_vocab::ElementKind::Bool));
        assert_eq!(check_kernel(&k), Ok(()));
        let mut args = inputs();
        run_launch(&k, &mut args).expect("runs");
        out_of(&args)
    };
    assert_eq!(equal(0), [1; N], "the same block");
    assert_eq!(equal(1), [0; N], "another block");
}
