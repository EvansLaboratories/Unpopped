// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A bulk copy from `Shared` to global memory in the launch interpreter** (ROADMAP U88): `CopyBulkStore`,
//! `BulkCommit`, `BulkWait`. Each trap has a program that shows it and a control that does not.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}
fn tile(i: i64) -> Place {
    Place::Alloc {
        alloc: 0,
        index: u(i),
    }
}
fn out(i: i64) -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![u(i)],
    }
}
fn on(t: i64, body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
            Box::new(u(t)),
        ),
        then: Block(body),
        els: Block(vec![]),
    }
}
fn fill() -> Vec<Stmt> {
    (0..4)
        .map(|i| Stmt::Store {
            place: tile(i),
            value: u(1 << i),
        })
        .collect()
}
fn fence() -> Stmt {
    Stmt::ProxyFence {
        space: MemorySpace::Shared,
    }
}
fn copy(elems: u32) -> Stmt {
    Stmt::CopyBulkStore {
        dst: out(0),
        src: tile(0),
        elems,
        byte_mask: None,
    }
}
fn wait(pending: u32) -> Stmt {
    Stmt::BulkWait {
        pending,
        read: false,
    }
}
fn wait_read(pending: u32) -> Stmt {
    Stmt::BulkWait {
        pending,
        read: true,
    }
}
fn read_back() -> Vec<Stmt> {
    vec![
        Stmt::Load {
            local: 0,
            place: out(3),
        },
        Stmt::Store {
            place: out(4),
            value: ScalarExpr::Local(0),
        },
    ]
}

/// Two threads, four `u32` `Shared` cells and an eight-element output.
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let mut k = KernelFn::new(
        "bulk_store",
        U32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]));
    k.allocs = vec![AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        U32,
        Extent::Static(4),
    )];
    k
}

/// Thread 0 fills the tile, fences, then runs `rest`.
fn issuer(rest: Vec<Stmt>) -> KernelFn {
    let mut body = fill();
    body.push(fence());
    body.extend(rest);
    kernel(vec![on(0, body)])
}

fn run(k: &KernelFn) -> Result<Vec<u32>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()));
    let mut args = [KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![8],
        vec![1],
        vec![0; 32],
    ))];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    Ok(b.bytes
        .chunks(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect())
}

fn landed() -> Result<Vec<u32>, KernelTrap> {
    Ok(vec![1, 2, 4, 8, 0, 0, 0, 0])
}

#[test]
fn a_committed_and_waited_copy_lands_in_the_buffer() {
    let k = issuer(vec![copy(4), Stmt::BulkCommit, wait(0)]);
    assert_eq!(run(&k), landed());
}

#[test]
fn the_issuer_reads_the_destination_only_after_the_wait() {
    let mut after = vec![copy(4), Stmt::BulkCommit, wait(0)];
    after.extend(read_back());
    assert_eq!(run(&issuer(after)), Ok(vec![1, 2, 4, 8, 8, 0, 0, 0]));
    let mut before = vec![copy(4), Stmt::BulkCommit];
    before.extend(read_back());
    before.push(wait(0));
    assert_eq!(
        run(&issuer(before)),
        Err(KernelTrap::BulkStoreRace { buffer: 0 })
    );
}

#[test]
fn a_second_copy_onto_a_destination_in_flight_traps() {
    let k = issuer(vec![copy(4), copy(4), Stmt::BulkCommit, wait(0)]);
    assert_eq!(run(&k), Err(KernelTrap::BulkStoreRace { buffer: 0 }));
    let in_turn = issuer(vec![
        copy(4),
        Stmt::BulkCommit,
        wait(0),
        copy(4),
        Stmt::BulkCommit,
        wait(0),
    ]);
    assert_eq!(run(&in_turn), landed());
}

#[test]
fn the_source_is_not_writable_until_the_wait() {
    let overwrite = Stmt::Store {
        place: tile(0),
        value: u(9),
    };
    let early = issuer(vec![copy(4), Stmt::BulkCommit, overwrite.clone(), wait(0)]);
    assert_eq!(
        run(&early),
        Err(KernelTrap::WriteToInFlightAsyncRead { alloc: 0 })
    );
    let late = issuer(vec![copy(4), Stmt::BulkCommit, wait(0), overwrite]);
    assert_eq!(run(&late), landed());
}

#[test]
fn a_copy_never_waited_for_traps() {
    let waited_for_nothing = issuer(vec![copy(4), wait(0)]);
    assert_eq!(run(&waited_for_nothing), Err(KernelTrap::AsyncUnwaited));
    let one_left = issuer(vec![copy(4), Stmt::BulkCommit, wait(1)]);
    assert_eq!(run(&one_left), Err(KernelTrap::AsyncUnwaited));
}

#[test]
fn the_cp_async_groups_do_not_cover_a_bulk_store() {
    let k = issuer(vec![
        copy(4),
        Stmt::AsyncCommit,
        Stmt::AsyncWait { pending: 0 },
    ]);
    assert_eq!(run(&k), Err(KernelTrap::AsyncUnwaited));
}

#[test]
fn a_stored_tile_needs_a_proxy_fence_before_the_copy() {
    let mut body = fill();
    body.extend([copy(4), Stmt::BulkCommit, wait(0)]);
    assert_eq!(
        run(&kernel(vec![on(0, body)])),
        Err(KernelTrap::MissingProxyFence { alloc: 0 })
    );
}

#[test]
fn a_generic_store_to_the_destination_needs_a_global_fence_first() {
    let dirty = Stmt::Store {
        place: out(0),
        value: u(7),
    };
    let rest = [copy(4), Stmt::BulkCommit, wait(0)];
    let mut unfenced = vec![dirty.clone()];
    unfenced.extend(rest.clone());
    assert_eq!(
        run(&issuer(unfenced)),
        Err(KernelTrap::MissingProxyFenceGlobal { buffer: 0 })
    );
    let mut fenced = vec![
        dirty,
        Stmt::ProxyFence {
            space: MemorySpace::Global,
        },
    ];
    fenced.extend(rest);
    assert_eq!(run(&issuer(fenced)), landed());
}

#[test]
fn another_thread_sees_the_data_after_a_barrier_that_follows_the_wait() {
    let build = |wait_first: bool| {
        let mut body = fill();
        body.extend([fence(), copy(4), Stmt::BulkCommit]);
        if wait_first {
            body.push(wait(0));
        }
        let mut tail = vec![on(0, body), Stmt::barrier(Scope::Block)];
        tail.push(on(1, read_back()));
        tail.push(Stmt::barrier(Scope::Block));
        if !wait_first {
            tail.push(on(0, vec![wait(0)]));
        }
        kernel(tail)
    };
    assert_eq!(run(&build(true)), Ok(vec![1, 2, 4, 8, 8, 0, 0, 0]));
    assert_eq!(
        run(&build(false)),
        Err(KernelTrap::BulkStoreRace { buffer: 0 })
    );
}

#[test]
fn another_thread_without_a_barrier_races_the_copy() {
    let mut body = fill();
    body.extend([fence(), copy(4), Stmt::BulkCommit, wait(0)]);
    let k = kernel(vec![on(0, body), on(1, read_back())]);
    assert!(matches!(
        run(&k),
        Err(KernelTrap::DataRace | KernelTrap::BulkStoreRace { .. })
    ));
}

#[test]
fn the_checker_refuses_what_a_bulk_store_cannot_be() {
    let refused = |s: Stmt| {
        matches!(
            check_kernel(&kernel(vec![s])),
            Err(KernelError::BulkCopyUnsupported { .. })
        )
    };
    assert!(refused(copy(2)), "8 bytes is not a multiple of 16");
    assert!(refused(copy(0)), "no elements");
    assert!(
        refused(Stmt::CopyBulkStore {
            dst: out(0),
            src: out(4),
            elems: 4,
            byte_mask: None,
        }),
        "a global source"
    );
    assert!(
        refused(Stmt::CopyBulkStore {
            dst: tile(0),
            src: tile(0),
            elems: 4,
            byte_mask: None,
        }),
        "a Shared destination"
    );
    let mut read_only = kernel(vec![copy(4)]);
    read_only.params = vec![Param::buffer("out", U32, BufferRole::Read, Some(1))];
    assert_eq!(
        check_kernel(&read_only),
        Err(KernelError::WriteToReadOnly { buffer: 0 })
    );
}

/// `.read` wait: the source may be rewritten at once, the destination is still in flight, and the copy still needs a
/// full wait. The copy took its values at issue, so the rewrite does not reach the buffer.
#[test]
fn a_read_wait_frees_the_source_but_not_the_destination() {
    let overwrite = Stmt::Store {
        place: tile(0),
        value: u(9),
    };
    let freed = issuer(vec![
        copy(4),
        Stmt::BulkCommit,
        wait_read(0),
        overwrite.clone(),
        wait(0),
    ]);
    assert_eq!(run(&freed), landed());
    // control: with no wait the same rewrite traps
    let early = issuer(vec![copy(4), Stmt::BulkCommit, overwrite, wait(0)]);
    assert_eq!(
        run(&early),
        Err(KernelTrap::WriteToInFlightAsyncRead { alloc: 0 })
    );
    let mut dest = vec![copy(4), Stmt::BulkCommit, wait_read(0)];
    dest.extend(read_back());
    dest.push(wait(0));
    assert_eq!(
        run(&issuer(dest)),
        Err(KernelTrap::BulkStoreRace { buffer: 0 })
    );
    let only_read = issuer(vec![copy(4), Stmt::BulkCommit, wait_read(0)]);
    assert_eq!(run(&only_read), Err(KernelTrap::AsyncUnwaited));
}

#[test]
fn a_read_wait_leaves_the_newest_groups_alone() {
    let overwrite = Stmt::Store {
        place: tile(0),
        value: u(9),
    };
    let k = issuer(vec![
        copy(4),
        Stmt::BulkCommit,
        wait_read(1),
        overwrite,
        wait(0),
    ]);
    assert_eq!(
        run(&k),
        Err(KernelTrap::WriteToInFlightAsyncRead { alloc: 0 })
    );
}

fn copy_to(at: i64) -> Stmt {
    Stmt::CopyBulkStore {
        dst: out(at),
        src: tile(0),
        elems: 4,        byte_mask: None,
    }
}

/// The destination run must lie inside the buffer: four elements at 4 end exactly at the eight-element buffer's end,
/// at 5 they pass it by one.
#[test]
fn a_bulk_store_may_end_at_the_buffer_end_and_not_one_past_it() {
    let exact = issuer(vec![copy_to(4), Stmt::BulkCommit, wait(0)]);
    assert_eq!(run(&exact), Ok(vec![0, 0, 0, 0, 1, 2, 4, 8]));
    let over = issuer(vec![copy_to(5), Stmt::BulkCommit, wait(0)]);
    assert_eq!(run(&over), Err(KernelTrap::OutOfBounds { buffer: 0 }));
}

/// A read wait ends the source reads once: the later full wait must not log them again. Thread 1 overwrites the
/// source after the read wait (a barrier orders that), and thread 0's full wait is not ordered after thread 1's write.
#[test]
fn a_full_wait_after_a_read_wait_does_not_read_the_source_again() {
    let mut body = fill();
    body.extend([fence(), copy(4), Stmt::BulkCommit, wait_read(0)]);
    let k = kernel(vec![
        on(0, body),
        Stmt::barrier(Scope::Block),
        on(
            1,
            vec![Stmt::Store {
                place: tile(0),
                value: u(99),
            }],
        ),
        on(0, vec![wait(0)]),
    ]);
    assert_eq!(run(&k), landed());
}

/// The same for a second read wait: a source whose read an earlier read wait ended is not read again by a later one that
/// still counts its group among the older ones.
#[test]
fn a_second_read_wait_does_not_read_the_source_again() {
    let mut body = fill();
    body.extend([fence(), copy(4), Stmt::BulkCommit, wait_read(0)]);
    let k = kernel(vec![
        on(0, body),
        Stmt::barrier(Scope::Block),
        on(
            1,
            vec![Stmt::Store {
                place: tile(0),
                value: u(99),
            }],
        ),
        on(0, vec![wait_read(0), wait(0)]),
    ]);
    assert_eq!(run(&k), landed());
}
