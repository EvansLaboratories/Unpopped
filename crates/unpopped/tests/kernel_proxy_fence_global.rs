// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`ProxyFence` over `Global`** (ROADMAP U51, `docs/options-u51-memory-proxies.md`): a generic-proxy store to a global buffer
//! and a later async-proxy read of the same element (the source of a `CopyBulk`, a `cp.async.bulk`) are ordered only by the
//! writer's own `fence.proxy.async.global` (PTX ISA 9.5, 9.7.10.28.2 "Accessing the same memory location across multiple proxies
//! needs a cross-proxy fence"; 8.7 "morally strong ... both are performed via the same proxy"). Without it the oracle traps
//! `MissingProxyFenceGlobal`, as `MissingProxyFence` does for `Shared`. Each behaviour has a program that shows it and a control.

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

fn at(alloc: u32, i: i64) -> Place {
    Place::Alloc { alloc, index: u(i) }
}

fn input(i: i64) -> Place {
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

/// A generic-proxy store of `v` to element `i` of the input buffer.
fn write(i: i64, v: i64) -> Stmt {
    Stmt::Store {
        place: input(i),
        value: u(v),
    }
}

fn fence(space: MemorySpace) -> Stmt {
    Stmt::ProxyFence { space }
}

/// Thread 0 waits on the barrier, then loads the four tile elements and publishes their sum to `out[0]`.
fn consume() -> Stmt {
    let sum = (1..4).fold(ScalarExpr::Local(0), |a, i| {
        ScalarExpr::Add(Box::new(a), Box::new(ScalarExpr::Local(i)))
    });
    let mut then = vec![Stmt::MbarWait {
        bar: at(0, 0),
        parity: u(0),
    }];
    then.extend((0..4).map(|i| Stmt::Load {
        local: i as u32,
        place: at(1, i64::from(i)),
    }));
    then.push(Stmt::Store {
        place: Place::Logical {
            buffer: 1,
            coords: vec![u(0)],
        },
        value: sum,
    });
    on(0, then)
}

/// Thread 1 announces 16 bytes and bulk-copies elements 0..4 of the input into `tile`, completing on `bar`.
fn copy() -> Stmt {
    on(
        1,
        vec![
            Stmt::MbarArrive {
                bar: at(0, 0),
                tx: Some(u(16)),
            },
            Stmt::CopyBulk {
                dst: at(1, 0),
                src: input(0),
                elems: 4,
                bar: at(0, 0),
            },
        ],
    )
}

/// The two-thread kernel around `body`: the input and output buffers, the barrier and the four-element tile.
fn wrap(body: Vec<Stmt>) -> KernelFn {
    let mut k = KernelFn::new(
        "proxy_global",
        U32,
        vec![
            Param::buffer("in", U32, BufferRole::ReadWrite, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
        ],
        (0..4).map(|_| LocalDecl::scalar(U32)).collect(),
        Block(body),
    )
    .with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]));
    k.allocs = vec![
        AllocDecl::new(
            "bar",
            MemorySpace::Shared,
            ElementKind::U64,
            Extent::Static(1),
        ),
        AllocDecl::new("tile", MemorySpace::Shared, U32, Extent::Static(4)),
    ];
    k
}

/// `before` (the writes, the fences) runs first, then a block barrier, then thread 0 consumes what thread 1 copies.
fn kernel(before: Vec<Stmt>) -> KernelFn {
    let init = on(
        0,
        vec![Stmt::MbarInit {
            bar: at(0, 0),
            count: u(1),
        }],
    );
    let mut body = vec![init];
    body.extend(before);
    body.extend([Stmt::barrier(Scope::Block), consume(), copy()]);
    wrap(body)
}

fn run(k: &KernelFn) -> Result<u32, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let words: Vec<u8> = [1u32, 2, 4, 8]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let mut args = [
        KernelArg::Buffer(TypedBuffer::new(U32, vec![4], vec![1], words)),
        KernelArg::Buffer(TypedBuffer::new(U32, vec![1], vec![1], vec![0; 4])),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    Ok(u32::from_le_bytes(b.bytes[..4].try_into().unwrap()))
}

const MISSING: Result<u32, KernelTrap> = Err(KernelTrap::MissingProxyFenceGlobal { buffer: 0 });

/// Thread 1 writes the four elements (to the values 10, 20, 30, 40), then `between`, then the block barrier and the copy.
fn written_by_one(between: Vec<Stmt>) -> KernelFn {
    let mut before = vec![on(1, (0..4).map(|i| write(i, 10 * (i + 1))).collect())];
    before.extend(between);
    kernel(before)
}

#[test]
fn a_generic_global_store_then_an_async_read_needs_the_writers_fence() {
    // the program: no fence, the oracle traps
    assert_eq!(run(&written_by_one(vec![])), MISSING);
    // the control: the writer's own `fence.proxy.async.global` orders it, and the copy delivers the written values
    let fenced = written_by_one(vec![on(1, vec![fence(MemorySpace::Global)])]);
    assert_eq!(run(&fenced), Ok(100));
}

#[test]
fn a_shared_space_fence_does_not_cover_global_memory() {
    // `.async.global` limits the ordering to the global space; the `Shared` form leaves a global write unfenced
    let wrong = written_by_one(vec![on(1, vec![fence(MemorySpace::Shared)])]);
    assert_eq!(run(&wrong), MISSING);
}

#[test]
fn another_threads_fence_does_not_cover_a_write_it_did_not_make() {
    // thread 1 writes, thread 0 fences: the fence takes effect within a single thread (9.7.15.4: "bi-directional proxy fences
    // ... take effect within a single thread")
    let other = written_by_one(vec![on(0, vec![fence(MemorySpace::Global)])]);
    assert_eq!(run(&other), MISSING);
    // the control: a fence by the writer after the same writes
    let own = written_by_one(vec![on(1, vec![fence(MemorySpace::Global)])]);
    assert_eq!(run(&own), Ok(100));
}

#[test]
fn one_unfenced_element_is_enough_and_an_unwritten_source_needs_no_fence() {
    // only element 3 is written by a thread: the other three are host data
    let one = kernel(vec![on(1, vec![write(3, 8)])]);
    assert_eq!(run(&one), MISSING);
    // the control: nothing written in the kernel, so the source is host data the async proxy reads without a fence
    assert_eq!(run(&kernel(vec![])), Ok(15));
}

#[test]
fn a_later_write_unfences_the_element_again() {
    // fence, then write element 2 again: the new store is generic and unfenced
    let again = written_by_one(vec![on(1, vec![fence(MemorySpace::Global), write(2, 99)])]);
    assert_eq!(run(&again), MISSING);
}

#[test]
fn a_fence_does_not_clear_a_later_writers_store_to_the_same_element() {
    // thread 1 writes all four and, after a block barrier, thread 0 writes element 2 again; thread 1's fence follows. Element 2's
    // last write is thread 0's and no fence of thread 0 has followed it, so the async read still traps (the guard is who wrote last)
    let barrier = Stmt::barrier(Scope::Block);
    let rewritten = written_by_one(vec![
        barrier,
        on(0, vec![write(2, 99)]),
        on(1, vec![fence(MemorySpace::Global)]),
    ]);
    assert_eq!(run(&rewritten), MISSING);
    // the control: thread 0 fences its own rewrite too, and the copy delivers 10 + 20 + 99 + 40
    let both = written_by_one(vec![
        Stmt::barrier(Scope::Block),
        on(0, vec![write(2, 99), fence(MemorySpace::Global)]),
        on(1, vec![fence(MemorySpace::Global)]),
    ]);
    assert_eq!(run(&both), Ok(169));
}

#[test]
fn the_checker_admits_a_global_proxy_fence_and_refuses_the_spaces_with_no_async_form() {
    let with = |space| check_kernel(&written_by_one(vec![fence(space)]));
    assert_eq!(with(MemorySpace::Shared), Ok(()));
    assert_eq!(with(MemorySpace::Global), Ok(()));
    for space in [
        MemorySpace::Private,
        MemorySpace::Constant,
        MemorySpace::Tile,
    ] {
        assert!(
            matches!(with(space), Err(KernelError::SyncUnsupported { .. })),
            "{space:?}"
        );
    }
}
