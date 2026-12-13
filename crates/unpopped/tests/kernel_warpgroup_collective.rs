// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Shuffle` and `Broadcast` at `Warpgroup` scope** (union row ThunderKittens 12): the lanes are numbered over the 128
//! threads of a warpgroup, so a read crosses subgroups; the other collectives are refused at that scope.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{ReduceOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelError, KernelFn, LocalDecl, Param, Place, ShuffleMode,
    Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::U32;

const THREADS: u32 = 256;

fn u(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

/// Every thread contributes its id and stores what the collective gives it.
fn kernel(kind: CollectiveKind, threads: u32) -> KernelFn {
    KernelFn::new(
        "warpgroup_collective",
        U32,
        vec![Param::buffer("out", U32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(vec![
            Stmt::Collective {
                kind,
                value: tid(),
                result: 0,
                scope: Scope::Warpgroup,
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![tid()],
                },
                value: ScalarExpr::Local(0),
            },
        ]),
    )
    .with_launch(LaunchShape::new([threads, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
}

fn run(kind: CollectiveKind) -> Vec<u32> {
    let k = kernel(kind, THREADS);
    let bytes = vec![0; THREADS as usize * 4];
    let out = TypedBuffer::new(U32, vec![i64::from(THREADS)], vec![1], bytes);
    let mut args = [KernelArg::Buffer(out)];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[0] else {
        unreachable!("one buffer argument")
    };
    out.bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().expect("four bytes")))
        .collect()
}

#[test]
fn a_broadcast_reads_a_lane_of_the_threads_own_warpgroup() {
    let got = run(CollectiveKind::Broadcast { lane: u(100) });
    for (t, v) in (0..THREADS).zip(got) {
        assert_eq!(v, t / 128 * 128 + 100, "thread {t}");
    }
}

#[test]
fn a_shuffle_crosses_subgroups_and_stays_in_the_warpgroup() {
    let shuffle = |mode, by| {
        run(CollectiveKind::Shuffle {
            mode,
            operand: u(by),
        })
    };
    let down = shuffle(ShuffleMode::Down, 40);
    let xor = shuffle(ShuffleMode::Xor, 96);
    for t in 0..THREADS {
        let (base, lane) = (t / 128 * 128, t % 128);
        // a source past the last lane leaves the thread its own value
        let want = if lane + 40 < 128 { t + 40 } else { t };
        assert_eq!(down[t as usize], want, "down, thread {t}");
        assert_eq!(xor[t as usize], base + (lane ^ 96), "xor, thread {t}");
    }
}

#[test]
fn only_shuffle_and_broadcast_in_whole_warpgroups_are_admitted() {
    let reduce = CollectiveKind::Reduce(ReduceOp::Sum);
    assert!(matches!(
        check_kernel(&kernel(reduce, THREADS)),
        Err(KernelError::CollectiveUnsupported { .. })
    ));
    let broadcast = || CollectiveKind::Broadcast { lane: u(0) };
    check_kernel(&kernel(broadcast(), 128)).expect("one warpgroup");
    assert!(matches!(
        check_kernel(&kernel(broadcast(), 64)),
        Err(KernelError::BadBarrierScope)
    ));
}
