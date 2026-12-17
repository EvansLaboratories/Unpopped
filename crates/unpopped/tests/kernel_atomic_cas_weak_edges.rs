// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The weak compare-exchange's spurious failure and a failed release** (ROADMAP U4): the spurious failure is the first
//! try that would have stored, not the first try; and a compare-exchange that does not store takes back the release it
//! would have made, so an earlier release by the same thread still publishes what it did.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch_with_limit;
use unpopped_vocab::ElementKind;

use MemoryOrder::{Acquire, Relaxed, Release};

const I32: ElementKind = ElementKind::I32;
const U32: ElementKind = ElementKind::U32;
const DEV: Scope = Scope::Device;

fn c(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn local(l: u32) -> ScalarExpr {
    ScalarExpr::Local(l)
}

fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

fn zero() -> ScalarExpr {
    ScalarExpr::ConstInt(0, U32)
}

fn cmp(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

fn block_is(t: i64) -> ScalarExpr {
    cmp(
        BinaryOp::CmpEq,
        ScalarExpr::Exec(ExecId::BlockIdx(0)),
        ScalarExpr::ConstInt(i128::from(t), U32),
    )
}

fn when(cond: ScalarExpr, then: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond,
        then: Block(then),
        els: Block(vec![]),
    }
}

/// Buffers: 0 `data`, 1 `flag`, 2 `out`; locals 0 `old`, 1 `expected`, 2 `stored`, 3 `i`, 4 the late read.
fn kernel(grid: u32, body: Vec<Stmt>) -> KernelFn {
    let params = vec![
        Param::buffer("data", I32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("flag", I32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("out", I32, BufferRole::ReadWrite, Some(1)),
    ];
    let locals = vec![
        LocalDecl::scalar(I32),
        LocalDecl::scalar(I32),
        LocalDecl::scalar(ElementKind::Bool),
        LocalDecl::scalar(I32),
        LocalDecl::scalar(I32),
    ];
    let launch = LaunchShape::new([1, 1, 1], [grid, 1, 1]).with_subgroup(4, 4);
    KernelFn::new("weak", I32, params, locals, Block(body)).with_launch(launch)
}

fn args() -> Vec<KernelArg> {
    (0..3)
        .map(|_| KernelArg::Buffer(TypedBuffer::new(I32, vec![4], vec![1], vec![0; 16])))
        .collect()
}

fn words(a: &KernelArg) -> Vec<i32> {
    let KernelArg::Buffer(b) = a else {
        unreachable!()
    };
    b.bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn weak(expected: ScalarExpr, order: MemoryOrder) -> Stmt {
    Stmt::AtomicCasWeak {
        place: at(1, zero()),
        expected,
        desired: c(1),
        old: Some(0),
        stored: 2,
        order,
        failure: Relaxed,
        scope: DEV,
    }
}

fn run(k: &KernelFn) -> Result<Vec<KernelArg>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let mut a = args();
    run_launch_with_limit(k, &mut a, 20_000)?;
    Ok(a)
}

/// One thread, one statement run three times: `expected` is 7 (a mismatch) the first time and 0 after, `flag` starts at 0.
/// `out[i]` is whether iteration `i` stored.
#[test]
fn a_mismatch_does_not_use_up_the_spurious_failure() {
    let record = Stmt::If {
        cond: local(2),
        then: Block(vec![Stmt::Store {
            place: at(2, local(3)),
            value: c(1),
        }]),
        els: Block(vec![]),
    };
    let step = Stmt::Assign {
        local: 3,
        value: ScalarExpr::Add(Box::new(local(3)), Box::new(c(1))),
    };
    let body = vec![
        Stmt::Let {
            local: 1,
            init: c(7),
        },
        Stmt::Let {
            local: 3,
            init: c(0),
        },
        Stmt::While {
            cond: cmp(BinaryOp::CmpLt, local(3), c(3)),
            body: Block(vec![
                weak(local(1), Relaxed),
                record,
                // the expected value is 0 from the second try on
                Stmt::Assign {
                    local: 1,
                    value: c(0),
                },
                step,
            ]),
        },
    ];
    let a = run(&kernel(1, body)).expect("runs");
    // try 0: 7 against 0, a mismatch. try 1: 0 against 0, the first match, so it fails spuriously. try 2: stores.
    assert_eq!(words(&a[2])[..3], [0, 0, 1]);
    assert_eq!(words(&a[1])[0], 1);
}

fn flag_up(order: MemoryOrder) -> Stmt {
    Stmt::AtomicRmw {
        op: AtomicOp::Exchange,
        place: at(1, zero()),
        value: c(1),
        old: None,
        order,
        scope: DEV,
    }
}

/// Block 0: `data = 42`, a `Release` set of the flag, then `failing`. Block 1 spins on the flag with an acquire and
/// copies the data to `out[0]`.
fn handoff(failing: Vec<Stmt>) -> KernelFn {
    let mut first = vec![
        Stmt::Store {
            place: at(0, zero()),
            value: c(42),
        },
        flag_up(Release),
    ];
    first.extend(failing);
    let seen = cmp(BinaryOp::CmpEq, local(0), c(1));
    let second = vec![
        Stmt::While {
            cond: c(1),
            body: Block(vec![
                Stmt::AtomicCas {
                    place: at(1, zero()),
                    expected: c(1),
                    desired: c(1),
                    old: Some(0),
                    order: Acquire,
                    scope: DEV,
                },
                when(seen, vec![Stmt::Break]),
            ]),
        },
        Stmt::Load {
            local: 1,
            place: at(0, zero()),
        },
        Stmt::Store {
            place: at(2, zero()),
            value: local(1),
        },
    ];
    kernel(2, vec![when(block_is(0), first), when(block_is(1), second)])
}

fn out0(k: &KernelFn) -> Result<i32, KernelTrap> {
    run(k).map(|a| words(&a[2])[0])
}

#[test]
fn a_failed_release_leaves_the_earlier_release_publishing_what_it_did() {
    // the control: with nothing after the release, the reader gets the data and there is no race
    assert_eq!(out0(&handoff(vec![])), Ok(42));
    // a strong compare-exchange of `Release` that does not match (the flag is 1, it expects 7)
    let mismatch = Stmt::AtomicCas {
        place: at(1, zero()),
        expected: c(7),
        desired: c(2),
        old: None,
        order: Release,
        scope: DEV,
    };
    assert_eq!(out0(&handoff(vec![mismatch])), Ok(42), "a mismatch");
    // a weak one that matches (the flag is 1) but fails spuriously the first time
    assert_eq!(
        out0(&handoff(vec![weak(c(1), Release)])),
        Ok(42),
        "a spurious failure"
    );
}

/// Like [`handoff`], but block 0 also stores `data[1]` after its release and before `failing`, and block 1 copies that.
fn late_write(failing: Vec<Stmt>) -> KernelFn {
    let mut k = handoff(vec![]);
    let Stmt::If { then, .. } = &mut k.body.0[0] else {
        unreachable!()
    };
    then.0.push(Stmt::Store {
        place: at(0, ScalarExpr::ConstInt(1, U32)),
        value: c(43),
    });
    then.0.extend(failing);
    let Stmt::If { then, .. } = &mut k.body.0[1] else {
        unreachable!()
    };
    // the reader copies data[1] as well
    then.0.push(Stmt::Load {
        local: 4,
        place: at(0, ScalarExpr::ConstInt(1, U32)),
    });
    k
}

/// What a failed release must not do is publish the write that came after the earlier release: the reader that acquired the
/// earlier one has no order with it.
#[test]
fn a_failed_release_does_not_publish_what_came_after_the_earlier_one() {
    let mismatch = Stmt::AtomicCas {
        place: at(1, zero()),
        expected: c(7),
        desired: c(2),
        old: None,
        order: Release,
        scope: DEV,
    };
    for (what, failing) in [
        ("a mismatch", mismatch),
        ("a spurious failure", weak(c(1), Release)),
    ] {
        assert_eq!(
            run(&late_write(vec![failing])).map(|_| ()),
            Err(KernelTrap::DataRace),
            "{what}"
        );
    }
    // the control: with the failing release gone, the same late write is a race too (it was never published at all)
    assert_eq!(
        run(&late_write(vec![])).map(|_| ()),
        Err(KernelTrap::DataRace)
    );
}

/// A thread's spurious failure is remembered across a barrier: one thread runs the statement three times with a block barrier
/// after each, `expected` 0 throughout. The first try fails spuriously, the second stores, the third finds 1.
#[test]
fn a_spurious_failure_is_remembered_across_a_barrier() {
    let record = Stmt::If {
        cond: local(2),
        then: Block(vec![Stmt::Store {
            place: at(2, local(3)),
            value: c(1),
        }]),
        els: Block(vec![]),
    };
    let body = vec![
        Stmt::Let {
            local: 3,
            init: c(0),
        },
        Stmt::While {
            cond: cmp(BinaryOp::CmpLt, local(3), c(3)),
            body: Block(vec![
                weak(c(0), Relaxed),
                record,
                Stmt::barrier(Scope::Block),
                Stmt::Assign {
                    local: 3,
                    value: ScalarExpr::Add(Box::new(local(3)), Box::new(c(1))),
                },
            ]),
        },
    ];
    let a = run(&kernel(1, body)).expect("runs");
    assert_eq!(words(&a[2])[..3], [0, 1, 0]);
    assert_eq!(words(&a[1])[0], 1);
}
