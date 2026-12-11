// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::RegisterBudget`** (union rows CUDA 15 and 79, CuTe 58, CUTLASS 60, Mojo 9, Triton 58): the warpgroups of one block move
//! registers between themselves (PTX `setmaxnreg`). It changes no value, so the interpreter runs a kernel with it to the
//! same result as without it; the checker owns the shape rules.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}
fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}
fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}
fn budget(regs: &[u32]) -> Stmt {
    Stmt::RegisterBudget {
        regs_per_thread: regs.to_vec(),
    }
}
/// `(tid + shift) % 256`, written without a remainder operator.
fn wrapped(shift: i64) -> ScalarExpr {
    let sum = add(tid(), u(shift));
    let over = ScalarExpr::Div(Box::new(sum.clone()), Box::new(u(256)));
    ScalarExpr::Sub(
        Box::new(sum),
        Box::new(ScalarExpr::Mul(Box::new(over), Box::new(u(256)))),
    )
}

/// Two warpgroups. Each thread stores `tid + 1` in shared memory, then reads what the thread `shift` places on stored. The
/// first warpgroup gives up registers around the exchange and takes them back after it.
fn exchange(shift: i64, with_budget: bool) -> KernelFn {
    let shared = |index| Place::Alloc { alloc: 0, index };
    let mut body = vec![
        Stmt::Store {
            place: shared(tid()),
            value: add(tid(), u(1)),
        },
        Stmt::barrier(Scope::Block),
        Stmt::Load {
            local: 0,
            place: shared(wrapped(shift)),
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![tid()],
            },
            value: ScalarExpr::Local(0),
        },
    ];
    if with_budget {
        body.insert(0, budget(&[40, 216]));
        body.push(budget(&[128, 128]));
    }
    let mut k = KernelFn::new(
        "exchange",
        U32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([256, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = vec![AllocDecl::new(
        "data",
        MemorySpace::Shared,
        U32,
        Extent::Static(256),
    )];
    k
}

fn run(k: &KernelFn) -> Vec<u32> {
    assert_eq!(check_kernel(k), Ok(()));
    let mut args = [KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![256],
        vec![1],
        vec![0u8; 1024],
    ))];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        panic!("a buffer")
    };
    b.bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// What the exchange between the two warpgroups must write: each thread sees its opposite number's value.
fn reference() -> Vec<u32> {
    (0..256).map(|t| (t + 128) % 256 + 1).collect()
}

#[test]
fn a_budget_changes_no_value() {
    assert_eq!(run(&exchange(128, true)), reference());
    assert_eq!(run(&exchange(128, false)), reference());
}

#[test]
fn an_exchange_with_the_wrong_partner_differs() {
    assert_ne!(run(&exchange(64, true)), reference());
}

fn refused(k: &KernelFn) -> bool {
    matches!(
        check_kernel(k),
        Err(KernelError::RegisterBudgetUnsupported { .. })
    )
}

fn alone(st: Stmt, launch: LaunchShape) -> KernelFn {
    KernelFn::new("b", U32, vec![], vec![], Block(vec![st])).with_launch(launch)
}

fn warpgroups(n: u32) -> LaunchShape {
    LaunchShape::new([128 * n, 1, 1], [1, 1, 1]).with_subgroup(32, 32)
}

#[test]
fn one_count_per_warpgroup() {
    assert_eq!(
        check_kernel(&alone(budget(&[64, 192]), warpgroups(2))),
        Ok(())
    );
    assert!(refused(&alone(budget(&[64]), warpgroups(2))));
    assert!(refused(&alone(budget(&[64, 64, 64]), warpgroups(2))));
}

#[test]
fn each_count_is_a_multiple_of_8_from_24_to_256() {
    for ok in [24, 32, 256] {
        assert_eq!(check_kernel(&alone(budget(&[ok]), warpgroups(1))), Ok(()));
    }
    for bad in [0, 16, 28, 264] {
        assert!(refused(&alone(budget(&[bad]), warpgroups(1))), "{bad}");
    }
}

#[test]
fn the_launch_is_whole_warpgroups() {
    let half = LaunchShape::new([64, 1, 1], [1, 1, 1]).with_subgroup(32, 32);
    let no_subgroup = LaunchShape::new([128, 1, 1], [1, 1, 1]);
    let two_rows = LaunchShape::new([128, 2, 1], [1, 1, 1]).with_subgroup(32, 32);
    for launch in [half, no_subgroup, two_rows] {
        assert!(refused(&alone(budget(&[64]), launch)));
    }
}

#[test]
fn it_may_not_sit_under_thread_dependent_control() {
    let first_group = ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(tid()), Box::new(u(128)));
    let st = Stmt::If {
        cond: first_group,
        then: Block(vec![budget(&[64, 64])]),
        els: Block(vec![]),
    };
    assert_eq!(
        check_kernel(&alone(st, warpgroups(2))),
        Err(KernelError::BarrierDivergent)
    );
}

/// Warp specialization with a register budget per role (Triton row 58): warpgroup 0 only produces, with few registers;
/// warpgroup 1 only consumes, with the rest. The roles are an `If` on the thread index joined by a named barrier.
fn specialized(consumer_waits: bool) -> KernelFn {
    let shared = |index| Place::Alloc { alloc: 0, index };
    let both = 256;
    let meet = |kind| Stmt::Barrier {
        scope: Scope::Block,
        kind,
    };
    let producer = vec![
        Stmt::Store {
            place: shared(tid()),
            value: add(tid(), u(1)),
        },
        meet(BarrierKind::NamedArrive { id: 1, count: both }),
    ];
    let mine = ScalarExpr::Sub(Box::new(tid()), Box::new(u(128)));
    let mut consumer = vec![
        Stmt::Load {
            local: 0,
            place: shared(mine),
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![tid()],
            },
            value: ScalarExpr::Local(0),
        },
    ];
    if consumer_waits {
        consumer.insert(0, meet(BarrierKind::Named { id: 1, count: both }));
    }
    let is_producer = ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(tid()), Box::new(u(128)));
    let roles = Stmt::If {
        cond: is_producer,
        then: Block(producer),
        els: Block(consumer),
    };
    let mut k = exchange(0, false);
    k.body = Block(vec![budget(&[40, 216]), roles]);
    k
}

#[test]
fn each_role_of_a_specialized_kernel_has_its_own_budget() {
    let want: Vec<u32> = (0..256)
        .map(|t| if t < 128 { 0 } else { t - 127 })
        .collect();
    assert_eq!(run(&specialized(true)), want);
}

#[test]
fn a_consumer_that_does_not_wait_does_not_run_cleanly() {
    let mut args = [KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![256],
        vec![1],
        vec![0u8; 1024],
    ))];
    let k = specialized(false);
    assert_eq!(check_kernel(&k), Ok(()));
    let outcome = run_launch(&k, &mut args);
    assert!(outcome.is_err(), "{outcome:?}");
}
