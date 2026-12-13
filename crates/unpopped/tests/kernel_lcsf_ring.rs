// SPDX-License-Identifier: MIT OR Apache-2.0
//! **An output-side stage ring inside a persistent task loop** (union row ThunderKittens 42, the store half of the
//! load-compute-store-finalize template). Block `b` of `B` takes tasks `b`, `b + B`, ...; each task is computed into one
//! of two `Shared` stages while the block stores the previous task's stage out, and a finalize step drains the last one.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::I32;

const WIDTH: i64 = 8;
const TASKS: i64 = 7;

const NTASKS: u32 = 0;
const TASK: u32 = 1;
const VALUE: u32 = 2;
const PENDING: u32 = 3;
const SLOT: u32 = 4;
const DRAINED: u32 = 5;

fn c(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn id(e: ExecId) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(ScalarExpr::Exec(e)),
        CastSpec {
            to: I32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

fn tid() -> ScalarExpr {
    id(ExecId::ThreadIdx(0))
}

fn local(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn sub(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Sub(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn task_element(buffer: u32, task: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![add(mul(task, c(WIDTH)), tid())],
    }
}

/// Element `i` of stage `slot`.
fn stage(slot: ScalarExpr, i: ScalarExpr) -> Place {
    Place::Alloc {
        alloc: 0,
        index: add(mul(slot, c(WIDTH)), i),
    }
}

/// Store the stage filled before `SLOT` out as task `PENDING`, if there is one. It is the other stage from the one being
/// filled, so no barrier separates the fill from this; the read is mirrored across threads.
fn drain() -> Stmt {
    let other = sub(c(1), local(SLOT));
    let mirror = sub(c(WIDTH - 1), tid());
    Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpGe, Box::new(local(PENDING)), Box::new(c(0))),
        then: Block(vec![
            Stmt::Load {
                local: DRAINED,
                place: stage(other, mirror),
            },
            Stmt::Store {
                place: task_element(1, local(PENDING)),
                value: local(DRAINED),
            },
        ]),
        els: Block::default(),
    }
}

/// One iteration: compute the task into its stage while the previous task's stage is stored out.
fn one_task(barrier: bool) -> Vec<Stmt> {
    let mut out = vec![
        Stmt::Load {
            local: VALUE,
            place: task_element(0, local(TASK)),
        },
        Stmt::Store {
            place: stage(local(SLOT), tid()),
            value: add(mul(local(VALUE), c(3)), local(TASK)),
        },
    ];
    out.push(drain());
    // the next task fills the stage just drained
    if barrier {
        out.push(Stmt::barrier(Scope::Block));
    }
    out.extend([
        Stmt::Assign {
            local: PENDING,
            value: local(TASK),
        },
        Stmt::Assign {
            local: SLOT,
            value: sub(c(1), local(SLOT)),
        },
    ]);
    out
}

/// The kernel on `blocks` resident blocks; without `barrier` a thread refills a stage others are still draining.
fn kernel(blocks: u32, barrier: bool) -> KernelFn {
    let body = vec![
        Stmt::Let {
            local: PENDING,
            init: c(-1),
        },
        Stmt::Let {
            local: SLOT,
            init: c(0),
        },
        Stmt::For {
            local: TASK,
            start: id(ExecId::BlockIdx(0)),
            end: local(NTASKS),
            step: id(ExecId::GridDim(0)),
            unroll: Unroll::default(),
            body: Block(one_task(barrier)),
        },
        // finalize: the last task is still in its stage
        drain(),
    ];
    KernelFn::new(
        "lcsf_ring",
        I32,
        vec![
            Param::buffer("input", I32, BufferRole::Read, Some(1)),
            Param::buffer("out", I32, BufferRole::ReadWrite, Some(1)),
            Param::scalar("ntasks", I32, NTASKS),
        ],
        vec![LocalDecl::scalar(I32); 6],
        Block(body),
    )
    .with_launch(LaunchShape::new([WIDTH as u32, 1, 1], [blocks, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "stages",
        MemorySpace::Shared,
        I32,
        Extent::Static(2 * WIDTH as u32),
    )])
}

fn input(i: i64) -> i32 {
    (i * i % 101) as i32 - 50
}

fn run(k: &KernelFn) -> Result<Vec<i32>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let n = WIDTH * TASKS;
    let bytes = (0..n).flat_map(|i| input(i).to_le_bytes()).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::new(I32, vec![n], vec![1], bytes)),
        KernelArg::Buffer(TypedBuffer::new(
            I32,
            vec![n],
            vec![1],
            vec![0; 4 * n as usize],
        )),
        KernelArg::Int(i128::from(TASKS)),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    Ok(b.bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect())
}

#[test]
fn every_block_count_stores_every_task() {
    let want: Vec<i32> = (0..TASKS)
        .flat_map(|t| (0..WIDTH).map(move |i| input(t * WIDTH + WIDTH - 1 - i) * 3 + t as i32))
        .collect();
    // one block, a count that does not divide the tasks, one block per task, and more blocks than tasks
    for blocks in [1, 3, 7, 10] {
        assert_eq!(
            run(&kernel(blocks, true)),
            Ok(want.clone()),
            "{blocks} blocks"
        );
    }
}

#[test]
fn a_ring_without_its_barrier_traps() {
    assert!(run(&kernel(1, false)).is_err());
}
