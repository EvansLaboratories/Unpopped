// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A `Global` allocation is launch-wide scratch** (Triton union row 14, `global_scratch_alloc`): one instance per device,
//! seen by every block, not initialized, and race-checked as a global buffer is.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn int(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn cell(i: ScalarExpr) -> Place {
    Place::Alloc { alloc: 0, index: i }
}

fn out(i: i64) -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![int(i)],
    }
}

fn barrier() -> Stmt {
    Stmt::Barrier {
        scope: Scope::Device,
        kind: BarrierKind::Full,
    }
}

fn in_block(b: i64, then: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Local(0)),
            Box::new(int(b)),
        ),
        then: Block(then),
        els: Block(vec![]),
    }
}

/// Two blocks of one thread over a 4-element scratch; local 0 is the block index, local 1 a value.
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let mut stmts = vec![Stmt::Let {
        local: 0,
        init: ScalarExpr::Exec(ExecId::BlockIdx(0)),
    }];
    stmts.extend(body);
    KernelFn::new(
        "scratch",
        ElementKind::F32,
        vec![Param::buffer("out", U32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(U32)],
        Block(stmts),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [2, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "s",
        MemorySpace::Global,
        U32,
        Extent::Static(4),
    )])
}

fn run(body: Vec<Stmt>) -> Result<Vec<u8>, KernelTrap> {
    let k = kernel(body);
    check_kernel(&k).map_err(KernelTrap::Malformed)?;
    let mut args = vec![KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![1],
        vec![1],
        vec![0; 4],
    ))];
    run_launch(&k, &mut args)?;
    let KernelArg::Buffer(o) = &args[0] else {
        unreachable!("a buffer")
    };
    Ok(o.bytes.clone())
}

fn write_then_read(between: Vec<Stmt>) -> Vec<Stmt> {
    let mut body = vec![in_block(
        0,
        vec![Stmt::Store {
            place: cell(int(2)),
            value: int(41),
        }],
    )];
    body.extend(between);
    body.push(in_block(
        1,
        vec![
            Stmt::Load {
                local: 1,
                place: cell(int(2)),
            },
            Stmt::Store {
                place: out(0),
                value: ScalarExpr::Local(1),
            },
        ],
    ));
    body
}

#[test]
fn another_block_reads_what_one_wrote_after_a_device_barrier() {
    assert_eq!(run(write_then_read(vec![barrier()])), Ok(vec![41, 0, 0, 0]));
}

#[test]
fn the_same_read_without_the_barrier_is_a_race() {
    let r = run(write_then_read(vec![]));
    assert!(matches!(r, Err(KernelTrap::DataRace { .. })), "{r:?}");
}

#[test]
fn an_element_nobody_stored_is_uninitialized() {
    let body = vec![Stmt::Load {
        local: 1,
        place: cell(int(3)),
    }];
    assert_eq!(
        run(body),
        Err(KernelTrap::UninitializedScratch { alloc: 0 })
    );
}

#[test]
fn an_index_past_the_extent_traps() {
    let body = vec![Stmt::Load {
        local: 1,
        place: cell(int(4)),
    }];
    assert_eq!(run(body), Err(KernelTrap::AllocOutOfBounds { alloc: 0 }));
}

#[test]
fn a_raw_byte_address_into_scratch_is_refused() {
    let k = kernel(vec![Stmt::Load {
        local: 1,
        place: Place::AllocRaw {
            alloc: 0,
            byte_offset: int(0),
            elem: U32,
        },
    }]);
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::TypeMismatch { .. })
    ));
}
