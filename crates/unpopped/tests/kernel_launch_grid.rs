// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::LaunchGrid` (ROADMAP U49): what the checker admits, and what `run_launch_module` computes.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelError, KernelFn, LaunchStream, LocalDecl, Module, Param,
    Place, Stmt, check_module,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch_module;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at(buffer: u32, index: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

fn buffer(name: &str) -> Param {
    Param::buffer(name, U32, BufferRole::ReadWrite, Some(1))
}

/// A child of one thread: `data[0] = data[0] * 10 + digit`, so the order the grids ran in is the number's digits.
fn append(digit: i64) -> KernelFn {
    KernelFn::new(
        "append",
        ElementKind::I32,
        vec![buffer("data")],
        vec![LocalDecl::scalar(U32)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0, u(0)),
            },
            Stmt::Store {
                place: at(0, u(0)),
                value: ScalarExpr::Add(
                    Box::new(ScalarExpr::Mul(
                        Box::new(ScalarExpr::Local(0)),
                        Box::new(u(10)),
                    )),
                    Box::new(u(digit)),
                ),
            },
        ]),
    )
}

fn launch(callee: u32, stream: LaunchStream) -> Stmt {
    Stmt::LaunchGrid {
        callee,
        grid: [u(1), u(1), u(1)],
        block: [1, 1, 1],
        stream,
        args: vec![CallArg::Buffer(0)],
    }
}

fn parent(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "parent",
        ElementKind::I32,
        vec![buffer("data")],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(m: &Module, start: u32) -> Result<u32, KernelTrap> {
    let mut args = [KernelArg::Buffer(TypedBuffer::from_u32(&[1], &[start]))];
    run_launch_module(m, 0, &mut args)?;
    let KernelArg::Buffer(b) = &args[0] else {
        panic!("a buffer")
    };
    Ok(u32::try_from(b.to_i128_vec()[0]).expect("a u32"))
}

#[test]
fn tail_grids_run_after_every_other_grid_and_each_in_launch_order() {
    // the tail grids are launched FIRST in program order and still run last
    let m = Module::new(vec![
        parent(vec![
            launch(1, LaunchStream::Tail),
            launch(2, LaunchStream::Null),
            launch(3, LaunchStream::Tail),
            launch(4, LaunchStream::FireAndForget),
        ]),
        append(1),
        append(2),
        append(3),
        append(4),
    ]);
    check_module(&m, 0).expect("checks");
    assert_eq!(run(&m, 0), Ok(2413));
}

#[test]
fn a_child_sees_what_the_parent_wrote_and_runs_after_the_parent_grid() {
    // the parent stores 5 AFTER launching: the child still starts from it, since it runs after the parent grid
    let m = Module::new(vec![
        parent(vec![
            launch(1, LaunchStream::Null),
            Stmt::Store {
                place: at(0, u(0)),
                value: u(5),
            },
        ]),
        append(7),
    ]);
    assert_eq!(run(&m, 0), Ok(57));
}

#[test]
fn a_child_grid_launches_its_own_children_before_the_parents_next_grid() {
    let middle = KernelFn::new(
        "middle",
        ElementKind::I32,
        vec![buffer("data")],
        vec![],
        Block(vec![launch(2, LaunchStream::Null)]),
    );
    let m = Module::new(vec![
        parent(vec![
            launch(1, LaunchStream::Null),
            launch(3, LaunchStream::Null),
        ]),
        middle,
        append(1),
        append(2),
    ]);
    assert_eq!(run(&m, 0), Ok(12));
}

#[test]
fn every_thread_of_the_child_grid_runs() {
    let child = KernelFn::new(
        "each",
        ElementKind::I32,
        vec![buffer("data")],
        vec![],
        Block(vec![Stmt::Store {
            place: at(
                0,
                ScalarExpr::Add(
                    Box::new(ScalarExpr::Mul(
                        Box::new(ScalarExpr::Exec(ExecId::BlockIdx(0))),
                        Box::new(u(2)),
                    )),
                    Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
                ),
            ),
            value: u(1),
        }]),
    );
    let m = Module::new(vec![
        parent(vec![Stmt::LaunchGrid {
            callee: 1,
            grid: [u(3), u(1), u(1)],
            block: [2, 1, 1],
            stream: LaunchStream::Null,
            args: vec![CallArg::Buffer(0)],
        }]),
        child,
    ]);
    let mut args = [KernelArg::Buffer(TypedBuffer::from_u32(&[7], &[0; 7]))];
    run_launch_module(&m, 0, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        panic!("a buffer")
    };
    assert_eq!(b.to_i128_vec(), vec![1, 1, 1, 1, 1, 1, 0]);
}

fn refused(m: &Module, needle: &str) {
    match check_module(m, 0) {
        Err(KernelError::CallUnsupported { what }) => {
            assert!(what.contains(needle), "{what}");
        }
        other => panic!("expected a refusal naming {needle:?}, got {other:?}"),
    }
}

#[test]
fn the_checker_refuses_each_illegal_launch_by_name() {
    let one = |st: Stmt, child: KernelFn| Module::new(vec![parent(vec![st]), child]);
    // control: the legal form checks
    check_module(&one(launch(1, LaunchStream::Null), append(1)), 0).expect("legal");

    let mut st = launch(1, LaunchStream::Null);
    if let Stmt::LaunchGrid { block, .. } = &mut st {
        *block = [2048, 1, 1];
    }
    refused(&one(st, append(1)), "1024");

    let mut st = launch(1, LaunchStream::Null);
    if let Stmt::LaunchGrid { grid, .. } = &mut st {
        grid[0] = ScalarExpr::ConstInt(1, ElementKind::I32);
    }
    refused(&one(st, append(1)), "not a U32");

    refused(
        &one(
            launch(1, LaunchStream::Null),
            append(1).with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1])),
        ),
        "launch shape of its own",
    );

    // recursion through a launch has no bound yet
    let m = Module::new(vec![parent(vec![launch(0, LaunchStream::Null)])]);
    assert!(matches!(
        check_module(&m, 0),
        Err(KernelError::CallCycle { .. })
    ));
}

#[test]
fn a_grid_extent_of_zero_traps() {
    let mut st = launch(1, LaunchStream::Null);
    if let Stmt::LaunchGrid { grid, .. } = &mut st {
        grid[1] = u(0);
    }
    let m = Module::new(vec![parent(vec![st]), append(1)]);
    assert_eq!(
        run(&m, 0),
        Err(KernelTrap::Unsupported("a child grid extent of zero"))
    );
}
