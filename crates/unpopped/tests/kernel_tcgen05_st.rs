// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::Tcgen05St`** (`tcgen05.st.32x32b`; union rows CuTe 46, Triton 59): each thread writes its own
//! tensor-memory lane, the one `tcgen05.ld` reads back.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, KernelFn, Module, Place, Stmt, check_module};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch_module;
use unpopped_vocab::ElementKind::U32;

fn cu(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn thread() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

/// Each of `threads` threads stores its own index into column 1 of its lane.
fn kernel(threads: u32, dst: u32, count: u32) -> Module {
    let decl = |name, space, n| AllocDecl::new(name, space, U32, Extent::Static(n));
    let launch = LaunchShape::new([threads, 1, 1], [1, 1, 1]).with_subgroup(32, 32);
    let on_thread0 = |st| Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(thread()), Box::new(cu(0))),
        then: Block(vec![st]),
        els: Block(vec![]),
    };
    let k = KernelFn::new(
        "st",
        U32,
        vec![],
        vec![],
        Block(vec![
            on_thread0(Stmt::Tcgen05Alloc { d: 0, ncols: 32 }),
            Stmt::barrier(Scope::Block),
            Stmt::Store {
                place: Place::Alloc {
                    alloc: 1,
                    index: cu(0),
                },
                value: thread(),
            },
            Stmt::Tcgen05St {
                dst,
                col: cu(1),
                count,
                src: 1,
                shape: Default::default(),
                pack: false,
            },
            Stmt::barrier(Scope::Block),
            on_thread0(Stmt::Tcgen05Dealloc { d: 0, ncols: 32 }),
        ]),
    )
    .with_launch(launch)
    .with_allocs(vec![
        decl("tmem", MemorySpace::Tensor, 128 * 32),
        decl("frag", MemorySpace::Private, 1),
    ]);
    Module::new(vec![k])
}

#[test]
fn four_warps_write_their_own_lanes() {
    run_launch_module(&kernel(128, 0, 1), 0, &mut []).expect("no two threads share a lane");
}

#[test]
fn a_fifth_warp_reaches_the_first_ones_lanes_and_races() {
    let r = run_launch_module(&kernel(160, 0, 1), 0, &mut []);
    assert!(matches!(r, Err(KernelTrap::DataRace)), "{r:?}");
}

#[test]
fn the_checker_wants_tensor_memory_and_a_long_enough_register_side() {
    check_module(&kernel(128, 0, 1), 0).expect("the control");
    assert!(check_module(&kernel(128, 1, 1), 0).is_err());
    assert!(check_module(&kernel(128, 0, 2), 0).is_err());
}
