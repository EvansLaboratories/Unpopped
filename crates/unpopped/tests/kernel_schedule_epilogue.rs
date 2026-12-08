// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A GEMM epilogue under a stated epilogue schedule** (union row CUTLASS 41): one thread per epilogue tile of the
//! accumulator matrix walks it sub-tile by sub-tile, in one of two store modes (`d = acc * 3` or `d += acc * 3`).
//! The tile and sub-tile come from `ScheduleSpec::epilogue`; every legal choice gives the hand result and the wrong
//! kernels fail by value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::schedule::{EpilogueSchedule, ScheduleSpec};
use unpopped_vocab::ElementKind::{I32, U32};

const M: u32 = 8;
const N: u32 = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Overwrite,
    Accumulate,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// The last sub-tile of each tile is never stored.
    SkipsLastSubtile,
    /// `Accumulate` that does not read the destination.
    ForgetsDestination,
}

fn c(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn at(buffer: u32, index: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

/// The flat index of element `(i, j)` of the calling thread's tile.
fn index(tile: [u32; 2], i: u32, j: u32) -> ScalarExpr {
    let t = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let per_row = c(N / tile[1]);
    let tr = ScalarExpr::Div(Box::new(t.clone()), Box::new(per_row.clone()));
    let tc = ScalarExpr::Sub(Box::new(t), Box::new(mul(tr.clone(), per_row)));
    let row = add(mul(tr, c(tile[0])), c(i));
    let col = add(mul(tc, c(tile[1])), c(j));
    add(mul(row, c(N)), col)
}

fn epilogue(spec: &ScheduleSpec, mode: Mode, fault: Fault) -> KernelFn {
    let e = spec.epilogue.expect("an epilogue schedule");
    let (tile, sub) = (e.tile.expect("tile"), e.subtile.expect("subtile"));
    let mut subtiles: Vec<[u32; 2]> = (0..tile[0] / sub[0])
        .flat_map(|r| (0..tile[1] / sub[1]).map(move |s| [r * sub[0], s * sub[1]]))
        .collect();
    if fault == Fault::SkipsLastSubtile {
        subtiles.pop();
    }
    let mut locals = Vec::new();
    let mut body = Vec::new();
    for [r, s] in subtiles {
        for (i, j) in (0..sub[0]).flat_map(|i| (0..sub[1]).map(move |j| (r + i, s + j))) {
            let l = u32::try_from(locals.len()).unwrap();
            locals.extend([LocalDecl::scalar(I32), LocalDecl::scalar(I32)]);
            body.push(Stmt::Load {
                local: l,
                place: at(0, index(tile, i, j)),
            });
            let mut value = mul(ScalarExpr::Local(l), ScalarExpr::ConstInt(3, I32));
            if mode == Mode::Accumulate && fault != Fault::ForgetsDestination {
                body.push(Stmt::Load {
                    local: l + 1,
                    place: at(1, index(tile, i, j)),
                });
                value = add(value, ScalarExpr::Local(l + 1));
            }
            body.push(Stmt::Store {
                place: at(1, index(tile, i, j)),
                value,
            });
        }
    }
    let threads = (M / tile[0]) * (N / tile[1]);
    KernelFn::new(
        "epilogue",
        I32,
        vec![
            Param::buffer("acc", I32, BufferRole::Read, Some(1)),
            Param::buffer("d", I32, BufferRole::ReadWrite, Some(1)),
        ],
        locals,
        Block(body),
    )
    .with_launch(LaunchShape::new([threads, 1, 1], [1, 1, 1]))
    .with_schedule(spec.clone())
}

fn spec(tile: [u32; 2], subtile: [u32; 2]) -> ScheduleSpec {
    ScheduleSpec {
        epilogue: Some(EpilogueSchedule {
            tile: Some(tile),
            subtile: Some(subtile),
        }),
        ..ScheduleSpec::default()
    }
}

fn acc() -> Vec<i32> {
    (0..64).map(|i| i * 5 % 17 - 8).collect()
}

fn old() -> Vec<i32> {
    (0..64).map(|i| 1000 + i).collect()
}

fn reference(mode: Mode) -> Vec<f64> {
    acc()
        .iter()
        .zip(old())
        .map(|(&a, d)| match mode {
            Mode::Overwrite => f64::from(a * 3),
            Mode::Accumulate => f64::from(a * 3 + d),
        })
        .collect()
}

fn run(k: &KernelFn) -> Vec<f64> {
    assert_eq!(check_kernel(k), Ok(()));
    let buffer = |v: &[i32]| KernelArg::Buffer(TypedBuffer::from_i32(&[v.len() as i64], v));
    let mut args = [buffer(&acc()), buffer(&old())];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(d) = &args[1] else {
        unreachable!("a buffer")
    };
    d.to_f64_vec()
}

#[test]
fn every_tiling_and_store_mode_gives_the_epilogue() {
    for (tile, sub) in [([4, 8], [4, 2]), ([8, 4], [2, 4]), ([4, 4], [1, 1])] {
        for mode in [Mode::Overwrite, Mode::Accumulate] {
            let got = run(&epilogue(&spec(tile, sub), mode, Fault::None));
            assert_eq!(got, reference(mode), "{tile:?} {sub:?} {mode:?}");
        }
    }
}

#[test]
fn a_wrong_epilogue_gives_a_wrong_matrix() {
    let s = spec([4, 8], [4, 2]);
    for fault in [Fault::SkipsLastSubtile, Fault::ForgetsDestination] {
        let got = run(&epilogue(&s, Mode::Accumulate, fault));
        assert_ne!(got, reference(Mode::Accumulate), "{fault:?}");
    }
}
