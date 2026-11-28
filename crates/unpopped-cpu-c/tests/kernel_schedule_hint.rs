// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `Stmt::ScheduleHint` (ROADMAP U55) is ignored by `unpopped-cpu-c`: ignoring a hint is always correct, so a kernel with hints lowers and
//! its serial C writes the oracle's bytes; the hint emits nothing and in particular is never turned into a barrier.

use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, ScheduleHint, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::F32;

#[path = "support/cc.rs"]
mod cc;
#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/kernel_data.rs"]
mod kernel_data;
#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/kernel_run.rs"]
mod kernel_run;
use kernel_run::run_c;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

fn kernel() -> KernelFn {
    let hint = |h| Stmt::ScheduleHint { hint: h };
    KernelFn::new(
        "hintc",
        F32,
        vec![
            Param::buffer("in", F32, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(F32)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0, tid()),
            },
            hint(ScheduleHint::Barrier { mask: 0x7f }),
            Stmt::Store {
                place: at(1, tid()),
                value: ScalarExpr::Add(
                    Box::new(ScalarExpr::Local(0)),
                    Box::new(ScalarExpr::Const(1.0)),
                ),
            },
            hint(ScheduleHint::GroupBarrier {
                mask: 1,
                size: 2,
                id: 3,
            }),
        ]),
    )
    .with_launch(LaunchShape::new([8, 1, 1], [1, 1, 1]))
}

fn args() -> Vec<KernelArg> {
    let data: Vec<f32> = (0..8).map(|i| i as f32 * 1.5).collect();
    vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &data)),
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &[0.0; 8])),
    ]
}

#[test]
fn a_kernel_with_hints_lowers_and_the_c_agrees_with_the_oracle() {
    let k = kernel();
    assert_eq!(check_kernel(&k), Ok(()));
    let g = CpuC
        .lower_kernel(&k)
        .expect("a hint is ignored, not declined");
    assert!(!g.source.contains("sched"), "nothing is emitted for a hint");
    let mut want = args();
    run_launch(&k, &mut want).expect("the oracle runs it");
    let KernelArg::Buffer(w) = &want[1] else {
        unreachable!()
    };
    if let Some(c) = run_c("hint_c", &k, &args()) {
        assert_eq!((c.status, &c.outs[0]), (0, &w.bytes));
    }
}
