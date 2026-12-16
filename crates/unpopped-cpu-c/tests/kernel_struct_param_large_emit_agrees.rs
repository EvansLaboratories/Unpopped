// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A struct parameter of 320 fields (the walker's array bound, ROADMAP U107) goes through serial C and agrees with the
//! interpreter.** The struct is passed flattened, one C argument per field. The emitter has no size limit of its own, so this pins
//! that it neither truncates nor reorders at that width: the first, a middle and the last field are read, and each differs.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, StructField};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

#[path = "support/cc.rs"]
mod cc;
#[expect(
    dead_code,
    reason = "the shared driver; this file uses the part that runs a launched kernel"
)]
#[path = "support/kernel_run.rs"]
mod kernel_run;
#[path = "support/launch_run.rs"]
mod launch_run;
use launch_run::agree_launch;

const F32: ElementKind = ElementKind::F32;
const U32: ElementKind = ElementKind::U32;
const FIELDS: u32 = 320;
const PICKS: [u32; 4] = [0, 1, 159, 319];

fn kernel() -> KernelFn {
    let fields = (0..FIELDS)
        .map(|i| StructField::new(format!("f{i}"), F32, i))
        .collect();
    let store = |slot: usize, local: u32| Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::ConstInt(slot as i128, U32)],
        },
        value: ScalarExpr::Local(local),
    };
    KernelFn::new(
        "wide",
        F32,
        vec![
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
            Param::structure("cfg", fields),
        ],
        (0..FIELDS).map(|_| LocalDecl::scalar(F32)).collect(),
        Block(
            PICKS
                .iter()
                .enumerate()
                .map(|(slot, f)| store(slot, *f))
                .collect(),
        ),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn args() -> Vec<KernelArg> {
    vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[-1.0; 4])),
        KernelArg::Struct(
            (0..FIELDS)
                .map(|i| KernelArg::Float(f64::from(i) * 1.5 + 0.25))
                .collect(),
        ),
    ]
}

#[test]
fn a_320_field_struct_lowers_and_agrees_with_the_interpreter() {
    let k = kernel();
    let c = CpuC
        .lower_kernel(&k)
        .expect("a wide struct parameter lowers");
    let text = format!("{c:?}");
    for f in PICKS {
        assert!(
            text.contains(&format!("f{f}")),
            "field f{f} is spelled in the C"
        );
    }
    agree_launch("320 fields", &k, args());
}
