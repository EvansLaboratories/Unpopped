// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `Bitcast` between a byte and `Fp8E4M3FN` is a plain bit reinterpretation in the IR (and the interpreter). cpu_c has no C
//! type or conversion helper for an 8-bit float, so it declines the kernel by name, never approximates it.

use unpopped::exec::LaunchShape;
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Module, Param, Place, Stmt};
use unpopped_cpu_c::lower_module;
use unpopped_vocab::ElementKind::{F32, Fp8E4M3FN, I32, U8};

#[test]
fn a_byte_to_e4m3_bitcast_is_declined_by_name() {
    let at = |buffer| Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(0, I32)],
    };
    let k = KernelFn::new(
        "widen",
        F32,
        vec![
            Param::buffer("src", U8, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(U8)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Store {
                place: at(1),
                value: ScalarExpr::Cast(
                    Box::new(ScalarExpr::Bitcast(
                        Box::new(ScalarExpr::Local(0)),
                        Fp8E4M3FN,
                    )),
                    CastSpec {
                        to: F32,
                        round: RoundMode::NearestEven,
                        sat: Saturation::Wrap,
                    },
                ),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let why = lower_module(&Module::new(vec![k]), 0)
        .map(|_| ())
        .expect_err("cpu_c has no 8-bit float")
        .to_string();
    assert!(
        why.contains("Bitcast"),
        "the refusal names the Bitcast: {why}"
    );
}
