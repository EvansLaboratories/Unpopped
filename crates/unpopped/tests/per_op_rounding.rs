// SPDX-License-Identifier: MIT OR Apache-2.0
//! An opt-in per-operation rounding evaluation in the oracle (`Leniency::per_op_rounding`, ROADMAP U45): the default oracle rounds once
//! per statement at `f64`, so a cancellation is not discriminated by value; with the option every floating operation rounds at its own
//! type, which is the reference an emitter's bit-exact test of an UNFUSED kernel needs. The default does not change, an `Fma` stays one
//! rounding, and the option does nothing to an expression that is exact either way.

use unpopped::exec::LaunchShape;
use unpopped::ir::{BinaryOp, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::{Leniency, run_launch_lenient};
use unpopped_vocab::ElementKind::{F32, F64, I32};

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(0, I32)],
    }
}

fn l0() -> Box<ScalarExpr> {
    Box::new(ScalarExpr::Local(0))
}

/// `out[0] = body` with local 0 loaded from `in[0]`; one thread.
fn kernel(compute: unpopped_vocab::ElementKind, body: ScalarExpr) -> KernelFn {
    KernelFn::new(
        "perop",
        compute,
        vec![
            Param::buffer("in", compute, BufferRole::Read, Some(1)),
            Param::buffer("out", compute, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(compute)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Store {
                place: at(1),
                value: body,
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run32(k: &KernelFn, x: f32, leniency: Leniency) -> f32 {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[x])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
    ];
    run_launch_lenient(k, &mut args, leniency).expect("runs");
    let KernelArg::Buffer(o) = &args[1] else {
        unreachable!()
    };
    o.to_f64_vec()[0] as f32
}

/// `x*x - 1` at `x = 1 + 2^-12`: the exact product is `1 + 2^-11 + 2^-24`, which `f32` rounds to `1 + 2^-11` (a tie, to even), so the
/// unfused result is `2^-11` and the one-rounding-per-statement result is `2^-11 + 2^-24`.
fn x() -> f32 {
    1.0 + 2f32.powi(-12)
}

fn mul_then_sub() -> ScalarExpr {
    ScalarExpr::Sub(
        Box::new(ScalarExpr::Mul(l0(), l0())),
        Box::new(ScalarExpr::Const(1.0)),
    )
}

#[test]
fn per_op_rounding_discriminates_the_unfused_result_and_the_default_does_not_change() {
    let k = kernel(F32, mul_then_sub());
    let fused_like = 2f32.powi(-11) + 2f32.powi(-24);
    let unfused = 2f32.powi(-11);
    assert_eq!(
        run32(&k, x(), Leniency::default()),
        fused_like,
        "the default keeps the exact product"
    );
    assert_eq!(
        run32(&k, x(), Leniency::strict().with_per_op_rounding()),
        unfused,
        "per-op rounds the product first"
    );
    assert_ne!(fused_like, unfused, "the case discriminates");
}

#[test]
fn an_fma_stays_one_rounding_in_both_modes() {
    let fma = ScalarExpr::Fma(l0(), l0(), Box::new(ScalarExpr::Const(-1.0)));
    let k = kernel(F32, fma);
    let one_rounding = 2f32.powi(-11) + 2f32.powi(-24);
    assert_eq!(run32(&k, x(), Leniency::default()), one_rounding);
    assert_eq!(
        run32(&k, x(), Leniency::strict().with_per_op_rounding()),
        one_rounding
    );
}

#[test]
fn an_expression_exact_either_way_is_unchanged_and_so_is_a_double_kernel() {
    // 3*0.5 + 0.25 is exact at f32: the same in both modes
    let exact = ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(l0(), Box::new(ScalarExpr::Const(0.5)))),
        Box::new(ScalarExpr::Const(0.25)),
    );
    let k = kernel(F32, exact);
    assert_eq!(run32(&k, 3.0, Leniency::default()), 1.75);
    assert_eq!(
        run32(&k, 3.0, Leniency::strict().with_per_op_rounding()),
        1.75
    );
    // at F64 the per-statement and per-operation roundings are the same width: no difference
    let k64 = kernel(F64, mul_then_sub());
    let run64 = |len: Leniency| {
        let xv = 1.0 + 2f64.powi(-12);
        let mut args = vec![
            KernelArg::Buffer(TypedBuffer::from_f64(&[1], &[xv])),
            KernelArg::Buffer(TypedBuffer::from_f64(&[1], &[0.0])),
        ];
        run_launch_lenient(&k64, &mut args, len).expect("runs");
        let KernelArg::Buffer(o) = &args[1] else {
            unreachable!()
        };
        o.to_f64_vec()[0]
    };
    assert_eq!(
        run64(Leniency::default()),
        run64(Leniency::strict().with_per_op_rounding())
    );
}

/// One case per operation kind: `(a OP b) - R` with `R` the operation's own `f32` result. Per-operation rounding gives exactly `0`
/// (the operation rounded to `f32` before the subtraction); the default keeps the exact value, so the residual is not `0`.
#[test]
fn every_operation_kind_rounds_at_its_own_type_in_the_mode_and_not_by_default() {
    let b = |e: ScalarExpr| Box::new(e);
    let c = ScalarExpr::Const;
    let (l0, l1) = (|| b(ScalarExpr::Local(0)), || b(ScalarExpr::Local(1)));
    let r = |v: f64| c(f64::from(v as f32));
    let cases: Vec<(&str, ScalarExpr, f32, f32)> = vec![
        ("Add", ScalarExpr::Add(l0(), l1()), 1.0, 2f32.powi(-30)),
        ("Sub", ScalarExpr::Sub(l0(), l1()), 1.0, 2f32.powi(-30)),
        ("Mul", ScalarExpr::Mul(l0(), l1()), x(), x()),
        ("Div", ScalarExpr::Div(l0(), l1()), 1.0, 3.0),
        ("Sqrt", ScalarExpr::Unary(UnaryOp::Sqrt, l0()), 2.0, 0.0),
        ("Exp", ScalarExpr::Unary(UnaryOp::Exp, l0()), 1.0, 0.0),
        (
            "Pow",
            ScalarExpr::Binary(BinaryOp::Pow, l0(), l1()),
            3.0,
            0.5,
        ),
        (
            "Atan2",
            ScalarExpr::Binary(BinaryOp::Atan2, l0(), l1()),
            1.0,
            2.0,
        ),
    ];
    for (name, op, a, bb) in cases {
        // the operation's exact value at f64, and its f32 rounding R (the oracle computes it the same way)
        let (fa, fb) = (f64::from(a), f64::from(bb));
        let exact = match name {
            "Add" => fa + fb,
            "Sub" => fa - fb,
            "Mul" => fa * fb,
            "Div" => fa / fb,
            "Sqrt" => fa.sqrt(),
            "Exp" => fa.exp(),
            "Pow" => fa.powf(fb),
            _ => fa.atan2(fb),
        };
        let body = ScalarExpr::Sub(Box::new(op), Box::new(r(exact)));
        let k = KernelFn::new(
            "perop2",
            F32,
            vec![
                Param::buffer("in", F32, BufferRole::Read, Some(1)),
                Param::buffer("out", F32, BufferRole::Write, Some(1)),
            ],
            vec![LocalDecl::scalar(F32), LocalDecl::scalar(F32)],
            Block(vec![
                Stmt::Load {
                    local: 0,
                    place: Place::Logical {
                        buffer: 0,
                        coords: vec![ScalarExpr::ConstInt(0, I32)],
                    },
                },
                Stmt::Load {
                    local: 1,
                    place: Place::Logical {
                        buffer: 0,
                        coords: vec![ScalarExpr::ConstInt(1, I32)],
                    },
                },
                Stmt::Store {
                    place: at(1),
                    value: body,
                },
            ]),
        )
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
        let run = |len: Leniency| {
            let mut args = vec![
                KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[a, bb])),
                KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
            ];
            run_launch_lenient(&k, &mut args, len).expect("runs");
            let KernelArg::Buffer(o) = &args[1] else {
                unreachable!()
            };
            o.to_f64_vec()[0]
        };
        assert_eq!(
            run(Leniency::strict().with_per_op_rounding()),
            0.0,
            "{name}: per-op rounds the operation first"
        );
        assert_ne!(
            run(Leniency::default()),
            0.0,
            "{name}: the default keeps the exact value, so the case discriminates"
        );
    }
}
