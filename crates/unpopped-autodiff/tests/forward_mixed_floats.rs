// SPDX-License-Identifier: MIT OR Apache-2.0
//! A function may mix float types. The tangent has the type of its value, so a derivative computed in `F64` inside an
//! `F32` function must equal the one an all-`F64` function computes, and the same the other way round.

use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr as E, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, Stmt,
};
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped::oracle::{TypedBuffer, run_module};
use unpopped_autodiff::{AutodiffError, forward, forward_module};
use unpopped_vocab::ElementKind as K;

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![E::ConstInt(0, K::U32)],
    }
}

fn x() -> E {
    E::Local(0)
}

fn boxed(e: E) -> Box<E> {
    Box::new(e)
}

fn cast(e: E, to: K, sat: Saturation) -> E {
    let spec = CastSpec {
        to,
        round: RoundMode::NearestEven,
        sat,
    };
    E::Cast(boxed(e), spec)
}

/// `y = body(x)` over buffers and locals of type `ty`, in a function whose compute type is `compute`.
fn kernel(compute: K, ty: K, body: E) -> KernelFn {
    KernelFn::new(
        "entry",
        compute,
        vec![
            Param::buffer("x", ty, BufferRole::Read, Some(1)),
            Param::buffer("y", ty, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(ty); 2],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Let {
                local: 1,
                init: body,
            },
            Stmt::Store {
                place: at(1),
                value: E::Local(1),
            },
        ]),
    )
}

fn buffers(ty: K, x: f64) -> Vec<KernelArg> {
    [x, 0.0, 1.0, 0.0]
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f64_as(ty, &[1], &[*v])))
        .collect()
}

fn output_tangent(args: &[KernelArg]) -> f64 {
    match &args[3] {
        KernelArg::Buffer(b) => b.to_f64_vec()[0],
        other => panic!("not a buffer: {other:?}"),
    }
}

/// `dy/dx` at `x`, by the derivative of `k`.
fn slope(k: &KernelFn, ty: K, x: f64) -> f64 {
    let d = forward(k, &[0, 1]).expect("differentiable");
    let mut args = buffers(ty, x);
    run_kernel(&d, &mut args).expect("the derivative runs");
    output_tangent(&args)
}

/// The unary functions, each differentiated at 0.4.
const UNARY: [UnaryOp; 30] = [
    UnaryOp::Neg,
    UnaryOp::Abs,
    UnaryOp::Sqr,
    UnaryOp::Sqrt,
    UnaryOp::Rsqrt,
    UnaryOp::Cbrt,
    UnaryOp::Recip,
    UnaryOp::Exp,
    UnaryOp::Exp2,
    UnaryOp::Expm1,
    UnaryOp::Log,
    UnaryOp::Log2,
    UnaryOp::Log10,
    UnaryOp::Log1p,
    UnaryOp::Sin,
    UnaryOp::Cos,
    UnaryOp::Tan,
    UnaryOp::Sinh,
    UnaryOp::Cosh,
    UnaryOp::Tanh,
    UnaryOp::Asin,
    UnaryOp::Acos,
    UnaryOp::Atan,
    UnaryOp::Asinh,
    UnaryOp::Atanh,
    UnaryOp::Sigmoid,
    UnaryOp::Relu,
    UnaryOp::Silu,
    UnaryOp::Erf,
    UnaryOp::Erfc,
];

/// Every unary function and the binary ones whose derivative formulas hold constants, with a point inside the domain.
fn formulas() -> Vec<(E, f64)> {
    use UnaryOp as U;
    let mut all: Vec<(E, f64)> = UNARY
        .iter()
        .map(|op| (E::Unary(*op, boxed(x())), 0.4))
        .collect();
    all.push((E::Unary(U::Acosh, boxed(x())), 1.5));
    let square = || E::Mul(boxed(x()), boxed(x()));
    for op in [BinaryOp::Pow, BinaryOp::Max, BinaryOp::Min] {
        all.push((E::Binary(op, boxed(square()), boxed(x())), 0.4));
    }
    let positive = E::Binary(
        BinaryOp::CmpGt,
        boxed(x()),
        boxed(E::Sub(boxed(x()), boxed(x()))),
    );
    all.push((E::Select(boxed(positive), boxed(square()), boxed(x())), 0.4));
    all
}

#[test]
fn every_formula_gives_the_same_slope_whatever_the_compute_type_is() {
    for (ty, other, tolerance) in [(K::F64, K::F32, 1e-12), (K::F32, K::F64, 1e-6)] {
        for (e, at) in formulas() {
            let want = slope(&kernel(ty, ty, e.clone()), ty, at);
            let got = slope(&kernel(other, ty, e.clone()), ty, at);
            assert!(
                (got - want).abs() <= tolerance * want.abs().max(1.0),
                "{ty:?} values in a {other:?} function, {e:?}: {got} against {want}"
            );
        }
    }
}

#[test]
fn half_precision_values_have_half_precision_tangents() {
    for ty in [K::F16, K::Bf16] {
        let k = kernel(K::F32, ty, E::Unary(UnaryOp::Sqr, boxed(x())));
        assert_eq!(slope(&k, ty, 1.5), 3.0, "{ty:?}");
    }
}

#[test]
fn a_conversion_converts_the_tangent() {
    // y = (f64)((f32)x * (f32)x), so dy/dx = 2x to F32 precision.
    let narrow = || cast(x(), K::F32, Saturation::Wrap);
    let product = E::Mul(boxed(narrow()), boxed(narrow()));
    let k = kernel(K::F64, K::F64, cast(product, K::F64, Saturation::Wrap));
    let got = slope(&k, K::F64, 0.3);
    assert!((got - 0.6).abs() < 1e-6, "{got}");
}

#[test]
fn a_derivative_can_be_differentiated_again() {
    // sin(2^x) uses the constant ln 2, which an F32 function spells by its bits for an F64 value.
    let power = E::Unary(UnaryOp::Exp2, boxed(x()));
    let k = kernel(K::F32, K::F64, E::Unary(UnaryOp::Sin, boxed(power)));
    let first = forward(&k, &[0, 1]).expect("differentiable");
    forward(&first, &[0, 1, 2, 3]).expect("differentiable twice");
}

#[test]
fn a_saturating_conversion_or_one_to_a_type_with_no_tangent_is_refused() {
    for (to, sat) in [
        (K::F32, Saturation::ClampFinite),
        (K::Fp8E5M2, Saturation::Wrap),
    ] {
        let there = cast(x(), to, sat);
        let k = kernel(K::F64, K::F64, cast(there, K::F64, Saturation::Wrap));
        assert!(
            matches!(forward(&k, &[0, 1]), Err(AutodiffError::Unsupported(_))),
            "{to:?} {sat:?}"
        );
    }
}

/// `result = sin(a)` over `F32`, in an `F64` function.
fn narrow_sine() -> KernelFn {
    KernelFn::new(
        "sine",
        K::F64,
        vec![Param::scalar("a", K::F32, 0)],
        vec![LocalDecl::scalar(K::F32); 2],
        Block(vec![Stmt::Let {
            local: 1,
            init: E::Unary(UnaryOp::Sin, boxed(x())),
        }]),
    )
    .with_result(1)
}

#[test]
fn a_callee_takes_and_returns_narrower_values_with_their_tangents() {
    let narrow = cast(x(), K::F32, Saturation::Wrap);
    let mut entry = kernel(K::F64, K::F64, x());
    entry.locals.push(LocalDecl::scalar(K::F32));
    entry.body.0[1] = Stmt::Call {
        callee: 1,
        args: vec![CallArg::Scalar(narrow)],
        result: Some(2),
    };
    entry.body.0.insert(
        2,
        Stmt::Let {
            local: 1,
            init: cast(E::Local(2), K::F64, Saturation::Wrap),
        },
    );
    let m = Module::new(vec![entry, narrow_sine()]);
    let d = forward_module(&m, 0, &[0, 1]).expect("differentiable");
    let mut args = buffers(K::F64, 0.3);
    run_module(&d, 0, &mut args).expect("the derivative runs");
    let got = output_tangent(&args);
    assert!((got - 0.3_f64.cos()).abs() < 1e-6, "{got}");
}
