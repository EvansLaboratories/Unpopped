// SPDX-License-Identifier: MIT OR Apache-2.0
//! The tangent `unpopped_autodiff::forward` computes must match a central difference of the original kernel, both run
//! by the oracle. Refusals are checked by name.

use unpopped::ir::{BinaryOp, ScalarExpr as E, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped_autodiff::{AutodiffError, forward};
use unpopped_vocab::ElementKind as K;

const STEP: f64 = 1e-6;

fn at(buffer: u32, i: E) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

fn int(v: u32) -> E {
    E::ConstInt(i128::from(v), K::U32)
}

fn buffer(values: &[f64]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_f64(&[values.len() as i64], values))
}

fn contents(a: &KernelArg) -> Vec<f64> {
    match a {
        KernelArg::Buffer(b) => b.to_f64_vec(),
        other => panic!("not a buffer: {other:?}"),
    }
}

/// `y[0] = body(x[0], x[1])`, with `x` read-only and `y` write-only.
fn pointwise(value: E) -> KernelFn {
    KernelFn::new(
        "pointwise",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64); 2],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0, int(0)),
            },
            Stmt::Load {
                local: 1,
                place: at(0, int(1)),
            },
            Stmt::Store {
                place: at(1, int(0)),
                value,
            },
        ]),
    )
}

fn value_of(k: &KernelFn, x: [f64; 2]) -> f64 {
    let mut args = [buffer(&x), buffer(&[0.0])];
    run_kernel(k, &mut args).expect("the kernel runs");
    contents(&args[1])[0]
}

/// The primal value and the derivative along `direction`, from the transformed kernel.
fn differentiated(k: &KernelFn, x: [f64; 2], direction: [f64; 2]) -> (f64, f64) {
    let d = forward(k, &[0, 1]).expect("differentiable");
    let mut args = [
        buffer(&x),
        buffer(&[0.0]),
        buffer(&direction),
        buffer(&[0.0]),
    ];
    run_kernel(&d, &mut args).expect("the tangent kernel runs");
    (contents(&args[1])[0], contents(&args[3])[0])
}

fn check(name: &str, value: E, x: [f64; 2]) {
    let k = pointwise(value);
    let direction = [0.7, -1.3];
    let moved = |s: f64| [x[0] + s * direction[0], x[1] + s * direction[1]];
    let difference = (value_of(&k, moved(STEP)) - value_of(&k, moved(-STEP))) / (2.0 * STEP);
    let (primal, tangent) = differentiated(&k, x, direction);
    assert_eq!(primal.to_bits(), value_of(&k, x).to_bits(), "{name} primal");
    let bound = 1e-5 * difference.abs().max(1.0);
    assert!(
        (tangent - difference).abs() <= bound,
        "{name}: tangent {tangent}, difference {difference}"
    );
}

fn a() -> E {
    E::Local(0)
}

fn b() -> E {
    E::Local(1)
}

#[test]
fn every_supported_unary_function() {
    use UnaryOp as U;
    let smooth = [
        U::Neg,
        U::Abs,
        U::Sqr,
        U::Sqrt,
        U::Rsqrt,
        U::Cbrt,
        U::Recip,
        U::Exp,
        U::Exp2,
        U::Expm1,
        U::Log,
        U::Log2,
        U::Log10,
        U::Log1p,
        U::Sin,
        U::Cos,
        U::Tan,
        U::Sinh,
        U::Cosh,
        U::Tanh,
        U::Asin,
        U::Acos,
        U::Atan,
        U::Asinh,
        U::Atanh,
        U::Sigmoid,
        U::Relu,
        U::Silu,
        U::Erf,
        U::Erfc,
        U::Floor,
        U::Sign,
    ];
    for op in smooth {
        check(&format!("{op:?}"), E::Unary(op, Box::new(a())), [0.37, 0.0]);
    }
    check("Acosh", E::Unary(U::Acosh, Box::new(a())), [1.7, 0.0]);
}

#[test]
fn arithmetic_and_two_operand_functions() {
    let boxed = |e: E| Box::new(e);
    let cases = [
        ("add", E::Add(boxed(a()), boxed(b()))),
        ("sub", E::Sub(boxed(a()), boxed(b()))),
        ("mul", E::Mul(boxed(a()), boxed(b()))),
        ("div", E::Div(boxed(a()), boxed(b()))),
        ("fma", E::Fma(boxed(a()), boxed(b()), boxed(a()))),
        ("max", E::Binary(BinaryOp::Max, boxed(a()), boxed(b()))),
        ("min", E::Binary(BinaryOp::Min, boxed(a()), boxed(b()))),
        ("pow", E::Binary(BinaryOp::Pow, boxed(a()), boxed(b()))),
        ("select", E::Select(boxed(int(0)), boxed(a()), boxed(b()))),
        ("constant minus", E::Sub(boxed(E::Const(3.0)), boxed(b()))),
        ("constant over", E::Div(boxed(E::Const(3.0)), boxed(b()))),
    ];
    for (name, value) in cases {
        check(name, value.clone(), [1.9, 0.6]);
        check(name, value, [0.4, 2.3]);
    }
}

/// A constant exponent takes no logarithm of the base, so a negative base stays finite.
#[test]
fn a_constant_power_of_a_negative_number() {
    let cube = E::Binary(BinaryOp::Pow, Box::new(a()), Box::new(E::Const(3.0)));
    check("cube", cube, [-1.5, 0.0]);
}

/// `for i in 0..4 { acc = acc * w + x[i] }`, a loop that carries a value from one pass to the next.
fn horner() -> KernelFn {
    let step = E::Fma(
        Box::new(E::Local(1)),
        Box::new(E::Local(0)),
        Box::new(E::Local(3)),
    );
    let body = Block(vec![
        Stmt::Load {
            local: 3,
            place: at(0, E::Local(2)),
        },
        Stmt::Assign {
            local: 1,
            value: step,
        },
    ]);
    KernelFn::new(
        "horner",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::scalar("w", K::F64, 0),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![
            LocalDecl::scalar(K::F64),
            LocalDecl::scalar(K::F64),
            LocalDecl::scalar(K::U32),
            LocalDecl::scalar(K::F64),
        ],
        Block(vec![
            Stmt::Let {
                local: 1,
                init: E::Const(0.0),
            },
            Stmt::For {
                local: 2,
                start: int(0),
                end: int(4),
                step: int(1),
                unroll: Unroll::default(),
                body,
            },
            Stmt::Store {
                place: at(2, int(0)),
                value: E::Local(1),
            },
        ]),
    )
}

#[test]
fn a_loop_differentiated_by_a_scalar_parameter() {
    let d = forward(&horner(), &[1]).expect("differentiable");
    let x = [2.0, -1.0, 0.5, 3.0];
    let w = 1.5;
    let mut args = [
        buffer(&x),
        KernelArg::Float(w),
        buffer(&[0.0]),
        KernelArg::Float(1.0),
    ];
    run_kernel(&d, &mut args).expect("runs");
    assert_eq!(contents(&args[2]), [2.0 * 3.375 - 2.25 + 0.5 * 1.5 + 3.0]);
    assert_eq!(args.len(), d.params.len());
}

#[test]
fn a_read_write_buffer_must_be_differentiated() {
    let mut k = pointwise(a());
    k.params[1] = Param::buffer("y", K::F64, BufferRole::ReadWrite, Some(1));
    assert!(matches!(
        forward(&k, &[0]),
        Err(AutodiffError::InactiveReadWrite(1))
    ));
}

#[test]
fn what_is_not_differentiated_is_refused_by_name() {
    let gamma = pointwise(E::Unary(UnaryOp::Lgamma, Box::new(a())));
    assert!(matches!(
        forward(&gamma, &[0, 1]),
        Err(AutodiffError::Unsupported(name)) if name == "Lgamma"
    ));
    assert!(matches!(
        forward(&pointwise(a()), &[0, 0]),
        Err(AutodiffError::Parameter(0))
    ));
    assert!(matches!(
        forward(&pointwise(a()), &[7]),
        Err(AutodiffError::Parameter(7))
    ));
}

/// `t = x[0]` where the mask holds, else `2 * x[1]`; then, in a branch, `y[0] = t * t` stored under a mask.
fn masked_in_a_branch(load_mask: u32) -> KernelFn {
    let twice = E::Mul(Box::new(E::Const(2.0)), Box::new(b()));
    let mut k = pointwise(a());
    k.locals.push(LocalDecl::scalar(K::F64));
    k.body.0.truncate(2);
    k.body.0.push(Stmt::MaskedLoad {
        local: 2,
        place: at(0, int(0)),
        mask: int(load_mask),
        fill: twice,
    });
    k.body.0.push(Stmt::If {
        cond: int(1),
        then: Block(vec![Stmt::MaskedStore {
            place: at(1, int(0)),
            value: E::Mul(Box::new(E::Local(2)), Box::new(E::Local(2))),
            mask: int(1),
        }]),
        els: Block(Vec::new()),
    });
    k
}

#[test]
fn a_masked_load_and_a_masked_store_inside_a_branch() {
    let x = [3.0, 5.0];
    let direction = [1.0, 10.0];
    assert_eq!(
        differentiated(&masked_in_a_branch(1), x, direction),
        (9.0, 6.0)
    );
    assert_eq!(
        differentiated(&masked_in_a_branch(0), x, direction),
        (100.0, 400.0)
    );
}

/// With `x` not differentiated, a masked load of it has tangent zero where it reads and the fill's tangent elsewhere.
#[test]
fn a_masked_load_from_a_buffer_that_is_not_differentiated() {
    for (mask, expected) in [(1, 0.0), (0, 4.0)] {
        let mut k = masked_in_a_branch(mask);
        k.params.push(Param::scalar("s", K::F64, 3));
        k.locals.push(LocalDecl::scalar(K::F64));
        let Stmt::MaskedLoad { fill, .. } = &mut k.body.0[2] else {
            panic!("the masked load");
        };
        *fill = E::Local(3);
        let d = forward(&k, &[1, 2]).expect("differentiable");
        let mut args = [
            buffer(&[3.0, 5.0]),
            buffer(&[0.0]),
            KernelArg::Float(2.0),
            buffer(&[0.0]),
            KernelArg::Float(1.0),
        ];
        run_kernel(&d, &mut args).expect("runs");
        assert_eq!(contents(&args[3]), [expected], "mask {mask}");
    }
}
