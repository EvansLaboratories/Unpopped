// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `CustomDerivative` must replace the derivative of the body it is given for. Each custom derivative here is either
//! exact, and must then agree with the generated one, or three times too large, so that its use shows in the result.

use unpopped::exec::LaunchShape;
use unpopped::ir::{ScalarExpr as E, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, Stmt, StructField,
};
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::oracle::{TypedBuffer, run_module};
use unpopped_autodiff::{
    AutodiffError, CustomDerivative, forward_module_with, reverse_module_with,
};
use unpopped_vocab::ElementKind as K;

const X: [f64; 2] = [0.8, 1.7];
const DIRECTION: [f64; 2] = [0.7, -1.3];
const SEED: [f64; 2] = [1.3, -0.6];

fn at(buffer: u32, i: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![E::ConstInt(i128::from(i), K::U32)],
    }
}

fn local(i: u32) -> E {
    E::Local(i)
}

fn mul(a: E, b: E) -> E {
    E::Mul(Box::new(a), Box::new(b))
}

fn add(a: E, b: E) -> E {
    E::Add(Box::new(a), Box::new(b))
}

fn sin(a: E) -> E {
    E::Unary(UnaryOp::Sin, Box::new(a))
}

fn cos(a: E) -> E {
    E::Unary(UnaryOp::Cos, Box::new(a))
}

fn let_(local: u32, init: E) -> Stmt {
    Stmt::Let { local, init }
}

fn store(buffer: u32, i: u32, value: E) -> Stmt {
    Stmt::Store {
        place: at(buffer, i),
        value,
    }
}

fn call(callee: u32, args: [E; 2], results: &[u32]) -> Stmt {
    let args = args.into_iter().map(CallArg::Scalar).collect();
    match results {
        [one] => Stmt::Call {
            callee,
            args,
            result: Some(*one),
        },
        _ => Stmt::CallTuple {
            callee,
            args,
            results: results.to_vec(),
        },
    }
}

/// A function of `takes` scalar `F64` parameters (locals 0, 1, ...) that binds `values` to the locals after them and
/// returns the last `returns` of those.
fn function(takes: u32, values: Vec<E>, returns: u32) -> KernelFn {
    let params = (0..takes)
        .map(|i| Param::scalar(format!("p{i}"), K::F64, i))
        .collect();
    let end = takes + values.len() as u32;
    let body = (takes..end).zip(values).map(|(l, v)| let_(l, v)).collect();
    let f = KernelFn::new(
        "f",
        K::F64,
        params,
        vec![LocalDecl::scalar(K::F64); end as usize],
        Block(body),
    );
    let first = end - returns;
    f.with_result(first)
        .with_results((first + 1..end).collect::<Vec<_>>())
}

/// `sin(a) * b`.
fn product() -> KernelFn {
    function(2, vec![mul(sin(local(0)), local(1))], 1)
}

/// The forward derivative of [`product`], with the tangent `scale` times too large.
fn product_forward(scale: f64) -> KernelFn {
    let tangent = add(
        mul(mul(cos(local(0)), local(2)), local(1)),
        mul(sin(local(0)), local(3)),
    );
    let values = vec![mul(sin(local(0)), local(1)), mul(E::Const(scale), tangent)];
    function(4, values, 2)
}

/// The reverse derivative of [`product`], with the gradients `scale` times too large.
fn product_reverse(scale: f64) -> KernelFn {
    let seed = || mul(E::Const(scale), local(2));
    let values = vec![
        mul(seed(), mul(cos(local(0)), local(1))),
        mul(seed(), sin(local(0))),
    ];
    function(3, values, 2)
}

/// The entry: loads `x[0]` and `x[1]` into locals 0 and 1, then runs `rest`, with `more` further `F64` locals.
fn entry(more: usize, rest: Vec<Stmt>) -> KernelFn {
    let load = |i| Stmt::Load {
        local: i,
        place: at(0, i),
    };
    let mut body = vec![load(0), load(1)];
    body.extend(rest);
    KernelFn::new(
        "entry",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64); 2 + more],
        Block(body),
    )
}

/// `y[0] = f(x[0], x[1]); y[1] = x[0]`, where `f` is function 1.
fn one_call() -> KernelFn {
    entry(
        1,
        vec![
            call(1, [local(0), local(1)], &[2]),
            store(1, 0, local(2)),
            store(1, 1, local(0)),
        ],
    )
}

fn buffers(values: [&[f64; 2]; 4]) -> Vec<KernelArg> {
    values
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f64(&[2], *v)))
        .collect()
}

fn values(arg: &KernelArg) -> Vec<f64> {
    match arg {
        KernelArg::Buffer(b) => b.to_f64_vec(),
        other => panic!("not a buffer: {other:?}"),
    }
}

/// The values of `y` and their tangents along [`DIRECTION`].
fn pushed(m: &Module, custom: &[CustomDerivative]) -> (Vec<f64>, Vec<f64>) {
    let d = forward_module_with(m, 0, &[0, 1], custom).expect("forward");
    let mut args = buffers([&X, &[0.0; 2], &DIRECTION, &[0.0; 2]]);
    run_module(&d, 0, &mut args).expect("forward runs");
    (values(&args[1]), values(&args[3]))
}

/// The values of `y` and the gradient of `SEED . y` with respect to `x`.
fn pulled(m: &Module, custom: &[CustomDerivative]) -> (Vec<f64>, Vec<f64>) {
    let d = reverse_module_with(m, 0, &[0, 1], custom).expect("reverse");
    let mut args = buffers([&X, &[0.0; 2], &[0.0; 2], &SEED]);
    if d.allocs.is_empty() {
        run_kernel(&d, &mut args).expect("reverse runs");
    } else {
        let launched = d.with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
        run_launch(&launched, &mut args).expect("reverse runs");
    }
    (values(&args[1]), values(&args[2]))
}

fn close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{got:?} against {want:?}"
        );
    }
}

/// Both modes of `m` with `custom` must give what they give without it.
fn agrees(m: &Module, custom: &[CustomDerivative]) {
    for mode in [pushed, pulled] {
        let (values, derivative) = mode(m, custom);
        let (plain_values, plain) = mode(m, &[]);
        close(&values, &plain_values);
        close(&derivative, &plain);
        assert!(plain.iter().any(|&d| d != 0.0), "does not discriminate");
    }
}

#[test]
fn the_supplied_derivative_is_the_one_used() {
    let m = Module::new(vec![
        one_call(),
        product(),
        product_forward(3.0),
        product_reverse(3.0),
    ]);
    let custom = [CustomDerivative::new(1).with_forward(2).with_reverse(3)];
    let by_a = X[0].cos() * X[1];
    let by_b = X[0].sin();
    let (y, tangent) = pushed(&m, &custom);
    close(&y, &[X[0].sin() * X[1], X[0]]);
    let along = by_a * DIRECTION[0] + by_b * DIRECTION[1];
    close(&tangent, &[3.0 * along, DIRECTION[0]]);
    let (y, gradient) = pulled(&m, &custom);
    close(&y, &[X[0].sin() * X[1], X[0]]);
    close(
        &gradient,
        &[3.0 * SEED[0] * by_a + SEED[1], 3.0 * SEED[0] * by_b],
    );
}

#[test]
fn a_mode_with_no_derivative_supplied_differentiates_the_body() {
    let m = Module::new(vec![
        one_call(),
        product(),
        product_forward(3.0),
        product_reverse(3.0),
    ]);
    let forward_only = [CustomDerivative::new(1).with_forward(2)];
    close(&pulled(&m, &forward_only).1, &pulled(&m, &[]).1);
    let reverse_only = [CustomDerivative::new(1).with_reverse(3)];
    close(&pushed(&m, &reverse_only).1, &pushed(&m, &[]).1);
}

/// Each pass calls with other arguments, so the reverse sweep needs those of every pass.
#[test]
fn a_call_in_a_loop() {
    let count = Stmt::For {
        local: 3,
        start: E::ConstInt(0, K::I32),
        end: E::ConstInt(3, K::I32),
        step: E::ConstInt(1, K::I32),
        unroll: Default::default(),
        body: Block(vec![
            call(1, [local(0), local(1)], &[2]),
            Stmt::Assign {
                local: 0,
                value: add(local(2), local(0)),
            },
        ]),
    };
    let mut caller = entry(
        1,
        vec![
            count,
            store(1, 0, local(0)),
            store(1, 1, mul(local(0), local(1))),
        ],
    );
    caller.locals.push(LocalDecl::scalar(K::I32));
    let m = Module::new(vec![
        caller,
        product(),
        product_forward(1.0),
        product_reverse(1.0),
    ]);
    agrees(
        &m,
        &[CustomDerivative::new(1).with_forward(2).with_reverse(3)],
    );
}

/// The caller overwrites an argument after the call; the reverse derivative must still see the value it was passed.
#[test]
fn an_argument_assigned_after_the_call() {
    let caller = entry(
        1,
        vec![
            call(1, [local(0), local(1)], &[2]),
            Stmt::Assign {
                local: 0,
                value: mul(local(0), local(0)),
            },
            store(1, 0, local(2)),
            store(1, 1, local(0)),
        ],
    );
    let m = Module::new(vec![caller, product(), product_reverse(1.0)]);
    let custom = [CustomDerivative::new(1).with_reverse(2)];
    let gradient = pulled(&m, &custom).1;
    close(
        &gradient,
        &[
            SEED[0] * X[0].cos() * X[1] + SEED[1] * 2.0 * X[0],
            SEED[0] * X[0].sin(),
        ],
    );
}

#[test]
fn a_function_with_two_values() {
    // (a * b, a + sin(b))
    let pair = function(
        2,
        vec![mul(local(0), local(1)), add(local(0), sin(local(1)))],
        2,
    );
    let forward = function(
        4,
        vec![
            mul(local(0), local(1)),
            add(local(0), sin(local(1))),
            add(mul(local(2), local(1)), mul(local(0), local(3))),
            add(local(2), mul(cos(local(1)), local(3))),
        ],
        4,
    );
    let reverse = function(
        4,
        vec![
            add(mul(local(2), local(1)), local(3)),
            add(mul(local(2), local(0)), mul(local(3), cos(local(1)))),
        ],
        2,
    );
    let caller = entry(
        2,
        vec![
            call(1, [local(0), local(1)], &[2, 3]),
            store(1, 0, local(2)),
            store(1, 1, local(3)),
        ],
    );
    let m = Module::new(vec![caller, pair, forward, reverse]);
    agrees(
        &m,
        &[CustomDerivative::new(1).with_forward(2).with_reverse(3)],
    );
}

/// A custom derivative may call other functions of the module, which come along as they are.
#[test]
fn a_derivative_that_calls_another_function() {
    // (a, b, da, db) -> (sin(a) * b, the tangent), the value from a call of `product`.
    let mut forward = product_forward(1.0);
    forward.body.0[0] = call(1, [local(0), local(1)], &[4]);
    // (a, b, seed): the second gradient is `product(a, seed)`.
    let mut reverse = product_reverse(1.0);
    reverse.body.0[1] = call(1, [local(0), local(2)], &[4]);
    let m = Module::new(vec![one_call(), product(), forward, reverse]);
    agrees(
        &m,
        &[CustomDerivative::new(1).with_forward(2).with_reverse(3)],
    );
}

/// [`product`] with its parameters as the two fields of a struct. The second field passed is an expression, so the
/// derivatives are given its value and, in forward mode, its tangent.
#[test]
fn a_function_of_a_struct() {
    let mut of_struct = product();
    let fields = vec![
        StructField::new("a", K::F64, 0),
        StructField::new("b", K::F64, 1),
    ];
    of_struct.params = vec![Param::structure("s", fields)];
    let passed = Stmt::Call {
        callee: 1,
        args: vec![CallArg::Struct(vec![local(0), mul(local(1), local(1))])],
        result: Some(2),
    };
    let caller = entry(
        1,
        vec![passed, store(1, 0, local(2)), store(1, 1, local(0))],
    );
    let m = Module::new(vec![
        caller,
        of_struct,
        product_forward(1.0),
        product_reverse(1.0),
    ]);
    agrees(
        &m,
        &[CustomDerivative::new(1).with_forward(2).with_reverse(3)],
    );
}

fn refusal(custom: &[CustomDerivative]) -> [String; 2] {
    let m = Module::new(vec![
        one_call(),
        product(),
        product_forward(1.0),
        product_reverse(1.0),
    ]);
    let what = |e| match e {
        AutodiffError::CustomDerivative(what) => what,
        other => panic!("another error: {other:?}"),
    };
    [
        what(forward_module_with(&m, 0, &[0, 1], custom).expect_err("forward")),
        what(reverse_module_with(&m, 0, &[0, 1], custom).expect_err("reverse")),
    ]
}

#[test]
fn what_cannot_be_a_custom_derivative_is_refused() {
    let one = CustomDerivative::new(1);
    let cases = [
        (vec![CustomDerivative::new(0)], "is the entry"),
        (vec![one, one], "listed twice"),
        (vec![CustomDerivative::new(9)], "there is no function 9"),
        (vec![one.with_forward(9)], "there is no function 9"),
        // each of the two derivatives in the other's place
        (vec![one.with_forward(3)], "function 3 must take"),
        (vec![one.with_reverse(2)], "function 2 must take"),
    ];
    for (custom, want) in cases {
        for what in refusal(&custom) {
            assert!(what.contains(want), "{what} lacks {want}");
        }
    }
}
