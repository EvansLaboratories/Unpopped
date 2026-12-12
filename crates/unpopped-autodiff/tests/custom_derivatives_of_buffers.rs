// SPDX-License-Identifier: MIT OR Apache-2.0
//! Custom derivatives of functions with buffer parameters. Each derivative written here is checked against the one
//! generated from the function's body, or is three times too large, so that its use shows in the result.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{ScalarExpr as E, UnaryOp};
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, Stmt,
};
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::oracle::{TypedBuffer, run_module};
use unpopped_autodiff::{
    AutodiffError, CustomDerivative, forward_module_with, reverse_module_with,
};
use unpopped_vocab::ElementKind as K;

const X: [f64; 2] = [0.8, 1.7];
const DIRECTION: [f64; 2] = [0.7, -1.3];
const SEED: [f64; 2] = [1.3, -0.6];

fn local(i: u32) -> E {
    E::Local(i)
}

fn word(i: u32) -> E {
    E::ConstInt(i128::from(i), K::U32)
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

fn at(buffer: u32, i: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![word(i)],
    }
}

fn load(local: u32, buffer: u32, i: u32) -> Stmt {
    Stmt::Load {
        local,
        place: at(buffer, i),
    }
}

fn store(buffer: u32, i: u32, value: E) -> Stmt {
    Stmt::Store {
        place: at(buffer, i),
        value,
    }
}

fn buffer(name: &str, role: BufferRole) -> Param {
    Param::buffer(name, K::F64, role, Some(1))
}

fn kernel(name: &str, params: Vec<Param>, locals: usize, body: Vec<Stmt>) -> KernelFn {
    let locals = vec![LocalDecl::scalar(K::F64); locals];
    KernelFn::new(name, K::F64, params, locals, Block(body))
}

/// The function: `y[i] = sin(x[i]) * k`, with `k` in local 0.
fn waves() -> KernelFn {
    let element = |i| {
        vec![
            load(1 + i, 0, i),
            store(1, i, mul(sin(local(1 + i)), local(0))),
        ]
    };
    let params = vec![
        buffer("x", BufferRole::Read),
        buffer("y", BufferRole::Write),
        Param::scalar("k", K::F64, 0),
    ];
    let body = [element(0), element(1)].concat();
    kernel("waves", params, 3, body)
}

/// The forward derivative of [`waves`], with the tangent `scale` times too large: `(x, y, k, dx, dy, dk)`.
fn waves_forward(scale: f64) -> KernelFn {
    let element = |i: u32| {
        let (x, dx) = (2 + 2 * i, 3 + 2 * i);
        let tangent = add(
            mul(mul(cos(local(x)), local(dx)), local(0)),
            mul(sin(local(x)), local(1)),
        );
        vec![
            load(x, 0, i),
            load(dx, 3, i),
            store(1, i, mul(sin(local(x)), local(0))),
            store(4, i, mul(E::Const(scale), tangent)),
        ]
    };
    let params = vec![
        buffer("x", BufferRole::Read),
        buffer("y", BufferRole::Write),
        Param::scalar("k", K::F64, 0),
        buffer("dx", BufferRole::Read),
        buffer("dy", BufferRole::Write),
        Param::scalar("dk", K::F64, 1),
    ];
    let body = [element(0), element(1)].concat();
    kernel("waves_forward", params, 6, body)
}

/// The reverse derivative of [`waves`], with the gradients `scale` times too large: `(x, y, k, x_bar, y_bar)`,
/// returning `k_bar`. The adds to `x_bar` are atomic where `atomic`.
fn waves_reverse(scale: f64, atomic: bool) -> KernelFn {
    let element = |i: u32| {
        // Locals 2 .. 5 are the seed, the input and the old gradient.
        let (s, x, old) = (2 + 3 * i, 3 + 3 * i, 4 + 3 * i);
        let term = mul(mul(E::Const(scale), local(s)), mul(cos(local(x)), local(0)));
        let mut out = vec![load(s, 4, i), store(4, i, E::Const(0.0)), load(x, 0, i)];
        if atomic {
            out.push(Stmt::atomic_rmw(AtomicOp::Add, at(3, i), term));
        } else {
            out.push(load(old, 3, i));
            out.push(store(3, i, add(local(old), term)));
        }
        let by_k = mul(mul(E::Const(scale), local(s)), sin(local(x)));
        out.push(Stmt::Assign {
            local: 1,
            value: add(local(1), by_k),
        });
        out
    };
    let params = vec![
        buffer("x", BufferRole::Read),
        buffer("y", BufferRole::Write),
        Param::scalar("k", K::F64, 0),
        buffer("x_bar", BufferRole::ReadWrite),
        buffer("y_bar", BufferRole::ReadWrite),
    ];
    let mut body = vec![Stmt::Let {
        local: 1,
        init: E::Const(0.0),
    }];
    body.extend([element(0), element(1)].concat());
    kernel("waves_reverse", params, 8, body).with_result(1)
}

fn call(args: Vec<CallArg>) -> Stmt {
    Stmt::Call {
        callee: 1,
        args,
        result: None,
    }
}

fn waves_call() -> Stmt {
    call(vec![
        CallArg::Buffer(0),
        CallArg::Buffer(1),
        CallArg::Scalar(local(0)),
    ])
}

/// `waves(x, y, x[1])`.
fn one_call() -> KernelFn {
    let params = vec![
        buffer("x", BufferRole::Read),
        buffer("y", BufferRole::Write),
    ];
    kernel("entry", params, 1, vec![load(0, 0, 1), waves_call()])
}

fn module(entry: KernelFn, scale: f64, atomic: bool) -> Module {
    Module::new(vec![
        entry,
        waves(),
        waves_forward(scale),
        waves_reverse(scale, atomic),
    ])
}

fn both() -> [CustomDerivative; 1] {
    [CustomDerivative::new(1).with_forward(2).with_reverse(3)]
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

/// `y` and its tangent along [`DIRECTION`].
fn pushed(m: &Module, custom: &[CustomDerivative]) -> (Vec<f64>, Vec<f64>) {
    let d = forward_module_with(m, 0, &[0, 1], custom).expect("forward");
    let mut args = buffers([&X, &[0.0; 2], &DIRECTION, &[0.0; 2]]);
    run_module(&d, 0, &mut args).expect("forward runs");
    (values(&args[1]), values(&args[3]))
}

/// `y` and the gradient of `SEED . y` with respect to `x`.
fn pulled(m: &Module, custom: &[CustomDerivative]) -> (Vec<f64>, Vec<f64>) {
    let d = reverse_module_with(m, 0, &[0, 1], custom).expect("reverse");
    let mut args = buffers([&X, &[0.0; 2], &[0.0; 2], &SEED]);
    let launched = if d.launch.is_some() {
        d
    } else {
        d.with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    };
    run_launch(&launched, &mut args).expect("reverse runs");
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
fn agrees(m: &Module) {
    for mode in [pushed, pulled] {
        let (values, derivative) = mode(m, &both());
        let (plain_values, plain) = mode(m, &[]);
        close(&values, &plain_values);
        close(&derivative, &plain);
        assert!(plain.iter().any(|&d| d != 0.0), "does not discriminate");
    }
}

#[test]
fn an_exact_derivative_agrees_with_the_generated_one() {
    agrees(&module(one_call(), 1.0, false));
}

#[test]
fn the_supplied_derivative_is_the_one_used() {
    let m = module(one_call(), 3.0, false);
    let tripled = |v: Vec<f64>| v.into_iter().map(|v| 3.0 * v).collect::<Vec<_>>();
    close(&pushed(&m, &both()).1, &tripled(pushed(&m, &[]).1));
    close(&pulled(&m, &both()).1, &tripled(pulled(&m, &[]).1));
}

/// Each pass overwrites `y`, so only the last one's derivative takes the seed.
#[test]
fn a_call_in_a_loop() {
    let step = Stmt::Assign {
        local: 0,
        value: mul(local(0), E::Const(1.5)),
    };
    let count = Stmt::For {
        local: 1,
        start: E::ConstInt(0, K::I32),
        end: E::ConstInt(3, K::I32),
        step: E::ConstInt(1, K::I32),
        unroll: Default::default(),
        body: Block(vec![waves_call(), step]),
    };
    let mut entry = one_call();
    entry.body.0[1] = count;
    entry.locals.push(LocalDecl::scalar(K::I32));
    agrees(&module(entry, 1.0, false));
}

/// A derivative adds to the inputs' adjoints atomically, as a launched kernel needs.
#[test]
fn an_atomic_add_in_the_derivative() {
    let entry = one_call().with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let m = module(entry, 1.0, true);
    close(&pulled(&m, &both()).1, &pulled(&m, &[]).1);
}

fn refusal(entry: KernelFn, reverse: bool, wrt: &[usize]) -> String {
    let m = module(entry, 1.0, false);
    let got = if reverse {
        reverse_module_with(&m, 0, wrt, &both()).map(|_| ())
    } else {
        forward_module_with(&m, 0, wrt, &both()).map(|_| ())
    };
    match got {
        Err(AutodiffError::Unsupported(what)) => what,
        other => panic!("not refused: {other:?}"),
    }
}

/// `waves(a, y, x[1])` for an allocation `a` of the entry.
fn through_an_allocation() -> KernelFn {
    let mut entry = one_call();
    entry.allocs.push(AllocDecl::new(
        "a",
        MemorySpace::Private,
        K::F64,
        Extent::Static(2),
    ));
    if let Stmt::Call { args, .. } = &mut entry.body.0[1] {
        args[0] = CallArg::Alloc(0);
    }
    entry.with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn an_argument_the_kernel_could_change_is_refused() {
    let what = refusal(through_an_allocation(), true, &[0, 1]);
    assert!(what.contains("Read and Write buffers"), "{what}");
}

#[test]
fn a_buffer_with_no_derivative_is_refused() {
    for reverse in [false, true] {
        let what = refusal(one_call(), reverse, &[1]);
        assert!(what.contains("not differentiated"), "{reverse}: {what}");
    }
}

#[test]
fn a_derivative_with_another_signature_is_refused() {
    // the forward derivative in the reverse one's place
    let m = module(one_call(), 1.0, false);
    let custom = [CustomDerivative::new(1).with_reverse(2)];
    let got = reverse_module_with(&m, 0, &[0, 1], &custom);
    assert!(
        matches!(&got, Err(AutodiffError::CustomDerivative(w)) if w.contains("must take")),
        "{got:?}"
    );
}
