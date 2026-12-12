// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode through `While`, whose pass count only the run knows. It must be the transpose of forward mode, which
//! is checked against central differences elsewhere.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, Stmt,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_autodiff::{
    AutodiffError, forward, reverse, reverse_bounded, reverse_module, reverse_module_bounded,
};
use unpopped_vocab::ElementKind as K;

const X: [f64; 3] = [0.4, 0.7, 0.9];
const DIRECTION: [f64; 3] = [0.3, -1.1, 0.8];
const SEED: [f64; 3] = [1.3, -0.6, 0.5];

fn local(i: u32) -> E {
    E::Local(i)
}

fn int(v: i128) -> E {
    E::ConstInt(v, K::U32)
}

fn mul(a: E, b: E) -> E {
    E::Mul(Box::new(a), Box::new(b))
}

fn add(a: E, b: E) -> E {
    E::Add(Box::new(a), Box::new(b))
}

fn below(a: E, b: E) -> E {
    E::Binary(BinaryOp::CmpLt, Box::new(a), Box::new(b))
}

fn at(buffer: u32, index: E) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

fn load(local: u32, buffer: u32, index: E) -> Stmt {
    Stmt::Load {
        local,
        place: at(buffer, index),
    }
}

fn store(index: E, value: E) -> Stmt {
    Stmt::Store {
        place: at(1, index),
        value,
    }
}

fn bind(local: u32, init: E) -> Stmt {
    Stmt::Let { local, init }
}

fn set(local: u32, value: E) -> Stmt {
    Stmt::Assign { local, value }
}

fn repeat(cond: E, body: Vec<Stmt>) -> Stmt {
    Stmt::While {
        cond,
        body: Block(body),
    }
}

/// `v = v * v / 2 + x + 0.2` while `v` is below `limit`: the values decide the number of passes.
fn climb(v: u32, x: u32, limit: f64) -> Stmt {
    // The constant keeps every start above the fixed point, so every climb ends.
    let square = mul(mul(local(v), local(v)), E::Const(0.5));
    let next = add(square, add(local(x), E::Const(0.2)));
    repeat(below(local(v), E::Const(limit)), vec![set(v, next)])
}

/// A kernel from the three-element input `x` to the three-element output `y`, with one local for each of `types`.
fn kernel(types: &[K], body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "entry",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        types.iter().map(|&t| LocalDecl::scalar(t)).collect(),
        Block(body),
    )
}

/// Each element climbs from itself, so each takes its own number of passes.
fn climbing() -> KernelFn {
    let mut body = Vec::new();
    for i in 0..3 {
        let (x, v) = (2 * i, 2 * i + 1);
        body.push(load(x, 0, int(i.into())));
        body.push(bind(v, local(x)));
        body.push(climb(v, x, 1.5));
        body.push(store(int(i.into()), local(v)));
    }
    kernel(&[K::F64; 6], body)
}

/// `v = v * (x + 0.9)` twice.
fn scale_twice() -> Stmt {
    Stmt::For {
        local: 4,
        start: int(0),
        end: int(2),
        step: int(1),
        unroll: Default::default(),
        body: Block(vec![set(1, mul(local(1), add(local(0), E::Const(0.9))))]),
    }
}

/// `count` goes from 0 up to the outer counter, so the passes differ on each outer pass.
fn climb_to_the_counter() -> Stmt {
    let body = vec![
        bind(5, mul(local(1), local(0))),
        set(1, add(local(1), local(5))),
        set(3, add(local(3), int(1))),
    ];
    repeat(below(local(3), local(2)), body)
}

/// A `While` in a `For`, in an `If`, holding a `For` and a `While` with a count of its own.
fn nested() -> KernelFn {
    let once = vec![scale_twice(), set(3, add(local(3), int(1)))];
    let outer = Stmt::For {
        local: 2,
        start: int(0),
        end: int(3),
        step: int(1),
        unroll: Default::default(),
        body: Block(vec![
            set(3, int(0)),
            repeat(below(local(3), int(1)), once),
            set(3, int(0)),
            climb_to_the_counter(),
        ]),
    };
    let guarded = Stmt::If {
        cond: below(local(0), E::Const(10.0)),
        then: Block(vec![outer]),
        els: Block(vec![]),
    };
    let body = vec![
        load(0, 0, int(0)),
        bind(1, local(0)),
        bind(3, int(0)),
        guarded,
        store(int(0), local(1)),
    ];
    let types = [K::F64, K::F64, K::U32, K::U32, K::U32, K::F64];
    kernel(&types, body)
}

fn buffer(values: &[f64]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_f64_as(
        K::F64,
        &[values.len() as i64],
        values,
    ))
}

fn values(arg: &KernelArg) -> Vec<f64> {
    match arg {
        KernelArg::Buffer(b) => b.to_f64_vec(),
        other => panic!("not a buffer: {other:?}"),
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn launched(k: &KernelFn, threads: u32) -> KernelFn {
    k.clone()
        .with_launch(LaunchShape::new([threads, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn, args: &mut [KernelArg]) -> Result<(), KernelTrap> {
    if k.launch.is_some() {
        return run_launch(k, args).map(drop);
    }
    run_launch(&launched(k, 1), args).map(drop)
}

/// `s . forward(v) == reverse(s) . v`, for `d`, a reverse kernel of `k`.
fn assert_transposes(k: &KernelFn, d: &KernelFn) {
    let pushed = forward(k, &[0, 1]).expect("forward");
    let zero = [0.0; 3];
    let mut args = [&X, &zero, &DIRECTION, &zero].map(|v| buffer(v));
    run(&pushed, &mut args).expect("forward runs");
    let tangent = values(&args[3]);
    let mut args = [&X, &zero, &zero, &SEED].map(|v| buffer(v));
    run(d, &mut args).expect("reverse runs");
    let (left_over, gradient) = (values(&args[3]), values(&args[2]));
    let used: Vec<f64> = SEED.iter().zip(&left_over).map(|(s, l)| s - l).collect();
    let (want, got) = (dot(&used, &tangent), dot(&gradient, &DIRECTION));
    assert!(want != 0.0, "the case does not discriminate");
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{got} against {want}"
    );
}

#[test]
fn passes_that_depend_on_the_values_transpose() {
    let k = climbing();
    assert_transposes(&k, &reverse_bounded(&k, &[0, 1], 64).expect("reverse"));
}

#[test]
fn nested_loops_transpose() {
    let k = nested();
    assert_transposes(&k, &reverse_bounded(&k, &[0, 1], 4).expect("reverse"));
}

/// Thread `i` climbs from element `i`: the threads of one launch make different numbers of passes.
#[test]
fn threads_that_make_different_passes_transpose() {
    let thread = E::Exec(ExecId::ThreadIdx(0));
    let body = vec![
        load(0, 0, thread.clone()),
        bind(1, local(0)),
        climb(1, 0, 1.5),
        store(thread, local(1)),
    ];
    let k = launched(&kernel(&[K::F64; 2], body), 3);
    assert_transposes(&k, &reverse_bounded(&k, &[0, 1], 64).expect("reverse"));
}

#[test]
fn a_while_in_a_called_function_transposes() {
    let callee = KernelFn::new(
        "climb",
        K::F64,
        vec![Param::scalar("x", K::F64, 0)],
        vec![LocalDecl::scalar(K::F64); 2],
        Block(vec![bind(1, local(0)), climb(1, 0, 1.5)]),
    )
    .with_result(1);
    let mut body = Vec::new();
    for i in 0..3 {
        body.push(load(2 * i, 0, int(i.into())));
        body.push(Stmt::Call {
            callee: 1,
            args: vec![CallArg::Scalar(local(2 * i))],
            result: Some(2 * i + 1),
        });
        body.push(store(int(i.into()), local(2 * i + 1)));
    }
    let entry = kernel(&[K::F64; 6], body);
    let m = Module::new(vec![entry, callee]);
    let d = reverse_module_bounded(&m, 0, &[0, 1], &[], 64).expect("reverse");
    // The same computation without the call.
    assert_transposes(&climbing(), &d);
    assert!(matches!(
        reverse_module(&m, 0, &[0, 1]),
        Err(AutodiffError::Unsupported(what)) if what.contains("While")
    ));
}

/// `y[0]` is `x[0]` multiplied by itself `passes` times.
fn counted(passes: u32) -> KernelFn {
    let body = vec![
        load(0, 0, int(0)),
        bind(1, E::Const(1.0)),
        bind(2, int(0)),
        repeat(
            below(local(2), int(passes.into())),
            vec![
                set(1, mul(local(1), local(0))),
                set(2, add(local(2), int(1))),
            ],
        ),
        store(int(0), local(1)),
    ];
    kernel(&[K::F64, K::F64, K::U32], body)
}

fn gradient(passes: u32, bound: u32) -> Result<f64, KernelTrap> {
    let d = reverse_bounded(&counted(passes), &[0, 1], bound).expect("reverse");
    let zero = [0.0; 3];
    let mut args = [&X, &zero, &zero, &[1.0, 0.0, 0.0]].map(|v| buffer(v));
    run(&d, &mut args)?;
    Ok(values(&args[2])[0])
}

#[test]
fn the_bound_holds_that_many_passes_and_traps_the_next() {
    assert_eq!(gradient(0, 0), Ok(0.0));
    assert_eq!(gradient(1, 1), Ok(1.0));
    assert!((gradient(3, 3).expect("runs") - 3.0 * X[0] * X[0]).abs() < 1e-12);
    assert_eq!(gradient(4, 3), Err(KernelTrap::DeviceTrap));
    assert_eq!(gradient(1, 0), Err(KernelTrap::DeviceTrap));
}

#[test]
fn an_unbounded_or_over_long_nest_is_refused() {
    let k = climbing();
    assert!(matches!(
        reverse(&k, &[0, 1]),
        Err(AutodiffError::Unsupported(what)) if what.contains("reverse_bounded")
    ));
    for (k, bound) in [(climbing(), (1 << 16) + 1), (nested(), 1 << 15)] {
        assert!(matches!(
            reverse_bounded(&k, &[0, 1], bound),
            Err(AutodiffError::Unsupported(what)) if what.contains("65536")
        ));
    }
    // An early exit is still refused.
    let exits = kernel(&[], vec![repeat(below(int(0), int(1)), vec![Stmt::Break])]);
    assert!(matches!(
        reverse_bounded(&exits, &[0, 1], 4),
        Err(AutodiffError::Unsupported(what)) if what.contains("Break")
    ));
}
