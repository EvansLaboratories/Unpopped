// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode must be the transpose of forward mode: for any seed `s` and direction `v`,
//! `s . forward(v) == reverse(s) . v`. Forward mode is checked against central differences elsewhere; one case here is
//! checked against them directly too, so a formula both modes share cannot be wrong unnoticed.

use unpopped::exec::LaunchShape;
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr as E, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_autodiff::{AutodiffError, forward, reverse};
use unpopped_vocab::ElementKind as K;

const X: [f64; 3] = [0.4, 0.7, 0.9];
const DIRECTION: [f64; 3] = [0.3, -1.1, 0.8];
const SEED: [f64; 3] = [1.3, -0.6, 0.5];

fn boxed(e: E) -> Box<E> {
    Box::new(e)
}

fn local(i: u32) -> E {
    E::Local(i)
}

fn mul(a: E, b: E) -> E {
    E::Mul(boxed(a), boxed(b))
}

fn add(a: E, b: E) -> E {
    E::Add(boxed(a), boxed(b))
}

fn un(op: UnaryOp, a: E) -> E {
    E::Unary(op, boxed(a))
}

fn at(buffer: u32, i: i128) -> Place {
    Place::Logical {
        buffer,
        coords: vec![E::ConstInt(i, K::U32)],
    }
}

fn load(local: u32, i: i128) -> Stmt {
    Stmt::Load {
        local,
        place: at(0, i),
    }
}

fn store(i: i128, value: E) -> Stmt {
    Stmt::Store {
        place: at(1, i),
        value,
    }
}

fn bind(local: u32, init: E) -> Stmt {
    Stmt::Let { local, init }
}

fn set(local: u32, value: E) -> Stmt {
    Stmt::Assign { local, value }
}

/// A kernel from the three-element input `x` to the three-element output `y`, with `n` locals of type `ty`.
fn kernel(ty: K, n: usize, body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "entry",
        K::F64,
        vec![
            Param::buffer("x", ty, BufferRole::Read, Some(1)),
            Param::buffer("y", ty, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(ty); n],
        Block(body),
    )
}

fn buffer(ty: K, values: &[f64]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_f64_as(ty, &[values.len() as i64], values))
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

/// The output tangent along `DIRECTION`, by forward mode.
fn pushed(k: &KernelFn, ty: K) -> Vec<f64> {
    let d = forward(k, &[0, 1]).expect("forward");
    let zero = [0.0; 3];
    let mut args = [&X, &zero, &DIRECTION, &zero].map(|v| buffer(ty, v));
    run_kernel(&d, &mut args).expect("forward runs");
    values(&args[3])
}

/// Run `k`, under a one-thread launch if it has allocations.
fn run(k: &KernelFn, args: &mut [KernelArg]) {
    if k.allocs.is_empty() {
        run_kernel(k, args).expect("runs");
    } else {
        let launched = k
            .clone()
            .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
        run_launch(&launched, args).expect("runs");
    }
}

/// The output adjoint after the run, and the input gradient of `SEED`, by reverse mode.
fn pulled(k: &KernelFn, ty: K) -> (Vec<f64>, Vec<f64>) {
    let d = reverse(k, &[0, 1]).expect("reverse");
    let zero = [0.0; 3];
    let mut args = [&X, &zero, &zero, &SEED].map(|v| buffer(ty, v));
    run(&d, &mut args);
    (values(&args[3]), values(&args[2]))
}

fn assert_transposes(name: &str, k: &KernelFn, ty: K, tolerance: f64) {
    // An element the kernel never stores keeps its seed, and takes no part in the identity.
    let (left_over, gradient) = pulled(k, ty);
    let used: Vec<f64> = SEED.iter().zip(&left_over).map(|(s, l)| s - l).collect();
    let want = dot(&used, &pushed(k, ty));
    let got = dot(&gradient, &DIRECTION);
    assert!(want != 0.0, "{name}: the case does not discriminate");
    assert!(
        (got - want).abs() <= tolerance * want.abs().max(1.0),
        "{name}: {got} against {want}"
    );
}

/// `y[i] = body(x[i], x[i + 1])` for one element.
fn one_formula(ty: K, body: E) -> KernelFn {
    let body = vec![load(0, 0), load(1, 1), store(0, body)];
    kernel(ty, 2, body)
}

#[test]
fn every_formula_transposes() {
    use UnaryOp as U;
    let unary = [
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
    ];
    let mut all: Vec<E> = unary.iter().map(|op| un(*op, local(0))).collect();
    all.push(un(U::Acosh, add(local(0), E::Const(1.0))));
    for op in [BinaryOp::Pow, BinaryOp::Max, BinaryOp::Min] {
        all.push(E::Binary(op, boxed(local(0)), boxed(local(1))));
    }
    all.push(E::Sub(boxed(local(0)), boxed(local(1))));
    all.push(E::Div(boxed(local(0)), boxed(local(1))));
    all.push(E::Fma(boxed(local(0)), boxed(local(1)), boxed(local(0))));
    for e in all {
        let k = one_formula(K::F64, e.clone());
        assert_transposes(&format!("{e:?}"), &k, K::F64, 1e-12);
    }
}

/// Locals assigned several times, from themselves and from each other, and an element loaded twice.
fn reassigning() -> KernelFn {
    kernel(
        K::F64,
        4,
        vec![
            load(0, 0),
            load(1, 1),
            set(0, mul(local(0), local(0))),
            bind(2, mul(local(0), local(1))),
            set(1, un(UnaryOp::Sin, add(local(1), local(2)))),
            store(0, local(2)),
            set(2, mul(local(2), local(1))),
            store(1, local(2)),
            load(3, 0),
            store(2, mul(local(3), local(1))),
        ],
    )
}

#[test]
fn reassigned_locals_are_differentiated_at_the_value_they_had() {
    assert_transposes("reassigning", &reassigning(), K::F64, 1e-12);
}

#[test]
fn a_store_over_a_store_drops_the_earlier_one() {
    let k = kernel(
        K::F64,
        2,
        vec![
            load(0, 0),
            load(1, 1),
            store(0, mul(local(0), local(0))),
            store(0, local(1)),
        ],
    );
    let (left_over, gradient) = pulled(&k, K::F64);
    assert_eq!(gradient, [0.0, SEED[0], 0.0]);
    assert_eq!(left_over, [0.0, SEED[1], SEED[2]]);
}

#[test]
fn the_gradient_agrees_with_central_differences() {
    assert_central_differences(&reassigning());
}

fn assert_central_differences(k: &KernelFn) {
    let run = |x: &[f64]| {
        let mut args = [buffer(K::F64, x), buffer(K::F64, &[0.0; 3])];
        run_kernel(k, &mut args).expect("runs");
        // An element the kernel never stores stays zero, so it adds nothing.
        dot(&values(&args[1]), &SEED)
    };
    let (_, gradient) = pulled(k, K::F64);
    let h = 1e-6;
    for i in 0..3 {
        let (mut up, mut down) = (X, X);
        up[i] += h;
        down[i] -= h;
        let want = (run(&up) - run(&down)) / (2.0 * h);
        assert!((gradient[i] - want).abs() < 1e-6, "{i}: {gradient:?}");
    }
}

#[test]
fn values_of_two_float_types_get_adjoints_of_their_own_type() {
    let cast = |e: E, to: K| {
        let spec = CastSpec {
            to,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        };
        E::Cast(boxed(e), spec)
    };
    let mut k = kernel(
        K::F32,
        2,
        vec![
            load(0, 0),
            bind(1, cast(mul(local(0), local(0)), K::F64)),
            store(0, cast(mul(local(1), cast(local(0), K::F64)), K::F32)),
        ],
    );
    k.locals[1] = LocalDecl::scalar(K::F64);
    assert_transposes("mixed", &k, K::F32, 1e-5);
}

#[test]
fn an_input_gradient_is_added_to_what_the_buffer_holds() {
    let k = one_formula(K::F64, mul(local(0), local(1)));
    let d = reverse(&k, &[0, 1]).expect("reverse");
    let mut args = [&X, &[0.0; 3], &[10.0, 20.0, 30.0], &SEED].map(|v| buffer(K::F64, v));
    run_kernel(&d, &mut args).expect("runs");
    let want = [10.0 + SEED[0] * X[1], 20.0 + SEED[0] * X[0], 30.0];
    assert_eq!(values(&args[2]), want);
}

#[test]
fn a_scalar_parameter_gets_its_gradient() {
    // y[0] = a * a * x[0], so dy/da = 2 a x[0].
    let mut k = kernel(
        K::F64,
        2,
        vec![load(1, 0), store(0, mul(mul(local(0), local(0)), local(1)))],
    );
    k.params.push(Param::scalar("a", K::F64, 0));
    let d = reverse(&k, &[2, 1]).expect("reverse");
    let mut args = vec![
        buffer(K::F64, &X),
        buffer(K::F64, &[0.0; 3]),
        KernelArg::Float(3.0),
        buffer(K::F64, &[0.0]),
        buffer(K::F64, &[1.0, 0.0, 0.0]),
    ];
    run_kernel(&d, &mut args).expect("runs");
    assert_eq!(values(&args[3]), [2.0 * 3.0 * X[0]]);
}

#[test]
fn what_reverse_mode_does_not_cover_is_refused() {
    // A `While`, also inside a branch.
    let looping = Stmt::While {
        cond: greater(E::Const(0.0), E::Const(1.0)),
        body: Block(vec![]),
    };
    let nested = kernel(K::F64, 1, vec![when(0.0, vec![looping], vec![])]);
    assert!(matches!(
        reverse(&nested, &[0, 1]),
        Err(AutodiffError::Unsupported(what)) if what.contains("While")
    ));
    let k = one_formula(K::F64, local(0));
    assert!(matches!(
        reverse(&k, &[0, 0]),
        Err(AutodiffError::Parameter(0))
    ));
    assert!(matches!(
        reverse(&k, &[7]),
        Err(AutodiffError::Parameter(7))
    ));
    let mut read_write = k.clone();
    read_write.params[1] = Param::buffer("y", K::F64, BufferRole::ReadWrite, Some(1));
    assert!(matches!(
        reverse(&read_write, &[0, 1]),
        Err(AutodiffError::Unsupported(_))
    ));
    assert!(matches!(
        reverse(&read_write, &[0]),
        Err(AutodiffError::InactiveReadWrite(1))
    ));
}

fn greater(a: E, b: E) -> E {
    E::Binary(BinaryOp::CmpGt, boxed(a), boxed(b))
}

/// `if threshold > 0`, on a constant, for the cases that only need a branch.
fn when(threshold: f64, then: Vec<Stmt>, els: Vec<Stmt>) -> Stmt {
    branch(greater(E::Const(threshold), E::Const(0.0)), then, els)
}

fn branch(cond: E, then: Vec<Stmt>, els: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond,
        then: Block(then),
        els: Block(els),
    }
}

/// A branch on `x[0] > limit` that changes the local its condition reads, declares a local in each arm (one of them by a
/// load), nests a second branch, and stores from inside.
fn branching((limit, offset): (f64, f64)) -> KernelFn {
    let inner = branch(
        greater(add(local(0), E::Const(offset)), local(2)),
        vec![
            set(2, add(local(2), E::Const(1.0))),
            store(2, mul(local(2), local(0))),
        ],
        vec![store(2, mul(local(2), local(1)))],
    );
    let then = vec![
        set(0, mul(local(0), local(1))),
        bind(2, un(UnaryOp::Sin, local(0))),
        inner,
        set(1, add(local(1), local(2))),
    ];
    let els = vec![load(2, 2), set(1, mul(local(1), local(2)))];
    kernel(
        K::F64,
        3,
        vec![
            load(0, 0),
            load(1, 1),
            branch(greater(local(0), E::Const(limit)), then, els),
            // The same local is declared again by a later branch, and once more outside any.
            when(
                1.0,
                vec![bind(2, mul(local(0), local(0))), store(1, local(2))],
                vec![],
            ),
            bind(2, mul(local(1), local(1))),
            store(0, add(mul(local(1), local(0)), local(2))),
        ],
    )
}

/// `x[0]` is 0.4. The first two take the outer `then` arm, which lowers local 0 to 0.28, below the limit it was tested
/// against, and take the two arms of the inner branch; the third takes the outer `else` arm.
const CASES: [(f64, f64); 3] = [(0.35, 0.0), (0.35, -1.0), (2.0, 0.0)];

#[test]
fn a_branch_is_differentiated_along_the_arm_that_ran() {
    for case in CASES {
        assert_transposes(&format!("{case:?}"), &branching(case), K::F64, 1e-12);
    }
}

#[test]
fn the_gradient_through_a_branch_agrees_with_central_differences() {
    for case in CASES {
        assert_central_differences(&branching(case));
    }
}

/// `for local in start..end` by `step`, over `i32` constants.
fn count(local: u32, (start, end, step): (i128, i128, i128), body: Vec<Stmt>) -> Stmt {
    let n = |v| E::ConstInt(v, K::I32);
    Stmt::For {
        local,
        start: n(start),
        end: n(end),
        step: n(step),
        unroll: Default::default(),
        body: Block(body),
    }
}

fn element(buffer: u32, counter: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![local(counter)],
    }
}

/// A loop over the elements that carries a product from pass to pass, declares a local in its body, branches on a value
/// the next pass changes, and runs an inner loop backwards. Locals 0 to 2 are floats; 3 and 4 are the counters.
fn nested_loops() -> KernelFn {
    let read = Stmt::Load {
        local: 1,
        place: element(0, 3),
    };
    let inner = count(
        4,
        (3, 0, -1),
        vec![set(0, add(mul(local(0), local(2)), local(1)))],
    );
    let write = Stmt::Store {
        place: element(1, 3),
        value: mul(local(0), local(0)),
    };
    let pass = vec![
        read,
        bind(2, un(UnaryOp::Sin, add(local(0), local(1)))),
        branch(
            greater(local(0), E::Const(1.2)),
            vec![set(0, mul(local(0), local(2)))],
            vec![set(0, add(local(0), mul(local(1), local(1))))],
        ),
        inner,
        write,
    ];
    let mut k = kernel(
        K::F64,
        3,
        vec![bind(0, E::Const(1.0)), count(3, (0, 3, 1), pass)],
    );
    k.locals.extend([LocalDecl::scalar(K::I32); 2]);
    k
}

#[test]
fn a_loop_is_differentiated_pass_by_pass() {
    assert_transposes("nested loops", &nested_loops(), K::F64, 1e-12);
}

#[test]
fn the_gradient_through_a_loop_agrees_with_central_differences() {
    assert_central_differences(&nested_loops());
}

#[test]
fn a_loop_inside_a_branch_and_a_loop_that_makes_no_pass_transpose() {
    for (start, end) in [(0, 3), (3, 3), (3, 0)] {
        let scale = count(2, (start, end, 1), vec![set(0, mul(local(0), local(1)))]);
        for threshold in [1.0, -1.0] {
            let body = vec![
                load(0, 0),
                load(1, 1),
                when(threshold, vec![scale.clone()], vec![]),
                store(0, mul(local(0), local(0))),
            ];
            let mut k = kernel(K::F64, 2, body);
            k.locals.push(LocalDecl::scalar(K::I32));
            let name = format!("{start}..{end}, {threshold}");
            assert_transposes(&name, &k, K::F64, 1e-12);
        }
    }
}

fn refusal(k: &KernelFn) -> String {
    match reverse(k, &[0, 1]) {
        Err(AutodiffError::Unsupported(what)) => what,
        other => panic!("not refused: {other:?}"),
    }
}

/// A kernel that is one loop with these bounds, around `body`.
fn looping(bounds: (i128, i128, i128), body: Vec<Stmt>) -> KernelFn {
    let mut k = kernel(K::F64, 0, vec![count(0, bounds, body)]);
    k.locals.push(LocalDecl::scalar(K::I32));
    k
}

#[test]
fn loops_reverse_mode_cannot_keep_are_refused() {
    assert!(refusal(&looping((0, 3, 0), vec![])).contains("zero step"));
    assert!(refusal(&looping((0, 100_000, 1), vec![])).contains("more than"));
    assert!(reverse(&looping((0, 65_536, 1), vec![]), &[0, 1]).is_ok());
    assert!(refusal(&looping((0, 3, 1), vec![Stmt::Break])).contains("Break"));
    // The bound is the loop's own start, but not written as a constant.
    let mut computed = looping((0, 3, 1), vec![]);
    if let Stmt::For { end, .. } = &mut computed.body.0[0] {
        let n = |v| boxed(E::ConstInt(v, K::I32));
        *end = E::Add(n(1), n(2));
    }
    assert!(refusal(&computed).contains("not integer constants"));
    // The counter's local is declared again after the loop.
    let mut reused = looping((0, 3, 1), vec![]);
    reused.body.0.push(bind(0, E::ConstInt(0, K::I32)));
    assert!(refusal(&reused).contains("loop counter"));
}
