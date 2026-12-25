// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode of a launched kernel is the transpose of forward mode, also where every thread reads the same input
//! element and the same scalar, so that their gradients are sums over the threads.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{ScalarExpr as E, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_autodiff::{AutodiffError, forward, reverse};
use unpopped_vocab::ElementKind as K;

const THREADS: u32 = 4;
const X: [f64; 4] = [0.4, 0.7, 0.9, -0.3];
const DIRECTION: [f64; 4] = [0.3, -1.1, 0.8, 0.6];
const SEED: [f64; 4] = [1.3, -0.6, 0.5, 0.2];
const S: f64 = 1.7;
const S_DIRECTION: f64 = -0.9;
/// What the scalar's gradient buffer holds before the run.
const S_BEFORE: f64 = 10.0;

fn add(a: E, b: E) -> E {
    E::Add(Box::new(a), Box::new(b))
}

fn mul(a: E, b: E) -> E {
    E::Mul(Box::new(a), Box::new(b))
}

fn word(v: i128) -> E {
    E::ConstInt(v, K::U32)
}

fn at(buffer: u32, index: E) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

fn me() -> E {
    E::Exec(ExecId::ThreadIdx(0))
}

/// Thread `i` writes `y[i] = x[i] * x[0] * s + sin(x[0])`.
fn body() -> Vec<Stmt> {
    let product = mul(mul(E::Local(1), E::Local(2)), E::Local(0));
    let sine = E::Unary(UnaryOp::Sin, Box::new(E::Local(2)));
    vec![
        Stmt::Load {
            local: 1,
            place: at(0, me()),
        },
        Stmt::Load {
            local: 2,
            place: at(0, word(0)),
        },
        Stmt::Store {
            place: at(1, me()),
            value: add(product, sine),
        },
    ]
}

/// A kernel from `x` to `y` and a scalar `s` (local 0), launched as one block of `THREADS` threads.
fn kernel(ty: K, body: Vec<Stmt>) -> KernelFn {
    let mut locals = vec![LocalDecl::scalar(ty); 3];
    locals.push(LocalDecl::scalar(K::U32));
    KernelFn::new(
        "entry",
        K::F64,
        vec![
            Param::buffer("x", ty, BufferRole::Read, Some(1)),
            Param::buffer("y", ty, BufferRole::Write, Some(1)),
            Param::scalar("s", ty, 0),
        ],
        locals,
        Block(body),
    )
    .with_launch(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]))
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

/// The output tangent along the two directions, by forward mode.
fn pushed(k: &KernelFn, ty: K) -> Vec<f64> {
    let d = forward(k, &[0, 1, 2]).expect("forward");
    let zero = [0.0; 4];
    let mut args = [
        buffer(ty, &X),
        buffer(ty, &zero),
        KernelArg::Float(S),
        buffer(ty, &DIRECTION),
        buffer(ty, &zero),
        KernelArg::Float(S_DIRECTION),
    ];
    run_launch(&d, &mut args).expect("forward runs");
    values(&args[4])
}

/// The gradients of `SEED` with respect to `x` and `s`, by reverse mode.
fn pulled(k: &KernelFn, ty: K) -> (Vec<f64>, f64) {
    let d = reverse(k, &[0, 1, 2]).expect("reverse");
    let zero = [0.0; 4];
    let mut args = [
        buffer(ty, &X),
        buffer(ty, &zero),
        KernelArg::Float(S),
        buffer(ty, &zero),
        buffer(ty, &SEED),
        buffer(ty, &[S_BEFORE]),
    ];
    run_launch(&d, &mut args).expect("reverse runs");
    (values(&args[3]), values(&args[5])[0] - S_BEFORE)
}

fn assert_transposes(k: &KernelFn, ty: K, tolerance: f64) {
    let (x, s) = pulled(k, ty);
    let want = dot(&SEED, &pushed(k, ty));
    let got = dot(&x, &DIRECTION) + s * S_DIRECTION;
    assert!(want.abs() > 0.1, "the case does not discriminate: {want}");
    assert!(
        (got - want).abs() <= tolerance * want.abs().max(1.0),
        "{got} against {want}"
    );
}

#[test]
fn the_gradient_of_a_shared_input_sums_over_the_threads() {
    assert_transposes(&kernel(K::F64, body()), K::F64, 1e-12);
    assert_transposes(&kernel(K::F32, body()), K::F32, 1e-5);
}

#[test]
fn the_gradient_of_a_shared_element_is_the_sum_written_by_hand() {
    // d/dx[0] of sum_i seed[i] * (x[i] * x[0] * s + sin(x[0])), where x[0] is also x[i] for i = 0.
    let (x, s) = pulled(&kernel(K::F64, body()), K::F64);
    let others: f64 = (0..4).map(|i| SEED[i] * X[i] * S).sum();
    let own = SEED[0] * X[0] * S;
    let sines: f64 = SEED.iter().sum::<f64>() * X[0].cos();
    assert!((x[0] - (others + own + sines)).abs() < 1e-12, "{x:?}");
    let scalar: f64 = (0..4).map(|i| SEED[i] * X[i] * X[0]).sum();
    assert!((s - scalar).abs() < 1e-12, "{s}");
}

#[test]
fn a_loop_in_each_thread_keeps_its_own_tape() {
    // y[i] = s + the sum over j of x[j] * x[i].
    let pass = vec![
        Stmt::Load {
            local: 2,
            place: at(0, E::Local(3)),
        },
        Stmt::Assign {
            local: 4,
            value: add(E::Local(4), mul(E::Local(2), E::Local(1))),
        },
    ];
    let body = vec![
        Stmt::Load {
            local: 1,
            place: at(0, me()),
        },
        Stmt::Let {
            local: 4,
            init: E::Local(0),
        },
        Stmt::For {
            local: 3,
            start: word(0),
            end: word(4),
            step: word(1),
            unroll: Unroll::default(),
            body: Block(pass),
        },
        Stmt::Store {
            place: at(1, me()),
            value: E::Local(4),
        },
    ];
    let mut k = kernel(K::F64, body);
    k.locals.push(LocalDecl::scalar(K::F64));
    assert_transposes(&k, K::F64, 1e-12);
}

fn refusal(k: &KernelFn) -> String {
    match reverse(k, &[0, 1, 2]) {
        Err(AutodiffError::Unsupported(what)) => what,
        other => panic!("not refused: {other:?}"),
    }
}

#[test]
fn a_narrow_gradient_that_threads_would_share_is_refused() {
    for ty in [K::F16, K::Bf16] {
        assert!(refusal(&kernel(ty, body())).contains("input of a launched kernel"));
        // An output's adjoint belongs to one thread, so only the inputs matter.
        assert!(reverse(&kernel(ty, body()), &[1]).is_ok(), "{ty:?}");
    }
}

#[test]
fn a_barrier_of_a_launch_of_many_blocks_is_refused() {
    // One block is the subset `reverse` admits a barrier in (`tests/reverse_barriers.rs`); two are not.
    let mut with_barrier = body();
    with_barrier.insert(2, Stmt::barrier(Scope::Block));
    let mut k = kernel(K::F64, with_barrier);
    k.launch = Some(LaunchShape::new([THREADS, 1, 1], [2, 1, 1]));
    assert!(refusal(&k).contains("barrier"));
}
