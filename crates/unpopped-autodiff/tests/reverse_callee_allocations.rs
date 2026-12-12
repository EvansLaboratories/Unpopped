// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode of a callee with allocations of its own, checked against central differences of the same formula. The
//! call is made in a loop, so every pass goes through the one copy the inliner gives the call.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr as E, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, Stmt, Unroll,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_autodiff::{AutodiffError, CustomDerivative, reverse_module, reverse_module_with};
use unpopped_vocab::ElementKind as K;

const X: [f64; 2] = [0.8, 1.7];
const SEED: [f64; 2] = [1.3, -0.6];
const FACTOR: f64 = 1.5;

fn index(i: u32) -> E {
    E::ConstInt(i128::from(i), K::U32)
}

fn local(i: u32) -> E {
    E::Local(i)
}

fn mul(a: E, b: E) -> E {
    E::Mul(Box::new(a), Box::new(b))
}

fn at(buffer: u32, i: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index(i)],
    }
}

fn cell() -> Place {
    Place::Alloc {
        alloc: 0,
        index: index(0),
    }
}

fn load(local: u32, place: Place) -> Stmt {
    Stmt::Load { local, place }
}

fn store(place: Place, value: E) -> Stmt {
    Stmt::Store { place, value }
}

fn scratch(space: MemorySpace) -> AllocDecl {
    AllocDecl::new("p", space, K::F64, Extent::Static(1))
}

/// `sin(a * a) * b * FACTOR`, keeping `a * a` and then its sine in one element of `p`.
fn callee(p: AllocDecl) -> KernelFn {
    let value = mul(mul(local(3), local(1)), E::Const(FACTOR));
    KernelFn::new(
        "f",
        K::F64,
        vec![Param::scalar("a", K::F64, 0), Param::scalar("b", K::F64, 1)],
        vec![LocalDecl::scalar(K::F64); 5],
        Block(vec![
            store(cell(), mul(local(0), local(0))),
            load(2, cell()),
            store(cell(), E::Unary(UnaryOp::Sin, Box::new(local(2)))),
            load(3, cell()),
            Stmt::Let {
                local: 4,
                init: value,
            },
        ]),
    )
    .with_allocs(vec![p])
    .with_result(4)
}

/// `v = x[0]`, three times `v = f(v, x[1])`, then `y = (v, x[1])`. The entry has an allocation of its own, which holds
/// `x[1]` across the calls: a copy of the callee's that took its place would overwrite it.
fn module(p: AllocDecl) -> Module {
    let call = Stmt::Call {
        callee: 1,
        args: vec![CallArg::Scalar(local(0)), CallArg::Scalar(local(1))],
        result: Some(2),
    };
    let passes = Stmt::For {
        local: 3,
        start: index(0),
        end: index(3),
        step: index(1),
        unroll: Unroll::default(),
        body: Block(vec![
            call,
            Stmt::Assign {
                local: 0,
                value: local(2),
            },
        ]),
    };
    let mut locals = vec![LocalDecl::scalar(K::F64); 3];
    locals.push(LocalDecl::scalar(K::U32));
    locals.push(LocalDecl::scalar(K::F64));
    let entry = KernelFn::new(
        "entry",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        locals,
        Block(vec![
            load(0, at(0, 0)),
            load(1, at(0, 1)),
            store(cell(), local(1)),
            passes,
            load(4, cell()),
            store(at(1, 0), local(0)),
            store(at(1, 1), local(4)),
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    .with_allocs(vec![scratch(MemorySpace::Private)]);
    Module::new(vec![entry, callee(p)])
}

/// One call of [`callee`]: `f(v, b)`.
type Pass = fn(f64, f64) -> f64;

fn squared(v: f64, b: f64) -> f64 {
    (v * v).sin() * b * FACTOR
}

/// What the seed pulls back to: `SEED . y`, as plain arithmetic.
fn seeded(x: [f64; 2], f: Pass) -> f64 {
    let pass = |v: f64| f(v, x[1]);
    SEED[0] * pass(pass(pass(x[0]))) + SEED[1] * x[1]
}

/// The values `d` computes must be the kernel's, and its gradient that of [`seeded`].
fn assert_gradient(d: &KernelFn, f: Pass) {
    let mut args: Vec<KernelArg> = [X, [0.0; 2], [0.0; 2], SEED]
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f64(&[2], v)))
        .collect();
    run_launch(d, &mut args).expect("runs");
    let KernelArg::Buffer(gradient) = &args[2] else {
        panic!("not a buffer");
    };
    let gradient = gradient.to_f64_vec();
    let KernelArg::Buffer(y) = &args[1] else {
        panic!("not a buffer");
    };
    let pass = |v: f64| f(v, X[1]);
    let y = y.to_f64_vec();
    assert_eq!(y[1], X[1], "the entry's own allocation was overwritten");
    assert!((y[0] - pass(pass(pass(X[0])))).abs() <= 1e-12, "{y:?}");
    let h = 1e-6;
    for (i, got) in gradient.iter().enumerate() {
        let (mut up, mut down) = (X, X);
        up[i] += h;
        down[i] -= h;
        let want = (seeded(up, f) - seeded(down, f)) / (2.0 * h);
        assert!(want != 0.0, "does not discriminate");
        assert!(
            (got - want).abs() <= 1e-6 * want.abs().max(1.0),
            "{i}: {got} against {want}"
        );
    }
}

#[test]
fn a_callee_with_allocations_gets_the_gradient_of_its_formula() {
    let m = module(scratch(MemorySpace::Private));
    assert_gradient(&reverse_module(&m, 0, &[0, 1]).expect("reverse"), squared);
}

/// `(a, b, seed) -> (a_bar, b_bar)` of [`callee`], keeping the seed in an allocation.
fn derivative() -> KernelFn {
    let square = || mul(local(0), local(0));
    let unary = |op| E::Unary(op, Box::new(square()));
    let scaled = |e| mul(mul(local(5), E::Const(FACTOR)), e);
    let a_bar = mul(
        mul(unary(UnaryOp::Cos), local(1)),
        mul(E::Const(2.0), local(0)),
    );
    KernelFn::new(
        "f_rev",
        K::F64,
        ["a", "b", "seed"]
            .iter()
            .zip(0..)
            .map(|(n, i)| Param::scalar(*n, K::F64, i))
            .collect(),
        vec![LocalDecl::scalar(K::F64); 6],
        Block(vec![
            store(cell(), local(2)),
            load(5, cell()),
            Stmt::Let {
                local: 3,
                init: scaled(a_bar),
            },
            Stmt::Let {
                local: 4,
                init: scaled(unary(UnaryOp::Sin)),
            },
        ]),
    )
    .with_allocs(vec![scratch(MemorySpace::Private)])
    .with_result(3)
    .with_results(vec![4])
}

/// A function with a custom reverse derivative is inlined too, and so is the derivative: both bring allocations.
#[test]
fn a_custom_derivative_and_its_function_may_have_allocations() {
    let mut m = module(scratch(MemorySpace::Private));
    m.fns.push(derivative());
    let custom = [CustomDerivative::new(1).with_reverse(2)];
    assert_gradient(
        &reverse_module_with(&m, 0, &[0, 1], &custom).expect("reverse"),
        squared,
    );
}

/// An allocation that starts with `values`.
fn table(name: &str, elem: K, values: &[i128]) -> AllocDecl {
    let mut a = AllocDecl::new(name, MemorySpace::Private, elem, Extent::Static(1));
    a.init = Some(values.to_vec());
    a
}

/// `sin(a * w * n) * b * FACTOR`, with the weight `w` and the count `n` read from tables. The call overwrites the
/// weight, so a later call that did not start from the table again would compute something else.
fn weighted() -> KernelFn {
    let spec = CastSpec {
        to: K::F64,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    let count = E::Cast(Box::new(local(5)), spec);
    let value = mul(mul(local(3), local(1)), E::Const(FACTOR));
    let other = Place::Alloc {
        alloc: 1,
        index: index(0),
    };
    let mut locals = vec![LocalDecl::scalar(K::F64); 5];
    locals.push(LocalDecl::scalar(K::I32));
    let mut f = callee(scratch(MemorySpace::Private));
    f.locals = locals;
    f.body = Block(vec![
        load(2, cell()),
        load(5, other),
        store(cell(), mul(mul(local(0), local(2)), count)),
        load(3, cell()),
        Stmt::Assign {
            local: 3,
            value: E::Unary(UnaryOp::Sin, Box::new(local(3))),
        },
        Stmt::Let {
            local: 4,
            init: value,
        },
    ]);
    let weight = table("w", K::F64, &[i128::from(0.75f64.to_bits())]);
    f.with_allocs(vec![weight, table("n", K::I32, &[2])])
}

fn scaled_sine(v: f64, b: f64) -> f64 {
    (v * 0.75 * 2.0).sin() * b * FACTOR
}

#[test]
fn a_callee_allocation_starts_every_call_with_its_initial_values() {
    let mut m = module(scratch(MemorySpace::Private));
    m.fns[1] = weighted();
    let d = reverse_module(&m, 0, &[0, 1]).expect("reverse");
    assert_gradient(&d, scaled_sine);
}

#[test]
fn a_callee_allocation_sized_by_a_parameter_is_refused() {
    let mut m = module(AllocDecl::new(
        "p",
        MemorySpace::Private,
        K::F64,
        Extent::Param(5),
    ));
    m.fns[1].params.push(Param::scalar("n", K::U32, 5));
    m.fns[1].locals.push(LocalDecl::scalar(K::U32));
    let Stmt::For { body, .. } = &mut m.fns[0].body.0[3] else {
        panic!("not the loop");
    };
    let Stmt::Call { args, .. } = &mut body.0[0] else {
        panic!("not the call");
    };
    args.push(CallArg::Scalar(index(1)));
    match reverse_module(&m, 0, &[0, 1]) {
        Err(AutodiffError::Unsupported(what)) => {
            assert!(what.contains("sized by a parameter"), "{what}");
        }
        other => panic!("not refused: {other:?}"),
    }
}
