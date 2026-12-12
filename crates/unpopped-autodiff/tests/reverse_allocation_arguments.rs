// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode through allocations passed to a call, checked against central differences of the same formula. The
//! entry passes its own array, and the callee passes one of its own on to a second callee.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{ScalarExpr as E, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, Stmt,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_autodiff::reverse_module;
use unpopped_vocab::ElementKind as K;

const X: [f64; 2] = [0.8, 1.7];
const SEED: [f64; 2] = [1.3, -0.6];

fn index(i: u32) -> E {
    E::ConstInt(i128::from(i), K::U32)
}

fn local(i: u32) -> E {
    E::Local(i)
}

fn mul(a: E, b: E) -> E {
    E::Mul(Box::new(a), Box::new(b))
}

fn sin(a: E) -> E {
    E::Unary(UnaryOp::Sin, Box::new(a))
}

/// Element `i` of buffer parameter `buffer`.
fn at(buffer: u32, i: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index(i)],
    }
}

/// Element `i` of the function's first allocation.
fn cell(i: u32) -> Place {
    Place::Alloc {
        alloc: 0,
        index: index(i),
    }
}

fn load(local: u32, place: Place) -> Stmt {
    Stmt::Load { local, place }
}

fn store(place: Place, value: E) -> Stmt {
    Stmt::Store { place, value }
}

fn array(n: u32) -> AllocDecl {
    AllocDecl::new("a", MemorySpace::Private, K::F64, Extent::Static(n))
}

fn call(callee: u32, arg: CallArg) -> Stmt {
    Stmt::Call {
        callee,
        args: vec![arg],
        result: None,
    }
}

/// A function of one read-write `F64` array.
fn function(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "f",
        K::F64,
        vec![Param::buffer("p", K::F64, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(K::F64); 2],
        Block(body),
    )
}

/// `p = (p0 * p1, sin(p0))`, the sine taken by a second callee from a copy of `p0` in an array of its own.
fn module() -> Module {
    let mut body = vec![load(0, at(0, 0)), load(1, at(0, 1))];
    body.extend([
        store(cell(0), local(0)),
        store(cell(1), local(1)),
        call(1, CallArg::Alloc(0)),
        call(1, CallArg::Alloc(0)),
        load(2, cell(0)),
        load(3, cell(1)),
        store(at(1, 0), local(2)),
        store(at(1, 1), local(3)),
    ]);
    let entry = KernelFn::new(
        "entry",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64); 4],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    .with_allocs(vec![array(2)]);
    let outer = function(vec![
        load(0, at(0, 0)),
        load(1, at(0, 1)),
        store(cell(0), local(0)),
        call(2, CallArg::Alloc(0)),
        store(at(0, 0), mul(local(0), local(1))),
        Stmt::Load {
            local: 2,
            place: cell(0),
        },
        store(at(0, 1), local(2)),
    ]);
    let mut outer = outer.with_allocs(vec![array(1)]);
    outer.locals.push(LocalDecl::scalar(K::F64));
    let inner = function(vec![load(0, at(0, 0)), store(at(0, 0), sin(local(0)))]);
    Module::new(vec![entry, outer, inner])
}

/// What the seed pulls back to: `SEED . y`, as plain arithmetic.
fn seeded(x: [f64; 2]) -> f64 {
    let pass = |[a, b]: [f64; 2]| [a * b, a.sin()];
    let y = pass(pass(x));
    SEED[0] * y[0] + SEED[1] * y[1]
}

#[test]
fn an_allocation_passed_to_a_call_carries_its_adjoint() {
    let d = reverse_module(&module(), 0, &[0, 1]).expect("reverse");
    let mut args: Vec<KernelArg> = [X, [0.0; 2], [0.0; 2], SEED]
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f64(&[2], v)))
        .collect();
    run_launch(&d, &mut args).expect("runs");
    let KernelArg::Buffer(gradient) = &args[2] else {
        panic!("not a buffer");
    };
    let h = 1e-6;
    for (i, got) in gradient.to_f64_vec().iter().enumerate() {
        let (mut up, mut down) = (X, X);
        up[i] += h;
        down[i] -= h;
        let want = (seeded(up) - seeded(down)) / (2.0 * h);
        assert!(want != 0.0, "does not discriminate");
        assert!(
            (got - want).abs() <= 1e-6 * want.abs().max(1.0),
            "{i}: {got} against {want}"
        );
    }
}
