// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Complex element operations in a kernel** (ThunderKittens 8): the four field operations and select on `Complex64` and
//! `Complex128`, the `(re, im)` lane view that real part, imaginary part, conjugate and negation are written with, and the
//! refusal, at check time, of the nodes that have no complex meaning.

use unpopped::exec::LaunchShape;
use unpopped::ir::{BinaryOp, ScalarExpr as E, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, Complex64, Complex128, F32, F64, U32};

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![E::ConstInt(0, U32)],
    }
}

fn z() -> Box<E> {
    Box::new(E::Local(0))
}

/// `out[0] = value`, with `Local(0)` holding `in[0]`.
fn kernel(value: E, t: ElementKind, compute: ElementKind) -> KernelFn {
    KernelFn::new(
        "complex",
        compute,
        vec![
            Param::buffer("in", t, BufferRole::Read, Some(1)),
            Param::buffer("out", t, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(t)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Store {
                place: at(1),
                value,
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(value: E, t: ElementKind, compute: ElementKind, [re, im]: [f64; 2]) -> [f64; 2] {
    let k = kernel(value, t, compute);
    assert_eq!(check_kernel(&k), Ok(()));
    let wide = t == Complex128;
    let encode = |x: f64| {
        if wide {
            x.to_le_bytes().to_vec()
        } else {
            (x as f32).to_le_bytes().to_vec()
        }
    };
    let size = if wide { 16 } else { 8 };
    let mut args = [
        KernelArg::Buffer(TypedBuffer::new(
            t,
            vec![1],
            vec![1],
            [encode(re), encode(im)].concat(),
        )),
        KernelArg::Buffer(TypedBuffer::new(t, vec![1], vec![1], vec![0; size])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("a buffer")
    };
    let part = |i: usize| {
        let b = &out.bytes[i * size / 2..(i + 1) * size / 2];
        if wide {
            f64::from_le_bytes(b.try_into().expect("eight bytes"))
        } else {
            f64::from(f32::from_le_bytes(b.try_into().expect("four bytes")))
        }
    };
    [part(0), part(1)]
}

fn lane(t: ElementKind, i: u8) -> E {
    let part = if t == Complex64 { F32 } else { F64 };
    E::Extract(Box::new(E::BitcastPacked(z(), part, 2)), i)
}

fn join(re: E, im: E, t: ElementKind) -> E {
    E::Bitcast(Box::new(E::Pack(vec![re, im])), t)
}

fn neg(x: E) -> E {
    E::Unary(UnaryOp::Neg, Box::new(x))
}

#[test]
fn the_field_operations_and_the_lanes() {
    for t in [Complex64, Complex128] {
        for compute in [F32, t] {
            let of = |v| run(v, t, compute, [3.0, 4.0]);
            assert_eq!(of(E::Add(z(), z())), [6.0, 8.0]);
            assert_eq!(of(E::Mul(z(), z())), [-7.0, 24.0]);
            assert_eq!(of(E::Sub(z(), z())), [0.0, 0.0]);
            assert_eq!(of(E::Div(z(), z())), [1.0, 0.0]);
        }
        let of = |v| run(v, t, t, [3.0, 4.0]);
        assert_eq!(
            of(join(lane(t, 0), neg(lane(t, 1)), t)),
            [3.0, -4.0],
            "conj"
        );
        assert_eq!(of(join(neg(lane(t, 0)), neg(lane(t, 1)), t)), [-3.0, -4.0]);
        assert_eq!(of(join(lane(t, 1), lane(t, 0), t)), [4.0, 3.0], "swap");
        // z times its conjugate is |z|^2
        let conj = join(lane(t, 0), neg(lane(t, 1)), t);
        assert_eq!(of(E::Mul(z(), Box::new(conj))), [25.0, 0.0]);
    }
}

#[test]
fn a_node_with_no_complex_meaning_is_refused_by_the_checker() {
    let refused = |v: E| check_kernel(&kernel(v, Complex64, Complex64)).is_err();
    for op in [
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Sqrt,
        UnaryOp::Exp,
        UnaryOp::Relu,
    ] {
        assert!(refused(E::Unary(op, z())), "{op:?}");
    }
    for op in [
        BinaryOp::Max,
        BinaryOp::Min,
        BinaryOp::CmpLt,
        BinaryOp::CmpEq,
        BinaryOp::Pow,
    ] {
        assert!(refused(E::Binary(op, z(), z())), "{op:?}");
    }
    assert!(refused(E::Fma(z(), z(), z())));
    assert!(refused(E::Select(z(), z(), z())), "a complex condition");
    // the control: a real condition choosing between complex arms
    let arms = E::Select(Box::new(E::ConstInt(1, U32)), z(), z());
    assert_eq!(run(arms, Complex64, F32, [3.0, 4.0]), [3.0, 4.0]);
}
