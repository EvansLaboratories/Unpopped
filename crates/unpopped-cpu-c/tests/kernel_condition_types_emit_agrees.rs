// SPDX-License-Identifier: MIT OR Apache-2.0
//! The `unpopped-cpu-c` C and the launch interpreter agree on a non-integer condition: an integer `Select`, a float
//! `Select`, an `If` and a `MaskedStore` over the smallest `F64` in an `F32` kernel, and a float `Select` in a half kernel.

use unpopped::backend::Backend;
use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Place, Stmt, VoteKind,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, F64, U32};

#[path = "support/cc.rs"]
mod cc;
#[expect(dead_code, reason = "the shared driver needs the module")]
#[path = "support/kernel_data.rs"]
mod kernel_data;
#[expect(
    dead_code,
    reason = "the shared driver; this file uses the part that runs a launched kernel"
)]
#[path = "support/kernel_run.rs"]
mod kernel_run;
#[path = "support/launch_run.rs"]
mod launch_run;
use launch_run::agree_launch;

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(0, U32)],
    }
}

fn select(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Select(Box::new(ScalarExpr::Local(0)), Box::new(a), Box::new(b))
}

fn kernel(tag: &str, out: ElementKind, tail: Stmt) -> KernelFn {
    let k = KernelFn::new(
        "c",
        F32,
        vec![
            Param::buffer("in", F64, BufferRole::Read, Some(1)),
            Param::buffer("out", out, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(F64)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            tail,
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&k), Ok(()), "{tag}");
    assert!(CpuC.lower_kernel(&k).is_ok(), "{tag}: lowered");
    k
}

fn check(tag: &str, out: ElementKind, tail: Stmt) {
    let k = kernel(tag, out, tail);
    let buffer = |t, bytes| KernelArg::Buffer(TypedBuffer::new(t, vec![1], vec![1], bytes));
    let smallest = 1u64.to_le_bytes().to_vec();
    agree_launch(
        tag,
        &k,
        vec![buffer(F64, smallest), buffer(out, vec![0; 4])],
    );
}

fn store(value: ScalarExpr) -> Stmt {
    Stmt::Store {
        place: at(1),
        value,
    }
}

#[test]
fn a_tiny_f64_condition_agrees_in_every_form() {
    let u = |v| ScalarExpr::ConstInt(v, U32);
    check("int_select", U32, store(select(u(1), u(0))));
    let (one, zero) = (ScalarExpr::Const(1.0), ScalarExpr::Const(0.0));
    check("float_select", F32, store(select(one, zero)));
    let branch = Stmt::If {
        cond: ScalarExpr::Local(0),
        then: Block(vec![store(u(1))]),
        els: Block(vec![store(u(0))]),
    };
    check("if", U32, branch);
    let masked = Stmt::MaskedStore {
        place: at(1),
        value: u(1),
        mask: ScalarExpr::Local(0),
    };
    check("masked_store", U32, masked);
}

/// The float `Select` takes a tiny `F64` condition, as the `If` does: agreement alone would pass if both did not.
#[test]
fn a_float_select_takes_a_tiny_f64_condition() {
    let (one, zero) = (ScalarExpr::Const(1.0), ScalarExpr::Const(0.0));
    let k = kernel("taken", F32, store(select(one, zero)));
    let buffer = |t, bytes| KernelArg::Buffer(TypedBuffer::new(t, vec![1], vec![1], bytes));
    let mut args = [
        buffer(F64, 1u64.to_le_bytes().to_vec()),
        buffer(F32, vec![0; 4]),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    assert_eq!(b.bytes, 1.0f32.to_le_bytes());
}

/// A float `Select` in a half kernel tests an `F32` or `F16` condition at the condition's type: the smallest subnormal
/// is taken, negative zero is not.
#[test]
fn a_float_select_in_a_half_kernel_agrees() {
    let cases = [
        (F32, 1u32.to_le_bytes().to_vec(), true),
        (F32, 0x8000_0000u32.to_le_bytes().to_vec(), false),
        (F16, 1u16.to_le_bytes().to_vec(), true),
        (F16, 0x8000u16.to_le_bytes().to_vec(), false),
    ];
    for (compute, one_bits) in [(F16, 0x3C00u16), (Bf16, 0x3F80)] {
        for (ty, bits, taken) in &cases {
            let tag = format!("{compute:?}_{ty:?}_{taken}");
            let (one, zero) = (ScalarExpr::Const(1.0), ScalarExpr::Const(0.0));
            let mut k = kernel("half", F32, store(select(one, zero)));
            k.compute = compute;
            k.params[0] = Param::buffer("in", *ty, BufferRole::Read, Some(1));
            k.locals[0] = LocalDecl::scalar(*ty);
            k.params[1] = Param::buffer("out", compute, BufferRole::ReadWrite, Some(1));
            assert_eq!(check_kernel(&k), Ok(()), "{tag}");
            let buffer = |t, b| KernelArg::Buffer(TypedBuffer::new(t, vec![1], vec![1], b));
            let args = || vec![buffer(*ty, bits.clone()), buffer(compute, vec![0; 2])];
            agree_launch(&tag, &k, args());
            let mut run = args();
            run_launch(&k, &mut run).expect("runs");
            let KernelArg::Buffer(b) = &run[1] else {
                unreachable!("a buffer")
            };
            let want = if *taken { one_bits } else { 0 };
            assert_eq!(b.bytes, want.to_le_bytes(), "{tag}");
        }
    }
}

/// `cond` over locals loaded from `in`, run in a `compute` kernel: the interpreter takes it iff `taken`, and the C agrees.
fn half_if(
    tag: &str,
    compute: ElementKind,
    ty: ElementKind,
    bytes: &[u8],
    cond: ScalarExpr,
    taken: bool,
) {
    let u = |v| ScalarExpr::ConstInt(v, U32);
    let branch = Stmt::If {
        cond,
        then: Block(vec![store(u(1))]),
        els: Block(vec![store(u(2))]),
    };
    let mut k = kernel("base", U32, branch);
    k.compute = compute;
    k.params[0] = Param::buffer("in", ty, BufferRole::Read, Some(1));
    k.locals[0] = LocalDecl::scalar(ty);
    assert_eq!(check_kernel(&k), Ok(()), "{tag}");
    let buffer = |t, b| KernelArg::Buffer(TypedBuffer::new(t, vec![1], vec![1], b));
    let args = || vec![buffer(ty, bytes.to_vec()), buffer(U32, vec![0; 4])];
    let mut run = args();
    run_launch(&k, &mut run).expect("runs");
    let KernelArg::Buffer(b) = &run[1] else {
        unreachable!("a buffer")
    };
    let want: u32 = if taken { 1 } else { 2 };
    assert_eq!(b.bytes, want.to_le_bytes(), "{tag}: interpreter");
    agree_launch(tag, &k, args());
}

/// 2^-100 as `Bf16` is below the range of `F16`; it is still not zero.
#[test]
fn a_bf16_condition_in_an_f16_kernel_is_not_rounded_to_f16() {
    let local = || ScalarExpr::Local(0);
    for (tag, bits, taken) in [("tiny", 0x0D80u16, true), ("negative_zero", 0x8000, false)] {
        half_if(tag, F16, Bf16, &bits.to_le_bytes(), local(), taken);
    }
}

/// A composed condition is rounded to its own type: 2^-100 squared is zero in `F32`, whatever the compute type.
#[test]
fn a_composed_f32_condition_is_rounded_to_f32() {
    let local = || Box::new(ScalarExpr::Local(0));
    let bytes = 2.0f32.powi(-100).to_le_bytes();
    for compute in [F32, F16, Bf16] {
        let square = ScalarExpr::Mul(local(), local());
        half_if(
            &format!("square_{compute:?}"),
            compute,
            F32,
            &bytes,
            square,
            false,
        );
    }
}

/// A vote tests each lane's predicate as an `If` does: 2^-100 squared is zero in `F32`.
#[test]
fn a_composed_vote_predicate_is_rounded_to_its_own_type() {
    let local = || Box::new(ScalarExpr::Local(0));
    let vote = Stmt::Collective {
        kind: CollectiveKind::Vote(VoteKind::Any),
        value: ScalarExpr::Mul(local(), local()),
        result: 1,
        scope: Scope::Block,
    };
    let mut k = kernel("base", U32, store(ScalarExpr::ConstInt(0, U32)));
    k.body.0[1] = vote;
    k.params[0] = Param::buffer("in", F32, BufferRole::Read, Some(1));
    k.locals = vec![LocalDecl::scalar(F32), LocalDecl::scalar(U32)];
    k.body.0.push(store(ScalarExpr::Local(1)));
    assert_eq!(check_kernel(&k), Ok(()));
    let buffer = |t, b| KernelArg::Buffer(TypedBuffer::new(t, vec![1], vec![1], b));
    let tiny = 2.0f32.powi(-100).to_le_bytes().to_vec();
    let args = || vec![buffer(F32, tiny.clone()), buffer(U32, vec![0xFF; 4])];
    let mut run = args();
    run_launch(&k, &mut run).expect("runs");
    let KernelArg::Buffer(b) = &run[1] else {
        unreachable!("a buffer")
    };
    assert_eq!(b.bytes, [0; 4], "interpreter");
    agree_launch("vote", &k, args());
}
