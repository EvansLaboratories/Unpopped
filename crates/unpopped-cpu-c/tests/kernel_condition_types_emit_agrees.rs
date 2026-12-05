// SPDX-License-Identifier: MIT OR Apache-2.0
//! The `unpopped-cpu-c` C and the launch interpreter agree on a non-integer condition: an integer `Select`, a float
//! `Select`, an `If` and a `MaskedStore` over the smallest `F64` in an `F32` kernel, and a float `Select` in a half kernel.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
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
