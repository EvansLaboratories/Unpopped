// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`KernelFn::fast_math`** in the interpreter: `f32` arithmetic flushes subnormal operands and results.

use unpopped::exec::LaunchShape;
use unpopped::ir::{Numerics, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, F32Strict, F64, U32};

/// A kernel storing `value` to `out[0]`.
fn kernel(dtype: ElementKind, value: ScalarExpr) -> KernelFn {
    KernelFn::new(
        "flush",
        dtype,
        vec![Param::buffer("out", dtype, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![ScalarExpr::ConstInt(0, U32)],
            },
            value,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn, dtype: ElementKind) -> Vec<u8> {
    let width = if dtype == F64 { 8 } else { 4 };
    let out = TypedBuffer::new(dtype, vec![1], vec![1], vec![0; width]);
    let mut args = [KernelArg::Buffer(out)];
    run_launch(k, &mut args).unwrap_or_else(|e| panic!("{e:?}"));
    let KernelArg::Buffer(out) = &args[0] else {
        unreachable!("one buffer argument")
    };
    out.bytes.clone()
}

fn f32_of(k: &KernelFn, dtype: ElementKind) -> f32 {
    f32::from_le_bytes(run(k, dtype).try_into().expect("four bytes"))
}

fn lit(v: f32) -> Box<ScalarExpr> {
    Box::new(ScalarExpr::Const(f64::from(v)))
}

#[test]
fn a_subnormal_result_and_a_subnormal_operand_are_flushed() {
    let tiny = f32::MIN_POSITIVE;
    // a subnormal result
    let k = kernel(F32, ScalarExpr::Mul(lit(tiny), lit(0.5)));
    assert_eq!(f32_of(&k, F32), tiny / 2.0);
    assert_eq!(f32_of(&k.clone().with_fast_math(), F32), 0.0);
    // subnormal operands whose sum is normal: flushed before the addition
    let k = kernel(F32, ScalarExpr::Add(lit(tiny / 2.0), lit(tiny / 2.0)));
    assert_eq!(f32_of(&k, F32), tiny);
    assert_eq!(f32_of(&k.clone().with_fast_math(), F32), 0.0);
    // the flush reaches an inner node: the subnormal product is zero before the addition
    let mul = ScalarExpr::Mul(lit(tiny), lit(0.5));
    let k = kernel(F32, ScalarExpr::Add(Box::new(mul), lit(tiny))).with_fast_math();
    assert_eq!(f32_of(&k, F32), tiny);
}

#[test]
fn strict_f32_f64_and_a_stated_qualifier_keep_their_reading() {
    let tiny = f32::MIN_POSITIVE;
    let half = ScalarExpr::Mul(lit(tiny), lit(0.5));
    let k = kernel(F32Strict, half.clone()).with_fast_math();
    assert_eq!(f32_of(&k, F32Strict), tiny / 2.0);
    let k = kernel(
        F32,
        ScalarExpr::Qualified(Box::new(half), Numerics::default()),
    )
    .with_fast_math();
    assert_eq!(f32_of(&k, F32), tiny / 2.0);
    let wide = ScalarExpr::Mul(
        Box::new(ScalarExpr::Const(f64::MIN_POSITIVE)),
        Box::new(ScalarExpr::Const(0.5)),
    );
    let got = run(&kernel(F64, wide).with_fast_math(), F64);
    assert_eq!(
        f64::from_le_bytes(got.try_into().expect("eight bytes")),
        f64::MIN_POSITIVE / 2.0
    );
}

#[test]
fn the_flag_is_absent_from_the_text_of_a_kernel_without_it() {
    let k = kernel(F32, ScalarExpr::Const(1.0));
    let plain = serde_json::to_string(&k).expect("serializes");
    assert!(!plain.contains("fast_math"), "{plain}");
    let fast = serde_json::to_string(&k.clone().with_fast_math()).expect("serializes");
    assert!(fast.contains("\"fast_math\":true"), "{fast}");
    let back: KernelFn = serde_json::from_str(&fast).expect("parses");
    assert!(back.fast_math);
}
