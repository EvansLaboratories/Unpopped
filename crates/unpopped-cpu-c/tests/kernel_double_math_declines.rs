// SPDX-License-Identifier: MIT OR Apache-2.0
//! `unpopped-cpu-c` spells a math function from the compute dtype: on a `double` value in an `f32` kernel that would be the `float`
//! form (`sqrtf`), so it declines by name. The controls: the same operation on an `f32` value, and in an `f64` kernel, lower.

use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{CastSpec, Numerics, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::{self, F32, F64};

/// `out[0] = f((at) 3.0)`, stored at `at`, in a kernel of compute dtype `compute`.
fn kernel(compute: ElementKind, at: ElementKind, f: fn(Box<ScalarExpr>) -> ScalarExpr) -> KernelFn {
    let operand = ScalarExpr::Cast(
        Box::new(ScalarExpr::Const(3.0)),
        CastSpec {
            to: at,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    );
    let k = KernelFn::new(
        "dm",
        compute,
        vec![Param::buffer("out", at, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
            },
            value: f(Box::new(operand)),
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&k), Ok(()));
    k
}

fn sqrt(x: Box<ScalarExpr>) -> ScalarExpr {
    ScalarExpr::Unary(UnaryOp::Sqrt, x)
}

fn approx_sqrt(x: Box<ScalarExpr>) -> ScalarExpr {
    ScalarExpr::Qualified(
        Box::new(sqrt(x)),
        Numerics {
            approx: true,
            ..Numerics::default()
        },
    )
}

fn fma(x: Box<ScalarExpr>) -> ScalarExpr {
    ScalarExpr::Fma(x.clone(), x.clone(), x)
}

#[test]
fn a_math_function_on_a_double_in_an_f32_kernel_is_declined_by_name() {
    for f in [sqrt, approx_sqrt, fma] {
        let why = CpuC
            .lower_kernel(&kernel(F32, F64, f))
            .expect_err("a narrowed double is declined")
            .to_string();
        assert!(why.contains("math function on a double value"), "{why}");
    }
}

#[test]
fn the_same_operations_lower_on_f32_values_and_in_f64_kernels() {
    for f in [sqrt, fma] {
        CpuC.lower_kernel(&kernel(F32, F32, f)).expect("f32 lowers");
        CpuC.lower_kernel(&kernel(F64, F64, f)).expect("f64 lowers");
    }
}
