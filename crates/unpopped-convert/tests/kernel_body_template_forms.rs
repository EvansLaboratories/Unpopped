// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Template forms the walker used to decline** (ROADMAP U77): a default that names an earlier parameter
//! (`template <int N, bool B = N>`, on a kernel and on a helper), and an `int` constant expression as an explicit template argument
//! beside an explicit specialisation (`g<2 + 2>` is `g<4>`, as C++ reads it). Oracle runs; the values are the C++ ones.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str, n: Option<i64>) -> Result<KernelFn, KernelLiftError> {
    let mut ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    if let Some(n) = n {
        ctx = ctx.with_const("N", n);
    }
    lift_kernel_in(&C, src, "k", &ctx)
}

fn run(k: &KernelFn) -> Vec<f32> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[3], &[0.0; 3])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("four bytes")))
        .collect()
}

#[test]
fn a_default_naming_an_earlier_parameter_takes_its_value_on_a_helper() {
    let src = "template <int N, bool B = N> float f() { return B ? 2.0f : 1.0f; } \
               void k(float* out, const float* in) { out[0] = f<3>(); out[1] = f<0>(); out[2] = f<0, true>(); }";
    assert_eq!(run(&lift(src, None).expect("lifts")), vec![2.0, 1.0, 2.0]);
}

#[test]
fn a_default_naming_an_earlier_parameter_takes_its_value_on_the_kernel() {
    let src = "template <int N, bool B = N> void k(float* out, const float* in) { out[0] = B ? 2.0f : 1.0f; }";
    assert_eq!(run(&lift(src, Some(3)).expect("lifts"))[0], 2.0);
    assert_eq!(run(&lift(src, Some(0)).expect("lifts"))[0], 1.0);
}

#[test]
fn a_constant_expression_argument_selects_the_specialisation_it_equals() {
    let pre =
        "template <int N> float g() { return 1.0f; } template <> float g<4>() { return 2.0f; } ";
    let src = format!(
        "{pre}void k(float* out, const float* in) {{ out[0] = g<2 + 2>(); out[1] = g<3>(); out[2] = g<(8 / 2)>(); }}"
    );
    assert_eq!(run(&lift(&src, None).expect("lifts")), vec![2.0, 1.0, 2.0]);
    // an expression that is not a decimal `int` constant stays undecided and declines, never takes the primary
    let name = format!(
        "{pre}constexpr int K = 4; void k(float* out, const float* in) {{ out[0] = g<K>(); }}"
    );
    assert!(lift(&name, None).is_err());
    let overflow =
        format!("{pre}void k(float* out, const float* in) {{ out[0] = g<2147483647 + 1>(); }}");
    assert!(lift(&overflow, None).is_err());
}
