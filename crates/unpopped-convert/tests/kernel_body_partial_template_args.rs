// SPDX-License-Identifier: MIT OR Apache-2.0
//! A function template called with its leading arguments written and the last type deduced
//! (`dequantize_block<QK, QR, dequantize_q5_0>(x, y, k)`).

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(src: &str, input: &[f32], n: usize) -> Vec<f64> {
    let k = lift(src).unwrap();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[n as i64], &vec![0.0; n])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[input.len() as i64], input)),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn the_last_type_is_deduced_from_a_pointer() {
    let src = "template <int N, typename T> void scale(const float* x, T* y) { y[0] = (T)(x[0] * N); } \
        void k(float* out, const float* in) { scale<3>(in, out); }";
    assert_eq!(run(src, &[2.0], 1), vec![6.0]);
}

#[test]
fn a_function_given_as_a_template_argument_with_a_deduced_type() {
    let src = "typedef void (*op_t)(const float*, float&); \
        static void twice(const float* x, float& v) { v = x[0] * 2.0f; } \
        template <int N, op_t op, typename T> void apply(const float* x, T* y) { float v; op(x, v); y[0] = (T)(v + N); } \
        void k(float* out, const float* in) { apply<1, twice>(in, out); }";
    assert_eq!(run(src, &[2.0], 1), vec![5.0]);
}

#[test]
fn a_specialisation_that_the_deduced_type_could_pick_declines() {
    let src = "template <int N, typename T> void f(T* y) { y[0] = N; } \
        template <> void f<1, float>(float* y) { y[0] = 100.0f; } \
        void k(float* out, const float* in) { f<1>(out); }";
    assert!(matches!(
        lift(src),
        Err(KernelLiftError::NotYetLifted { .. })
    ));
}

#[test]
fn a_type_that_cannot_be_deduced_declines() {
    let src = "template <int N, typename T> void f(float* y) { y[0] = (T)N; } \
        void k(float* out, const float* in) { f<1>(out); }";
    assert!(lift(src).is_err());
}
