// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Census wall: vector parameters of inlined functions** (`dequantize_q4_0(..., dfloat2 & v)` in the gguf `mmvq` kernels), and
//! the aliasing a `const T&` has in C++: it names the caller's variable, so a write to that variable is seen through it.
//! Oracle runs against hand-computed values.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn run(src: &str, n: usize) -> Vec<f64> {
    let k = lift_kernel_in(
        &C,
        src,
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
    .expect("lifts and passes the checker");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[n as i64], &vec![9.0; n])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.5, -2.0, 4.0, 8.0])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn a_vector_reference_parameter_writes_the_callers_vector() {
    let src = "typedef float2 dfloat2;\n\
        void fill(const float* x, int i, dfloat2 & v) { v.x = x[i]; v.y += x[i + 1]; }\n\
        void k(float* out, const float* in) { dfloat2 v; fill(in, 0, v); fill(in, 2, v); out[0] = v.x; out[1] = v.y; }";
    assert_eq!(run(src, 2), vec![4.0, 6.0]);
}

#[test]
fn a_vector_value_parameter_is_a_copy() {
    let src = "float sum(float2 a) { a.x += a.y; return a.x; }\n\
        void k(float* out, const float* in) { float2 v = make_float2(in[0], in[1]); out[0] = sum(v); out[1] = v.x; \
        out[2] = sum(make_float2(in[2], in[3])); }";
    assert_eq!(run(src, 3), vec![-0.5, 1.5, 12.0]);
}

#[test]
fn a_const_vector_reference_sees_a_write_to_the_same_vector() {
    let src = "void g(const float2& a, float2& b, float* out) { b.x = 7.0f; out[0] = a.x; }\n\
        void k(float* out, const float* in) { float2 v = make_float2(in[0], in[1]); g(v, v, out); }";
    assert_eq!(run(src, 1), vec![7.0]);
}

#[test]
fn a_const_scalar_reference_sees_a_write_to_the_same_local() {
    let src = "void g(const float& a, float& b, float* out) { b = 7.0f; out[0] = a; }\n\
        void k(float* out, const float* in) { float v = in[0]; g(v, v, out); }";
    assert_eq!(run(src, 1), vec![7.0]);
}

#[test]
fn a_const_scalar_reference_to_a_converted_argument_is_a_temporary() {
    // `int v` bound to `const float&` makes a float temporary in C++, so a later write to `v` is not seen
    let src = "void g(const float& a, int& b, float* out) { b = 7; out[0] = a; }\n\
        void k(float* out, const float* in) { int v = 3; g(v, v, out); }";
    assert_eq!(run(src, 1), vec![3.0]);
}
