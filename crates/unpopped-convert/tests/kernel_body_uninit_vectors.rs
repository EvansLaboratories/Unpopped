// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Census wall: a vector local without an initializer.** `float4 v;` filled lane by lane (the gguf `mmvq` kernels) starts at zero,
//! as an uninitialised scalar and struct field already do (C leaves it indeterminate, so zero is a refinement). Oracle runs
//! against hand-computed values.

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
fn an_uninitialised_vector_is_filled_lane_by_lane_and_its_untouched_lanes_are_zero() {
    let src = "void k(float* out, const float* in) { float4 v, w; v.x = in[0]; v.z = in[2]; v.x += in[1]; \
        w = make_float4(v.x, v.y, v.z, v.w); out[0] = w.x; out[1] = w.y; out[2] = w.z; out[3] = w.w; \
        float2 u; out[4] = u.x + u.y; }";
    assert_eq!(run(src, 5), vec![-0.5, 0.0, 4.0, 0.0, 0.0]);
}

#[test]
fn an_uninitialised_vector_declared_in_a_loop_body_starts_at_zero_on_every_iteration() {
    let src = "void k(float* out, const float* in) { for (int i = 0; i < 3; i++) { float2 v; v.x += in[i]; out[i] = v.x; } }";
    assert_eq!(run(src, 3), vec![1.5, -2.0, 4.0]);
}

#[test]
fn an_uninitialised_integer_and_half_vector_start_at_zero() {
    let src = "void k(float* out, const float* in) { int4 n; n.y = 7; out[0] = (float)n.x; out[1] = (float)n.y; \
        uint2 m; out[2] = (float)(m.x + m.y); half2 h; out[3] = __half2float(h.x); }";
    assert_eq!(run(src, 4), vec![0.0, 7.0, 0.0, 0.0]);
}
