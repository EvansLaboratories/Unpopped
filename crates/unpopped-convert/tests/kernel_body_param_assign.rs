// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19: a by-value scalar parameter the kernel assigns.** C++ lets a kernel change its own copy of an argument
//! (`prob_m = 16;`, `n += 2`, `n++`). The walker declined each as "an assignment to the parameter"; the parameter now keeps its
//! position and the body reads and writes a local that starts as its value. Each lifted kernel runs on the oracle.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, LiftContext, ParamValue, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn ctx() -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn lift(src: &str, c: &LiftContext) -> KernelFn {
    lift_kernel_in(&C, src, "k", c).unwrap()
}

fn run(k: &KernelFn, n: i128) -> Vec<i32> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[8], &[0; 8])),
        KernelArg::Int(n),
    ];
    run_launch(k, &mut args).unwrap();
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec().iter().map(|&v| v as i32).collect()
}

const K: &str = "void k(int* out, int n) {
  if (n > 4) { n = 4; }
  for (int i = 0; i < n; i++) out[i] = n;
  n += 2;
  n++;
  out[7] = n;
}";

#[test]
fn an_assigned_parameter_is_a_local_that_starts_as_the_argument() {
    let k = lift(K, &ctx());
    assert_eq!(run(&k, 9), vec![4, 4, 4, 4, 0, 0, 0, 7]);
    // the control: an argument the branch leaves alone
    assert_eq!(run(&k, 2), vec![2, 2, 0, 0, 0, 0, 0, 5]);
}

#[test]
fn a_parameter_the_caller_bound_to_a_constant_can_be_assigned() {
    let k = lift(K, &ctx().with_param_value("n", ParamValue::Int(3)));
    // the argument passed at launch is ignored
    assert_eq!(run(&k, 9), vec![3, 3, 3, 0, 0, 0, 0, 6]);
}

#[test]
fn an_assigned_bool_parameter_stays_a_bool() {
    let src = "void k(int* out, bool flip) {
  if (flip) flip = 7 > 9;
  else flip = 5;
  out[0] = flip;
}";
    let k = lift(src, &ctx());
    assert_eq!(run(&k, 1)[0], 0);
    assert_eq!(run(&k, 0)[0], 1);
}

#[test]
fn an_update_of_a_parameter_used_as_a_value_takes_the_old_and_new_values() {
    let src = "void k(int* out, int n) { out[0] = n++; out[1] = n; out[2] = --n; out[3] = n; }";
    assert_eq!(run(&lift(src, &ctx()), 5)[..4], [5, 6, 5, 5]);
}

// ---- a pointer parameter the kernel moves ----

fn run_f32(src: &str, input: &[f32], skip: i128) -> Vec<f64> {
    let k = lift(src, &ctx());
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &[0.0; 8])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[input.len() as i64], input)),
        KernelArg::Int(skip),
    ];
    run_launch(&k, &mut args).unwrap();
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

const IN: [f32; 12] = [0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.];

#[test]
fn a_moved_pointer_parameter_reads_and_writes_from_where_it_was_moved() {
    let src = "void k(float* out, const float* in, int skip) {
  if (skip > 0) { in += skip; out += 2; }
  out[0] = in[0];
  in++;
  out[1] = *in;
  out++;
  in -= 1;
  out[1] = in[2];
}";
    assert_eq!(run_f32(src, &IN, 3)[..6], [0., 0., 3., 4., 5., 0.]);
    // the control: nothing moved by the branch
    assert_eq!(run_f32(src, &IN, 0)[..4], [0., 1., 2., 0.]);
}

#[test]
fn a_moved_vector_pointer_parameter_moves_in_whole_vectors() {
    let src = "void k(float* out, const float4* in, int skip) {
  in += skip;
  float4 v = in[0];
  out[0] = v.x;
  out[1] = v.w;
  in++;
  out[2] = in[0].y;
}";
    assert_eq!(run_f32(src, &IN, 1)[..3], [4., 7., 9.]);
}
