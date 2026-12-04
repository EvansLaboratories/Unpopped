// SPDX-License-Identifier: MIT OR Apache-2.0
//! `return f(...);` in a `void` function: the call runs, then the function returns. Oracle runs.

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

const SET: &str = "void set(int* o, int i, int v) { o[i] = v; }";

fn run(rest: &str, n: i128) -> Vec<f64> {
    let src = format!("{SET} {rest}");
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let k = lift_kernel_in(&C, &src, "k", &ctx).expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[3], &[0; 3])),
        KernelArg::Int(n),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn the_last_statement_of_a_callee() {
    let k =
        "void f(int* o) { return set(o, 0, 7); } void k(int* out, int n) { f(out); out[1] = 8; }";
    assert_eq!(run(k, 0), vec![7.0, 8.0, 0.0]);
}

#[test]
fn an_early_tail_if_skips_the_rest_of_the_callee() {
    let k = "void f(int* o, int n) { if (n > 0) { return set(o, 0, 1); } set(o, 1, 2); } \
             void k(int* out, int n) { f(out, n); out[2] = 3; }";
    assert_eq!(run(k, 1), vec![1.0, 0.0, 3.0]);
    assert_eq!(run(k, 0), vec![0.0, 2.0, 3.0]);
}

#[test]
fn inside_a_loop_of_a_callee() {
    let k = "void f(int* o, int n) { for (int i = 0; i < 3; ++i) { if (i == n) { return set(o, i, 5); } } set(o, 2, 9); } \
             void k(int* out, int n) { f(out, n); out[0] += 1; }";
    assert_eq!(run(k, 1), vec![1.0, 5.0, 0.0]);
    assert_eq!(run(k, 7), vec![1.0, 0.0, 9.0]);
}

#[test]
fn in_the_kernel_itself() {
    let k = "void k(int* out, int n) { if (n > 0) { return set(out, 0, 4); } out[1] = 6; }";
    assert_eq!(run(k, 1), vec![4.0, 0.0, 0.0]);
    assert_eq!(run(k, 0), vec![0.0, 6.0, 0.0]);
}
