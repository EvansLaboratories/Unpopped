// SPDX-License-Identifier: MIT OR Apache-2.0
//! A constant loop's condition and update work in C's types. Oracle runs.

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

fn run(body: &str, outn: usize) -> Vec<f64> {
    let src = format!("void k(int* out, int n) {{ {body} }}");
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let k = lift_kernel_in(&C, &src, "k", &ctx).expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[outn as i64], &vec![0; outn])),
        KernelArg::Int(5),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn a_loop_condition_applies_the_usual_conversions() {
    let got = run(
        "int a = 0; for (int i = -1; i < 1u; ++i) { a += 1; } out[0] = a;",
        1,
    );
    assert_eq!(got, vec![0.0]);
}

#[test]
fn a_loop_update_applies_the_usual_conversions() {
    let got = run(
        "int a = 0; for (int i = -8; i < 0; i /= 2u) { a += 1; } out[0] = a;",
        1,
    );
    assert_eq!(got, vec![1.0]);
}

#[test]
fn a_constant_round_trip_through_float_rounds() {
    let got = run(
        "int a = 0; for (int i = (int)(float)16777217; i < 16777218; ++i) { a += 1; } out[0] = a;",
        1,
    );
    assert_eq!(got, vec![2.0]);
}

#[test]
fn a_constant_sum_wraps_at_its_types_width() {
    // `0xFFFFFFFFu + 1u` is 0 in C, so `i` (8, then halved) runs 8, 4, 2, 1: four trips.
    let got = run(
        "int a = 0; for (unsigned long long i = 8; i > 0xFFFFFFFFu + 1u; i /= 2) { a += 1; } out[0] = a;",
        1,
    );
    assert_eq!(got, vec![4.0]);
}

#[test]
fn a_run_time_negative_start_compares_as_unsigned() {
    // `n - 10` is -5 at run time; against `3u` C compares it as a large unsigned value: no trips.
    let got = run(
        "int a = 0; for (int i = n - 10; i < 3u; ++i) { a += 1; } out[0] = a;",
        1,
    );
    assert_eq!(got, vec![0.0]);
}

#[test]
fn a_loop_update_wraps_in_the_counters_type() {
    let got = run(
        "int a = 0; for (unsigned int i = 4294967290u; i != 4u; i += 5) { a += 1; } out[0] = a;",
        1,
    );
    assert_eq!(got, vec![2.0]);
}

#[test]
fn a_file_scope_constant_wraps_at_its_width() {
    let src =
        "constexpr unsigned int g = 0xFFFFFFFFu + 3u; void k(int* out, int n) { out[0] = g; }";
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let k = lift_kernel_in(&C, src, "k", &ctx).expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[1], &[0])),
        KernelArg::Int(5),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec(), vec![2.0]);
}

#[test]
fn a_constant_local_wraps_at_its_width() {
    let got = run(
        "const unsigned int m = 0xFFFFFFFFu + 3u; int a = 0; for (int i = 0; i < m; ++i) { a += 1; } out[0] = a;",
        1,
    );
    assert_eq!(got, vec![2.0]);
}

#[test]
fn an_array_size_wraps_at_its_width() {
    let got = run("int x[0xFFFFFFFFu + 3u]; x[1] = 7; out[0] = x[1];", 1);
    assert_eq!(got, vec![7.0]);
}

#[test]
fn a_leading_zero_literal_in_code_is_octal() {
    assert_eq!(
        run(
            "out[0] = 010; int s[010]; s[7] = 2; out[1] = s[7] + 0x10;",
            2
        ),
        vec![8.0, 18.0]
    );
}
