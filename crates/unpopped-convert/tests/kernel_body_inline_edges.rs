// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of inlining the source's own functions (round 76): what an inlined call leaves behind in its caller (aliases, the
//! `bool` return, the tail-call exit), arguments nobody reads, trailing return types and lanes a vector does not have.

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

fn lift(defs: &str, body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("{defs} void k(float* out, int n) {{ {body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// The first two elements of `out` after running the kernel with `n = 1`.
fn run(defs: &str, body: &str) -> Vec<f64> {
    let k = lift(defs, body).unwrap_or_else(|e| panic!("{defs} {body}: {e}"));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.0; 2])),
        KernelArg::Int(1),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()
}

fn decline(defs: &str, body: &str) -> String {
    match lift(defs, body) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("{defs} {body} lifted"),
    }
}

#[test]
fn an_argument_of_an_unnamed_parameter_is_still_evaluated() {
    let got = run(
        "void f(int /*unused*/) {}",
        "int i = 0; f(i++); out[0] = (float)i;",
    );
    assert_eq!(got[0], 1.0);
}

#[test]
fn a_template_constant_sizes_an_array_of_the_callee() {
    let got = run(
        "template <int N> float f() { float a[N]; a[N - 1] = (float)N; return a[N - 1]; }",
        "out[0] = f<3>();",
    );
    assert_eq!(got[0], 3.0);
}

#[test]
fn a_volatile_parameter_of_a_helper_declines() {
    let why = decline(
        "float f(volatile float x) { return x; }",
        "out[0] = f(1.0f);",
    );
    assert!(why.contains("volatile"), "{why}");
}

#[test]
fn an_alias_declared_in_a_callee_stays_there() {
    let got = run(
        "void f() { using T = int; T a = 1; }",
        "using T = float; f(); T x = 1.5f; out[0] = x;",
    );
    assert_eq!(got[0], 1.5);
}

#[test]
fn a_deduced_template_type_stays_in_its_call() {
    let got = run(
        "using T = float; template <typename T> void f(T x) {}",
        "f(1); T y = 1.5f; out[0] = y;",
    );
    assert_eq!(got[0], 1.5);
}

#[test]
fn an_early_return_after_a_nested_call_still_leaves_the_kernel() {
    let got = run(
        "void b() {} void a(float* o, int n) { b(); if (n > 0) return; o[0] = 7.0f; }",
        "out[1] = 2.0f; a(out, n);",
    );
    assert_eq!(got, [0.0, 2.0]);
}

#[test]
fn a_bool_helper_does_not_make_its_caller_return_bool() {
    let got = run(
        "bool g() { return true; } int h() { g(); return 5; }",
        "out[0] = (float)h();",
    );
    assert_eq!(got[0], 5.0);
}

#[test]
fn a_trailing_bool_return_type_normalises_the_value() {
    let got = run(
        "auto f(int x) -> bool { return x; }",
        "out[0] = (float)f(5);",
    );
    assert_eq!(got[0], 1.0);
}

#[test]
fn a_trailing_pointer_return_type_declines() {
    let why = decline("auto f(float* p) -> float* { return p; }", "f(out);");
    assert!(why.contains("trailing return type"), "{why}");
}

#[test]
fn a_lane_the_vector_does_not_have_cannot_be_passed_by_reference() {
    let defs = "void f(const float& x) {}";
    assert!(lift(defs, "float2 v = make_float2(0.0f, 0.0f); f(v.y);").is_ok());
    let why = decline(defs, "float2 v = make_float2(0.0f, 0.0f); f(v.w);");
    assert!(why.contains("`w`"), "{why}");
}
