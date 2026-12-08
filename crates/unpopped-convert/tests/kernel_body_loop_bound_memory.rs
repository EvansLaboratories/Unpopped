// SPDX-License-Identifier: MIT OR Apache-2.0
//! A counted `for` re-reads the memory its bound or step names on each iteration. Oracle runs.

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

fn run(src: &str) -> Vec<f64> {
    let k = lift_kernel_in(
        &C,
        src,
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
    .expect("lifts and passes the checker");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[9.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.5, -2.0, 4.0, 8.0])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

const SET: &str = "out[i] = 7.0f;";

/// The kernel `k` stores 3 in an integer cell, and the loop body stores 1 there: one iteration runs.
fn one_pass(src: &str) {
    assert_eq!(
        run(&src.replace("BODY", SET))[..3],
        [7.0, 9.0, 9.0],
        "{src}"
    );
}

#[test]
fn a_bound_through_a_dereference() {
    one_pass(
        "void k(float* out, const float* in) { int* p = (int*)out + 3; *p = 3; for (int i = 0; i < *p; ++i) { *p = 1; BODY } }",
    );
}

#[test]
fn a_bound_naming_a_local_whose_address_is_taken() {
    one_pass(
        "void k(float* out, const float* in) { int n = 3; int* p = &n; for (int i = 0; i < n; ++i) { *p = 1; BODY } }",
    );
}

#[test]
fn a_bound_naming_a_reference_to_an_element() {
    for kind in ["const int&", "int&"] {
        one_pass(&format!(
            "void f(float* out, int* p, {kind} n) {{ for (int i = 0; i < n + 0; i += 1) {{ p[0] = 1; BODY }} }}\n\
             void k(float* out, const float* in) {{ int* p = (int*)out + 3; p[0] = 3; f(out, p, p[0]); }}"
        ));
    }
}

#[test]
fn a_bound_through_a_dereference_in_other_loop_forms() {
    for (head, tail) in [
        ("#pragma unroll\n for (int i = 0; i < *p; ++i) {", "}"),
        ("#pragma unroll 4\n for (int i = 0; i < *p; ++i) {", "}"),
        ("int i = 0; while (i < *p) {", "++i; }"),
        ("int i = 0; do {", "++i; } while (i < *p);"),
    ] {
        one_pass(&format!(
            "void k(float* out, const float* in) {{ int* p = (int*)out + 3; *p = 3; {head} *p = 1; BODY {tail} }}"
        ));
    }
}

#[test]
fn a_step_naming_a_reference_to_an_element() {
    let src = "void f(float* out, int* p, const int& s) { for (int i = 0; i < 3; i += s) { out[i] = 7.0f; p[0] = 2; } }\n\
        void k(float* out, const float* in) { int* p = (int*)out + 3; p[0] = 1; f(out, p, p[0]); }";
    assert_eq!(run(src)[..3], [7.0, 9.0, 7.0]);
}

/// The initializer of a `for` runs once, whichever loop form it lifts to.
#[test]
fn a_loop_initializer_with_an_atomic_runs_once() {
    for head in [
        "for (int i = atomicAdd(p, 1); i < 2; ++i)",
        "for (int i = atomicAdd(p, 1) + 1; i < 3; i <<= 1)",
        "for (int i = atomicAdd(p, 1); i < *p; ++i)",
    ] {
        let src = format!(
            "void k(float* out, const float* in) {{ int* p = (int*)out + 3; *p = 0; {head} {{ }} out[0] = (float)*p; }}"
        );
        assert_eq!(run(&src)[0], 1.0, "{head}");
    }
}
