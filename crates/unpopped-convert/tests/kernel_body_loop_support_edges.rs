// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the loop analysis (round 71): every route by which a loop can change what its bound names refuses the counted
//! `for`, and a loop counting down stops where C stops.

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

const PRE: &str = "struct S { int n; };\n\
    void by_ref(int& x) { x -= 1; }\n\
    void by_ptr(int* x) { *x -= 1; }\n\
    void two(int& a, int& b, float* out) { for (int i = 0; i < a; ++i) { b = 1; out[i] = 0.0f; } }\n\
    void two_s(S& a, S& b, float* out) { for (int i = 0; i < a.n; ++i) { b.n = 1; out[i] = 0.0f; } }\n\
    void two_v(int2& a, int2& b, float* out) { for (int i = 0; i < a.x; ++i) { b.x = 1; out[i] = 0.0f; } }\n";

fn lift(body: &str) -> Result<unpopped::kernel::KernelFn, String> {
    let src = format!("{PRE}void k(float* out, const float* in) {{ {body} }}");
    lift_kernel_in(
        &C,
        &src,
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
    .map_err(|e| e.to_string())
}

/// `out` after `body`, with `in = {1.5, 2.5, 3.5, 4.5}` and `out` starting at 9.
fn run(body: &str) -> Vec<f64> {
    let k = lift(body).unwrap_or_else(|e| panic!("{body}: {e}"));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[9.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.5, 2.5, 3.5, 4.5])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()
}

#[test]
fn a_loop_that_can_change_its_bound_is_refused() {
    for body in [
        "S s; s.n = 3; for (int i = 0; i < s.n; ++i) { s.n = 2; out[i] = in[i]; }",
        "S s; s.n = 3; for (int i = 0; i < s.n; ++i) { s.n--; out[i] = in[i]; }",
        "int n = 3; for (int i = 0; i < n; ++i) { by_ref(n); out[i] = in[i]; }",
        "int n = 3; for (int i = 0; i < n; ++i) { by_ref((n)); out[i] = in[i]; }",
        "int n = 3; for (int i = 0; i < n; ++i) { by_ptr(&n); out[i] = in[i]; }",
        "int n = 3; two(n, n, out);",
        "S s; s.n = 3; two_s(s, s, out);",
        "int2 v; v.x = 3; two_v(v, v, out);",
    ] {
        match lift(body) {
            Err(e) => assert!(e.contains("loop bound"), "{body}: {e}"),
            Ok(_) => panic!("{body} lifted"),
        }
    }
}

#[test]
fn distinct_objects_passed_to_two_references_do_not_alias() {
    let body = "int n = 2; int m = 0; two(n, m, out);";
    assert_eq!(run(body), [0.0, 0.0, 9.0, 9.0]);
}

#[test]
fn a_loop_counting_down_stops_where_c_stops() {
    for (body, want) in [
        (
            "for (int i = 3; i >= 1; --i) { out[i] = in[i]; }",
            [9.0, 2.5, 3.5, 4.5],
        ),
        (
            "for (int i = 3; i >= 0; i -= 2) { out[i] = in[i]; }",
            [9.0, 2.5, 9.0, 4.5],
        ),
        (
            "for (int i = 3; i > 1; i -= 1) { out[i] = in[i]; }",
            [9.0, 9.0, 3.5, 4.5],
        ),
    ] {
        assert_eq!(run(body), want, "{body}");
    }
}
