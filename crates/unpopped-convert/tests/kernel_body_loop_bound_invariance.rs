// SPDX-License-Identifier: MIT OR Apache-2.0
//! **What a counted `for`'s bound and step may name** (#828): the IR reads a bound once and C reads it every iteration, so the
//! two agree only when nothing in it is assigned while the loop runs and nothing is loaded from memory or called. A
//! `static_cast<T>(x)` is a conversion of `x`, so it is exactly as acceptable as `x`; `sizeof` does not evaluate its operand. Each
//! refusal is asserted by name, and each acceptance by running the loop.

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

const PRE: &str = "struct S { int n; }; struct T { S s; }; int foo() { return 3; }\n";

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

/// `out` after the loop, with `in = {1.5, 2.5, 3.5, 4.5}` and `out` starting at 9.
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

fn refused(body: &str) -> String {
    match lift(body) {
        Err(e) => e,
        Ok(_) => panic!("{body} lifted"),
    }
}

#[test]
fn a_bound_that_is_not_assigned_in_the_loop_lifts_through_any_cast_of_it() {
    for body in [
        "int n = 3; for (int i = 0; i < static_cast<int>(n); ++i) { out[i] = in[i]; }",
        "int n = 2; for (int i = 0; i < static_cast<int>(n) + 1; ++i) { out[i] = in[i]; }",
        "int n = 2; n += 1; for (int i = 0; i < n; ++i) { out[i] = in[i]; }",
        "S s; s.n = 3; for (int i = 0; i < s.n; ++i) { out[i] = in[i]; }",
        "S s; s.n = 3; for (int i = 0; i < static_cast<int>(s.n); ++i) { out[i] = in[i]; }",
    ] {
        assert_eq!(run(body), [1.5, 2.5, 3.5, 9.0], "{body}");
    }
}

#[test]
fn sizeof_does_not_evaluate_its_operand_so_a_bound_may_use_it() {
    // `sizeof(in[0])` is 4: reading `in[0]` would be refused if it were evaluated
    let got = run("for (int i = 0; i < sizeof(in[0]); ++i) { out[i] = in[i]; }");
    assert_eq!(got, [1.5, 2.5, 3.5, 4.5]);
}

#[test]
fn a_bound_that_reads_memory_or_calls_is_refused_even_inside_a_cast() {
    for body in [
        "for (int i = 0; i < static_cast<int>(in[0]); ++i) { out[i] = in[i]; }",
        "for (int i = 0; i < static_cast<int>(foo()); ++i) { out[i] = in[i]; }",
        "for (int i = 0; i < foo(); ++i) { out[i] = in[i]; }",
        "for (int i = 0; i < in[0]; ++i) { out[i] = in[i]; }",
        // a cast that is not `static_cast` is not the conversion the rule looks through, even of a name nothing assigns
        "for (int i = 0; i < reinterpret_cast<int>(foo()); ++i) { out[i] = in[i]; }",
        "int n = 3; for (int i = 0; i < const_cast<int>(n); ++i) { out[i] = in[i]; }",
    ] {
        let why = refused(body);
        assert!(
            why.contains("reads memory or calls a function"),
            "{body}: {why}"
        );
    }
}

#[test]
fn a_bound_naming_what_the_loop_assigns_is_refused_by_name() {
    for body in [
        "int n = 3; for (int i = 0; i < n; ++i) { n = 2; out[i] = in[i]; }",
        "int n = 3; for (int i = 0; i < static_cast<int>(n); ++i) { n = 2; out[i] = in[i]; }",
        "S s; s.n = 3; for (int i = 0; i < s.n; ++i) { s.n = 2; out[i] = in[i]; }",
        "S s; s.n = 3; for (int i = 0; i < static_cast<int>(s.n); ++i) { s.n = 2; out[i] = in[i]; }",
        "int n = 1; for (int i = 0; i < 4; i += static_cast<int>(n)) { n = 2; out[i] = in[i]; }",
        // assigned through a reference to it, and a member of a member, and a member written with a space
        "int n = 3; int& r = n; for (int i = 0; i < n; ++i) { r = 2; out[i] = in[i]; }",
        "int n = 3; int& r = n; for (int i = 0; i < static_cast<int>(n); ++i) { r += 1; out[i] = in[i]; }",
        "T t; t.s.n = 3; for (int i = 0; i < t.s.n; ++i) { t.s.n = 2; out[i] = in[i]; }",
        "S s; s.n = 3; for (int i = 0; i < s .n; ++i) { s.n = 2; out[i] = in[i]; }",
    ] {
        let why = refused(body);
        assert!(
            why.contains("names a variable the function assigns"),
            "{body}: {why}"
        );
    }
}
