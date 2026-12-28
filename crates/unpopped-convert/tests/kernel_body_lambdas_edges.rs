// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of the named-lambda lift** (ROADMAP U19): a capture list written with spaces, a lambda named like a function of the
//! source, a lambda declared twice, and a lambda declared beside another declarator. Seeded mutants of `lambdas.rs` survived the lambda suite. Each decline has a control that lifts.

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

const IN: [f32; 6] = [1.5, -2.0, 4.0, 0.5, 8.0, -1.0];

fn run(k: &KernelFn, n: i32) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[6], &IN)),
        KernelArg::Int(i128::from(n)),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

fn declines(src: &str, needle: &str) {
    match lift(src) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains(needle), "`{construct}` lacks `{needle}`");
        }
        other => panic!("expected NotYetLifted({needle}), got {other:?}"),
    }
}

#[test]
fn a_capture_list_with_spaces_is_still_by_reference() {
    for caps in ["[ & ]", "[ ]", "[  &  ]"] {
        let src = format!(
            "void k(float* out, const float* in, int n) {{ auto f = {caps}(int i) -> float {{ return in[i]; }}; out[0] = f(1); }}"
        );
        let k = lift(&src).unwrap_or_else(|e| panic!("{caps}: {e:?}"));
        assert_eq!(run(&k, 0)[0], f64::from(IN[1]), "{caps}");
    }
}

#[test]
fn a_lambda_named_like_a_function_declines_and_a_fresh_name_lifts() {
    let ok = "int g(int i) { return i; }\nvoid k(float* out, const float* in, int n) { auto h = [&](int i) -> float { return in[i]; }; out[0] = h(g(1)); }";
    lift(ok).expect("the control lifts");
    declines(
        "int g(int i) { return i; }\nvoid k(float* out, const float* in, int n) { auto g = [&](int i) -> float { return in[i]; }; out[0] = g(1); }",
        "which is also a function of the source",
    );
}

#[test]
fn a_lambda_declared_twice_under_one_name_is_not_refused_as_a_function() {
    let k = lift(
        "void k(float* out, const float* in, int n) { { auto f = [&](int i) -> float { return in[i]; }; out[0] = f(1); }\n\
           { auto f = [&](int i) -> float { return in[i] + 1.0f; }; out[1] = f(1); } }",
    )
    .expect("two scopes, one name");
    let r = run(&k, 0);
    assert_eq!(r[0], f64::from(IN[1]));
    assert_eq!(r[1], f64::from(IN[1] + 1.0));
}

#[test]
fn a_lambda_beside_another_declarator_is_not_a_lambda_declaration() {
    declines(
        "void k(float* out, const float* in, int n) { int a = 1, b = 2; auto f = [&](int i) -> float { return in[i]; }, g = 0; out[0] = f(1); }",
        "lambda_expression",
    );
}
