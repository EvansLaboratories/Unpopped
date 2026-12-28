// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U38**: deduction through a class-template parameter (`vec_t<float, n>&`): the argument's instance gives `T` and `n`.
//! Oracle runs against Rust references; what does not match declines.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const S: &str = "template <typename T, int n> struct vec_t {};\n\
template <int n> struct vec_t<float, n> { float data[n]; };\n\
template <int n> struct vec_t<int, n> { int data[n]; };\n";

fn source(decls: &str, body: &str) -> String {
    format!("{S}{decls}\nvoid k(float* out, const float* in) {{ {body} }}")
}

fn run(decls: &str, body: &str) -> Vec<f64> {
    let k = lift_kernel_launched(
        &C,
        &source(decls, body),
        "k",
        LaunchShape::new([1, 1, 1], [1, 1, 1]),
    )
    .unwrap_or_else(|e| panic!("{e:?}"));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.5, 2.5, 3.5, 4.5])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

fn declines(decls: &str, body: &str, words: &str) {
    let e = lift_kernel_launched(
        &C,
        &source(decls, body),
        "k",
        LaunchShape::new([1, 1, 1], [1, 1, 1]),
    )
    .expect_err("declines")
    .to_string();
    assert!(e.contains(words), "{e}");
}

const LAST: &str =
    "template <int n> void last(vec_t<float, n>& v, float* o) { o[0] = v.data[n - 1] + n; }";

#[test]
fn a_value_parameter_is_the_arguments_own() {
    let got = run(
        LAST,
        "vec_t<float, 2> a; a.data[0] = in[0]; a.data[1] = in[1]; last(a, out);\
         vec_t<float, 4> b; b.data[3] = in[3]; last(b, out + 1);",
    );
    assert_eq!(got, [4.5, 8.5, 0.0, 0.0]);
}

#[test]
fn the_element_type_and_the_size_deduce_together() {
    let decls = "template <typename T, int n> void f(const vec_t<T, n>& v, float* o) { T y = v.data[n - 1] / 2; o[0] = y; }";
    let got = run(
        decls,
        "vec_t<float, 2> a; a.data[1] = 5.0f; f(a, out);\
         vec_t<int, 2> b; b.data[1] = 5; f(b, out + 1);",
    );
    assert_eq!(got, [2.5, 2.0, 0.0, 0.0]);
}

#[test]
fn two_sizes_for_one_parameter_decline() {
    declines(
        "template <int n> void f(vec_t<float, n>& a, vec_t<float, n>& b) { a.data[0] = b.data[0]; }",
        "vec_t<float, 2> a; vec_t<float, 4> b; b.data[0] = 1.0f; f(a, b);",
        "conflicting deductions",
    );
}

#[test]
fn a_pattern_the_argument_does_not_match_deduces_nothing() {
    declines(LAST, "vec_t<int, 2> a; a.data[1] = 1; last(a, out);", "`n`");
}

#[test]
fn a_specialisation_the_deduced_size_could_pick_declines() {
    let decls = format!(
        "{LAST}\ntemplate <> void last<2>(vec_t<float, 2>& v, float* o) {{ o[0] = 0.0f; }}"
    );
    declines(
        &decls,
        "vec_t<float, 2> a; a.data[1] = 1.0f; last(a, out);",
        "specialisation",
    );
}

#[test]
fn another_class_template_with_the_same_arguments_deduces_nothing() {
    // the first argument is a `vec_t`, not an `arr_t`, so its 4 is no deduction to conflict with the second's 2
    let decls = "template <typename T, int n> struct arr_t { float data[n]; };\n\
        template <int n> void f(arr_t<float, n>& v, vec_t<float, n>& w) { v.data[0] = w.data[0]; }";
    declines(
        decls,
        "vec_t<float, 4> a; vec_t<float, 2> b; b.data[0] = 1.0f; f(a, b);",
        "`arr_t<float, n>`",
    );
}
