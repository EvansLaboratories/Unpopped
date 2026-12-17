// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Struct operators and struct values returned by a call** (#861): `a < b`, `a > b`, `a == b`, `a != b` on two instances of
//! one struct run that struct's own `operator`, `!=` being `!(a == b)` only where the struct defines no `operator!=`. Every
//! expected value is what C++ gives for the same source. The refusals are asserted by name: an operator the struct does not
//! define, two different structs, a call that returns another struct, an operator with other than one parameter.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const PRE: &str = "\
struct A { int v; \
  bool operator<(const A& o) const { return v < o.v; } \
  bool operator>(const A& o) const { return v > o.v; } \
  bool operator==(const A& o) const { return v == o.v; } \
  bool operator<=(const A& o) const { return v <= o.v; } }; \
struct B { int v; \
  bool operator==(const B& o) const { return v == o.v; } \
  bool operator!=(const B& o) const { return v != o.v + 100; } }; \
struct Q { int v; bool operator==(const Q& o) const { return v == o.v; } }; \
struct Z { int v; bool operator==(const Z& o, int k) const { return true; } }; \
struct W { A a; A b; }; \
A make(int v) { A r; r.v = v; return r; } \
B mkb(int v) { B r; r.v = v; return r; }\n";

fn run(body: &str) -> Result<i32, KernelLiftError> {
    let src = format!("{PRE}void k(int* out, const float* in) {{ {body} }}");
    let kernel = lift_kernel_in(
        &C,
        &src,
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[1], &[0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.5, 1.0])),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec()[0] as i32)
}

fn check(cases: &[(&str, i32)]) {
    for (body, want) in cases {
        assert_eq!(
            run(body).unwrap_or_else(|e| panic!("{body}: {e:?}")),
            *want,
            "{body}"
        );
    }
}

fn refused(body: &str) -> String {
    match run(body) {
        Err(e) => e.to_string(),
        Ok(v) => panic!("{body} lifted and gave {v}"),
    }
}

#[test]
fn each_comparison_runs_the_structs_own_operator() {
    check(&[
        (
            "A a = {3}; A b = {5}; out[0] = (a < b) * 8 + (a > b) * 4 + (a == b) * 2 + (a != b);",
            9,
        ),
        (
            "A a = {5}; A b = {3}; out[0] = (a < b) * 8 + (a > b) * 4 + (a == b) * 2 + (a != b);",
            5,
        ),
        (
            "A a = {4}; A b = {4}; out[0] = (a < b) * 8 + (a > b) * 4 + (a == b) * 2 + (a != b);",
            2,
        ),
    ]);
}

#[test]
fn a_struct_that_defines_not_equal_uses_it_not_the_negated_equal() {
    // B's `!=` is `v != o.v + 100`: true for two equal values, where `!(a == b)` is false
    check(&[
        (
            "B a = {1}; B b = {1}; out[0] = (a != b) * 10 + (a == b);",
            11,
        ),
        (
            "B a = {1}; B b = {101}; out[0] = (a != b) * 10 + (a == b);",
            10,
        ),
    ]);
}

#[test]
fn members_that_are_structs_compare_too() {
    check(&[
        (
            "W w; w.a.v = 3; w.b.v = 5; out[0] = (w.a < w.b) * 2 + (w.b > w.a);",
            3,
        ),
        (
            "W w; w.a.v = 5; w.b.v = 5; out[0] = (w.a == w.b) * 2 + (w.b < w.a);",
            2,
        ),
    ]);
}

#[test]
fn what_the_struct_does_not_define_or_the_walker_does_not_take_is_refused() {
    // no `operator<` on Q
    assert!(!refused("Q a = {1}; Q b = {2}; out[0] = a < b;").is_empty());
    // `<=` is not one of the four, though A defines it
    assert!(!refused("A a = {1}; A b = {2}; out[0] = a <= b;").is_empty());
    // two different structs
    assert!(!refused("A a = {1}; B b = {1}; out[0] = a == b;").is_empty());
    // an operator that does not take exactly one parameter
    let why = refused("Z a = {1}; Z b = {1}; out[0] = a == b;");
    assert!(why.contains("parameter"), "{why}");
}

#[test]
fn a_function_returning_a_struct_gives_that_struct_by_value() {
    check(&[
        ("auto x = make(7); out[0] = x.v;", 7),
        ("A x = make(7); out[0] = x.v;", 7),
        (
            "auto x = make(7); auto y = make(9); out[0] = (x < y) * 100 + x.v + y.v;",
            116,
        ),
        ("auto x = mkb(7); out[0] = x.v;", 7),
        ("auto x = 5; out[0] = x;", 5),
    ]);
    // a call that returns another struct is not a value of the struct asked for
    let why = refused("A x = mkb(7); out[0] = x.v;");
    assert!(why.contains("does not return a value of struct"), "{why}");
    // two declarators in one `auto` statement are not the one-call form
    let why = refused("auto x = make(1), y = make(2); out[0] = x.v * 10 + y.v;");
    assert!(why.contains("`make`"), "{why}");
}
