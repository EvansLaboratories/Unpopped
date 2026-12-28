// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of class template instantiation (round 64): the integer type spellings that name one specialisation, a repeated
//! pattern parameter, the ranking of specialisations, an aliased argument, a redeclaration after the
//! definition and static members defined out of the class.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src.replace("__device__", "          "), None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

/// `out[0..n]` after `body` runs in `k(float* out)` under `prelude`.
fn run(prelude: &str, body: &str, n: usize) -> Vec<f64> {
    let src = format!("{prelude}void k(float* out) {{ {body} }}");
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .unwrap_or_else(|e| panic!("{body}: {e}"));
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(
        &[n as i64],
        &vec![0.0; n],
    ))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()
}

#[test]
fn an_integer_type_is_matched_by_any_of_its_spellings() {
    let mut prelude =
        "template <typename T> struct V { int x; __device__ int n() { return 1; } };\n".to_string();
    for (i, t) in [
        "short",
        "unsigned short",
        "signed char",
        "long long",
        "unsigned long long",
    ]
    .iter()
    .enumerate()
    {
        prelude += &format!(
            "template <> struct V<{t}> {{ int x; __device__ int n() {{ return {}; }} }};\n",
            i + 2
        );
    }
    for (spelled, want) in [
        ("std::int16_t", 2.0),
        ("int16_t", 2.0),
        ("uint16_t", 3.0),
        ("int8_t", 4.0),
        ("int64_t", 5.0),
        ("uint64_t", 6.0),
    ] {
        let body = format!("V<{spelled}> v; out[0] = (float)v.n();");
        assert_eq!(run(&prelude, &body, 1), [want], "{spelled}");
    }
}

#[test]
fn a_repeated_pattern_parameter_needs_the_same_argument_twice() {
    let prelude = "template <typename A, typename B> struct V { int x; __device__ int n() { return 1; } };\n\
        template <typename T> struct V<T, T> { int x; __device__ int n() { return 2; } };\n";
    let body = "V<float, float> a; V<float, int> b; out[0] = (float)a.n(); out[1] = (float)b.n();";
    assert_eq!(run(prelude, body, 2), [2.0, 1.0]);
}

#[test]
fn the_specialisation_with_more_fixed_arguments_wins() {
    let prelude = "template <int A, int B> struct V { int x; __device__ int n() { return 1; } };\n\
        template <> struct V<4, 8> { int x; __device__ int n() { return 3; } };\n\
        template <int B> struct V<4, B> { int x; __device__ int n() { return 2; } };\n";
    let body = "V<4, 8> a; V<4, 2> b; out[0] = (float)a.n(); out[1] = (float)b.n();";
    assert_eq!(run(prelude, body, 2), [3.0, 2.0]);
}

#[test]
fn an_aliased_argument_picks_the_specialisation_of_its_type() {
    let prelude = "using F = float;\n\
        template <typename T> struct V { int x; __device__ int n() { return 1; } };\n\
        template <> struct V<float> { int x; __device__ int n() { return 2; } };\n";
    assert_eq!(run(prelude, "V<F> v; out[0] = (float)v.n();", 1), [2.0]);
}

#[test]
fn a_redeclaration_after_the_definition_does_not_replace_it() {
    let prelude = "template <typename T> struct V { int x; __device__ int n() { return 5; } };\n\
        template <typename T> struct V;\n";
    assert_eq!(run(prelude, "V<float> v; out[0] = (float)v.n();", 1), [5.0]);
}

#[test]
fn a_member_defined_out_of_a_specialisation_keeps_its_static() {
    let prelude = "template <typename T> struct A;\n\
        template <> struct A<float> { static float identity(); };\n\
        template <> float A<float>::identity() { return 2.0f; }\n";
    assert_eq!(run(prelude, "out[0] = A<float>::identity();", 1), [2.0]);
}

#[test]
fn a_static_member_does_not_make_the_ones_after_it_static() {
    let prelude = "template <typename T> struct A;\n\
        template <> struct A<float> { float v; static float my_get() {} static void none() {} float get(); };\n\
        template <> float A<float>::get() { return v + 1.0f; }\n";
    let body = "A<float> a; a.v = 3.0f; out[0] = a.get();";
    assert_eq!(run(prelude, body, 1), [4.0]);
}
