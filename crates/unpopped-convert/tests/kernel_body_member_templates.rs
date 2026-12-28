// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U38**: member function templates (`v.f<T>(x)`, `v.f(p)`), inlined like member functions with their template
//! parameters bound for the call. What cannot be bound, and a member name with an explicit specialisation, declines.

use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel(&C, src, "k")
}

/// Runs `body` (with `out` and `in` in scope) over `input` and returns `out`.
fn run(decls: &str, body: &str, input: &[f32]) -> Vec<f64> {
    let src = format!("{decls}\nvoid k(float* out, const float* in) {{ {body} }}");
    let k = lift(&src).unwrap_or_else(|e| panic!("{e:?}"));
    let n = input.len() as i64;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[n], &vec![0.0; input.len()])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[n], input)),
    ];
    run_kernel(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        panic!()
    };
    b.to_f64_vec()
}

fn declines(decls: &str, body: &str, words: &str) {
    let src = format!("{decls}\nvoid k(float* out, const float* in) {{ {body} }}");
    let e = lift(&src).expect_err("declines").to_string();
    assert!(e.contains(words), "{e}");
}

const S: &str = "struct S { float k;\n\
  template <typename T> T twice(T x) const { return x + x + k; }\n\
  template <int N> float add(float x) const { return x + N; }\n\
  template <typename T> float first(const T* p) const { T v = p[0]; return v + k; }\n\
};";

#[test]
fn a_member_template_with_written_arguments_binds_them() {
    let got = run(
        S,
        "S s; s.k = 0.5f; out[0] = s.twice<float>(in[0]); out[1] = s.add<3>(in[1]); out[2] = s.template add<7>(in[2]);",
        &[1.25, 2.0, 4.0],
    );
    assert_eq!(got, [3.0, 5.0, 11.0]);
}

#[test]
fn a_written_integer_type_truncates_as_it_says() {
    let got = run(S, "S s; s.k = 0.0f; out[0] = s.twice<int>(in[0]);", &[2.75]);
    assert_eq!(got, [4.0]);
}

#[test]
fn a_member_template_deduces_from_its_arguments() {
    let got = run(
        S,
        "S s; s.k = 1.0f; out[0] = s.first(in + 1); out[1] = s.twice(in[0]);",
        &[2.0, 5.0],
    );
    assert_eq!(got, [6.0, 5.0]);
}

#[test]
fn a_parameter_left_unbound_declines_even_beside_an_alias_of_its_name() {
    declines(
        "struct S { template <typename T> float f(float x) const { T y = x; return y; } };",
        "using T = int; S s; out[0] = s.f(in[0]);",
        "whose template parameters",
    );
}

#[test]
fn a_member_with_an_explicit_specialisation_declines() {
    let body = "S s; out[0] = s.f<int>(in[0]);";
    declines(
        "struct S { template <typename T> float f(float x) const { return x; }\n\
         template <> float f<int>(float x) const { return x + 1.0f; } };",
        body,
        "explicit specialisation",
    );
    declines(
        "struct S { template <typename T> float f(float x) const { return x; } };\n\
         template <> float S::f<int>(float x) const { return x + 1.0f; }",
        body,
        "explicit specialisation",
    );
}

#[test]
fn a_comparison_of_a_field_is_not_read_as_a_template_call() {
    let got = run(
        "struct S { float n; template <int N> float f(float x) const { return x; } };",
        "S s; s.n = 1.0f; out[0] = s.n < 3 > (in[0]);",
        &[0.5],
    );
    assert_eq!(got, [1.0]);
}

#[test]
fn overloads_of_a_member_are_picked_by_the_argument() {
    let got = run(
        "struct S { float f(int x) const { return 100.0f; } float f(float x) const { return 200.0f; } };",
        "S s; int i = 1; out[0] = s.f(i); out[1] = s.f(in[0]);",
        &[1.0, 0.0],
    );
    assert_eq!(got, [100.0, 200.0]);
}

#[test]
fn a_const_and_a_plain_member_of_one_signature_are_not_two_overloads() {
    let got = run(
        "struct S { float k; float f(float x) { return x + k; } float f(float x) const { return x + k; } };",
        "S s; s.k = 2.0f; out[0] = s.f(in[0]);",
        &[1.0],
    );
    assert_eq!(got, [3.0]);
}

#[test]
fn a_member_template_does_not_stand_in_for_a_free_one_of_its_name() {
    let free = "template <typename T> float g(float x) { return 1.0f; }";
    let member = "struct S { template <typename T> float g(float x) const { return 2.0f; } };";
    for decls in [format!("{free}\n{member}"), format!("{member}\n{free}")] {
        assert_eq!(run(&decls, "out[0] = g<int>(in[0]);", &[1.0]), [1.0]);
    }
}

#[test]
fn a_member_does_not_stand_in_for_a_free_function_of_its_name() {
    for (free, member) in [
        (
            "float g(float x) { return 1.0f; }",
            "struct S { float g(float x) const { return 2.0f; } };",
        ),
        (
            "template <typename T> float g(T x) { return 1.0f; }",
            "struct S { template <typename T> float g(T x) const { return 2.0f; } };",
        ),
    ] {
        for decls in [format!("{free}\n{member}"), format!("{member}\n{free}")] {
            assert_eq!(run(&decls, "out[0] = g(in[0]);", &[1.0]), [1.0], "{decls}");
        }
    }
}

#[test]
fn a_qualified_or_sibling_call_still_reaches_the_member_template() {
    let decls = "template <typename T> float g(float x) { return 1.0f; }\n\
        struct S { template <typename T> static float g(float x) { return 2.0f; }\n\
          float h(float x) const { return g<int>(x); } };";
    let got = run(
        decls,
        "S s; out[0] = S::g<int>(in[0]); out[1] = s.h(in[0]); out[2] = g<int>(in[0]);",
        &[1.0, 0.0, 0.0],
    );
    assert_eq!(got, [2.0, 2.0, 1.0]);
}

#[test]
fn a_member_hides_a_free_function_inside_a_method() {
    let got = run(
        "float g(float x) { return 1.0f; }\n\
         struct S { float k; float g(float x) const { return x + k; } float h(float x) const { return g(x); } };",
        "S s; s.k = 2.0f; out[0] = s.h(in[0]); out[1] = g(in[0]);",
        &[1.0, 0.0],
    );
    assert_eq!(got, [3.0, 1.0]);
}

#[test]
fn a_static_member_hides_a_free_function_from_its_static_sibling() {
    let got = run(
        "float g(float x) { return 1.0f; }\n\
         struct S { static float g(float x) { return 2.0f; } static float h(float x) { return g(x); } };",
        "out[0] = S::h(in[0]); out[1] = g(in[0]);",
        &[1.0, 0.0],
    );
    assert_eq!(got, [2.0, 1.0]);
}

/// `V` views `out` twice, two elements apart: `a[i]` is `out[i]`, `b[i]` is `out[i + 2]`.
fn view(members: &str, body: &str) -> Result<Vec<f64>, String> {
    let src = format!(
        "struct V {{ float* a; float* b;\n{members} }};\n\
         void k(float* out) {{ V v = {{out, out + 2}}; {body} }}"
    );
    let k = lift(&src).map_err(|e| e.to_string())?;
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4]))];
    run_kernel(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        panic!()
    };
    Ok(b.to_f64_vec())
}

#[test]
fn an_operator_with_two_bodies_for_one_signature_declines_by_name() {
    for (op, write) in [
        ("operator[]", "v[1] = 9.0f;"),
        ("operator()", "v(1) = 9.0f;"),
    ] {
        let e = view(
            &format!(
                "float& {op}(int i) {{ return a[i]; }}\n\
                 const float& {op}(int i) const {{ return b[i]; }}"
            ),
            write,
        )
        .expect_err("declines");
        assert!(e.contains(&format!("V::{op}")), "{e}");
    }
}

#[test]
fn an_operator_is_picked_by_the_argument_type() {
    let members = "float& operator[](int i) { return a[i]; }\n\
                   float& operator[](unsigned int i) { return b[i]; }\n\
                   float& operator()(int i) { return a[i]; }\n\
                   float& operator()(unsigned int i) { return b[i]; }";
    let got = view(
        members,
        "int i = 0; unsigned int u = 0u; v[i] = 1.0f; v[u] = 2.0f; v(i + 1) = 3.0f; v(u + 1u) = 4.0f;",
    );
    assert_eq!(got, Ok(vec![1.0, 3.0, 2.0, 4.0]));
}

#[test]
fn a_const_and_a_plain_operator_of_one_body_are_one() {
    let got = view(
        "float& operator[](int i) { return a[i]; }\n\
         const float& operator[](int i) const { return a[i]; }",
        "v[1] = 9.0f;",
    );
    assert_eq!(got, Ok(vec![0.0, 9.0, 0.0, 0.0]));
}
