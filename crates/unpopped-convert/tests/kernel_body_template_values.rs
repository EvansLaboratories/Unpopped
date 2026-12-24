// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A template value has its parameter's type, and picks the specialisation that names that value** (ROADMAP U77).
//! Each case states what C gives.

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

/// Runs `void k(float* out) { out[0] = <value>; }` after `<head>`, and returns `out[0]`.
fn run(head: &str, value: &str) -> Result<f64, String> {
    let src = format!("{head}\nvoid k(float* out) {{ out[0] = {value}; }}");
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .map_err(|e| format!("lift: {e:?}"))?;
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-1.0]))];
    run_launch(&k, &mut args).map_err(|e| format!("run: {e:?}"))?;
    let KernelArg::Buffer(o) = &args[0] else {
        return Err("no buffer".into());
    };
    Ok(o.to_f64_vec()[0])
}

/// `(head, value, what C gives)`.
fn check(cases: &[(&str, &str, f64)]) {
    let wrong: Vec<String> = cases
        .iter()
        .filter_map(|(head, value, want)| match run(head, value) {
            Ok(got) if got == *want => None,
            got => Some(format!("{head} | {value}: want {want}, got {got:?}")),
        })
        .collect();
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

#[test]
fn an_unsigned_or_wide_template_value_keeps_its_type() {
    const ALL_ONES: f64 = 4_294_967_296.0;
    check(&[
        (
            "template <unsigned N> float f() { return (float)(N - 1); }",
            "f<0>()",
            ALL_ONES,
        ),
        (
            "template <unsigned int N> float f() { return (float)(N > -1); }",
            "f<0>()",
            0.0,
        ),
        (
            "template <uint32_t N> float f() { return (float)(-N); }",
            "f<1>()",
            ALL_ONES,
        ),
        (
            "template <long long N> float f() { return (float)(N * N); }",
            "f<100000>()",
            1e10,
        ),
        (
            "template <int64_t N> float f() { return (float)(N * N); }",
            "f<100000>()",
            1e10,
        ),
        (
            "template <size_t N = 0> float f() { return (float)(N - 1); }",
            "f<>()",
            u64::MAX as f32 as f64,
        ),
        (
            "template <unsigned N> struct S { static constexpr float v() { return (float)(N - 1); } };",
            "S<0>::v()",
            ALL_ONES,
        ),
    ]);
}

#[test]
fn controls_an_extent_a_loop_bound_and_a_narrow_type() {
    check(&[
        // the value still works as an array extent and a loop bound
        (
            "template <size_t N> float f() { float a[N] = {0}; a[N - 1] = 7.0f; float s = 0; \
             for (int i = 0; i < N; i++) s += a[i]; return s; }",
            "f<4>()",
            7.0,
        ),
        // a narrow type promotes to `int`
        (
            "template <unsigned short N> float f() { return (float)(N - 1); }",
            "f<0>()",
            -1.0,
        ),
    ]);
}

const G: &str =
    "template <int N> float g() { return 1.0f; } template <> float g<0>() { return 2.0f; }";
const S: &str = "template <int N> struct S { static constexpr float v() { return 1.0f; } }; \
                 template <> struct S<0> { static constexpr float v() { return 2.0f; } };";
const B: &str =
    "template <bool B> float g() { return 1.0f; } template <> float g<true>() { return 2.0f; }";

#[test]
fn a_specialisation_is_picked_by_value() {
    let through_g = format!("{G} template <int N> float f() {{ return g<N>(); }}");
    let through_s = format!("{S} template <int N> float f() {{ return S<N>::v(); }}");
    let through_b = format!("{B} template <bool B> float f() {{ return g<B>(); }}");
    let unsigned = "template <size_t N> struct S { static constexpr float v() { return 1.0f; } }; \
                    template <> struct S<0> { static constexpr float v() { return 2.0f; } }; \
                    template <size_t N> float f() { return S<N>::v(); }";
    check(&[
        (&through_g, "f<0>()", 2.0),
        (G, "g<(0)>()", 2.0),
        (G, "g<5>()", 1.0),
        (&through_s, "f<0>()", 2.0),
        (S, "S<3>::v()", 1.0),
        (B, "g<1>()", 2.0),
        (&through_b, "f<true>()", 2.0),
        (unsigned, "f<0>()", 2.0),
    ]);
}

#[test]
fn an_int_constant_expression_is_picked_by_its_value() {
    // `1 - 1` is `0` as C++ reads it, so the specialisation for `0` is the one called (ROADMAP U77)
    let through_g = format!("{G} template <int N> float f() {{ return g<N - 1>(); }}");
    check(&[
        (&through_g, "f<1>()", 2.0),
        (&through_g, "f<2>()", 1.0),
        (G, "g<1 - 1>()", 2.0),
        (G, "g<(2 * 3) - 6>()", 2.0),
        (S, "S<1 - 1>::v()", 2.0),
    ]);
}

#[test]
fn a_literal_of_any_base_and_a_comparison_are_picked_by_value() {
    let eight =
        "template <int N> float g() { return 1.0f; } template <> float g<8>() { return 2.0f; }";
    let hex =
        "template <int N> float g() { return 1.0f; } template <> float g<0x10>() { return 2.0f; }";
    check(&[
        // a leading `0` is octal
        (eight, "g<010>()", 2.0),
        (eight, "g<10>()", 1.0),
        (eight, "g<0x8>()", 2.0),
        (eight, "g<0b1000>()", 2.0),
        // the specialisation's own argument is read by value too
        (hex, "g<16>()", 2.0),
        (G, "g<0x0>()", 2.0),
        (B, "g<1 == 1>()", 2.0),
        (B, "g<(2 > 3)>()", 1.0),
        (B, "g<(!0 && 3 >= 3)>()", 2.0),
        (G, "g<1 != 1 || 2 < 1>()", 2.0),
    ]);
}

#[test]
fn a_value_the_text_does_not_give_declines_beside_a_specialisation() {
    let constant = format!("{G} constexpr int K = 0;");
    let class_constant = format!("{S} constexpr int K = 0;");
    for (head, value) in [
        (constant.as_str(), "g<K>()"),
        (G, "g<0u>()"),
        (G, "g<0xFFFFFFFF>()"),
        (G, "g<1 << 1>()"),
        (G, "g<1 / 0>()"),
        (class_constant.as_str(), "S<K>::v()"),
    ] {
        let got = run(head, value);
        assert!(
            matches!(&got, Err(e) if e.starts_with("lift: NotYetLifted")),
            "{head} | {value}: {got:?}"
        );
    }
}

#[test]
fn a_type_specialisation_is_picked_by_the_type_not_its_spelling() {
    let unsigned = "template <typename T> float g() { return 1.0f; } template <> float g<unsigned>() { return 2.0f; }";
    let float = "template <typename T> float g() { return 1.0f; } template <> float g<float>() { return 2.0f; }";
    let int = "template <typename T> struct S { static constexpr float v() { return 1.0f; } }; \
               template <> struct S<int> { static constexpr float v() { return 2.0f; } };";
    let using = format!("{float} using F = float;");
    let typedef = format!("{float} typedef float F;");
    let through =
        format!("{float} template <typename T> float f() {{ return g<T>(); }} using F = float;");
    let chain = format!("{unsigned} using u = uint32_t; using v = u;");
    check(&[
        (unsigned, "g<uint32_t>()", 2.0),
        (unsigned, "g<unsigned int>()", 2.0),
        (int, "S<int32_t>::v()", 2.0),
        (int, "S<signed int>::v()", 2.0),
        (&chain, "g<v>()", 2.0),
        (&using, "g<F>()", 2.0),
        (&typedef, "g<F>()", 2.0),
        (&through, "f<F>()", 2.0),
        // controls: another type, and a `const` type is a different one
        (unsigned, "g<int>()", 1.0),
        (int, "S<const int>::v()", 1.0),
    ]);
    let member = format!("{float} template <typename T> struct H {{ using type = float; }};");
    let got = run(&member, "g<typename H<int>::type>()");
    assert!(
        matches!(&got, Err(e) if e.starts_with("lift: NotYetLifted")),
        "{got:?}"
    );
}

#[test]
fn a_parameter_type_is_read_as_the_type_it_names() {
    const ALL_ONES: f64 = 4_294_967_296.0;
    const F: &str = "float f() { return (float)(N - 1); }";
    let using = format!("using U = unsigned; template <U N> {F}");
    let typedef = format!("typedef unsigned U; template <U N> {F}");
    let chain = format!("using U = unsigned; using V = U; template <V N> {F}");
    let cuda = format!("template <uint N> {F}");
    let dependent = format!("template <class T, T N> {F}");
    check(&[
        (&using, "f<0>()", ALL_ONES),
        (&typedef, "f<0>()", ALL_ONES),
        (&chain, "f<0>()", ALL_ONES),
        (&cuda, "f<0>()", ALL_ONES),
        (&dependent, "f<unsigned, 0>()", ALL_ONES),
        (&dependent, "f<int, 0>()", -1.0),
        (
            "using U = unsigned; template <class T, T N> float f() { return (float)(N - 1); }",
            "f<U, 0>()",
            ALL_ONES,
        ),
        (
            "using B = bool; template <B X> float f() { return (float)X; }",
            "f<256>()",
            1.0,
        ),
    ]);
}
