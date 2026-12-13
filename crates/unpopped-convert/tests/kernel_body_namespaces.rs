// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Namespaces** (`unpopped_convert`): a constant is looked up from the namespace that uses it, and a kernel that reaches any
//! other name two namespaces declare declines. Expected values are MSVC's (`/std:c++17`) for the same code (ROADMAP U77).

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

/// The `int` that `body` leaves in `out[0]`, or why it did not lift. `in` holds `{0.5, 1.0}`.
fn run(src: &str) -> Result<i32, KernelLiftError> {
    let launch = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let kernel = lift_kernel_in(&C, src, "k", &launch)?;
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

/// A kernel in `namespace` (none for `""`) after `decls`.
fn source(decls: &str, namespace: &str, body: &str) -> String {
    let kernel = format!("void k(int* out, const float* in) {{ {body} }}");
    if namespace.is_empty() {
        format!("{decls}\n{kernel}")
    } else {
        format!("{decls}\nnamespace {namespace} {{ {kernel} }}")
    }
}

#[test]
fn a_constant_is_looked_up_from_the_namespace_that_uses_it() {
    let two = "namespace a { constexpr int N = 1; } namespace b { constexpr int N = 2; }";
    let outer = "constexpr int N = 10; namespace ns { constexpr int N = 100; }";
    let first = "namespace ns { constexpr int N = 100; } constexpr int N = 10;";
    for (decls, namespace, body, want) in [
        (two, "b", "out[0] = N;", 2),
        (two, "a", "out[0] = N;", 1),
        (two, "", "out[0] = a::N * 10 + b::N;", 12),
        (outer, "ns", "out[0] = N;", 100),
        (first, "", "out[0] = N;", 10),
        (outer, "ns", "out[0] = ::N;", 10),
    ] {
        let got = run(&source(decls, namespace, body));
        assert_eq!(got.expect("lifts"), want, "{decls} / {namespace} / {body}");
    }
}

#[test]
fn a_duplicate_the_kernel_does_not_reach_does_not_stop_it() {
    for (src, want) in [
        (
            r#"namespace a { int f() { return 1; } } namespace b { int f() { return 2; } }
void k(int* out, const float* in) { out[0] = 5; }"#,
            5,
        ),
        (
            r#"namespace ns { constexpr int N = 3; } using namespace ns;
void k(int* out, const float* in) { out[0] = N + ns::N * 10; }"#,
            33,
        ),
        (
            r#"inline namespace v1 { constexpr int N = 4; }
void k(int* out, const float* in) { out[0] = N + ::N * 10; }"#,
            44,
        ),
        (
            r#"namespace { constexpr int N = 6; }
void k(int* out, const float* in) { out[0] = N; }"#,
            6,
        ),
        (
            r#"namespace a { using T = int; int g() { T x = 2; return x; } } namespace b { using T = int; }
void k(int* out, const float* in) { out[0] = a::g(); }"#,
            2,
        ),
        (
            r#"namespace a { constexpr int N = 1; constexpr int M = N + 1; } namespace b { constexpr int N = 5; constexpr int M = N + 1; }
namespace b { void k(int* out, const float* in) { out[0] = M * 100 + a::M * 10 + ::a::N; } }"#,
            621,
        ),
        (
            r#"namespace o { namespace i { constexpr int N = 8; } constexpr int M = i::N + 1; }
namespace o { void k(int* out, const float* in) { out[0] = M * 10 + i::N; } }"#,
            98,
        ),
    ] {
        assert_eq!(run(src).expect("lifts"), want, "{src}");
    }
}

#[test]
fn a_reached_name_that_two_namespaces_declare_declines() {
    let same = |a: &str, b: &str| format!("namespace a {{ {a} }} namespace b {{ {b} }}");
    let cases = [
        (
            same("int f() { return 1; }", "int f() { return 2; }"),
            "out[0] = f();",
        ),
        (
            same("int f() { return 1; }", "int f() { return 2; }"),
            "out[0] = a::f();",
        ),
        (
            same(
                "struct S { int x = 1; int get() const { return 1; } };",
                "struct S { int x = 2; int get() const { return 2; } };",
            ),
            "S s; out[0] = s.get();",
        ),
        (
            same("enum E { V = 1 };", "enum E { V = 2 };"),
            "out[0] = V;",
        ),
        (
            same("using T = int;", "using T = unsigned char;"),
            "T x = 300; out[0] = x;",
        ),
        (
            same(
                "template <int N> int g() { return N; }",
                "template <int N> int g() { return N * 2; }",
            ),
            "out[0] = g<3>();",
        ),
        (
            same(
                "constexpr int N = 1; template <int K> int g() { return K * N; }",
                "constexpr int N = 2;",
            ),
            "out[0] = g<3>();",
        ),
    ];
    for (decls, body) in cases {
        let got = run(&source(&decls, "b", body));
        assert!(
            matches!(&got, Err(KernelLiftError::NotYetLifted { construct, .. }) if construct.contains("more than one namespace")),
            "{decls} / {body}: {got:?}"
        );
    }
}
