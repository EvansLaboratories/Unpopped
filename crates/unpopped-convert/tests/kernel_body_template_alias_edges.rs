// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the template expander's aliases and instances (round 68): which alias a name takes, a member alias picked by its
//! name, a default template argument after an explicit one, and a helper that deduces its last type. Values are by hand.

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

/// `out[0]` after `body` runs in `k(float* out)` under `prelude`.
fn value(prelude: &str, body: &str) -> f64 {
    let src = format!("{prelude}\nvoid k(float* out) {{ {body} }}");
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .unwrap_or_else(|e| panic!("{body}: {e}"));
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()[0]
}

const BOX: &str = "template <typename T> struct V { int x; int n() { return 1; } };\n\
    template <> struct V<float> { int x; int n() { return 2; } };\n\
    template <> struct V<int> { int x; int n() { return 3; } };";

#[test]
fn an_alias_declared_after_the_use_does_not_name_it() {
    let prelude = format!("using A = float;\n{BOX}");
    let body = "V<A> v; using A = int; V<A> w; out[0] = (float)(v.n() * 10 + w.n());";
    assert_eq!(value(&prelude, body), 23.0);
}

#[test]
fn a_local_alias_reads_the_member_of_its_name_from_the_trait() {
    let prelude = "template <typename T> struct Tr;\n\
        template <> struct Tr<float> { using Other = int; typedef float Compute; typedef int Last; };\n\
        template <typename C> float half(int x) { C y = x; return (float)(y / 2); }";
    let body = "using DT = Tr<float>; using A = int; using C = typename DT::Compute; using B = int; \
        out[0] = half<C>(3);";
    assert_eq!(value(prelude, body), 1.5);
}

#[test]
fn a_default_type_after_an_explicit_one_is_not_deduced() {
    let prelude = "template <typename T, typename U = float> float half(T x) { U y = x; return (float)(y / 2); }";
    assert_eq!(value(prelude, "out[0] = half<int>(3);"), 1.5);
}

#[test]
fn a_deduced_type_beside_another_templates_arguments() {
    let prelude = "template <typename T> float twice(float x) { return x * 2.0f; }\n\
        template <typename T, typename U> float f(U x) { return twice<int>((float)x) + (float)sizeof(T); }";
    assert_eq!(value(prelude, "int a = 5; out[0] = f<float>(a);"), 14.0);
}
