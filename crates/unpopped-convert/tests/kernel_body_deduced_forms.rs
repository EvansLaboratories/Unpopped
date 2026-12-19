// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Deduced and computed template forms** (ROADMAP U77): a deduced `auto` return, a computed integer argument, a `bool`
//! argument and a deduced `bool` parameter lift and agree with C on the oracle; `decltype` declines by name.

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

fn lift(helpers: &str, expr: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(
        &C,
        &format!("{helpers} void k(float* out, const float* in) {{ out[0] = {expr}; }}"),
        "k",
        LaunchShape::new([1, 1, 1], [1, 1, 1]),
    )
}

fn run(k: &KernelFn, x: f32) -> f64 {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[x])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("not a buffer")
    };
    o.to_f64_vec()[0]
}

#[test]
fn a_deduced_auto_return_and_a_computed_argument_follow_c() {
    let k = lift(
        "template <typename T> auto twice(T x) { return x * 2; }",
        "twice(in[0])",
    )
    .expect("lifts");
    assert_eq!(run(&k, 3.5), 7.0);
    let k = lift(
        "template <int N> float f(float x) { return x * N; }",
        "f<2 + 1>(in[0])",
    )
    .expect("lifts");
    assert_eq!(run(&k, 2.0), 6.0);
}

#[test]
fn a_bool_argument_and_a_deduced_bool_parameter_follow_c() {
    let h = "template <bool B> float f(float x) { return B ? x : -x; }";
    for (call, want) in [
        ("f<true>(in[0])", 2.0),
        ("f<false>(in[0])", -2.0),
        ("f<(1 < 2)>(in[0])", 2.0),
    ] {
        let k = lift(h, call).unwrap_or_else(|e| panic!("{call}: {e:?}"));
        assert_eq!(run(&k, 2.0), want, "{call}");
    }
    let k = lift(
        "template <typename T> float f(T x, bool b) { return b ? x : -x; }",
        "f(in[0], in[0] > 0.0f)",
    )
    .expect("lifts");
    assert_eq!((run(&k, 2.0), run(&k, -2.0)), (2.0, 2.0));
}

#[test]
fn decltype_declines_by_name() {
    let e = lift(
        "template <typename T> decltype(auto) id(T x) { return x; }",
        "id(in[0])",
    )
    .expect_err("decltype is not lifted");
    assert!(format!("{e:?}").contains("decltype"), "{e:?}");
}
