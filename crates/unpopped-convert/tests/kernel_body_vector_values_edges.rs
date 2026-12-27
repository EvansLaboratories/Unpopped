// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of vector values built from other vector values** (ROADMAP U19): a parenthesised vector, a helper that returns a vector
//! and calls itself, a chain of helpers deeper than the inline limit, and a helper with a `volatile` parameter. Seeded mutants of
//! `vector_values.rs` survived the vector-value suite. Each decline has a control that lifts.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src.replace("__shared__", "static    "), None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const CHAIN: &str = "cuFloatComplex f0(cuFloatComplex a) { return f1(a); } cuFloatComplex f1(cuFloatComplex a) { return f2(a); } cuFloatComplex f2(cuFloatComplex a) { return f3(a); } cuFloatComplex f3(cuFloatComplex a) { return f4(a); } cuFloatComplex f4(cuFloatComplex a) { return f5(a); } cuFloatComplex f5(cuFloatComplex a) { return f6(a); } cuFloatComplex f6(cuFloatComplex a) { return f7(a); } cuFloatComplex f7(cuFloatComplex a) { return f8(a); } cuFloatComplex f8(cuFloatComplex a) { return f9(a); } cuFloatComplex f9(cuFloatComplex a) { return f10(a); } cuFloatComplex f10(cuFloatComplex a) { return f11(a); } cuFloatComplex f11(cuFloatComplex a) { return f12(a); } cuFloatComplex f12(cuFloatComplex a) { return f13(a); } cuFloatComplex f13(cuFloatComplex a) { return f14(a); } cuFloatComplex f14(cuFloatComplex a) { return f15(a); } cuFloatComplex f15(cuFloatComplex a) { return f16(a); } cuFloatComplex f16(cuFloatComplex a) { return f17(a); } cuFloatComplex f17(cuFloatComplex a) { return f18(a); } cuFloatComplex f18(cuFloatComplex a) { return f19(a); } cuFloatComplex f19(cuFloatComplex a) { return f20(a); } cuFloatComplex f20(cuFloatComplex a) { return a; } ";

fn lift(helpers: &str, body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("{helpers} void k(float* out, const float* in) {{ {body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn exec(k: &KernelFn) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.0; 2])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[2.0, 3.0, 5.0, 7.0])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("out")
    };
    o.to_f64_vec()
}

const AB: &str = "cuFloatComplex a = make_cuFloatComplex(in[0], in[1]); cuFloatComplex b = make_cuFloatComplex(in[2], in[3]); ";
const OUT: &str = "out[0] = v.x; out[1] = v.y;";

fn declines(helpers: &str, body: &str, needle: &str) {
    let e = lift(helpers, body).map(|_| ()).expect_err(body).to_string();
    assert!(e.contains(needle), "{body}: {e}");
}

#[test]
fn a_parenthesised_vector_is_the_value() {
    for init in ["(b)", "((b))", "(a)"] {
        let k = lift("", &format!("{AB} cuFloatComplex v = {init}; {OUT}")).expect("lifts");
        let want = if init.contains('b') {
            [5.0, 7.0]
        } else {
            [2.0, 3.0]
        };
        assert_eq!(exec(&k), want, "{init}");
    }
}

#[test]
fn a_helper_that_calls_itself_declines_and_a_plain_helper_lifts() {
    let ok = "cuFloatComplex same(cuFloatComplex a) { return a; } ";
    let k =
        lift(ok, &format!("{AB} cuFloatComplex v = same(b); {OUT}")).expect("the control lifts");
    assert_eq!(exec(&k), [5.0, 7.0]);
    declines(
        "cuFloatComplex rec(cuFloatComplex a) { return rec(a); } ",
        &format!("{AB} cuFloatComplex v = rec(b); {OUT}"),
        "recursive call to `rec`",
    );
}

#[test]
fn a_chain_of_helpers_deeper_than_the_inline_limit_declines() {
    let chain = CHAIN;
    declines(
        chain,
        &format!("{AB} cuFloatComplex v = f0(b); {OUT}"),
        "recursive call",
    );
}

#[test]
fn a_helper_with_a_volatile_parameter_declines_by_name() {
    declines(
        "cuFloatComplex vh(volatile float* p) { return make_cuFloatComplex(p[0], p[1]); } ",
        &format!("{AB} cuFloatComplex v = vh(&out[0]); {OUT}"),
        "volatile",
    );
    lift(
        "cuFloatComplex vh(float* p) { return make_cuFloatComplex(p[0], p[1]); } ",
        &format!("{AB} cuFloatComplex v = vh(&out[0]); {OUT}"),
    )
    .expect("the control without volatile lifts");
}
