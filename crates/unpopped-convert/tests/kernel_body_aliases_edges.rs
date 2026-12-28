// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of aliases, enumerators, traits and limit constants (round 77): the operators of an enumerator initialiser, where
//! an enum stops being read, explicit specialisations found through aliases, and the types of the C limits.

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

fn lift(defs: &str, body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("{defs} void k(float* out) {{ {body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// `out[0]` after running the kernel.
fn run(defs: &str, body: &str) -> f64 {
    let k = lift(defs, body).unwrap_or_else(|e| panic!("{defs} {body}: {e}"));
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()[0]
}

fn declines(defs: &str, body: &str) {
    assert!(lift(defs, body).is_err(), "{defs} {body} lifted");
}

#[test]
fn the_operators_of_an_enumerator_initialiser() {
    for (init, want) in [("~2", -3.0), ("+3", 3.0), ("3 | 1", 3.0), ("1 << 4", 16.0)] {
        let defs = format!("enum N {{ A = {init} }};");
        assert_eq!(run(&defs, "out[0] = (float)A;"), want, "{init}");
    }
}

#[test]
fn a_mixed_width_enumerator_takes_the_wider_signed_type() {
    let got = run(
        "enum N : long long { A = -2LL + 1u };",
        "out[0] = (float)A;",
    );
    assert_eq!(got, -1.0);
}

#[test]
fn a_shift_past_64_bits_is_not_a_value() {
    declines("enum N { A = 1 << 70 };", "out[0] = (float)A;");
}

#[test]
fn enumerators_after_one_that_does_not_fold_are_unknown() {
    declines(
        "enum N { A = 1, B = sizeof(int), C };",
        "out[0] = (float)C;",
    );
}

#[test]
fn an_enum_struct_keeps_its_enumerators_qualified() {
    assert_eq!(
        run("enum struct S { A = 2 };", "out[0] = (float)S::A;"),
        2.0
    );
    declines("enum struct S { A = 2 };", "out[0] = (float)A;");
}

#[test]
fn a_decltype_of_a_pointer_returning_member_is_not_its_pointee() {
    let defs = "struct S { static float* p() { return nullptr; } };";
    declines(defs, "using T = decltype(S::p()); T x = 1.5f; out[0] = x;");
}

#[test]
fn an_explicit_specialisation_is_found_through_aliases() {
    let defs = "template <typename T> struct Tr { using type = float; }; \
                template <> struct Tr<int> { using type = int; };";
    for body in [
        "typename Tr<int>::type x = 1.5f; out[0] = x;",
        "using E = int; typename Tr<E>::type x = 1.5f; out[0] = x;",
    ] {
        assert_eq!(run(defs, body), 1.0, "{body}");
    }
}

#[test]
fn a_parenthesised_template_argument_does_not_join_the_next_one() {
    let defs = "struct S { static float f() { return 0.0f; } }; \
                template <typename A, typename B> struct P { using type = float; }; \
                template <> struct P<decltype(S::f()), int> { using type = int; };";
    let body = "using E = int; typename P<decltype(S::f()), E>::type x = 1.5f; out[0] = x;";
    assert_eq!(run(defs, body), 1.0);
}

#[test]
fn infinity_is_not_an_integer_constant() {
    let src = "void k(int* out) { out[0] = (int)INFINITY; }";
    let lifted = lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert!(lifted.is_err(), "{lifted:?}");
}

#[test]
fn flt_min_is_positive_and_uint8_max_is_an_int() {
    assert_eq!(run("", "out[0] = FLT_MIN > 0.0f ? 1.0f : 0.0f;"), 1.0);
    assert_eq!(run("", "out[0] = (float)(UINT8_MAX - 256);"), -1.0);
}

#[test]
fn an_unnamed_enum_at_file_scope_puts_its_enumerators_in_scope() {
    assert_eq!(run("enum { A = 2, B };", "out[0] = (float)(A * B);"), 6.0);
    assert_eq!(run("enum : unsigned { U = 7 };", "out[0] = (float)U;"), 7.0);
}

#[test]
fn an_unnamed_enum_of_a_struct_is_not_read_outside_it() {
    declines("struct S { enum { N = 4 }; };", "out[0] = (float)N;");
}
