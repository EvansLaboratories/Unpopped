// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A namespace alias or `using namespace` names a namespace by its WHOLE qualified path** (#866): `hmath` alone is not
//! `baracuda::hmath`, and `baracuda::hm` is not a namespace though it begins a declared name. Only the exact path the source
//! declares (with or without a leading `::`) is accepted; everything else declines, since a namespace the source does not
//! declare could bring in a name the walker treats as built in. Lift only: these tests assert what is accepted and refused.

use unpopped::exec::LaunchShape;
use unpopped_convert::{Frontend, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const PRE: &str = "namespace baracuda { namespace hmath { \
    inline float hadd(float a, float b) { return a + b; } } }\n";

/// `Ok` when the statement lifts, else the refusal text.
fn lifts(stmt: &str) -> Result<(), String> {
    let src = format!("{PRE}void k(float* out, const float* in) {{ {stmt} out[0] = in[0]; }}");
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    lift_kernel_in(&C, &src, "k", &ctx)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

#[test]
fn the_exact_path_is_accepted_with_or_without_leading_colons() {
    for stmt in [
        "namespace x = baracuda::hmath;",
        "namespace x = ::baracuda::hmath;",
        "namespace x = baracuda;",
        "using namespace baracuda::hmath;",
        "using namespace ::baracuda::hmath;",
        "using namespace baracuda;",
    ] {
        assert_eq!(lifts(stmt), Ok(()), "{stmt}");
    }
}

#[test]
fn a_tail_of_a_declared_path_is_not_a_namespace() {
    for stmt in ["namespace x = hmath;", "using namespace hmath;"] {
        let why = lifts(stmt).expect_err(stmt);
        assert!(names_the_statement(stmt, &why), "{stmt}: {why}");
    }
}

#[test]
fn the_start_of_a_declared_name_is_not_a_namespace() {
    for stmt in [
        "namespace x = baracuda::hm;",
        "namespace x = bara;",
        "using namespace baracuda::hm;",
        "using namespace bara;",
        "namespace x = baracuda::hmath::inner;",
        "using namespace baracuda::hmath::inner;",
    ] {
        let why = lifts(stmt).expect_err(stmt);
        assert!(names_the_statement(stmt, &why), "{stmt}: {why}");
    }
}

/// An alias refusal names `namespace_alias_definition`; a directive's names `using`.
fn names_the_statement(stmt: &str, why: &str) -> bool {
    if stmt.starts_with("using") {
        why.contains("using")
    } else {
        why.contains("namespace_alias_definition")
    }
}
