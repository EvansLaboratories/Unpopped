// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`using a::b::X;` in a body** (`unpopped_convert`): it changes nothing when the source declares `a::b::X` and `X` once,
//! and declines otherwise. The expected values follow from the declarations above each call (ROADMAP U19, U77).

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
const HELPERS: &str = "\
namespace a { namespace b { constexpr int N = 7; struct P { int x; }; int twice(int v) { return v * 2; } } }\n\
namespace c { constexpr int M = 3; }\n\
constexpr int M = 1;\n\
";

fn run(body: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("{HELPERS}void k(int* out, const float* in) {{ {body} }}"),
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

#[test]
fn a_using_declaration_of_a_single_name_changes_nothing() {
    check(&[
        ("using a::b::N; out[0] = N;", 7),
        ("using ::a::b::N; out[0] = N + 1;", 8),
        (
            "using a::b::P; using a::b::twice; P p = {4}; out[0] = twice(p.x);",
            8,
        ),
    ]);
}

#[test]
fn a_using_declaration_that_picks_between_two_constants_declines() {
    assert!(run("using c::M; out[0] = M;").is_err());
}

#[test]
fn a_using_declaration_of_something_the_source_does_not_declare_declines() {
    for body in [
        "using std::min; out[0] = min(4, 9);",
        "using a::N; out[0] = 1;",
        "using lib::twice; out[0] = twice(2);",
    ] {
        assert!(run(body).is_err(), "{body}");
    }
}

#[test]
fn a_using_directive_of_a_namespace_the_source_declares_changes_nothing() {
    check(&[
        ("using namespace a::b; out[0] = N + twice(1);", 9),
        ("using namespace ::a; out[0] = b::N;", 7),
        ("using namespace c; out[0] = c::M;", 3),
    ]);
}

#[test]
fn a_using_directive_of_a_namespace_the_source_does_not_declare_declines() {
    for body in [
        "using namespace std; out[0] = 1;",
        "using namespace a::z; out[0] = 1;",
    ] {
        assert!(
            matches!(run(body), Err(KernelLiftError::NotYetLifted { .. })),
            "{body}"
        );
    }
}
