// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the `switch` rewrite (round 65): comments around cases, a label with an operator, nested switches, a `break` of a
//! loop inside a case, braced blocks that fall through, and the shapes left alone. Values are by hand from C's rules.

use unpopped::exec::LaunchShape;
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

fn source(body: &str) -> String {
    format!("void k(float* out, int n) {{ float x = 0.0f; {body} out[0] = x; }}")
}

fn value(body: &str, n: i32) -> f64 {
    let k = lift_kernel_launched(
        &C,
        &source(body),
        "k",
        LaunchShape::new([1, 1, 1], [1, 1, 1]),
    )
    .unwrap_or_else(|e| panic!("{body}: {e}"));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Int(i128::from(n)),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()[0]
}

fn declines(body: &str) {
    let r = lift_kernel_launched(
        &C,
        &source(body),
        "k",
        LaunchShape::new([1, 1, 1], [1, 1, 1]),
    );
    assert!(
        matches!(r, Err(KernelLiftError::NotYetLifted { .. })),
        "{body}: {r:?}"
    );
}

#[test]
fn comments_around_cases_do_not_change_what_runs() {
    let body = "switch (n) { // before\n case 0: /* first */ x += 1.0f; break; // after the break\n \
                case 1: { // in the block\n x += 2.0f; break; } /* between */ default: x += 4.0f; }";
    for (n, want) in [(0, 1.0), (1, 2.0), (2, 4.0)] {
        assert_eq!(value(body, n), want, "n={n}");
    }
}

#[test]
fn a_label_with_an_operator_matches_its_value_only() {
    let body = "switch (n) { case 1 | 4: x = 2.0f; break; default: x = 3.0f; }";
    for (n, want) in [(5, 2.0), (1, 3.0), (0, 3.0)] {
        assert_eq!(value(body, n), want, "n={n}");
    }
}

#[test]
fn a_switch_inside_a_switch_inside_a_switch() {
    let body = "switch (n / 4) { case 0: switch (n / 2) { case 0: switch (n) { case 0: x = 1.0f; break; default: x = 2.0f; } break; \
                default: x = 3.0f; } break; default: x = 4.0f; }";
    for (n, want) in [(0, 1.0), (1, 2.0), (2, 3.0), (4, 4.0)] {
        assert_eq!(value(body, n), want, "n={n}");
    }
}

#[test]
fn a_break_in_a_do_loop_leaves_the_loop_only() {
    let body = "switch (n) { case 0: do { x += 1.0f; if (n == 0) { break; } } while (x < 1.0f); x += 2.0f; break; default: x = 9.0f; }";
    assert_eq!(value(body, 0), 3.0);
}

#[test]
fn a_braced_case_keeps_its_names_when_it_falls_through() {
    // the second block reads the outer `t`, not the first block's
    let body = "float t = 1.0f; switch (n) { case 0: { float t = 5.0f; x += t; } case 1: { x += t; break; } default: x = 9.0f; }";
    assert_eq!(value(body, 0), 6.0);
    assert_eq!(value(body, 1), 1.0);
}

#[test]
fn a_default_sharing_a_case_or_a_label_with_no_statements_declines() {
    declines("switch (n) { case 0: x = 1.0f; break; case 1: default: x = 2.0f; }");
    declines("switch (n) { case 0: x = 1.0f; break; case 1: }");
    declines("switch (n) { case 0: x = 1.0f; break; default: }");
    declines("switch (n) { case 0: int y; y = 1; x = (float)y; break; case 1: x = 2.0f; break; }");
}
