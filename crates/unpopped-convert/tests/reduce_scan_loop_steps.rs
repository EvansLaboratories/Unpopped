// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP U77: the reduce and scan recognisers read a loop's direction and step. A loop they
//! cannot read as visiting consecutive elements declines.

use unpopped::LiftError;
use unpopped::artifact::{BindingRole, Packing};
use unpopped::ir::OpDef;
use unpopped::resource_map::{DeclaredBuffer, ResourceMap};
use unpopped_convert::{Frontend, lift_reduction_with, lift_scan_with};
use unpopped_vocab::ElementKind as K;

const F32: &[K] = &[K::F32];

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut parser = tree_sitter::Parser::new();
    parser
        .set_language(&tree_sitter_cpp::LANGUAGE.into())
        .ok()?;
    parser.parse(src, None)
}

const OPENCL: Frontend = Frontend::new("opencl-c", "__kernel", &[], "out", "in", parse);

fn lift(head: &str, scan: bool) -> Result<OpDef, LiftError> {
    let b = |n: &str, i: u32, role| DeclaredBuffer::new(n, 0, i, role, K::F32, Packing::Unpacked);
    let map = ResourceMap::new(
        vec![
            b("out", 0, BindingRole::Write),
            b("in", 1, BindingRole::Read),
        ],
        None,
    );
    let body = if scan {
        format!("float acc = 0.0f; {head} {{ acc += in[i]; out[i] = acc; }}")
    } else {
        format!("float acc = 0.0f; {head} {{ acc += in[i]; }} out[0] = acc;")
    };
    let src = format!(
        "__kernel void f(__global const float* in, __global float* out, long k) {{ {body} }}"
    );
    if scan {
        lift_scan_with(&OPENCL, &src, "f", F32, Some(&map)).map(|l| l.op)
    } else {
        lift_reduction_with(&OPENCL, &src, "f", F32, Some(&map)).map(|l| l.op)
    }
}

#[test]
fn every_unit_step_spelling_keeps_its_direction() {
    let up = lift("for (long i = 0; i < k; ++i)", true).expect("forward");
    for step in ["i++", "i += 1", "i = i + 1", "i = 1 + i"] {
        let head = format!("for (long i = 0; i < k; {step})");
        assert_eq!(lift(&head, true).expect(step), up, "{step}");
    }
    let down = lift("for (long i = k - 1; i >= 0; --i)", true).expect("reverse");
    assert_ne!(up, down);
    for step in ["i--", "i -= 1", "i = i - 1", "i += -1"] {
        let head = format!("for (long i = k - 1; i >= 0; {step})");
        assert_eq!(lift(&head, true).expect(step), down, "{step}");
    }
}

#[test]
fn a_strided_loop_is_neither_a_scan_nor_a_reduction() {
    for step in ["i += 2", "i = i + 2", "i -= 2", "i *= 2", "i += k"] {
        let head = format!("for (long i = 0; i < k; {step})");
        for scan in [true, false] {
            assert!(lift(&head, scan).is_err(), "{step}, scan={scan}");
        }
    }
}

#[test]
fn a_descending_condition_other_than_down_to_zero_is_not_a_scan() {
    let head = "for (long i = k - 1; i - 1 >= 0; --i)";
    assert!(lift(head, true).is_err(), "it never visits in[0]");
}

#[test]
fn a_while_loop_is_declined() {
    let head = "long i = k - 1; while (i-- > 0)";
    for scan in [true, false] {
        assert!(lift(head, scan).is_err(), "scan={scan}");
    }
}

#[test]
fn a_loop_that_does_not_start_at_its_end_declines() {
    for head in [
        "for (long i = 1; i < k; ++i)",
        "for (long i = k; i < k; ++i)",
        "long i = 0; for (; i < k; ++i)",
        "for (long i = k - 2; i >= 0; --i)",
        "for (long i = k; i >= 0; --i)",
        "for (long i = k - 2 - 1; i >= 0; --i)",
    ] {
        for scan in [true, false] {
            assert!(lift(head, scan).is_err(), "{head}, scan={scan}");
        }
    }
}

#[test]
fn a_descending_reduction_must_run_down_to_zero() {
    assert!(lift("for (long i = k - 1; i >= 0; --i)", false).is_ok());
    assert!(lift("for (long i = k - 1; i > 0; --i)", false).is_err());
}

#[test]
fn an_assigned_start_is_read_like_a_declared_one() {
    assert!(lift("long i; for (i = 0; i < k; ++i)", true).is_ok());
    assert!(lift("long i; for (i = 1; i < k; ++i)", true).is_err());
}

#[test]
fn an_ascending_loop_that_stops_short_of_its_bound_declines() {
    for cond in [
        "i < k - 1",
        "i <= k",
        "i < k / 2",
        "i < 2 * k",
        "i != k",
        "i < k + 1",
    ] {
        let head = format!("for (long i = 0; {cond}; ++i)");
        for scan in [true, false] {
            assert!(lift(&head, scan).is_err(), "{cond}, scan={scan}");
        }
    }
}

#[test]
fn an_ascending_loop_to_a_single_operand_bound_lifts() {
    let plain = lift("for (long i = 0; i < k; ++i)", true).expect("i < k");
    for cond in ["k > i", "i < (k)", "i < get_global_size(0)", "i < 128"] {
        let head = format!("for (long i = 0; {cond}; ++i)");
        assert!(lift(&head, true).is_ok(), "{cond}");
    }
    assert_eq!(
        lift("for (long i = 0; k > i; ++i)", true).expect("flipped"),
        plain
    );
}

/// Lift the reduction of the kernel whose body is `body`.
fn reduce(body: &str) -> Result<OpDef, LiftError> {
    let b = |n: &str, i: u32, role| DeclaredBuffer::new(n, 0, i, role, K::F32, Packing::Unpacked);
    let map = ResourceMap::new(
        vec![
            b("out", 0, BindingRole::Write),
            b("in", 1, BindingRole::Read),
        ],
        None,
    );
    let src = format!(
        "__kernel void f(__global const float* in, __global float* out, long k) {{ {body} }}"
    );
    lift_reduction_with(&OPENCL, &src, "f", F32, Some(&map)).map(|l| l.op)
}

/// `acc = in[0]; for (i = 1; ..)` over `in[i]` reduces every element, as the loop from 0 does.
#[test]
fn a_loop_seeded_with_element_zero_lifts_as_the_whole_reduction() {
    for update in [
        "acc = fmaxf(acc, in[i])",
        "acc = fminf(acc, in[i])",
        "acc += in[i]",
    ] {
        let whole = reduce(&format!(
            "float acc = 0.0f; for (long i = 0; i < k; ++i) {{ {update}; }} out[0] = acc;"
        ))
        .expect("from 0");
        for seed in ["float acc = in[0];", "float acc; acc = in[0];"] {
            let body = format!("{seed} for (long i = 1; i < k; ++i) {{ {update}; }} out[0] = acc;");
            assert_eq!(reduce(&body).expect(&body), whole, "{body}");
        }
    }
}

#[test]
fn a_loop_from_one_that_is_not_seeded_that_way_declines() {
    let max = "for (long i = 1; i < k; ++i) { acc = fmaxf(acc, in[i]); }";
    for body in [
        // not seeded with element 0
        format!("float acc = 0.0f; {max} out[0] = acc;"),
        format!("float acc = in[1]; {max} out[0] = acc;"),
        // the seed is replaced before the loop
        format!("float acc = in[0]; acc = 0.0f; {max} out[0] = acc;"),
        // the seed is not the statement block's own
        format!("float acc; if (k > 0) {{ acc = in[0]; }} {max} out[0] = acc;"),
        // element 0 of the body is not the seed
        "float acc = in[0]; for (long i = 1; i < k; ++i) { acc += in[i] * in[i]; } out[0] = acc;"
            .into(),
        // a later start still skips elements
        "float acc = in[0]; for (long i = 2; i < k; ++i) { acc += in[i]; } out[0] = acc;".into(),
    ] {
        assert!(reduce(&body).is_err(), "{body}");
    }
}
