// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of the `bool` bookkeeping** (ROADMAP U19): the initialisers `auto` deduces as `bool` (a parenthesised, comparison,
//! negation, conditional or compound-literal form), a `bool*` parameter after a comment, and a `bool` held in a
//! float kernel. A name that deduces `bool` normalises the next value assigned to it (`x = n` is `n != 0`); one that does not keeps
//! `n`. Seeded mutants of `bools.rs` survived the conversion suite. Each case states what C gives.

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

/// Runs `void k(float* out, int n) { <body> }` after `<head>`, and returns `out[0]`.
fn run(head: &str, body: &str, n: i128) -> Result<f64, String> {
    let src = format!("{head}\nvoid k(float* out, int n) {{ {body} }}");
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .map_err(|e| format!("lift: {e:?}"))?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-1.0])),
        KernelArg::Int(n),
    ];
    run_launch(&k, &mut args).map_err(|e| format!("run: {e:?}"))?;
    let KernelArg::Buffer(o) = &args[0] else {
        return Err("no buffer".into());
    };
    Ok(o.to_f64_vec()[0])
}

/// `int t = 0; auto x = <init>; x = n; out[0] = (float)x;` with `n` = 256: 1 when `x` deduced `bool`, 256 when it deduced `int`.
fn after_assign(init: &str) -> Result<f64, String> {
    run(
        "",
        &format!("int t = 0; auto x = {init}; x = n; out[0] = (float)x;"),
        256,
    )
}

#[test]
fn every_initialiser_form_that_is_bool_deduces_bool() {
    let wrong: Vec<String> = [
        "(n > 0)",
        "((n > 0))",
        "n <= 300",
        "n >= 1",
        "n < 300",
        "!n",
        "(n ? true : false)",
        "(n ? n > 0 : n < 0)",
    ]
    .iter()
    .filter_map(|init| match after_assign(init) {
        Ok(1.0) => None,
        got => Some(format!("{init}: want 1, got {got:?}")),
    })
    .collect();
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

#[test]
fn an_initialiser_that_is_not_wholly_bool_keeps_its_own_type() {
    for init in ["(n ? true : 5)", "(n ? 5 : true)", "-n", "~n"] {
        assert_eq!(after_assign(init), Ok(256.0), "{init}");
    }
}

#[test]
fn a_bool_pointer_after_a_comment_parameter_is_still_a_bool_buffer() {
    let src = "void k(float* out, /* the flags */ bool* flags, int n) { flags[0] = n; out[0] = (float)flags[0]; }";
    let k =
        lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1])).expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-1.0])),
        KernelArg::Buffer(TypedBuffer::from_u8(&[1], &[0])),
        KernelArg::Int(256),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("out")
    };
    assert_eq!(o.to_f64_vec()[0], 1.0);
}

#[test]
fn a_bool_made_from_a_float_is_one_for_any_nonzero_value() {
    let wrong: Vec<String> = [
        ("bool b = 0.5f; out[0] = (float)b;", 1.0),
        ("bool b = -2.5f; out[0] = (float)b;", 1.0),
        ("bool b = 0.0f; out[0] = (float)b;", 0.0),
        ("float f = 0.25f; bool b = f; out[0] = (float)b;", 1.0),
    ]
    .iter()
    .filter_map(|(body, want)| match run("", body, 0) {
        Ok(got) if got == *want => None,
        got => Some(format!("{body}: want {want}, got {got:?}")),
    })
    .collect();
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}
