// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of the template-argument constant fold** (ROADMAP U77): `||`, `&&` and `<=` read as C reads them, `false` is zero, a
//! negative octal literal is negated after the base is read, and a namespaced unsigned parameter's substituted value is read.
//! Seeded mutants of `template_value.rs` survived the template suites. Each case states what C gives.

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

/// Runs `void k(float* out) { out[0] = <value>; }` after `<head>`, and returns `out[0]`.
fn run(head: &str, value: &str) -> Result<f64, String> {
    let src = format!("{head}\nvoid k(float* out) {{ out[0] = {value}; }}");
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .map_err(|e| format!("lift: {e:?}"))?;
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-1.0]))];
    run_launch(&k, &mut args).map_err(|e| format!("run: {e:?}"))?;
    let KernelArg::Buffer(o) = &args[0] else {
        return Err("no buffer".into());
    };
    Ok(o.to_f64_vec()[0])
}

/// `(head, value, what C gives)`.
fn check(cases: &[(&str, &str, f64)]) {
    let wrong: Vec<String> = cases
        .iter()
        .filter_map(|(head, value, want)| match run(head, value) {
            Ok(got) if got == *want => None,
            got => Some(format!("{head} | {value}: want {want}, got {got:?}")),
        })
        .collect();
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

const G: &str =
    "template <int N> float g() { return 1.0f; } template <> float g<0>() { return 2.0f; }";
const B: &str =
    "template <bool B> float g() { return 1.0f; } template <> float g<true>() { return 2.0f; }";

#[test]
fn logical_and_comparison_operators_fold_as_c_reads_them() {
    check(&[
        (G, "g<(1 || 0) - 1>()", 2.0),
        (G, "g<(0 || 0)>()", 2.0),
        (G, "g<(1 && 0)>()", 2.0),
        (G, "g<(1 && 1) - 1>()", 2.0),
        (G, "g<(2 <= 2) - 1>()", 2.0),
        (G, "g<(3 <= 2)>()", 2.0),
        (G, "g<(2 >= 2) - 1>()", 2.0),
        (G, "g<(1 >= 2)>()", 2.0),
        (G, "g<(1 > 2) + (2 < 1)>()", 2.0),
    ]);
}

#[test]
fn false_is_zero_and_true_is_one_in_a_bool_specialisation() {
    check(&[
        (B, "g<false>()", 1.0),
        (B, "g<true>()", 2.0),
        (B, "g<!1>()", 1.0),
        (B, "g<!0>()", 2.0),
    ]);
}

#[test]
fn a_negative_octal_or_hex_literal_is_negated_after_its_base_is_read() {
    let neg =
        "template <int N> float g() { return 1.0f; } template <> float g<-8>() { return 2.0f; }";
    check(&[
        (neg, "g<-010>()", 2.0),
        (neg, "g<-0x8>()", 2.0),
        (neg, "g<-8>()", 2.0),
        (neg, "g<-10>()", 1.0),
    ]);
}

#[test]
fn a_namespaced_unsigned_parameter_value_is_read_through_its_cast() {
    let head = format!("{G} template <std::uint32_t N> float f() {{ return g<N>(); }}");
    check(&[(&head, "f<0>()", 2.0), (&head, "f<1>()", 1.0)]);
}
