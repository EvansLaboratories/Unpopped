// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of struct parameters (round 74): the fields they decline, the subscripts an array field declines, a `double` array
//! read out of range and a compound assignment to a whole struct.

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

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// The text of the decline of a kernel taking `P p`, `P` having `fields`, and running `body`.
fn decline(fields: &str, body: &str) -> String {
    let src = format!("struct P {{ {fields} }}; void k(float* out, P p, float d) {{ {body} }}");
    match lift(&src) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("{fields} {body} lifted"),
    }
}

#[test]
fn a_field_that_cannot_be_flattened_declines() {
    for fields in ["float v[2][3];", "void* v[2];", "bool* v;"] {
        let why = decline(fields, "");
        assert!(
            why.contains("of a struct parameter: only scalar fields"),
            "{fields}: {why}"
        );
    }
}

#[test]
fn an_array_field_takes_one_integer_subscript() {
    let why = decline("float v[2];", "out[0] = p.v[0, 1];");
    assert!(why.contains("other than one subscript"), "{why}");
    let why = decline("float v[2];", "out[0] = p.v[d];");
    assert!(why.contains("floating-point index"), "{why}");
}

#[test]
fn a_double_array_field_reads_zero_out_of_range() {
    let src = "struct P { double v[2]; }; void k(double* out, P p, int i) { out[0] = p.v[5] + 1.0; out[1] = p.v[i] + 2.0; }";
    let k = lift(src).unwrap_or_else(|e| panic!("{e}"));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f64(&[2], &[9.0; 2])),
        KernelArg::Struct(vec![KernelArg::Float(3.0), KernelArg::Float(4.0)]),
        KernelArg::Int(7),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    assert_eq!(o.to_f64_vec(), [1.0, 2.0]);
}

#[test]
fn a_compound_assignment_to_a_whole_struct_declines() {
    let src = "struct S { int n; }; void k(float* out) { S a; S b; a.n = 1; b.n = 2; a += b; out[0] = (float)a.n; }";
    let why = lift(src).expect_err("declines").to_string();
    assert!(
        why.contains("compound assignment to a whole struct"),
        "{why}"
    );
}
