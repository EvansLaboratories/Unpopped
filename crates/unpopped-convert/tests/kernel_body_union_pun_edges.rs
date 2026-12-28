// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the union value read (round 66): a union that is not a template, and the union picked by its name among two.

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

/// `out[0]` after `body` runs with `in[0]` = 1.5.
fn value(prelude: &str, body: &str) -> f64 {
    let src = format!("{prelude}\nvoid k(double* out, const double* in) {{ {body} }}");
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .unwrap_or_else(|e| panic!("{body}: {e}"));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f64(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f64(&[1], &[1.5])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()[0]
}

#[test]
fn a_union_that_is_not_a_template_reads_the_bits() {
    let prelude = "union u { double a; unsigned long long b; };";
    let body = "out[0] = (double)(u{ .a = in[0] }.b >> 52);";
    assert_eq!(value(prelude, body), (1.5f64.to_bits() >> 52) as f64);
}

#[test]
fn the_union_is_picked_by_its_name() {
    let prelude = "union wide { double a; unsigned long long b; };\nunion narrow { float a; unsigned int b; };";
    let body = "out[0] = (double)(wide{ .a = in[0] }.b >> 52);";
    assert_eq!(value(prelude, body), (1.5f64.to_bits() >> 52) as f64);
}
