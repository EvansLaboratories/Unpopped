// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `double` literal in a `float` kernel (ROADMAP U19): where its value is exact as an `f32` it lifts as that `f32` widened, so the
//! arithmetic around it stays `double` as in C. An inexact one declines.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::{Leniency, run_launch_lenient};
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("void k(float* out, const float* in) {{ {body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(body: &str, input: &[f32]) -> f64 {
    let k = lift(body).unwrap_or_else(|e| panic!("{body}: {e:?}"));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[input.len() as i64], input)),
    ];
    // rounding after each operation, so that `float` and `double` arithmetic differ inside one expression
    let per_op = Leniency::strict().with_per_op_rounding();
    run_launch_lenient(&k, &mut args, per_op).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()[0]
}

#[test]
fn the_arithmetic_beside_a_double_literal_is_double() {
    // `tiny + 1` is 1 in `float` and keeps `tiny` in `double`
    let tiny = 2f32.powi(-30);
    let input = [tiny, 1.0];
    for body in [
        "out[0] = (in[0] + 1.0) - in[1];",
        "out[0] = (1.0 + in[0]) - 1.0;",
        "double d = in[0]; d += 1.0; out[0] = d - 1.0;",
    ] {
        assert_eq!(run(body, &input), f64::from(tiny), "{body}");
    }
    // the control: the same with a `float` literal loses it
    assert_eq!(run("out[0] = (in[0] + 1.0f) - in[1];", &input), 0.0);
}

#[test]
fn an_exact_double_literal_is_read_where_a_float_is_expected() {
    for (body, want) in [
        ("out[0] = 0.0;", 0.0),
        ("out[0] = -0.5;", -0.5),
        ("float x = 2.0; out[0] = x * in[0];", 6.0),
        ("out[0] = in[0]; out[0] += 0.5;", 3.5),
        ("out[0] = in[0] > 2.0 ? 1.0 : 4.0;", 1.0),
    ] {
        assert_eq!(run(body, &[3.0]), want, "{body}");
    }
}

#[test]
fn an_inexact_double_literal_declines() {
    // `16777217.0` is one past the `f32` integers
    for lit in ["0.1", "1e-7", "16777217.0"] {
        match lift(&format!("out[0] = in[0] * {lit};")) {
            Err(KernelLiftError::NotYetLifted { construct, .. }) => {
                assert!(construct.contains("F64 literal"), "{lit}: {construct}");
            }
            other => panic!("{lit}: {other:?}"),
        }
    }
}
