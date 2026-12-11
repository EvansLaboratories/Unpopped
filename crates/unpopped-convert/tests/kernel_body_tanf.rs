// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`__tanf`** (ROADMAP U37): an `approx` tangent that records its spelling, run on the oracle inside its checked domain.

use unpopped::exec::LaunchShape;
use unpopped::ir::{ApproxSpelling, QualOp};
use unpopped::numerics::{TAN_APPROX_ABS, approx_within};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

#[test]
fn tanf_lifts_as_an_approximate_tangent_with_its_spelling() {
    let k = lift_kernel_in(
        &C,
        "void k(float* out, const float* in) { for (int i = 0; i < 4; i++) out[i] = __tanf(in[i]); }",
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
    .expect("lifts and passes the checker");
    let text = format!("{k:?}");
    assert!(text.contains("approx: true"), "{text}");
    assert!(
        text.contains(&format!("{:?}", ApproxSpelling::Tanf)),
        "{text}"
    );

    // a sine or cosine in the tangent's place fails on the last three
    let xs = [0.0f32, 0.5, -0.75, std::f32::consts::FRAC_PI_4];
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[9.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &xs)),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    let got = o.to_f64_vec();
    for (got, x) in got.iter().zip(xs) {
        assert!(
            approx_within(QualOp::Tan, *got as f32, x.tan()),
            "{x}: {got}"
        );
    }
    // `approx_within` accepts anything at an exact zero, so that input is checked directly
    assert!(got[0].abs() <= TAN_APPROX_ABS, "{}", got[0]);
}

#[test]
fn the_tangent_tolerance_is_absolute() {
    assert!(approx_within(QualOp::Tan, 1.0 - 1.5e-6, 1.0));
    assert!(!approx_within(QualOp::Tan, 1.0 - 2.0e-6, 1.0));
    // near the zero of the tangent the error allowed is the same, not a few ulp of the tiny result
    assert!(approx_within(QualOp::Tan, 1.5e-6, 1.0e-8));
}
