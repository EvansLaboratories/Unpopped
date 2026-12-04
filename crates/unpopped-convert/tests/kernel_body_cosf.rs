// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`__cosf`** (ROADMAP U37): an `approx` cosine that records its spelling, run on the oracle inside its stated domain.

use unpopped::exec::LaunchShape;
use unpopped::ir::{ApproxSpelling, QualOp};
use unpopped::numerics::{COS_APPROX_ABS, approx_within};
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
fn cosf_lifts_as_an_approximate_cosine_with_its_spelling() {
    let k = lift_kernel_in(
        &C,
        "void k(float* out, const float* in) { for (int i = 0; i < 4; i++) out[i] = __cosf(in[i]); }",
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
    .expect("lifts and passes the checker");
    let text = format!("{k:?}");
    assert!(text.contains("approx: true"), "{text}");
    assert!(
        text.contains(&format!("{:?}", ApproxSpelling::Cosf)),
        "{text}"
    );

    let xs = [0.0f32, 1.0, -3.0, std::f32::consts::FRAC_PI_2];
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[9.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &xs)),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    for (got, x) in o.to_f64_vec().into_iter().zip(xs) {
        assert!(
            approx_within(QualOp::Cos, got as f32, x.cos()),
            "{x}: {got}"
        );
    }
}

#[test]
fn the_cosine_bound_is_absolute() {
    assert!((COS_APPROX_ABS - (-21.19f64).exp2()).abs() < 1e-11);
    // never tighter than 2^-21.41, the guide's sine figure
    assert!(COS_APPROX_ABS >= (-21.41f64).exp2());
    assert!(approx_within(QualOp::Cos, 1.0 - 3.0e-7, 1.0));
    assert!(!approx_within(QualOp::Cos, 1.0 - 5.0e-7, 1.0));
    // near a zero of the cosine the error allowed is the same, not a few ulp of the tiny result
    assert!(approx_within(QualOp::Cos, 3.0e-7, 1.0e-8));
}
