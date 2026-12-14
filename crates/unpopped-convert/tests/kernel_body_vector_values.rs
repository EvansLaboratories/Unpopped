// SPDX-License-Identifier: MIT OR Apache-2.0
//! Vector values from a helper that is one `return`, a cast to the same vector type, and `?:` between vectors.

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

const HELPERS: &str = "template <typename T> T one_T() { return (T)1; } \
    template <> cuFloatComplex one_T<cuFloatComplex>() { return make_cuFloatComplex(1.0f, 0.0f); } \
    static cuFloatComplex mul(cuFloatComplex a, cuFloatComplex b) { return cuCmulf(a, b); } ";

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("{HELPERS} void k(float* out, const float* in) {{ {body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// The two lanes of `v` after `body`, with `in = [2, 3, 5, 7]`.
fn run(body: &str) -> Vec<f64> {
    let k = lift(&format!("{body} out[0] = v.x; out[1] = v.y;")).unwrap();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.0; 2])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[2.0, 3.0, 5.0, 7.0])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

const AB: &str = "cuFloatComplex a = make_cuFloatComplex(in[0], in[1]); cuFloatComplex b = make_cuFloatComplex(in[2], in[3]); ";

#[test]
fn a_helper_that_returns_a_vector() {
    assert_eq!(
        run("cuFloatComplex v = one_T<cuFloatComplex>();"),
        [1.0, 0.0]
    );
    // (2 + 3i)(5 + 7i) = -11 + 29i
    assert_eq!(
        run(&format!("{AB} cuFloatComplex v = mul(a, b);")),
        [-11.0, 29.0]
    );
    // the parameters are copies of the arguments, also when the result goes back into one of them
    assert_eq!(
        run(&format!("{AB} a = mul(b, a); cuFloatComplex v = a;")),
        [-11.0, 29.0]
    );
}

#[test]
fn a_cast_to_the_same_vector_type_is_the_value() {
    assert_eq!(
        run(&format!("{AB} cuFloatComplex v = (cuFloatComplex)b;")),
        [5.0, 7.0]
    );
}

#[test]
fn a_conditional_between_vectors_takes_one_arm() {
    for (flag, want) in [("in[0] > 0.0f", [2.0, 3.0]), ("in[0] < 0.0f", [5.0, 7.0])] {
        assert_eq!(
            run(&format!("{AB} cuFloatComplex v = ({flag}) ? a : b;")),
            want,
            "{flag}"
        );
    }
}

#[test]
fn a_longer_helper_or_another_vector_type_declines() {
    for body in [
        "cuFloatComplex v = (cuDoubleComplex)make_cuFloatComplex(1.0f, 2.0f);",
        "cuDoubleComplex v = one_T<cuFloatComplex>();",
    ] {
        assert!(
            matches!(lift(body), Err(KernelLiftError::NotYetLifted { .. })),
            "{body}"
        );
    }
}
