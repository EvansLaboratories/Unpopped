// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Census wall: the double `CUDART_*` constants** (`CUDART_INF` 4 real instantiations). `CUDART_INF` and `CUDART_NAN` are exact at
//! either float compute type, `CUDART_PI` only at F64 (a double constant in an F32 kernel declines like a double literal). The double
//! rounding intrinsics (`__dadd_rn` ...) lift too (ROADMAP U43b).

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

fn run(k: &KernelFn, input: &[f64], outs: usize) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f64(&[outs as i64], &vec![0.0; outs])),
        KernelArg::Buffer(TypedBuffer::from_f64(&[input.len() as i64], input)),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn the_double_rounding_intrinsics_lift_and_round_the_stated_way_at_f64() {
    let up = |x: f64| x.next_up();
    let tiny = 2f64.powi(-60);
    // (call, expected) over in = [1.0, 2^-60]
    for (call, want) in [
        ("__dadd_rn(in[0], in[1])", 1.0),
        ("__dadd_ru(in[0], in[1])", up(1.0)),
        ("__dsub_rz(in[0], in[1])", 1.0f64.next_down()),
        ("__dmul_rd(in[0] + 0.5, in[0] + 0.5)", 2.25),
        ("__ddiv_ru(1.0, in[0] + 2.0)", up(1.0 / 3.0)),
        ("__dsqrt_rn(in[0] + 3.0)", 2.0),
        ("__fma_ru(in[0], in[0], in[1])", up(1.0)),
    ] {
        let src = format!("void k(double* out, const double* in) {{ out[0] = {call}; }}");
        let k = lift(&src).unwrap_or_else(|e| panic!("{call}: {e:?}"));
        assert_eq!(run(&k, &[1.0, tiny], 1)[0], want, "{call}");
    }
    // `__drcp_rn` and a name with no rounding mode stay declined
    for call in ["__drcp_rn(in[0])", "__dadd(in[0], in[1])"] {
        let src = format!("void k(double* out, const double* in) {{ out[0] = {call}; }}");
        assert!(
            matches!(lift(&src), Err(KernelLiftError::NotYetLifted { .. })),
            "{src}"
        );
    }
}

#[test]
fn a_double_intrinsic_in_a_float_kernel_rounds_at_f64() {
    // (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24 is exact at f64 and loses the last term at f32
    let src = "void k(float* out, const float* in) { out[0] = (float)(__dmul_rn((double)in[0], (double)in[0]) - (double)in[1]); }";
    let k = lift(src).expect("lifts");
    let x = 1.0 + 2f32.powi(-12);
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[x, 1.0 + 2f32.powi(-11)])),
    ];
    // `in[0]` is the factor, `in[1]` what is subtracted
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec()[0], 2f64.powi(-24));
}

#[test]
fn a_float_intrinsic_in_a_double_kernel_rounds_at_f32() {
    // upward at f32 gives the next f32 above 1
    let k = lift(
        "void k(double* out, const double* in) { out[0] = __fadd_ru((float)in[0], (float)in[1]); }",
    )
    .expect("lifts");
    assert_eq!(
        run(&k, &[1.0, 2f64.powi(-30)], 1)[0],
        f64::from(1.0f32.next_up())
    );
}

#[test]
fn the_double_constants_infinity_and_nan_and_pi_at_double_compute() {
    let k = lift(
        "void k(double* out, const double* in) { out[0] = CUDART_INF; out[1] = -CUDART_INF; out[2] = CUDART_NAN; out[3] = CUDART_PI; }",
    )
    .expect("lifts");
    let r = run(&k, &[0.0], 4);
    assert_eq!(r[0], f64::INFINITY);
    assert_eq!(r[1], f64::NEG_INFINITY);
    assert!(r[2].is_nan());
    assert_eq!(r[3], std::f64::consts::PI);
    // infinity is exact in a float kernel too; a double pi is not
    assert!(lift("void k(float* out, const float* in) { out[0] = CUDART_INF; }").is_ok());
    assert!(matches!(
        lift("void k(float* out, const float* in) { out[0] = CUDART_PI; }"),
        Err(KernelLiftError::NotYetLifted { .. })
    ));
}
