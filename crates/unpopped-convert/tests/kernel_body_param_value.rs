// SPDX-License-Identifier: MIT OR Apache-2.0
//! A scalar kernel parameter the caller binds to a constant (`LiftContext::with_param_value`, ROADMAP U19): the body reads the
//! constant, not the argument, and every other parameter keeps its position. A vector pair per dtype (bound and unbound, the
//! argument passed in both), and the declines by name: a value that does not fit, a float that is not exact, a name that is no
//! scalar parameter.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, ParamValue, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let b = src.replace("__device__", "          ");
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(b, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const SRC: &str = "extern \"C\" void k(float* out, int n, float a, double d, unsigned char b) \
    { out[0] = (float)(n * 2); out[1] = a; out[2] = (float)d; out[3] = (float)b; }";

fn lift(ctx: LiftContext) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_in(&C, SRC, "k", &ctx)
}

fn ctx() -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// Run with the arguments `n = 100`, `a = 7.5`, `d = 9.25`, `b = 3`.
fn run(k: &KernelFn) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4])),
        KernelArg::Int(100),
        KernelArg::Float(7.5),
        KernelArg::Float(9.25),
        KernelArg::Int(3),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

fn declines(r: Result<KernelFn, KernelLiftError>) {
    assert!(
        matches!(r, Err(KernelLiftError::NotYetLifted { .. })),
        "{r:?}"
    );
}

#[test]
fn unbound_parameters_read_their_arguments() {
    assert_eq!(run(&lift(ctx()).unwrap()), vec![200.0, 7.5, 9.25, 3.0]);
}

#[test]
fn an_integer_parameter_reads_its_bound_value() {
    let k = lift(ctx().with_param_value("n", ParamValue::Int(21))).unwrap();
    assert_eq!(run(&k), vec![42.0, 7.5, 9.25, 3.0]);
}

#[test]
fn a_float_parameter_reads_its_bound_value() {
    let k = lift(ctx().with_param_value("a", ParamValue::Float(0.25))).unwrap();
    assert_eq!(run(&k), vec![200.0, 0.25, 9.25, 3.0]);
}

#[test]
fn a_double_and_a_byte_parameter_read_their_bound_values() {
    let k = lift(
        ctx()
            .with_param_value("d", ParamValue::Float(-1.5))
            .with_param_value("b", ParamValue::Int(255)),
    )
    .unwrap();
    assert_eq!(run(&k), vec![200.0, 7.5, -1.5, 255.0]);
}

#[test]
fn the_signature_keeps_every_parameter() {
    let plain = lift(ctx()).unwrap();
    let bound = lift(ctx().with_param_value("n", ParamValue::Int(1))).unwrap();
    assert_eq!(plain.params.len(), bound.params.len());
}

#[test]
fn a_value_that_does_not_fit_or_is_not_exact_or_names_no_parameter_declines() {
    declines(lift(ctx().with_param_value("b", ParamValue::Int(256))));
    declines(lift(ctx().with_param_value("n", ParamValue::Int(1 << 40))));
    declines(lift(ctx().with_param_value("a", ParamValue::Float(0.1))));
    declines(lift(ctx().with_param_value("n", ParamValue::Float(1.0))));
    declines(lift(ctx().with_param_value("out", ParamValue::Int(0))));
    declines(lift(ctx().with_param_value("nope", ParamValue::Int(0))));
}
