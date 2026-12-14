// SPDX-License-Identifier: MIT OR Apache-2.0
//! A kernel parameter with no name (`double* __restrict__ /*unused*/`) keeps its place in the argument list.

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

#[test]
fn unnamed_pointer_and_scalar_parameters_keep_the_later_ones_in_place() {
    let k = lift(
        "void k(float* out, const float* __restrict__ /*spare*/, float* /*other*/, int /*n*/, const float* in) { \
         out[0] = in[0]; }",
    )
    .unwrap();
    assert_eq!(k.params.len(), 5);
    let buffer = |v: f32| KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[v]));
    let mut args = vec![
        buffer(0.0),
        buffer(1.0),
        buffer(2.0),
        KernelArg::Int(7),
        buffer(3.0),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec(), vec![3.0]);
}

#[test]
fn an_unnamed_pointer_to_a_pointer_declines() {
    assert!(matches!(
        lift("void k(float* out, float** /*rows*/) { out[0] = 1.0f; }"),
        Err(KernelLiftError::NotYetLifted { .. })
    ));
}
