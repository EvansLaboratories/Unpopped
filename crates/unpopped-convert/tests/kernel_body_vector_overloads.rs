// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19**: a helper overloaded on vector types is picked by the vector argument's element type and lane count.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch_with_subgroup;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const TWO: &str =
    "float pick(float2 a) { return a.x + 10.0f; }\nfloat pick(int2 a) { return 20.0f; }";

fn lift(helpers: &str, body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("{helpers}\nvoid k(float* out, float2* in, int2* ints) {{ {body}; }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(body: &str) -> f64 {
    let k = lift(TWO, body).expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[3.0, 4.0])),
        KernelArg::Buffer(TypedBuffer::from_i32(&[2], &[5, 6])),
    ];
    run_launch_with_subgroup(&k, &mut args, None).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()[0]
}

#[test]
fn each_vector_argument_reaches_its_own_overload() {
    // an element of a vector buffer, and a vector local
    assert_eq!(run("out[0] = pick(in[0])"), 13.0);
    assert_eq!(run("out[0] = pick(ints[0])"), 20.0);
    assert_eq!(run("float2 v = in[0]; out[0] = pick(v)"), 13.0);
}

#[test]
fn a_vector_that_no_overload_takes_declines() {
    let only = "float pick(float4 a) { return 1.0f; }\nfloat pick(int2 a) { return 2.0f; }";
    match lift(only, "out[0] = pick(in[0])") {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains("no overload fits"), "{construct}");
        }
        other => panic!("expected a decline, got {other:?}"),
    }
}
