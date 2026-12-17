// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A block-local namespace alias** (`namespace hm = baracuda::hmath;`, as the helper-instantiation kernels write it): the alias
//! is a name for a namespace the source declares, so a call through it reaches the function by its (unique) short name, exactly
//! as the full path does. An alias of a namespace the source does not declare, or one that shadows another namespace's name,
//! still declines by name. Oracle runs.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const PRE: &str = "namespace baracuda { namespace hmath { \
    inline float hadd(float a, float b) { return a + b; } \
    inline float hmul(float a, float b) { return a * b; } } }\n";

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_in(
        &C,
        &format!("{PRE}{body}"),
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
}

fn run(k: &KernelFn) -> Vec<f32> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.0, 0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[3.0, 4.0])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("four bytes")))
        .collect()
}

#[test]
fn a_call_through_a_block_local_namespace_alias_reaches_the_function() {
    let k = lift(
        "void k(float* out, const float* in) { namespace hm = baracuda::hmath; \
         out[0] = hm::hadd(in[0], in[1]); out[1] = hm::hmul(in[0], in[1]); }",
    )
    .expect("lifts");
    assert_eq!(run(&k), vec![7.0, 12.0]);
}

#[test]
fn an_alias_of_a_namespace_the_source_does_not_declare_still_declines_by_name() {
    let e = lift(
        "void k(float* out, const float* in) { namespace x = not_here::inner; out[0] = in[0]; }",
    )
    .expect_err("an alias of an unknown namespace")
    .to_string();
    assert!(e.contains("namespace_alias_definition"), "{e}");
}

#[test]
fn a_name_declared_in_two_namespaces_still_declines_through_the_alias() {
    let src = "namespace p { inline float f(float a) { return a; } } namespace q { inline float f(float a) { return -a; } } \
               void k(float* out, const float* in) { namespace pp = p; out[0] = pp::f(in[0]); }";
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert!(lift_kernel_in(&C, src, "k", &ctx).is_err());
}
