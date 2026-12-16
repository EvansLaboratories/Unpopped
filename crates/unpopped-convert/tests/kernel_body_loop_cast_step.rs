// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `static_cast<T>(x)` in a counted `for`'s bound or step is a conversion of `x`, not a call: the loop lifts when `x` is not
//! assigned while it runs, and is still refused when it is.

use unpopped::exec::LaunchShape;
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

fn lift(src: &str) -> Result<unpopped::kernel::KernelFn, String> {
    lift_kernel_in(
        &C,
        src,
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
    .map_err(|e| format!("{e:?}"))
}

#[test]
fn a_cast_of_the_block_size_is_a_loop_step() {
    let k = lift(
        "void k(float* out, const float* in) { for (long long i = static_cast<long long>(threadIdx.x); i < 4; i += static_cast<long long>(blockDim.x)) { out[i] = in[i]; } }",
    )
    .expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[9.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.5, -2.0, 4.0, 8.0])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec(), [1.5, -2.0, 4.0, 8.0]);
}

#[test]
fn a_cast_of_a_variable_the_loop_assigns_is_still_refused() {
    let r = lift(
        "void k(float* out, const float* in) { int n = 1; for (int i = 0; i < 4; i += static_cast<int>(n)) { n = 2; out[i] = in[i]; } }",
    );
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn a_call_in_a_bound_is_still_refused() {
    let r = lift(
        "void k(float* out, const float* in) { for (int i = 0; i < foo(); ++i) { out[i] = in[i]; } }",
    );
    assert!(r.is_err(), "{r:?}");
}

/// A call that is not a `static_cast` is refused for being a call, whatever its name begins with, and a cast does not
/// excuse a call inside it.
#[test]
fn a_call_in_a_bound_is_refused_in_its_own_words_even_inside_a_cast() {
    for bound in [
        "sqrt(4)",
        "static_cast<int>(foo())",
        "static_cast_x<int>(4)",
    ] {
        let src = format!(
            "void k(float* out, const float* in) {{ for (int i = 0; i < {bound}; ++i) {{ out[i] = in[i]; }} }}"
        );
        let e = lift(&src).expect_err(bound);
        assert!(e.contains("calls a function"), "{bound}: {e}");
    }
}
