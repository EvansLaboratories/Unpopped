// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of the walker's tree helpers** (ROADMAP U19): a `const` (not `constexpr`) file-scope
//! constant with a spread-out type, a double-only kernel, and the named kernel picked when other functions follow it. Seeded mutants of `tree.rs` survived the
//! compute-type, constant, namespace, overload and volatile suites. Each decline has a control that lifts.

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
fn a_const_file_scope_constant_with_spread_out_type_is_a_constant() {
    for decl in [
        "constexpr int K = 3;",
        "const int K = 3;",
        "const   int   K = 3;",
        "const unsigned  int K = 3;",
    ] {
        let src =
            format!("{decl}\nvoid k(float* out) {{ float a[K]; a[2] = 7.0f; out[0] = a[2]; }}");
        lift(&src).unwrap_or_else(|e| panic!("{decl}: {e:?}"));
    }
}

#[test]
fn a_double_only_kernel_computes_in_double() {
    let k = lift("void k(double* out) { out[0] = 0.1; }").expect("lifts");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f64(&[1], &[0.0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("out")
    };
    assert_eq!(o.to_f64_vec()[0], 0.1);
}

#[test]
fn the_named_kernel_is_picked_when_another_function_follows_it() {
    let k = lift(
        "void k(float* out) { out[0] = 1.0f; }\nvoid other(float* o) { o[0] = 2.0f; }\nvoid first_and_last(float* o) { o[0] = 3.0f; }",
    )
    .expect("lifts");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("out")
    };
    assert_eq!(o.to_f64_vec()[0], 1.0);
}
