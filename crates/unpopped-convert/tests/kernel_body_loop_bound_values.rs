// SPDX-License-Identifier: MIT OR Apache-2.0
//! A counted loop whose bound is above its counter's range runs as many iterations as C does. Each loop here leaves early at
//! `i == 3`, so C's count is small and known whatever the bound: `min(bound, 3)`. A bound converted to the counter's type
//! first (`0x80000000` as an `int` is negative; `2^32` as an `int` is zero) would run none. The accepted control beside
//! each is a bound that fits.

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

fn kernel(counter: &str, n_ty: &str) -> String {
    format!(
        "void k(float* out, const float* in, {n_ty} n) {{ float c = 0.0f; for ({counter} i = 0; i < n; ++i) {{ if (i == 3) {{ break; }} c += 1.0f; }} out[0] = c; }}"
    )
}

fn iterations(k: &KernelFn, n: i128) -> f64 {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Int(n),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()[0]
}

#[test]
fn a_bound_above_the_counters_maximum_still_runs_c_s_iterations() {
    // (counter, bound type, bound value above the counter's maximum)
    for (counter, n_ty, big) in [
        ("int", "unsigned int", 0x8000_0000_i128),
        ("int", "unsigned int", 0xFFFF_FFFF),
        ("int", "unsigned long long", 1 << 32),
        ("unsigned", "unsigned long long", 1 << 32),
        ("unsigned", "unsigned long long", (1 << 40) + 5),
        ("long long", "unsigned long long", 1 << 63),
    ] {
        let k = lift(&kernel(counter, n_ty)).unwrap_or_else(|e| panic!("{counter}/{n_ty}: {e:?}"));
        assert_eq!(
            iterations(&k, big),
            3.0,
            "{counter}/{n_ty} with n = {big:#x}"
        );
        // control: the same loop with a bound that fits, below and above the early exit
        assert_eq!(iterations(&k, 2), 2.0, "{counter}/{n_ty} with n = 2");
        assert_eq!(iterations(&k, 9), 3.0, "{counter}/{n_ty} with n = 9");
        assert_eq!(iterations(&k, 0), 0.0, "{counter}/{n_ty} with n = 0");
    }
}

#[test]
fn a_bound_of_the_counters_own_type_is_unchanged() {
    for (counter, n_ty) in [("int", "int"), ("unsigned", "unsigned int")] {
        let k = lift(&kernel(counter, n_ty)).unwrap_or_else(|e| panic!("{counter}/{n_ty}: {e:?}"));
        assert_eq!(iterations(&k, 2), 2.0, "{counter}/{n_ty} with n = 2");
        assert_eq!(iterations(&k, 7), 3.0, "{counter}/{n_ty} with n = 7");
    }
}
