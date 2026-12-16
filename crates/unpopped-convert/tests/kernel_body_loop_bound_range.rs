// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A counted loop whose bound can exceed its counter's range is not a counted `For`.** A `For` converts its bound to the counter's
//! type, so an unsigned or wider bound above the counter's maximum would wrap (to zero iterations, or to fewer than C runs). Such a
//! loop is left to the general path, which compares in the common type as C does. A bound that provably fits, and a bound of the
//! counter's own type, keep the counted form: each is the accepted control beside the refusal.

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

/// `out[0] = number of iterations` of `for (<counter> i = 0; i < <bound>; ++i)` with `n` as the bound's variable.
fn kernel(counter: &str, n_ty: &str, bound: &str) -> String {
    format!(
        "void k(float* out, const float* in, {n_ty} n) {{ float c = 0.0f; for ({counter} i = 0; i < {bound}; ++i) {{ c += 1.0f; }} out[0] = c; }}"
    )
}

fn counted(k: &KernelFn) -> bool {
    format!("{:?}", k.body).contains("For {")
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
fn a_bound_that_can_exceed_the_counter_is_not_a_counted_for_but_still_counts_right() {
    for (counter, n_ty, bound) in [
        ("int", "unsigned int", "n"),
        ("int", "unsigned int", "static_cast<unsigned>(n)"),
        ("unsigned", "unsigned long long", "n"),
        ("int", "unsigned long long", "n"),
    ] {
        let k = lift(&kernel(counter, n_ty, bound))
            .unwrap_or_else(|e| panic!("{counter}/{n_ty}/{bound}: {e:?}"));
        assert!(
            !counted(&k),
            "{counter} counter, {n_ty} bound `{bound}` is not a counted For"
        );
        assert_eq!(
            iterations(&k, 7),
            7.0,
            "{counter}/{n_ty}/{bound} with n = 7"
        );
        assert_eq!(
            iterations(&k, 0),
            0.0,
            "{counter}/{n_ty}/{bound} with n = 0"
        );
    }
}

#[test]
fn a_bound_that_fits_keeps_the_counted_for() {
    for (counter, n_ty, bound) in [
        ("int", "int", "n"),
        ("unsigned", "unsigned int", "n"),
        ("int", "short", "n"),
        ("int", "unsigned short", "n"),
        ("int", "int", "100u"),
        ("long long", "long long", "n"),
    ] {
        let k = lift(&kernel(counter, n_ty, bound))
            .unwrap_or_else(|e| panic!("{counter}/{n_ty}/{bound}: {e:?}"));
        assert!(
            counted(&k),
            "{counter} counter, {n_ty} bound `{bound}` keeps the counted For"
        );
        let want = if bound == "100u" { 100.0 } else { 7.0 };
        assert_eq!(
            iterations(&k, 7),
            want,
            "{counter}/{n_ty}/{bound} with n = 7"
        );
    }
}
