// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A constant-trip loop is unrolled by its comparison and its counter is read-only** (ROADMAP U39 mutant pass: seeded mutants
//! of `constant_trips` and `unroll_values` survived every existing test). Each loop below steps by a shift, so it is not the
//! counted form and goes through the unroller; the visit order is read back as digits appended to an accumulator, so a wrong
//! comparison (an extra or a missing trip) shows as a different number.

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

fn run(src: &str) -> f64 {
    let k = lift(src).unwrap();
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()[0]
}

fn digits(head: &str) -> f64 {
    run(&format!(
        "void k(float* out) {{ float a = 0.0f; for ({head}) {{ a = a * 10.0f + (float)s; }} out[0] = a; }}"
    ))
}

#[test]
fn each_comparison_runs_exactly_the_trips_it_names() {
    assert_eq!(digits("int s = 1; s < 8; s <<= 1"), 124.0);
    assert_eq!(digits("int s = 1; s <= 8; s <<= 1"), 1248.0);
    assert_eq!(digits("int s = 8; s > 1; s >>= 1"), 842.0);
    assert_eq!(digits("int s = 8; s >= 1; s >>= 1"), 8421.0);
    assert_eq!(digits("int s = 1; s != 16; s <<= 1"), 1248.0);
}

#[test]
fn the_unrolled_counter_is_read_only_in_the_body() {
    let src = "void k(float* out) { float a = 0.0f; for (int s = 1; s <= 8; s <<= 1) { s = 3; a = a + 1.0f; } out[0] = a; }";
    let Err(KernelLiftError::NotYetLifted { construct, .. }) = lift(src) else {
        panic!("an assignment to an unrolled loop counter must decline");
    };
    assert!(construct.contains("loop counter"), "{construct}");
}

#[test]
fn a_bound_that_folds_min_or_max_of_constants_gives_the_smaller_or_larger_trip_count() {
    // U39 mutant pass: swapping `Min` and `Max` in the constant folder survived every other test
    assert_eq!(digits("int s = 1; s <= min(8, 4); s <<= 1"), 124.0);
    assert_eq!(digits("int s = 1; s <= max(2, 4); s <<= 1"), 124.0);
    assert_eq!(digits("int s = 1; s <= max(8, 4); s <<= 1"), 1248.0);
}
