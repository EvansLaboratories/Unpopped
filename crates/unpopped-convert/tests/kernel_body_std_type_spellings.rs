// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Census wall: type spellings** `std::size_t`, `std::int32_t`, `std::int8_t`, `unsigned long long int`. Oracle runs.

use unpopped::exec::LaunchShape;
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

fn lift(src: &str) -> Result<unpopped::kernel::KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn out(src: &str, n: usize) -> Vec<f64> {
    let k = lift(src).unwrap();
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(
        &[n as i64],
        &vec![0.0; n],
    ))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn each_spelling_has_its_width_and_signedness() {
    // each narrowing is visible in the value: int8 wraps 200 to -56, int32 wraps 2^32 + 5 to 5, the 64-bit unsigned types
    // wrap 0 - 1 to a large positive number
    let src = "void k(float* out) { std::int8_t a = 200; std::int32_t b = 4294967301ll; std::size_t c = 0; c = c - 1; \
        unsigned long long int d = 0; d = d - 1; ::size_t e = 7; signed long long int f = -3; \
        out[0] = (float)a; out[1] = (float)b; out[2] = (float)(c > 0); out[3] = (float)(d > 0); out[4] = (float)e; \
        out[5] = (float)f; }";
    assert_eq!(out(src, 6), vec![-56.0, 5.0, 1.0, 1.0, 7.0, -3.0]);
}

#[test]
fn casts_take_the_qualified_names() {
    let src = "void k(float* out) { int x = 200; out[0] = (float)static_cast<std::int8_t>(x); out[1] = (float)((std::uint8_t)(x + 100)); \
        out[2] = (float)((std::size_t)x / 3); }";
    assert_eq!(out(src, 3), vec![-56.0, 44.0, 66.0]);
}

#[test]
fn another_std_type_still_declines_by_its_written_name() {
    let src = "void k(float* out) { std::string s; out[0] = 0.0f; }";
    let e = format!("{:?}", lift(src).unwrap_err());
    assert!(e.contains("std::string"), "{e}");
}

#[test]
fn a_comparison_or_logical_value_is_c_int() {
    // each was a compute-type float: `(c > 0) / 2` gave 0.5 where C's integer division gives 0
    let src = "void k(float* out) { int c = 1; float f = 2.0f; out[0] = (c > 0) / 2; out[1] = ((f > 0.0f) + (f > 1.0f)) / 4; \
        out[2] = (c && c) / 2; out[3] = (!c) + 7 / 2; out[4] = (float)(c > 0); out[5] = c + (int)f; \
        int n = (f < 3.0f) * 6; out[6] = n / 4; out[7] = c + (f > 1.0f); }";
    assert_eq!(out(src, 8), vec![0.0, 0.0, 0.0, 3.0, 1.0, 3.0, 1.0, 2.0]);
}
