// SPDX-License-Identifier: MIT OR Apache-2.0
//! A chained assignment `a = b = e`: the inner assignment happens first and its converted value is the outer one's. Oracle runs.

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

fn run(body: &str, outn: usize) -> Vec<f64> {
    let src = format!("void k(int* out, int n) {{ {body} }}");
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let k = lift_kernel_in(&C, &src, "k", &ctx).expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[outn as i64], &vec![0; outn])),
        KernelArg::Int(5),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn both_targets_get_the_value() {
    let got = run(
        "int a = 0; int b = 0; int w = 9; if (a >= 0) { a = b = n - 1; w = 0; } out[0] = a; out[1] = b; out[2] = w;",
        3,
    );
    assert_eq!(got, vec![4.0, 4.0, 0.0]);
}

#[test]
fn the_outer_target_takes_the_inner_targets_converted_value() {
    // `b` is unsigned char: 261 stores as 5, and `a` receives 5, not 261.
    let got = run(
        "int a = 0; unsigned char b = 0; a = b = n + 256; out[0] = a; out[1] = b;",
        2,
    );
    assert_eq!(got, vec![5.0, 5.0]);
}

#[test]
fn a_compound_inner_assignment_and_an_element_target() {
    let got = run(
        "int b = 1; int c = 0; out[0] = c = b += n; out[1] = b; out[2] = c;",
        3,
    );
    assert_eq!(got, vec![6.0, 6.0, 6.0]);
}

#[test]
fn a_chain_counts_its_inner_target_as_assigned() {
    // `m` is a loop bound and the inner target of a chain in the body: not invariant, so the loop declines.
    let src = "void k(int* out, int n) { int m = n; int x = 0; for (int i = 0; i < m; ++i) { x = m = 3; } out[0] = x; }";
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let why = format!("{:?}", lift_kernel_in(&C, src, "k", &ctx).err());
    assert!(why.contains("the function assigns"), "{why}");
}
