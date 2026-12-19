// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A struct array field sized by arithmetic over file-scope constants** (ROADMAP U19): `float data[ROWS][COLS + 1];`, as a class
//! template's extent reads once its arguments are named constants. Oracle runs: the pad column is addressable, one past it traps.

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

fn run(k: &KernelFn) -> Result<Vec<f64>, String> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.0; 2])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[3.0, 7.0])),
    ];
    run_launch(k, &mut args).map_err(|e| format!("{e:?}"))?;
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("not a buffer")
    };
    Ok(o.to_f64_vec())
}

fn kernel(extent: &str, index: &str) -> String {
    format!(
        "constexpr int ROWS = 4, COLS = 4; struct T2 {{ float data{extent}; }}; \
         void k(float* out, const float* in) {{ T2 t; t.data[1][2] = in[0]; t.data{index} = in[1]; out[0] = t.data[1][2]; out[1] = t.data{index}; }}"
    )
}

#[test]
fn a_name_plus_a_literal_and_a_parenthesised_name_are_extents() {
    let k = lift(&kernel("[(ROWS)][(COLS) + 1]", "[3][4]")).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(run(&k).expect("runs"), vec![3.0, 7.0]);
}

#[test]
fn the_extent_is_exactly_the_expression() {
    // `COLS + 1` is 5: the array has 20 elements, so [3][5] (flat 20) is out of range
    let k = lift(&kernel("[ROWS][COLS + 1]", "[3][5]")).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(run(&k).is_err(), "column 5 of 5 must trap");
    // `ROWS * COLS` is 16
    let k = lift(&kernel("[ROWS * COLS][COLS]", "[15][3]")).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(run(&k).expect("runs"), vec![3.0, 7.0]);
}

#[test]
fn a_name_that_is_not_a_constant_declines_by_name() {
    let src = "struct T2 { float data[NOPE + 1]; }; void k(float* out, const float* in) { T2 t; out[0] = in[0]; }";
    let e = lift(src).expect_err("an unknown name is not an extent");
    assert!(format!("{e:?}").contains("NOPE"), "{e:?}");
}
