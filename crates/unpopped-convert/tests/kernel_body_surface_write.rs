// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Surface writes** (`unpopped_convert`, ROADMAP U21): a `cudaSurfaceObject_t` parameter with `surf1Dwrite(v, s, x)` and
//! `surf2Dwrite(v, s, x, y)` and `surf3Dwrite(v, s, x, y, z)`, lifted to a plain linear store and run by `unpopped`'s launch oracle. The caller states each
//! surface's dimension and texel type. A boundary-mode argument, the other forms and a read decline by name.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};
use unpopped_vocab::ElementKind;

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn ctx(rank: u8) -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_surface(
        "s",
        rank,
        ElementKind::F32,
    )
}

/// The floats of a surface of `shape` after `body` ran, starting from zeros.
fn run(body: &str, shape: &[i64], rank: u8) -> Result<Vec<f32>, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("void k(float v, cudaSurfaceObject_t s) {{ {body} }}"),
        "k",
        &ctx(rank),
    )?;
    let n: i64 = shape.iter().product();
    let mut args = vec![
        KernelArg::Float(2.5),
        KernelArg::Buffer(TypedBuffer::from_f32(shape, &vec![0.0; n as usize])),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[1] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec().iter().map(|&x| x as f32).collect())
}

#[test]
fn a_one_dimensional_write_stores_at_the_byte_offset() {
    // byte 8 of a float surface is element 2; byte 12 is element 3
    let got = run(
        "surf1Dwrite(v, s, 8); surf1Dwrite(v * 2.0f, s, 3 * sizeof(float));",
        &[4],
        1,
    )
    .expect("lifts");
    assert_eq!(got, vec![0.0, 0.0, 2.5, 5.0]);
}

#[test]
fn a_two_dimensional_write_stores_at_row_y_and_column_x_over_the_texel_size() {
    let got = run(
        "surf2Dwrite(v, s, 1 * sizeof(float), 2); surf2Dwrite(7.0f, s, 4 * 2, 0);",
        &[3, 3],
        2,
    )
    .expect("lifts");
    // [y = 2, x = 1] is element 7; [y = 0, x = 2] is element 2
    assert_eq!(got, vec![0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 0.0, 2.5, 0.0]);
}

#[test]
fn a_three_dimensional_write_stores_at_plane_z_row_y_and_column_x() {
    let got = run(
        "surf3Dwrite(v, s, 1 * sizeof(float), 2, 1); surf3Dwrite(7.0f, s, 0 * sizeof(float), 0, 0);",
        &[2, 3, 2],
        3,
    )
    .expect("lifts");
    // [z = 1, y = 2, x = 1] is element 1 * 6 + 2 * 2 + 1 = 11; [0, 0, 0] is element 0
    let mut want = vec![0.0; 12];
    want[11] = 2.5;
    want[0] = 7.0;
    assert_eq!(got, want);
    // a floating-point or a non-texel-unit coordinate declines
    declines("surf3Dwrite(v, s, 5, 2, 1);", &[2, 3, 2], 3);
    declines("surf3Dwrite(v, s, 4, 2.0f, 1);", &[2, 3, 2], 3);
}

#[test]
fn the_write_matches_the_same_store_through_a_pointer() {
    let via = run("surf1Dwrite(v, s, 4);", &[3], 1).expect("lifts");
    let kernel = lift_kernel_in(
        &C,
        "void k(float v, float* s) { s[1] = v; }",
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
    .expect("lifts");
    let mut args = vec![
        KernelArg::Float(2.5),
        KernelArg::Buffer(TypedBuffer::from_f32(&[3], &[0.0; 3])),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[1] else {
        panic!("a buffer")
    };
    let plain: Vec<f32> = o.to_f64_vec().iter().map(|&x| x as f32).collect();
    assert_eq!(via, plain);
}

fn declines(body: &str, shape: &[i64], rank: u8) {
    let r = run(body, shape, rank);
    assert!(
        matches!(r, Err(KernelLiftError::NotYetLifted { .. })),
        "{body}: {r:?}"
    );
}

#[test]
fn every_other_form_declines_by_name() {
    // a boundary-mode argument, a dimension mismatch, a coordinate not in texel units, another form
    declines("surf1Dwrite(v, s, 4, cudaBoundaryModeClamp);", &[3], 1);
    declines("surf2Dwrite(v, s, 4, 1);", &[3], 1);
    declines("surf2Dwrite(v, s, 5, 1);", &[3, 3], 2);
    declines("surf3Dwrite(v, s, 4, 1, 1);", &[3, 3], 2);
    declines("surf1Dwrite<int>(v, s, 4);", &[3], 1);
    // no stated surface
    let r = lift_kernel_in(
        &C,
        "void k(float v, cudaSurfaceObject_t s) { surf1Dwrite(v, s, 0); }",
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    );
    assert!(
        matches!(r, Err(KernelLiftError::NotYetLifted { .. })),
        "{r:?}"
    );
}
