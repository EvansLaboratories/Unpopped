// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Surface writes** (`unpopped_convert`, ROADMAP U21): a `cudaSurfaceObject_t` parameter with `surf1Dwrite(v, s, x)` and
//! `surf2Dwrite(v, s, x, y)` and `surf3Dwrite(v, s, x, y, z)`, lifted to a plain linear store and run by `unpopped`'s launch oracle. The caller states each
//! surface's dimension and texel type. A write with a named boundary mode lifts to
//! `Stmt::SurfaceStore`, which the oracle refuses; the other forms and a read decline by name.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{Place, Stmt, SurfaceBoundary};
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
    // a dimension mismatch, a coordinate not in texel units, another form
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

fn lift(body: &str, rank: u8) -> Result<unpopped::kernel::KernelFn, KernelLiftError> {
    lift_kernel_in(
        &C,
        &format!("void k(float v, cudaSurfaceObject_t s) {{ {body} }}"),
        "k",
        &ctx(rank),
    )
}

#[test]
fn a_named_boundary_mode_lifts_to_a_surface_store_at_the_same_coordinates() {
    let calls = [
        (1, "surf1Dwrite", "3 * sizeof(float)"),
        (2, "surf2Dwrite", "1 * sizeof(float), 2"),
        (3, "surf3Dwrite", "1 * sizeof(float), 2, 1"),
    ];
    for (rank, form, at) in calls {
        for (name, want) in [
            ("cudaBoundaryModeTrap", SurfaceBoundary::Trap),
            ("cudaBoundaryModeClamp", SurfaceBoundary::Clamp),
            ("cudaBoundaryModeZero", SurfaceBoundary::Zero),
        ] {
            let k = lift(&format!("{form}(v, s, {at}, {name});"), rank).expect("lifts");
            let Some(Stmt::SurfaceStore {
                coords,
                layer: None,
                value,
                boundary,
                ..
            }) = k.body.0.last()
            else {
                panic!("{form} {name}: {:?}", k.body)
            };
            assert_eq!(boundary, &want, "{form}");
            assert_eq!(value.len(), 1);
            assert_eq!(coords.len(), usize::from(rank));
            // the control: the same call with no mode is a linear store; above rank 1 it names the same coordinates
            let plain = lift(&format!("{form}(v, s, {at});"), rank).expect("lifts");
            match plain.body.0.last() {
                Some(Stmt::Store {
                    place: Place::Logical { coords: c, .. },
                    ..
                }) if rank > 1 => assert_eq!(coords, c, "{form}"),
                Some(Stmt::Store {
                    place: Place::Raw { .. },
                    ..
                }) if rank == 1 => {}
                other => panic!("{form} with no mode: {other:?}"),
            }
        }
    }
}

#[test]
fn the_oracle_refuses_a_boundary_mode_write_by_name() {
    let k = lift("surf1Dwrite(v, s, 0 * 4, cudaBoundaryModeZero);", 1).expect("lifts");
    let mut args = vec![
        KernelArg::Float(2.5),
        KernelArg::Buffer(TypedBuffer::from_f32(&[3], &[0.0; 3])),
    ];
    let err = run_launch(&k, &mut args).expect_err("refused");
    assert!(format!("{err:?}").contains("SurfaceStore"), "{err:?}");
}

#[test]
fn a_boundary_mode_that_is_not_named_or_a_byte_offset_declines() {
    for body in [
        "surf1Dwrite(v, s, 1 * 4, cudaBoundaryModeWrap);",
        "int m = 0; surf1Dwrite(v, s, 1 * 4, m);",
        "int cudaBoundaryModeZero = 0; surf1Dwrite(v, s, 1 * 4, cudaBoundaryModeZero);",
        // `SurfaceStore` counts elements, so `x` has to say how many
        "surf1Dwrite(v, s, 4, cudaBoundaryModeClamp);",
        "surf1Dwrite(v, s, 1 * 4, cudaBoundaryModeClamp, 0);",
    ] {
        let r = lift(body, 1);
        assert!(
            matches!(r, Err(KernelLiftError::NotYetLifted { .. })),
            "{body}: {r:?}"
        );
    }
}
