// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the surface write lift (round 69): the ranks and texel types it takes, the parameter spellings, the ways a texel
//! coordinate is written, and the declines named for each.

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

fn lift(
    src: &str,
    rank: u8,
    texel: ElementKind,
) -> Result<unpopped::kernel::KernelFn, KernelLiftError> {
    let ctx =
        LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_surface("s", rank, texel);
    lift_kernel_in(&C, src, "k", &ctx)
}

/// The text of the decline `body` draws on an `F32` surface of `rank`.
fn decline(body: &str, rank: u8) -> String {
    let src = format!("void k(float v, float d, cudaSurfaceObject_t s) {{ {body} }}");
    match lift(&src, rank, ElementKind::F32) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => construct,
        other => panic!("{body}: expected a decline, got {other:?}"),
    }
}

/// The floats of a surface of `shape` after `src` ran, starting from zeros, `v` = 2.5.
fn run(src: &str, shape: &[i64], rank: u8) -> Vec<f64> {
    let k = lift(src, rank, ElementKind::F32).unwrap_or_else(|e| panic!("{src}: {e}"));
    let n: i64 = shape.iter().product();
    let mut args = vec![
        KernelArg::Float(2.5),
        KernelArg::Buffer(TypedBuffer::from_f32(shape, &vec![0.0; n as usize])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[1] else {
        panic!("a buffer")
    };
    o.to_f64_vec()
}

#[test]
fn a_const_parameter_an_explicit_texel_type_and_either_coordinate_order_store() {
    let src = "void k(float v, const cudaSurfaceObject_t s) { surf2Dwrite<float>(v, s, ((sizeof(float) * 1)), 1); \
               surf2Dwrite(v * 2.0f, s, (4 * 0), 0); }";
    assert_eq!(run(src, &[2, 2], 2), [5.0, 0.0, 0.0, 2.5]);
}

#[test]
fn an_integer_value_is_converted_to_the_texel_type() {
    let src = "void k(float v, cudaSurfaceObject_t s) { surf1Dwrite((int)(v * 2.0f), s, 0); }";
    assert_eq!(run(src, &[1], 1), [5.0]);
}

#[test]
fn every_other_surface_form_declines_as_another_form() {
    for form in [
        "surf1DLayeredwrite",
        "surf2DLayeredwrite",
        "surfCubemapwrite",
        "surfCubemapLayeredwrite",
        "surf1Dread",
        "surf2Dread",
        "surf3Dread",
        "surf1DLayeredread",
        "surf2DLayeredread",
        "surfCubemapread",
        "surfCubemapLayeredread",
    ] {
        let why = decline(&format!("{form}(v, s, 0);"), 1);
        assert!(why.contains("a surface form other than"), "{form}: {why}");
    }
}

#[test]
fn a_rank_or_texel_type_the_store_cannot_take_declines() {
    let src = "void k(float v, cudaSurfaceObject_t s) { }";
    for rank in [0, 4] {
        assert!(lift(src, rank, ElementKind::F32).is_err(), "rank {rank}");
    }
    assert!(lift(src, 3, ElementKind::F32).is_ok(), "the control");
    assert!(lift(src, 1, ElementKind::Bool).is_err(), "bool texels");
}

#[test]
fn a_pointer_to_a_surface_object_is_not_a_surface() {
    let src = "void k(float v, cudaSurfaceObject_t *s) { }";
    match lift(src, 1, ElementKind::F32) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains("not a plain name"), "{construct}");
        }
        other => panic!("expected a decline, got {other:?}"),
    }
}

#[test]
fn a_floating_point_offset_or_outer_coordinate_declines() {
    for (body, rank, want) in [
        (
            "surf1Dwrite(v, s, d);",
            1,
            "floating-point surface byte offset",
        ),
        (
            "surf2Dwrite(v, s, 0 * 4, d);",
            2,
            "floating-point surface coordinate",
        ),
        (
            "surf2Dwrite(v, s, d * 4, 0);",
            2,
            "floating-point surface coordinate",
        ),
        ("surf1Dwrite(v, s);", 1, "with 2 argument(s)"),
        ("surf2Dwrite(v, s, 0 + 4, 0);", 2, "i * sizeof(T)"),
        ("surf1Dwrite(v, v, 0);", 1, "other than a surface parameter"),
    ] {
        let why = decline(body, rank);
        assert!(why.contains(want), "{body}: {why}");
    }
}

#[test]
fn a_space_before_the_texel_argument_still_names_the_form() {
    let src = "void k(float v, cudaSurfaceObject_t s) { surf1Dwrite <float>(v, s, 0); }";
    assert_eq!(run(src, &[1], 1), [2.5]);
}

#[test]
fn a_surface_of_more_dimensions_or_another_texel_size_declines() {
    let why = decline("surf1Dwrite(v, s, 0);", 2);
    assert!(why.contains("on a surface of 2 dimension(s)"), "{why}");
    let why = decline("surf2Dwrite(v, s, 1 * sizeof(double), 0);", 2);
    assert!(why.contains("i * sizeof(T)"), "{why}");
}
