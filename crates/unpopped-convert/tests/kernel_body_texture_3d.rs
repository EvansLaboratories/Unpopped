// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Three-dimensional texture reads** (`unpopped_convert`, ROADMAP U21): `tex3D<float>(t, x, y, z)` is `Stmt::Sample` over a
//! rank-3 buffer in row-major order, `x` the last dimension. Run by `unpopped`'s launch oracle against a reference written here
//! without it.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{SampleAddress, SampleFilter};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn ctx(filter: SampleFilter) -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_texture(
        "t",
        3,
        filter,
        SampleAddress::Clamp,
    )
}

/// 2 planes x 3 rows x 4 columns; each texel's value names its own position (`100 * z + 10 * y + x`).
fn volume() -> Vec<f32> {
    let mut v = Vec::new();
    for z in 0..2 {
        for y in 0..3 {
            for x in 0..4 {
                v.push((100 * z + 10 * y + x) as f32);
            }
        }
    }
    v
}

fn run(body: &str, outs: usize, filter: SampleFilter) -> Result<Vec<f32>, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("void k(float* out, cudaTextureObject_t t) {{ {body} }}"),
        "k",
        &ctx(filter),
    )?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[outs as i64], &vec![0.0; outs])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2, 3, 4], &volume())),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec().iter().map(|&v| v as f32).collect())
}

#[test]
fn a_nearest_read_takes_x_last_then_y_then_z() {
    // (x, y, z) = (3.5, 1.5, 0.5) is column 3, row 1, plane 0; the out-of-range ones clamp
    let got = run(
        "out[0] = tex3D<float>(t, 3.5f, 1.5f, 0.5f); out[1] = tex3D<float>(t, 0.5f, 2.5f, 1.5f); \
         out[2] = tex3D<float>(t, 9.0f, -4.0f, 7.0f);",
        3,
        SampleFilter::Nearest,
    )
    .expect("lifts");
    assert_eq!(got, vec![13.0, 120.0, 103.0]);
}

#[test]
fn a_linear_read_filters_all_three_axes() {
    // at a texel centre the read is that texel; halfway between two planes it is their mean
    let got = run(
        "out[0] = tex3D<float>(t, 2.5f, 1.5f, 0.5f); out[1] = tex3D<float>(t, 2.5f, 1.5f, 1.0f); \
         out[2] = tex3D<float>(t, 3.0f, 1.5f, 0.5f);",
        3,
        SampleFilter::Linear,
    )
    .expect("lifts");
    assert_eq!(got, vec![12.0, 62.0, 12.5]);
}

#[test]
fn a_three_dimensional_read_of_a_texture_stated_two_dimensional_declines() {
    let two = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_texture(
        "t",
        2,
        SampleFilter::Nearest,
        SampleAddress::Clamp,
    );
    let r = lift_kernel_in(
        &C,
        "void k(float* out, cudaTextureObject_t t) { out[0] = tex3D<float>(t, 1.0f, 1.0f, 1.0f); }",
        "k",
        &two,
    );
    assert!(
        matches!(r, Err(KernelLiftError::NotYetLifted { .. })),
        "{r:?}"
    );
}

#[test]
fn a_layered_three_dimensional_texture_declines() {
    let layered = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_layered_texture(
        "t",
        3,
        SampleFilter::Nearest,
        SampleAddress::Clamp,
    );
    let r = lift_kernel_in(
        &C,
        "void k(float* out, cudaTextureObject_t t) { out[0] = tex3D<float>(t, 1.0f, 1.0f, 1.0f); }",
        "k",
        &layered,
    );
    assert!(
        matches!(r, Err(KernelLiftError::NotYetLifted { .. })),
        "{r:?}"
    );
}
