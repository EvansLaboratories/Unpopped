// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Layered texture reads** (`unpopped_convert`, ROADMAP U21): `tex1DLayered<float>(t, x, layer)` and
//! `tex2DLayered<float>(t, x, y, layer)` on a texture the caller states as layered. The buffer's first dimension is the layer; a
//! layer outside it is clamped and never filtered. Run by `unpopped`'s launch oracle against a reference written here without it.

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

fn layered(rank: u8, filter: SampleFilter) -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_layered_texture(
        "t",
        rank,
        filter,
        SampleAddress::Clamp,
    )
}

fn run(
    body: &str,
    outs: usize,
    (shape, texels): (&[i64], &[f32]),
    ctx: &LiftContext,
) -> Result<Vec<f32>, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("void k(float* out, cudaTextureObject_t t) {{ {body} }}"),
        "k",
        ctx,
    )?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[outs as i64], &vec![0.0; outs])),
        KernelArg::Buffer(TypedBuffer::from_f32(shape, texels)),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec().iter().map(|&v| v as f32).collect())
}

/// Three layers of four texels.
const LAYERS: [f32; 12] = [
    10.0, 20.0, 30.0, 45.0, 1.0, 2.0, 4.0, 8.0, -5.0, 0.5, 7.0, 9.0,
];
/// Two layers of a 2x3 grid.
const GRID: [f32; 12] = [
    1.0, 2.5, 4.0, 8.0, 16.0, 11.0, 7.0, 3.0, 5.0, 13.0, 9.0, 21.0,
];

/// The nearest texel of a row of `LAYERS`, coordinate and layer both clamped.
fn nearest(x: f32, layer: i32) -> f32 {
    let l = layer.clamp(0, 2) as usize;
    let i = (x.floor() as i64).clamp(0, 3) as usize;
    LAYERS[l * 4 + i]
}

#[test]
fn a_one_dimensional_layered_read_picks_the_layer_and_clamps_it() {
    let reads = [
        (0.5f32, 0),
        (2.9, 1),
        (1.0, 2),
        (3.5, -1),
        (0.0, 7),
        (-2.0, 2),
    ];
    let body = reads
        .iter()
        .enumerate()
        .map(|(k, (x, l))| format!("out[{k}] = tex1DLayered<float>(t, {x:?}f, {l});"))
        .collect::<Vec<_>>()
        .join(" ");
    let got = run(
        &body,
        reads.len(),
        (&[3, 4], &LAYERS),
        &layered(1, SampleFilter::Nearest),
    )
    .expect("lifts");
    let want: Vec<f32> = reads.iter().map(|&(x, l)| nearest(x, l)).collect();
    assert_eq!(got, want);
}

#[test]
fn a_linear_layered_read_filters_the_coordinate_and_not_the_layer() {
    let got = run(
        "out[0] = tex1DLayered<float>(t, 1.25f, 1);",
        1,
        (&[3, 4], &LAYERS),
        &layered(1, SampleFilter::Linear),
    )
    .expect("lifts")[0];
    // x = 1.25 sits between texel 0 (weight 0.25) and texel 1 (weight 0.75) of layer 1
    assert_eq!(got, 1.0f32 * 0.25 + 2.0f32 * 0.75);
}

#[test]
fn a_two_dimensional_layered_read_takes_x_last_then_the_layer() {
    // layer 1, row 1 (y = 1.5), column 2 (x = 2.5): GRID[6 + 1 * 3 + 2]: each layer is 2 rows x 3 columns
    let got = run(
        "out[0] = tex2DLayered<float>(t, 2.5f, 1.5f, 1); out[1] = tex2DLayered<float>(t, 0.5f, 0.5f, 0);",
        2,
        (&[2, 2, 3], &GRID),
        &layered(2, SampleFilter::Nearest),
    )
    .expect("lifts");
    assert_eq!(got, vec![GRID[6 + 3 + 2], GRID[0]]);
}

#[test]
fn a_layered_read_of_a_texture_not_stated_layered_declines() {
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_texture(
        "t",
        1,
        SampleFilter::Nearest,
        SampleAddress::Clamp,
    );
    let err = run(
        "out[0] = tex1DLayered<float>(t, 0.5f, 0);",
        1,
        (&[4], &LAYERS[..4]),
        &ctx,
    )
    .expect_err("declines");
    assert!(format!("{err:?}").contains("tex1DLayered"), "{err:?}");
}

#[test]
fn a_plain_read_of_a_layered_texture_declines() {
    let err = run(
        "out[0] = tex1D<float>(t, 0.5f);",
        1,
        (&[3, 4], &LAYERS),
        &layered(1, SampleFilter::Nearest),
    )
    .expect_err("declines");
    assert!(format!("{err:?}").contains("layered"), "{err:?}");
}
