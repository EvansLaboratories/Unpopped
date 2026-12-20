// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Texture reads** (`unpopped_convert`, ROADMAP U21 slice 1): a `cudaTextureObject_t` parameter with `tex1Dfetch<float>`,
//! `tex1D<float>` and `tex2D<float>`, run by `unpopped`'s launch oracle against a reference written here without it. The
//! caller states each texture's dimension, filter and address mode; only clamp lifts.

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

fn launch() -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn textured(rank: u8, filter: SampleFilter, address: SampleAddress) -> LiftContext {
    launch().with_texture("t", rank, filter, address)
}

/// The `outs` floats the kernel `body` writes, reading texture `t` of `shape` holding `texels`.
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

/// The texels one dimension reads, as (index, weight), clamped.
fn taps(c: f32, n: i64, linear: bool) -> Vec<(i64, f32)> {
    let at = |i: i64| i.clamp(0, n - 1);
    if !linear {
        return vec![(at(c.floor() as i64), 1.0)];
    }
    let u = c - 0.5;
    let low = u.floor();
    let t = u - low;
    let i = low as i64;
    vec![(at(i), 1.0 - t), (at(i + 1), t)]
}

fn sum(terms: impl Iterator<Item = f32>) -> f32 {
    terms.reduce(|a, b| a + b).expect("a tap")
}

/// A sample at `coords` (in the buffer's own coordinate order, rank 1 or 2), summed in ascending tap order.
fn reference(shape: &[i64], texels: &[f32], coords: &[f32], linear: bool) -> f32 {
    let axes: Vec<_> = coords
        .iter()
        .zip(shape)
        .map(|(&c, &n)| taps(c, n, linear))
        .collect();
    if let [only] = axes.as_slice() {
        return sum(only.iter().map(|&(i, w)| texels[i as usize] * w));
    }
    let cols = shape[1];
    sum(axes[0].iter().map(|&(row, wr)| {
        let inner = sum(axes[1]
            .iter()
            .map(|&(col, wc)| texels[(row * cols + col) as usize] * wc));
        inner * wr
    }))
}

fn same(got: &[f32], want: &[f32]) {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(got), bits(want), "{got:?} vs {want:?}");
}

const ROW: [f32; 4] = [10.0, 20.0, 30.0, 45.0];
const GRID: [f32; 12] = [
    1.0, 2.5, 4.0, 8.0, 16.0, 11.0, 7.0, 3.0, 5.0, 13.0, 9.0, 21.0,
];
const XS: [f32; 10] = [-1.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.3, 3.5, 3.99, 5.0];
const XYS: [(f32, f32); 7] = [
    (0.5, 0.5),
    (1.25, 0.75),
    (3.9, 2.9),
    (-1.0, -1.0),
    (5.0, 1.5),
    (2.0, 1.0),
    (0.1, 2.6),
];

fn one_d_body(form: &str) -> String {
    XS.iter()
        .enumerate()
        .map(|(k, c)| format!("out[{k}] = {form}<float>(t, {c:?}f);"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn a_one_dimensional_read_matches_the_reference() {
    for (filter, linear) in [(SampleFilter::Nearest, false), (SampleFilter::Linear, true)] {
        let got = run(
            &one_d_body("tex1D"),
            XS.len(),
            (&[4], &ROW),
            &textured(1, filter, SampleAddress::Clamp),
        )
        .expect("lifts");
        let want: Vec<f32> = XS
            .iter()
            .map(|&c| reference(&[4], &ROW, &[c], linear))
            .collect();
        same(&got, &want);
    }
}

#[test]
fn the_filter_changes_the_value() {
    let at = |filter| {
        run(
            "out[0] = tex1D<float>(t, 1.25f);",
            1,
            (&[4], &ROW),
            &textured(1, filter, SampleAddress::Clamp),
        )
        .expect("lifts")[0]
    };
    assert_eq!(at(SampleFilter::Nearest), 20.0);
    assert_eq!(at(SampleFilter::Linear), 0.25f32 * 10.0 + 0.75f32 * 20.0);
}

#[test]
fn a_two_dimensional_read_takes_x_as_the_last_dimension() {
    let body = XYS
        .iter()
        .enumerate()
        .map(|(k, (x, y))| format!("out[{k}] = tex2D<float>(t, {x:?}f, {y:?}f);"))
        .collect::<Vec<_>>()
        .join(" ");
    for (filter, linear) in [(SampleFilter::Nearest, false), (SampleFilter::Linear, true)] {
        let got = run(
            &body,
            XYS.len(),
            (&[3, 4], &GRID),
            &textured(2, filter, SampleAddress::Clamp),
        )
        .expect("lifts");
        let want: Vec<f32> = XYS
            .iter()
            .map(|&(x, y)| reference(&[3, 4], &GRID, &[y, x], linear))
            .collect();
        same(&got, &want);
    }
}

#[test]
fn a_fetch_is_a_plain_indexed_read() {
    let ctx = textured(1, SampleFilter::Linear, SampleAddress::Clamp);
    let fetched = run(
        "out[0] = tex1Dfetch<float>(t, 2); out[1] = tex1Dfetch<float>(t, 0); out[2] = tex1Dfetch<float>(t, 3);",
        3,
        (&[4], &ROW),
        &ctx,
    )
    .expect("lifts");
    same(&fetched, &[ROW[2], ROW[0], ROW[3]]);
    // the control: the same indices through an ordinary pointer
    let kernel = lift_kernel_in(
        &C,
        "void k(float* out, const float* t) { out[0] = t[2]; out[1] = t[0]; out[2] = t[3]; }",
        "k",
        &launch(),
    )
    .expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[3], &[0.0; 3])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &ROW)),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    let plain: Vec<f32> = o.to_f64_vec().iter().map(|&v| v as f32).collect();
    same(&fetched, &plain);
}

fn declines(body: &str, ctx: &LiftContext) {
    let r = run(body, 1, (&[3, 4], &GRID), ctx);
    assert!(
        matches!(r, Err(KernelLiftError::NotYetLifted { .. })),
        "{body}: {r:?}"
    );
}

#[test]
fn every_other_form_declines_by_name() {
    let one = textured(1, SampleFilter::Linear, SampleAddress::Clamp);
    let two = textured(2, SampleFilter::Linear, SampleAddress::Clamp);
    // no stated mode
    declines("out[0] = tex1D<float>(t, 1.0f);", &launch());
    // an address mode other than clamp, and a dimension other than one to three (a rank-3 texture read by `tex1D`)
    declines(
        "out[0] = tex1D<float>(t, 1.0f);",
        &textured(1, SampleFilter::Linear, SampleAddress::Wrap),
    );
    declines(
        "out[0] = tex1D<float>(t, 1.0f);",
        &textured(3, SampleFilter::Linear, SampleAddress::Clamp),
    );
    // another element type, another form, another argument count, another dimension
    declines("out[0] = tex1D<int>(t, 1.0f);", &one);
    declines("out[0] = tex3D<float>(t, 1.0f, 1.0f, 1.0f);", &one);
    declines("out[0] = tex2DLod<float>(t, 1.0f, 1.0f, 0.0f);", &two);
    declines("out[0] = tex2D<float>(t, 1.0f);", &two);
    declines("out[0] = tex1D<float>(t, 1.0f);", &two);
    declines("out[0] = tex2D<float>(t, 1.0f, 1.0f);", &one);
    // a floating-point fetch index, and a read of something that is not a texture
    declines("out[0] = tex1Dfetch<float>(t, 1.5f);", &one);
    declines("out[0] = tex1D<float>(out, 1.0f);", &one);
}
