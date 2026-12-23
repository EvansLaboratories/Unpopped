// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Texel element types** (`unpopped_convert`, ROADMAP U21): a texture the caller states holds `F16`, `Bf16`, `Fp8E4M3FN` or
//! `Fp8E5M2` texels is read as `float` (`tex1D<float>`, `tex2D<float>`, `tex1Dfetch<float>`): each texel widens to `F32`
//! exactly. A `float` read of an integer texel type declines by name (the source would read a normalised float, which is not a widening); the integer read is `kernel_body_texture_int.rs`.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{SampleAddress, SampleFilter};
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

fn ctx(texel: ElementKind, filter: SampleFilter) -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .with_texture("t", 1, filter, SampleAddress::Clamp)
        .with_texture_texels("t", texel)
}

/// `TEXELS` stored as `texel`, written by hand from each format's own layout (each value is exact in all four).
fn texel_bytes(texel: ElementKind) -> Vec<u8> {
    match texel {
        ElementKind::F16 => [0x3800u16, 0x3E00, 0xC000, 0x4400]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        ElementKind::Bf16 => [0x3F00u16, 0x3FC0, 0xC000, 0x4080]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        ElementKind::Fp8E4M3FN => vec![0x30, 0x3C, 0xC0, 0x48],
        ElementKind::Fp8E5M2 => vec![0x38, 0x3E, 0xC0, 0x44],
        _ => TEXELS.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// The floats `body` writes, reading texture `t` of the values in `TEXELS` stored as `texel`.
fn run(body: &str, texel: ElementKind, filter: SampleFilter) -> Result<Vec<f32>, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("void k(float* out, cudaTextureObject_t t) {{ {body} }}"),
        "k",
        &ctx(texel, filter),
    )?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.0; 2])),
        KernelArg::Buffer(TypedBuffer::new(
            texel,
            vec![4],
            vec![1],
            texel_bytes(texel),
        )),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec().iter().map(|&v| v as f32).collect())
}

// values every narrow float below holds exactly
const TEXELS: [f32; 4] = [0.5, 1.5, -2.0, 4.0];

#[test]
fn a_narrow_float_texel_widens_exactly_through_a_fetch_and_a_sample() {
    for texel in [
        ElementKind::F16,
        ElementKind::Bf16,
        ElementKind::Fp8E4M3FN,
        ElementKind::Fp8E5M2,
    ] {
        let got = run(
            "out[0] = tex1Dfetch<float>(t, 1); out[1] = tex1D<float>(t, 2.5f);",
            texel,
            SampleFilter::Nearest,
        )
        .unwrap_or_else(|e| panic!("{texel:?}: {e:?}"));
        assert_eq!(got, vec![1.5, -2.0], "{texel:?}");
    }
}

#[test]
fn a_linear_sample_of_narrow_texels_filters_in_f32() {
    let got = run(
        "out[0] = tex1D<float>(t, 1.0f);",
        ElementKind::F16,
        SampleFilter::Linear,
    )
    .expect("lifts")[0];
    // x = 1.0 is halfway between texel 0 and texel 1
    assert_eq!(got, 0.5f32 * 0.5 + 1.5f32 * 0.5);
}

#[test]
fn an_integer_texel_declines_by_name() {
    let err = run(
        "out[0] = tex1Dfetch<float>(t, 1);",
        ElementKind::I16,
        SampleFilter::Nearest,
    )
    .expect_err("declines");
    assert!(format!("{err:?}").contains("not a widening"), "{err:?}");
}
