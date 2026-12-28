// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the texture read lift (round 70): the descriptions and parameter spellings it declines, the argument counts,
//! integer coordinates, a spaced texel argument and a narrow texel used in arithmetic.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{KernelFn, SampleAddress, SampleFilter};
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

fn launch() -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn plain(rank: u8) -> LiftContext {
    launch().with_texture("t", rank, SampleFilter::Nearest, SampleAddress::Clamp)
}

fn layered(rank: u8) -> LiftContext {
    launch().with_layered_texture("t", rank, SampleFilter::Nearest, SampleAddress::Clamp)
}

fn lift(ctx: &LiftContext, param: &str, body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("void k(float* out, float d, {param}) {{ {body} }}");
    lift_kernel_in(&C, &src, "k", ctx)
}

/// The text of the decline.
fn decline(ctx: &LiftContext, param: &str, body: &str) -> String {
    match lift(ctx, param, body) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => construct,
        other => panic!("{param} {body}: expected a decline, got {other:?}"),
    }
}

/// `out[0]` after `body` reads a 1D texture of the `F32` values 10, 20, 30, 40 stored as `texel`.
fn read(texel: ElementKind, bytes: Vec<u8>, body: &str) -> f64 {
    let ctx = plain(1).with_texture_texels("t", texel);
    let k = lift(&ctx, "cudaTextureObject_t t", body).unwrap_or_else(|e| panic!("{body}: {e}"));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Float(0.0),
        KernelArg::Buffer(TypedBuffer::new(texel, vec![4], vec![1], bytes)),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()[0]
}

fn floats() -> Vec<u8> {
    [10.0f32, 20.0, 30.0, 40.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

#[test]
fn an_integer_coordinate_and_a_spaced_texel_argument_read_the_texel() {
    let got = read(ElementKind::F32, floats(), "out[0] = tex1D <float >(t, 2);");
    assert_eq!(got, 30.0);
}

#[test]
fn a_narrow_texel_adds_as_a_float() {
    // F16 1.0 is 0x3C00; adding 2^-20 is exact in F32 and lost in F16
    let ones = [0x3C00u16; 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let body = "out[0] = (tex1Dfetch<float>(t, 1) + 0.00000095367431640625f) - 1.0f;";
    assert_eq!(read(ElementKind::F16, ones, body), 2f64.powi(-20));
}

#[test]
fn a_description_the_lift_cannot_take_declines() {
    let param = "cudaTextureObject_t t";
    assert!(lift(&plain(3), param, "").is_ok(), "the control");
    assert!(decline(&layered(3), param, "").contains("layered and three-dimensional"));
    for rank in [0, 4] {
        let why = decline(&plain(rank), param, "");
        assert!(why.contains("one to three only"), "{rank}: {why}");
    }
    let bools = plain(1).with_texture_texels("t", ElementKind::Bool);
    assert!(decline(&bools, param, "").contains("texels"));
}

#[test]
fn a_const_parameter_lifts_and_a_pointer_to_one_declines() {
    let body = "out[0] = tex1Dfetch<float>(t, 0);";
    assert!(lift(&plain(1), "const cudaTextureObject_t t", body).is_ok());
    let why = decline(&plain(1), "cudaTextureObject_t *t", "");
    assert!(why.contains("not a plain name"), "{why}");
}

#[test]
fn a_wrong_argument_count_or_a_floating_layer_declines() {
    let param = "cudaTextureObject_t t";
    let why = decline(&plain(1), param, "out[0] = tex1D<float>(t, 1.0f, 2.0f);");
    assert!(why.contains("with 3 argument(s)"), "{why}");
    let why = decline(
        &layered(1),
        param,
        "out[0] = tex1DLayered<float>(t, 1.0f, d);",
    );
    assert!(why.contains("floating-point texture layer"), "{why}");
}
