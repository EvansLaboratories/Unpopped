// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Integer texels** (`unpopped_convert`, ROADMAP U21): `tex1Dfetch<T>` of a texture the caller states holds `T` texels is an
//! indexed load that returns the texel as it is. Any other read of an integer texture declines by name.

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

fn lift(
    body: &str,
    texel: ElementKind,
    ctype: &str,
) -> Result<unpopped::kernel::KernelFn, KernelLiftError> {
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .with_texture("t", 1, SampleFilter::Nearest, SampleAddress::Clamp)
        .with_texture_texels("t", texel);
    lift_kernel_in(
        &C,
        &format!("void k({ctype}* out, cudaTextureObject_t t) {{ {body} }}"),
        "k",
        &ctx,
    )
}

/// Reads texel 1 and 3 of a four-texel texture through `tex1Dfetch<ctype>` and returns the output buffer as `f64`.
fn fetch(texel: ElementKind, ctype: &str, texels: Vec<u8>) -> Vec<f64> {
    let kernel = lift(
        &format!("out[0] = tex1Dfetch<{ctype}>(t, 1); out[1] = tex1Dfetch<{ctype}>(t, 3);"),
        texel,
        ctype,
    )
    .unwrap_or_else(|e| panic!("{texel:?}: {e:?}"));
    let zeros = vec![0u8; 2 * texel.byte_size_or_panic()];
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::new(texel, vec![2], vec![1], zeros)),
        KernelArg::Buffer(TypedBuffer::new(texel, vec![4], vec![1], texels)),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()
}

trait ByteSize {
    fn byte_size_or_panic(self) -> usize;
}

impl ByteSize for ElementKind {
    fn byte_size_or_panic(self) -> usize {
        match self {
            ElementKind::I8 | ElementKind::U8 => 1,
            ElementKind::I16 | ElementKind::U16 => 2,
            _ => 4,
        }
    }
}

#[test]
fn an_integer_fetch_returns_the_texel_as_it_is() {
    let le = |v: &[i64], w: usize| -> Vec<u8> {
        v.iter()
            .flat_map(|x| x.to_le_bytes()[..w].to_vec())
            .collect()
    };
    let cases: [(ElementKind, &str, usize, [i64; 4]); 6] = [
        (ElementKind::I8, "signed char", 1, [0, -7, 0, 100]),
        (ElementKind::U8, "unsigned char", 1, [0, 200, 0, 255]),
        (ElementKind::I16, "short", 2, [0, -300, 0, 32767]),
        (ElementKind::U16, "unsigned short", 2, [0, 40000, 0, 65535]),
        (ElementKind::I32, "int", 4, [0, -70000, 0, 2_000_000_000]),
        (
            ElementKind::U32,
            "unsigned int",
            4,
            [0, 3_000_000_000, 0, 7],
        ),
    ];
    for (texel, ctype, w, v) in cases {
        let got = fetch(texel, ctype, le(&v, w));
        assert_eq!(got, vec![v[1] as f64, v[3] as f64], "{texel:?}");
    }
}

#[test]
fn every_other_read_of_an_integer_texture_declines_by_name() {
    for (body, want) in [
        ("out[0] = tex1Dfetch<float>(t, 1);", "not a widening"),
        ("out[0] = tex1D<int>(t, 1.0f);", "tex1Dfetch"),
        ("out[0] = tex1Dfetch<unsigned int>(t, 1);", "tex1Dfetch"),
        ("out[0] = tex1Dfetch<long long>(t, 1);", "other than"),
    ] {
        let err = lift(body, ElementKind::I32, "int").expect_err(body);
        assert!(format!("{err:?}").contains(want), "{body}: {err:?}");
    }
}
