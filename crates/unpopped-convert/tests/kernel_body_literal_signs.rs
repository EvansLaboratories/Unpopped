// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Signed literals and enumerator initialisers** have C's values (U77). Oracle runs.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn run(src: &str) -> Result<f32, String> {
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let k = lift_kernel_in(&C, src, "k", &ctx).map_err(|e| format!("declined {e:?}"))?;
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[9.0]))];
    run_launch(&k, &mut args).map_err(|e| format!("{e:?}"))?;
    let KernelArg::Buffer(b) = &args[0] else {
        return Err("not a buffer".into());
    };
    Ok(f32::from_le_bytes([
        b.bytes[0], b.bytes[1], b.bytes[2], b.bytes[3],
    ]))
}

fn check(cases: &[(String, f32)]) {
    let wrong: Vec<String> = cases
        .iter()
        .filter_map(|(src, want)| {
            let got = run(src);
            (got != Ok(*want)).then(|| format!("{src}: {got:?}, want {want}"))
        })
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_signed_literal_is_the_negation_of_the_typed_literal() {
    let cases: Vec<(String, f32)> = [
        ("-1u >> 29", 7.0),
        ("-3u >> 29", 7.0),
        ("-0x10", -16.0),
        ("~0u", 4_294_967_300.0),
        ("-2147483648 - 1", -2_147_483_649.0),
    ]
    .iter()
    .map(|(e, v)| (format!("void k(float* out) {{ out[0] = ({e}); }}"), *v))
    .collect();
    check(&cases);
}

#[test]
fn an_enumerator_initialiser_wraps_at_its_type() {
    let cases: Vec<(String, f32)> = [
        ("~0u", 4_294_967_300.0),
        ("0u - 1", 4_294_967_300.0),
        ("-1u", 4_294_967_300.0),
        ("~0u | 0", 4_294_967_300.0),
        ("0xffffffffu + 1", 0.0),
        ("-0x10", -16.0),
    ]
    .iter()
    .map(|(e, v)| {
        (
            format!(
                "enum E : long long {{ A = {e} }}; void k(float* out) {{ out[0] = (float)A; }}"
            ),
            *v,
        )
    })
    .collect();
    check(&cases);
}
