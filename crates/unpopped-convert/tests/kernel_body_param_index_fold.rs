// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U77: the constant index of a struct parameter's array field follows C's types.** The walker folds such an index at lift
//! time and picks the element itself, so a fold that disagrees with C picks the wrong element silently. Each case here is an
//! index expression whose C value depends on a conversion, a wrap or a promotion, run through the oracle.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

/// `out[0] = (float)shape.v[<index>]` over `v = {10, 20, 30, 40}`.
fn read_at(index: &str) -> Result<f64, String> {
    let src = format!(
        "struct Dims {{ int v[4]; }};\nvoid k(float* out, Dims shape) {{ out[0] = (float)shape.v[{index}]; }}"
    );
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .map_err(|e| format!("lift: {e:?}"))?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Struct([10, 20, 30, 40].map(KernelArg::Int).into()),
    ];
    run_launch(&k, &mut args).map_err(|e| format!("run: {e:?}"))?;
    let KernelArg::Buffer(o) = &args[0] else {
        return Err("no buffer".into());
    };
    Ok(o.to_f64_vec()[0])
}

#[test]
fn a_constant_index_selects_the_element_c_selects() {
    // (index expression, the element C reads)
    let cases: &[(&str, f64)] = &[
        ("(bool)5", 20.0),
        ("(bool)256 + 1", 30.0),
        ("(0u - 1) >> 30", 40.0),
        ("~0u >> 30", 40.0),
        ("-1u / 0x40000000u", 40.0),
        ("(unsigned char)258", 30.0),
        ("(signed char)259", 40.0),
        ("(short)65537", 20.0),
        ("5 % 4", 20.0),
        ("(int)2.5f", 30.0),
        ("sizeof(int) - 1", 40.0),
        ("true + true", 30.0),
        ("!5 + 1", 20.0),
        ("(1 ? -1 : 0u) >> 30", 40.0),
        ("(1u << 31) >> 30", 30.0),
        ("0xFFFFFFFF + 3", 30.0),
        ("(-1 < 0u) + 1", 20.0),
        ("(unsigned char)200 + (unsigned char)100 - 297", 40.0),
        ("-(-2)", 30.0),
        ("(0u - 8) % 5", 40.0),
    ];
    let wrong: Vec<String> = cases
        .iter()
        .filter_map(|(index, want)| match read_at(index) {
            Ok(got) if got == *want => None,
            got => Some(format!("`{index}`: C reads {want}, got {got:?}")),
        })
        .collect();
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}
