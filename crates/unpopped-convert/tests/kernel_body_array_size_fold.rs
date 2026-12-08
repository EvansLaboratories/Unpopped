// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Local array sizes from constant locals** (U77). Oracle runs.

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

/// The last element of an array of the size C gives is in bounds, and the one past it is not.
#[test]
fn a_size_over_unsigned_constant_locals_is_the_c_value() {
    let mut wrong = Vec::new();
    for (size, want) in [
        ("(a - b) > 0u ? 8 : 4", 8),
        ("(a - b) >> 29", 7),
        ("(a - b) / 536870912u", 7),
        ("((a - b) >> 29) + 1", 8),
        ("~a >> 29", 7),
        ("(a * c) > 7u ? 8 : 4", 4),
        ("-a > 0u ? 8 : 4", 8),
    ] {
        for (last, in_bounds) in [(want - 1, true), (want, false)] {
            let src = format!(
                "void k(float* out) {{ const unsigned a = 3; const unsigned b = 5; const unsigned c = 1431655766; float s[{size}]; s[{last}] = 1.0f; out[0] = s[{last}]; }}"
            );
            let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
            let got = match lift_kernel_in(&C, &src, "k", &ctx) {
                Err(e) => format!("declined {e:?}"),
                Ok(k) => {
                    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[9.0]))];
                    match run_launch(&k, &mut args) {
                        Ok(_) if in_bounds => continue,
                        Err(_) if !in_bounds => continue,
                        r => format!("{r:?}"),
                    }
                }
            };
            wrong.push(format!("{size} at {last}: {got}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
