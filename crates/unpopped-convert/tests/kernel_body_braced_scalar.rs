// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19 census wall: a braced scalar `uint8_t{1}`** (Baracuda's bool `and`/`or`/`xor` functors). It is the conversion of its one
//! element, or zero when empty. Oracle runs against C's values.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!(
        "using Acc = int; struct Pair {{ float a; float b; }};\nvoid k(float* out, const float* in) {{ {body} }}"
    );
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn the_element_is_converted_and_empty_braces_are_zero() {
    let k = lift(
        "out[0] = uint8_t{1}; out[1] = (in[0] > 0.0f) ? uint8_t{1} : uint8_t{0}; out[2] = float{}; \
         out[3] = float{in[1]}; out[4] = (float)Acc{3}; out[5] = (float)(bool{in[0]} + bool{});",
    )
    .expect("lifts (was a decline)");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[6], &[9.0; 6])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[7.9, -2.5])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec(), [1.0, 1.0, 0.0, -2.5, 3.0, 1.0]);
}

#[test]
fn a_struct_or_several_elements_decline() {
    for body in [
        "out[0] = Pair{1.0f, 2.0f};",
        "out[0] = float{1.0f, 2.0f};",
        "out[0] = float{{1.0f}};",
    ] {
        match lift(body) {
            Err(KernelLiftError::NotYetLifted { .. }) => {}
            other => panic!("{body}: expected a decline, got {other:?}"),
        }
    }
}
