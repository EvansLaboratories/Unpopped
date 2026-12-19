// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A written template argument that is a file-scope constant or arithmetic over one** (ROADMAP U19): `put<SCALE * 2>(y, x)` with
//! the type parameter left to deduction, and the body naming it in another call's `<...>` (so the walker, not the source
//! rewrite, binds the arguments). Oracle runs.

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

fn lift(call: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(
        &C,
        &format!(
            "constexpr int SCALE = 3; template <typename T> constexpr int width() {{ return sizeof(T); }} \
             template <int B, typename T> void put(T* y, const T* x) {{ y[0] = x[0] * B * width<T>(); }} \
             void k(float* out, const float* in) {{ {call}(out, in); }}"
        ),
        "k",
        LaunchShape::new([1, 1, 1], [1, 1, 1]),
    )
}

fn run(k: &KernelFn) -> f64 {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[2.0])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("not a buffer")
    };
    o.to_f64_vec()[0]
}

#[test]
fn a_named_constant_and_arithmetic_over_it_are_written_arguments() {
    for (call, want) in [
        ("put<4>", 32.0),
        ("put<SCALE>", 24.0),
        ("put<SCALE * 2 + 1>", 56.0),
    ] {
        let k = lift(call).unwrap_or_else(|e| panic!("{call}: {e:?}"));
        assert_eq!(run(&k), want, "{call}");
    }
}

#[test]
fn a_name_that_is_not_a_constant_declines_by_name() {
    let e = lift("put<NOPE>").expect_err("an unknown name is not an argument");
    assert!(format!("{e:?}").contains("NOPE"), "{e:?}");
}
