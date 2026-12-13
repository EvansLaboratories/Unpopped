// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`#if` over macros that are not integers** (`unpopped_convert`): `defined`, `#ifdef` and `#ifndef` are true for every macro
//! that was defined, whatever its body, as in C (ROADMAP U77). A condition that needs the value of such a macro declines.

use unpopped::exec::LaunchShape;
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

/// The `int` a kernel stores when `prelude` defines its macros and `body` sets `c`.
fn run(prelude: &str, body: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("{prelude}\nvoid k(int* out) {{\nint c = 4;\n{body}\nout[0] = c;\n}}"),
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )?;
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_i32(&[1], &[0]))];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec()[0] as i32)
}

#[test]
fn a_macro_with_any_body_is_defined() {
    for prelude in [
        "#define M 1 + 1",
        "#define M some_name",
        "#define M(x) ((x) + 1)",
        "#define M __inline__ __device__",
    ] {
        for (directive, want) in [
            ("#if defined(M)\nc = 1;\n#else\nc = 2;\n#endif", 1),
            ("#ifdef M\nc = 1;\n#else\nc = 2;\n#endif", 1),
            ("#ifndef M\nc = 1;\n#else\nc = 2;\n#endif", 2),
            ("#if 0\n#elif defined M\nc = 3;\n#endif", 3),
        ] {
            assert_eq!(
                run(prelude, directive).expect("lifts"),
                want,
                "{prelude} / {directive}"
            );
        }
        assert_eq!(
            run(&format!("{prelude}\n#undef M"), "#ifdef M\nc = 1;\n#endif").expect("lifts"),
            4,
            "{prelude}"
        );
    }
}

#[test]
fn a_condition_that_needs_the_value_declines() {
    for prelude in ["#define M 1 + 1", "#define M some_name"] {
        let got = run(prelude, "#if M > 1\nc = 1;\n#endif");
        assert!(got.is_err(), "{prelude}: {got:?}");
    }
}
