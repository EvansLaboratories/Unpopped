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

#[test]
fn equality_binds_looser_than_a_relational_comparison() {
    // the values are MSVC's: `1 == 2 < 3` is `1 == (2 < 3)`
    for (condition, want) in [("1 == 2 < 3", 1), ("0 == 0 > 1", 1), ("2 > 1 != 1", 4)] {
        let got = run("", &format!("#if {condition}\nc = 1;\n#endif"));
        assert_eq!(got.expect("lifts"), want, "{condition}");
    }
}

#[test]
fn an_unsigned_condition_that_goes_below_zero_declines() {
    for (prelude, condition) in [
        ("", "-1 > 0u"),
        ("", "0u - 1 > 0"),
        ("#define M (-2)", "M > 0u"),
    ] {
        let got = run(prelude, &format!("#if {condition}\nc = 1;\n#endif"));
        assert!(got.is_err(), "{prelude} / {condition}: {got:?}");
    }
    assert_eq!(run("", "#if 2u > 1\nc = 1;\n#endif").expect("lifts"), 1);
}

#[test]
fn a_macro_computed_from_a_redefined_macro_is_not_stale() {
    let prelude = "#define A 3\n#define B (A * 2)\n#define D (B + 1)";
    assert_eq!(run(prelude, "c = B + D;").expect("lifts"), 13);
    for body in [
        "#undef A\n#define A 7\nc = B;",
        "#undef A\nc = B;",
        "#undef A\n#define A 7\nc = D;",
        "#undef A\n#define A 7\n#if B == 6\nc = 1;\n#endif",
    ] {
        let got = run(prelude, body);
        assert!(got.is_err(), "{body}: {got:?}");
    }
}

#[test]
fn hex_and_bit_operators_in_macros_follow_c() {
    // the values are MSVC's
    for (prelude, body, want) in [
        ("#define M 0x10", "c = M + 1;", 17),
        ("#define M 0X7fffffff", "c = M / 1000000;", 2147),
        ("#define M (0xF0 >> 4)", "c = M;", 15),
        ("#define M (1 << 3)", "c = M * 2;", 16),
        ("#define M (~0)", "c = M;", -1),
        ("#define M (6 & 3 | 8 ^ 1)", "c = M;", 11),
        ("#define M (1 + 2 << 3)", "c = M;", 24),
        ("#define M 010", "c = M;", 8),
        ("#define M 0x10", "#if M == 16\nc = 1;\n#endif", 1),
        (
            "#define M 4",
            "#if (M & 5) == 4 && M << 1 > 7\nc = 1;\n#endif",
            1,
        ),
        ("#define M 4", "#if M & 5 == 4\nc = 1;\n#endif", 4),
        ("#define M 1", "#if (M << 31) > 0\nc = 1;\n#endif", 1),
        ("#define M 1", "#if ~M == -2\nc = 1;\n#endif", 1),
    ] {
        assert_eq!(
            run(prelude, body).expect("lifts"),
            want,
            "{prelude} / {body}"
        );
    }
}

#[test]
fn a_literal_or_shift_that_c_types_otherwise_declines_at_its_use() {
    // `unsigned int` in C, or (`1 << 31`) negative
    for prelude in [
        "#define M 0xFFFFFFFF",
        "#define M 037777777777",
        "#define M 0x10u",
        "#define M (1 << 31)",
        "#define M (0x80000000 >> 31)",
    ] {
        let got = run(prelude, "c = M > 0;");
        assert!(got.is_err(), "{prelude}: {got:?}");
    }
}
