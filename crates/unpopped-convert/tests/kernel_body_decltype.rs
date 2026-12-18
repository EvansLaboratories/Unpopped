// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`decltype` declarations** (`unpopped_convert`): `decltype(x) y = e;` of a scalar local and `decltype(auto) y = e;`,
//! run by `unpopped`'s launch oracle.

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

/// The `int` that `body` leaves in `out[0]`, or why it did not lift. `in` holds `{0.5, 1.0}`.
fn run(body: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("void k(int* out, const float* in) {{ {body} }}"),
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[1], &[0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.5, 1.0])),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec()[0] as i32)
}

#[test]
fn a_decltype_of_a_scalar_local_takes_its_type() {
    for (body, want) in [
        // `float` keeps the fraction, `int` truncates: the declared type is the one read from `x`
        (
            "float x = 1.5f; decltype(x) y = 2.75f; out[0] = y * 100;",
            275,
        ),
        ("int x = 1; decltype(x) y = 2.75f; out[0] = y * 100;", 200),
        ("int x = 3; decltype(x) y; y = x + 1; out[0] = y;", 4),
        (
            "short x = 1; decltype(x) y = 32767; y += 1; out[0] = y;",
            -32768,
        ),
    ] {
        assert_eq!(
            run(body).unwrap_or_else(|e| panic!("{body}: {e:?}")),
            want,
            "{body}"
        );
    }
}

#[test]
fn a_decltype_auto_deduces_like_auto() {
    for (body, want) in [
        ("decltype(auto) y = 7 / 2; out[0] = y;", 3),
        (
            "float x = 1.5f; decltype(auto) y = x * 2.0f; out[0] = y * 10;",
            30,
        ),
    ] {
        assert_eq!(
            run(body).unwrap_or_else(|e| panic!("{body}: {e:?}")),
            want,
            "{body}"
        );
    }
}

#[test]
fn the_reference_forms_and_other_decltypes_decline() {
    for body in [
        "int x = 1; decltype((x)) y = x; out[0] = y;",
        "int x = 1; decltype(auto) y = (x); out[0] = y;",
        "bool b = true; decltype(b) c = false; out[0] = c;",
        "decltype(1 + 2) y = 3; out[0] = y;",
    ] {
        assert!(
            matches!(run(body), Err(KernelLiftError::NotYetLifted { .. })),
            "{body}"
        );
    }
}
