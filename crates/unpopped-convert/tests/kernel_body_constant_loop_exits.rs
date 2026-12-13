// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`break` and `continue` in a constant `for`** (`unpopped_convert`), run by `unpopped`'s launch oracle. Such a loop must not
//! be unrolled: its `break` would leave the loop around it.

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
        &format!(
            "struct S {{ int n; int a[2]; }}; int first(int n) {{ for (int i = 1; i < 16; i *= 2) {{ if (i >= n) return i; }} return 99; }} void add(int* p) {{ for (int i = 0; i != 4; i++) {{ if (i == 2) return; p[0] += 1; }} p[0] += 100; }}\nvoid k(int* out, const float* in) {{ {body} }}"
        ),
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

fn check(cases: &[(&str, i32)]) {
    for (body, want) in cases {
        assert_eq!(
            run(body).unwrap_or_else(|e| panic!("{body}: {e:?}")),
            *want,
            "{body}"
        );
    }
}

#[test]
fn break_and_continue_stay_in_their_own_loop() {
    check(&[
        (
            "int c = 0; for (int k = 0; k < 3; k++) { for (int i = 1; i < 8; i *= 2) { if (i == 2) break; c++; } } out[0] = c;",
            3,
        ),
        (
            "int c = 0; for (int k = 0; k < 3; k++) { for (int i = 1; i < 8; i *= 2) { if (i == 2) continue; c++; } c += 100; } out[0] = c;",
            306,
        ),
        (
            "int c = 0; int k = 0; while (k < 3) { k++; for (int i = 0; i != 4; i++) { if (i == 2) break; c++; } } out[0] = c;",
            6,
        ),
        (
            "int c = 0; for (unsigned short i = 65530; i > 5; i += 2) { if (++c > 9) break; } out[0] = c;",
            3,
        ),
        (
            "int c = 0; for (int i = 1; i < 8; i *= 2) { switch (i) { case 2: continue; default: c += i; break; } c += 10; } out[0] = c;",
            25,
        ),
        (
            "int c = 0; for (int i = 1; i < 8; i *= 2) { switch (i) { case 2: c += 100; break; default: c += i; break; } } out[0] = c;",
            105,
        ),
    ]);
}

#[test]
fn a_return_from_a_constant_loop_in_a_called_function_lifts() {
    check(&[
        ("out[0] = first(3) * 1000 + first(100);", 4099),
        ("out[0] = 0; add(out);", 2),
    ]);
}
