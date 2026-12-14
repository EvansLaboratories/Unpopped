// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Multi-dimensional arrays** (`unpopped_convert`): as struct fields, and what arithmetic on them means. Every value is what
//! MSVC (`/std:c++17`) printed for the same statements. Arithmetic on the array's own name steps by whole rows in C, which the
//! walker does not model, so it declines (ROADMAP U19, U77).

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
            "struct Tile {{ int data[2][3]; }};\nvoid k(int* out, const float* in) {{ {body} }}"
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
fn a_two_dimensional_field_is_read_written_and_copied() {
    check(&[
        ("Tile t; t.data[1][2] = 7; out[0] = t.data[1][2];", 7),
        (
            "Tile t; for (int r = 0; r < 2; r++) for (int c = 0; c < 3; c++) t.data[r][c] = r * 10 + c; out[0] = t.data[0][2] * 1000 + t.data[1][0] * 100 + t.data[1][2];",
            3012,
        ),
        (
            "Tile t; t.data[1][0] = 4; Tile u = t; t.data[1][0] = 9; out[0] = u.data[1][0] * 10 + t.data[1][0];",
            49,
        ),
        (
            "Tile t; t.data[1][0] = 4; Tile u; u = t; out[0] = u.data[1][0];",
            4,
        ),
        (
            "Tile t; int* p = &t.data[1][0]; *p = 6; out[0] = t.data[1][0];",
            6,
        ),
        (
            "Tile t; t.data[1][0] = 4; int* p = (int*)t.data; out[0] = p[3];",
            4,
        ),
        ("Tile t = {}; out[0] = t.data[1][1];", 0),
    ]);
}

#[test]
fn element_stepping_after_a_cast_or_from_an_element_address_runs() {
    check(&[
        (
            "int a[2][3]; a[1][0] = 4; a[0][1] = 2; int* p = (int*)a + 1; out[0] = p[0];",
            2,
        ),
        (
            "int a[2][3]; a[1][0] = 4; int* p = &a[0][0] + 3; out[0] = p[0];",
            4,
        ),
    ]);
}

#[test]
fn row_stepping_on_the_array_name_declines() {
    for body in [
        "int a[2][3]; int* p = (int*)(a + 1); out[0] = p[0];",
        "int a[2][3]; int* p = (int*)(1 + a); out[0] = p[0];",
        "Tile t; int* p = (int*)(t.data + 1); out[0] = p[0];",
        "__shared__ int a[2][3]; int* p = (int*)(a + 1); out[0] = p[0];",
    ] {
        assert!(run(body).is_err(), "{body}");
    }
}
