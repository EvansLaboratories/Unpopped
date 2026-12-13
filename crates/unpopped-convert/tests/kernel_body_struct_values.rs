// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Struct values and pointer steps** (`unpopped_convert`): brace lists with array fields and fields left out, copies, member
//! functions, `p++`. Every expected value is what MSVC (`/std:c++17`) printed for the same code (ROADMAP U19, U77).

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
            "struct P {{ int x; int y; int a[3]; void bump() {{ x += 1; a[x % 3] += 5; }} int sum() const {{ return x + y + a[0] + a[1] + a[2]; }} }}; \
             void byv(P p) {{ p.x += 100; p.a[0] += 100; }} \
             void byr(P& p) {{ p.x += 100; p.a[0] += 100; }} \
             \nvoid k(int* out, const float* in) {{ {body} }}"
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
fn a_struct_value_behaves_as_in_c() {
    check(&[
        ("P p = {1, 2, {3, 4, 5}}; out[0] = p.sum();", 15),
        ("P p = {1, 2}; out[0] = p.sum();", 3),
        (
            "P p = {1, 2, {3, 4, 5}}; P q; q = p; p.a[1] = 70; out[0] = q.a[1] * 1000 + p.a[1];",
            4070,
        ),
        (
            "P p = {1, 2, {3, 4, 5}}; int i = 0; p.a[i++] += p.x; out[0] = p.a[0] * 10 + i;",
            41,
        ),
        (
            "int2 v = make_int2(1, 2); int2 w = v; w.x += 5; out[0] = v.x * 100 + w.x * 10 + w.y;",
            162,
        ),
        (
            "P p = {1, 2, {3, 4, 5}}; int* e = &p.a[1]; *e = 40; out[0] = p.sum();",
            51,
        ),
        (
            "int a[3] = {1, 2, 3}; int* e = a + 1; e[1] += 10; ++e; out[0] = a[2] * 10 + *e;",
            143,
        ),
    ]);
}
