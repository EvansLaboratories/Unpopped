// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Constant arrays at file scope** (`unpopped_convert`): read in the kernel and in its functions, shadowed by parameters and
//! locals as in C. Every expected value is what MSVC (`/std:c++17`) printed for the same code (ROADMAP U19).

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
            "const int ARR[4] = {{1, 2, 3, 4}}; \
             static const int SHORTLIST[4] = {{7}}; \
             constexpr float W[3] = {{0.5f, 0.25f, 2.0f}}; \
             const int N = 2; \
             const int SIZED[N + 1] = {{N, N * 2, N * 3}}; \
             static constexpr unsigned char BYTES[] = {{250, 5, 10}}; \
             static const bool FLAGS[3] = {{true, 0, 5}}; \
             namespace ns {{ static const int TABLE[2] = {{11, 22}}; int pick(int i) {{ return TABLE[i]; }} }} \
             int sum3(int ARR) {{ return ARR + 1; }} \
             int first(const int* p) {{ return p[0] + p[1]; }} \
             int look(int i) {{ return ARR[i] * 10; }}\nvoid k(int* out, const float* in) {{ {body} }}"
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
fn a_file_scope_constant_array_reads_as_in_c() {
    check(&[
        ("out[0] = ARR[0] * 1000 + ARR[3];", 1004),
        ("out[0] = SHORTLIST[0] * 10 + SHORTLIST[3];", 70),
        ("out[0] = (int)((W[0] + W[1] + W[2]) * 4.0f);", 11),
        (
            "int s = 0; for (int i = 0; i < 3; i++) s += SIZED[i]; out[0] = s;",
            12,
        ),
        ("out[0] = FLAGS[0] * 100 + FLAGS[1] * 10 + FLAGS[2];", 101),
        ("out[0] = ns::pick(1);", 22),
        ("out[0] = sum3(5) * 100 + look(2);", 630),
        ("out[0] = first(ARR);", 3),
        (
            "int i = 3; int c = 0; while (i >= 0) { c = c * 10 + ARR[i]; i--; } out[0] = c;",
            4321,
        ),
        ("int ARR[2] = {8, 9}; out[0] = ARR[1] * 100 + look(1);", 920),
        ("const int* p = ARR + 1; out[0] = p[1];", 3),
        (
            "if (in[0] > 0.0f) { out[0] = ARR[1]; } out[0] += ARR[2] * 10;",
            32,
        ),
    ]);
}

#[test]
fn a_file_scope_array_that_is_not_constant_declines() {
    // the host can overwrite it, so its initialiser says nothing
    let src = "int T[2] = {1, 2};\nvoid k(int* out, const float* in) { out[0] = T[1]; }";
    let launch = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert!(lift_kernel_in(&C, src, "k", &launch).is_err());
}
