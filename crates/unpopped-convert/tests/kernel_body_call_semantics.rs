// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Calls into the source's functions and lambdas** (`unpopped_convert`): by-value copies, aliased reference arguments, early
//! returns and captures, run by `unpopped`'s launch oracle. Every expected value is what MSVC (`/std:c++17`) printed for the
//! same code (ROADMAP U77).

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
            "void both(int& a, int& b) {{ a += 1; b += 10; }} \
             int byval(int x) {{ x += 5; return x; }} \
             void mix(int x, int& r) {{ r = 7; r += x; }} \
             int early(int n) {{ if (n > 2) {{ return 1; }} if (n > 0) return 2; return 3; }} \
             int nest(int n) {{ for (int i = 0; i < 4; i++) {{ for (int j = 0; j < 4; j++) {{ if (i + j == n) return i * 10 + j; }} }} return -1; }} \
             int wh(int n) {{ int c = 0; while (c < 20) {{ if (c == n) return c * 2; c++; }} return 99; }} \
             int sw(int n) {{ switch (n) {{ case 0: return 5; case 1: n += 2; case 2: return n * 3; default: break; }} return n; }} \
             int shadow(int x) {{ {{ int x = 9; x++; }} return x; }} \
             void arr(int* a, int i) {{ a[i] += 100; i++; a[i] += 1000; }} \
             unsigned char narrow(unsigned char c) {{ return c + 1; }} \
             int to_int(float f) {{ return f; }} \
             int bump(int& x) {{ x++; return x * 2; }} \
             int cond(int& x) {{ return x > 0 ? bump(x) : 0; }} \
             bool isz(int x) {{ return x == 0; }}\nvoid k(int* out, const float* in) {{ {body} }}"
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
fn a_call_behaves_as_in_c() {
    check(&[
        ("int x = 1; both(x, x); out[0] = x;", 12),
        ("int x = 1; int y = byval(x); out[0] = y * 10 + x;", 61),
        ("int x = 2; mix(x, x); out[0] = x;", 9),
        ("out[0] = early(5) * 100 + early(1) * 10 + early(0);", 123),
        ("out[0] = nest(3) * 100 + nest(6) + nest(9);", 332),
        ("out[0] = wh(4) * 100 + wh(50);", 899),
        (
            "out[0] = sw(0) * 1000 + sw(1) * 100 + sw(2) * 10 + sw(7);",
            5967,
        ),
        ("out[0] = shadow(4);", 4),
        (
            "int a[4] = {0}; int i = 1; arr(a, i++); out[0] = a[1] + a[2] * 10 + i * 100000;",
            210100,
        ),
        ("out[0] = narrow(255) * 1000 + narrow(300);", 45),
        ("out[0] = to_int(3.9f) * 10 + to_int(-3.9f);", 27),
        ("int x = 1; int y = cond(x); out[0] = y * 10 + x;", 42),
        (
            "int x = 1; int y = bump(x) + 1000; out[0] = y * 10 + x;",
            10042,
        ),
        (
            "int x = 1; bool t = false; bool r = t && bump(x) > 0; out[0] = x * 10 + r;",
            10,
        ),
        (
            "int x = 1; int y = isz(x) ? bump(x) : byval(x); out[0] = y * 10 + x;",
            61,
        ),
        (
            "int k = 3; auto f = [&](int a) -> int { k += a; return k; }; int y = f(2); y += f(k); out[0] = y * 100 + k;",
            1510,
        ),
        (
            "int k = 3; auto f = [&]() -> int { return k * 2; }; k = 5; out[0] = f();",
            10,
        ),
        (
            "int x = 0; for (int i = 0; i < 3 && bump(x) < 100; i++) {} out[0] = x;",
            3,
        ),
        ("int x = 0; while (bump(x) < 8) {} out[0] = x;", 4),
    ]);
}
