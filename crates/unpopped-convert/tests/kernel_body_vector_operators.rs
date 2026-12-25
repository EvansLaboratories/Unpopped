// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A source's own operator on a CUDA vector type** (`float2 operator+(float2, float2)`): `a + b` runs that definition. Run
//! by `unpopped`'s launch oracle against Rust references.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut b = src.to_string();
    for q in [
        "__host__",
        "__device__",
        "__forceinline__",
        "__global__",
        "__shared__",
    ] {
        b = b.replace(q, &" ".repeat(q.len()));
    }
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(b, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

const IN: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

fn run(k: &KernelFn, outs: usize) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[outs as i64], &vec![0.0; outs])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &IN)),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

fn pairs(want: &[(f32, f32)]) -> Vec<f64> {
    want.iter()
        .flat_map(|&(x, y)| [f64::from(x), f64::from(y)])
        .collect()
}

const OPS: &str = "\
__device__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ float2 operator-(const float2& a, const float2& b) { return make_float2(a.x - b.x, a.y - b.y); }
__device__ float2 operator*(float s, float2 a) { return make_float2(s * a.x, s * a.y); }
__device__ float2 operator*(float2 a, float s) { return make_float2(a.x * s + 1.0f, a.y * s + 1.0f); }
__device__ float2 operator*(float2 a, float2 b) { float2 r; r.x = a.x * b.x - a.y * b.y; r.y = a.x * b.y + a.y * b.x; return r; }
";

fn lifted(body: &str) -> KernelFn {
    lift(&format!(
        "{OPS}void k(float2* out, const float2* in) {{ {body} }}"
    ))
    .expect("lifts")
}

fn input(i: usize) -> (f32, f32) {
    (IN[2 * i], IN[2 * i + 1])
}

#[test]
fn sums_and_differences_in_a_loop() {
    let k = lifted(
        "for (int i = 0; i < 3; ++i) { out[i] = in[i] + in[i + 1]; } out[3] = in[3] - in[0];",
    );
    let mut want: Vec<(f32, f32)> = (0..3)
        .map(|i| (input(i).0 + input(i + 1).0, input(i).1 + input(i + 1).1))
        .collect();
    want.push((input(3).0 - input(0).0, input(3).1 - input(0).1));
    assert_eq!(run(&k, 8), pairs(&want));
}

#[test]
fn the_overload_follows_which_operand_is_the_vector() {
    // the two scalar forms differ on purpose: `v * s` adds one, `s * v` does not
    let k =
        lifted("float2 v = in[1]; float s = 2.0f; out[0] = s * v; out[1] = v * s; out[2] = v * v;");
    let (x, y) = input(1);
    let want = [
        (2.0 * x, 2.0 * y),
        (x * 2.0 + 1.0, y * 2.0 + 1.0),
        (x * x - y * y, 2.0 * x * y),
        (0.0, 0.0),
    ];
    assert_eq!(run(&k, 8), pairs(&want));
}

#[test]
fn operators_nest_and_feed_a_declaration_and_a_helper_return() {
    let k = lift(&format!(
        "{OPS}__device__ float2 axpy(float a, float2 x, float2 y) {{ return a * x + y; }}\n\
         void k(float2* out, const float2* in) {{ float2 c = (in[0] + in[1]) * in[2]; out[0] = c; out[1] = axpy(3.0f, in[0], in[3]); }}"
    ))
    .expect("lifts");
    let (a, b, c, d) = (input(0), input(1), input(2), input(3));
    let s = (a.0 + b.0, a.1 + b.1);
    let want = [
        (s.0 * c.0 - s.1 * c.1, s.0 * c.1 + s.1 * c.0),
        (3.0 * a.0 + d.0, 3.0 * a.1 + d.1),
        (0.0, 0.0),
        (0.0, 0.0),
    ];
    assert_eq!(run(&k, 8), pairs(&want));
}

fn declined(src: &str) -> String {
    format!("{:?}", lift(src).expect_err("declines"))
}

#[test]
fn a_vector_sum_with_no_operator_in_the_source_still_declines() {
    let e = declined("void k(float2* out, const float2* in) { out[0] = in[0] + in[1]; }");
    assert!(
        e.contains("neither `make_<type>(...)` nor a vector local"),
        "{e}"
    );
}

#[test]
fn two_operators_that_fit_decline_by_name() {
    let e = declined(
        "__device__ float2 operator*(float2 a, float s) { return make_float2(a.x * s, a.y); }\n\
         __device__ float2 operator*(float2 a, double s) { return make_float2(a.x, a.y * s); }\n\
         void k(float2* out, const float2* in) { out[0] = in[0] * 2.0f; }",
    );
    assert!(
        e.contains("`operator*`: more than one overload fits"),
        "{e}"
    );
}

#[test]
fn an_operator_that_calls_itself_declines() {
    let e = declined(
        "__device__ float2 operator+(float2 a, float2 b) { return a + b; }\n\
         void k(float2* out, const float2* in) { out[0] = in[0] + in[1]; }",
    );
    assert!(e.contains("a recursive call to `operator+`"), "{e}");
}

const COMPOUND: &str = "\
__device__ float2 operator-(float2 a) { return make_float2(-a.y, -a.x); }
__device__ float2 operator*(float s, float2 a) { return make_float2(s * a.x, s * a.y); }
__device__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ float2& operator+=(float2& a, const float2& b) { a.x += b.x; a.y += b.y; return a; }
__device__ void operator-=(float2& a, float2 b) { a.x -= b.x; a.y -= b.y; }
__device__ float2& operator*=(float2& a, float s) { a.x *= s; a.y *= s; return a; }
";

fn compound(body: &str) -> Result<KernelFn, KernelLiftError> {
    lift(&format!(
        "{COMPOUND}void k(float2* out, const float2* in) {{ {body} }}"
    ))
}

#[test]
fn compound_assignments_write_the_target() {
    let k = compound(
        "float2 s = make_float2(0.0f, 0.0f); for (int i = 0; i < 4; ++i) { s += in[i]; } out[0] = s; \
         float2 t = in[3]; t -= in[0]; out[1] = t; t *= 2.0f; out[2] = t; t += t; out[3] = t;",
    )
    .expect("lifts");
    let sum = (0..4).fold((0.0, 0.0), |a, i| (a.0 + input(i).0, a.1 + input(i).1));
    let d = (input(3).0 - input(0).0, input(3).1 - input(0).1);
    let want = [sum, d, (2.0 * d.0, 2.0 * d.1), (4.0 * d.0, 4.0 * d.1)];
    assert_eq!(run(&k, 8), pairs(&want));
}

#[test]
fn a_negated_vector_and_a_negated_scalar() {
    // this `-a` swaps the lanes too, so a plain lane-wise negation would not pass
    let k = compound("out[0] = -in[0]; out[1] = -1.0f * in[1] + -in[2];").expect("lifts");
    let (a, b, c) = (input(0), input(1), input(2));
    let want = [
        (-a.1, -a.0),
        (-b.0 - c.1, -b.1 - c.0),
        (0.0, 0.0),
        (0.0, 0.0),
    ];
    assert_eq!(run(&k, 8), pairs(&want));
}

#[test]
fn a_compound_assignment_with_no_operator_still_declines() {
    let e = declined(
        "void k(float2* out, const float2* in) { float2 s = in[0]; s += in[1]; out[0] = s; }",
    );
    assert!(e.contains("a compound assignment to a whole vector"), "{e}");
    // a by-value first parameter would not write `s`, so it is not taken as the compound operator
    let e = declined(
        "__device__ float2 operator+=(float2 a, float2 b) { return a; }\n\
         void k(float2* out, const float2* in) { float2 s = in[0]; s += in[1]; out[0] = s; }",
    );
    assert!(e.contains("a compound assignment to a whole vector"), "{e}");
}

#[test]
fn a_compound_assignment_to_a_vector_in_memory_runs_the_operator() {
    let k = compound(
        "out[0] = in[0]; out[0] += in[1]; out[1] = in[2]; out[1] -= in[3]; out[2] = in[3]; out[2] *= 3.0f; \
         float2* q = out + 3; *q = in[0]; *q += in[0];",
    )
    .expect("lifts");
    let (a, b, c, d) = (input(0), input(1), input(2), input(3));
    let want = [
        (a.0 + b.0, a.1 + b.1),
        (c.0 - d.0, c.1 - d.1),
        (3.0 * d.0, 3.0 * d.1),
        (2.0 * a.0, 2.0 * a.1),
    ];
    assert_eq!(run(&k, 8), pairs(&want));
}

#[test]
fn a_vector_in_memory_with_no_compound_operator_declines() {
    let e = declined("void k(float2* out, const float2* in) { out[0] = in[0]; out[0] += in[1]; }");
    assert!(
        e.contains("a compound assignment to a vector in memory"),
        "{e}"
    );
}
