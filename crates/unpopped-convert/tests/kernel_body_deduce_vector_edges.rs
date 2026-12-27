// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of `kernel_body/deduce_vector.rs`** (`unpopped_convert`; U19): a template parameter deduced from a vector argument
//! (a local, an element of a vector pointer, a `make_` call) takes that vector's type. Run by `unpopped`'s launch oracle, with
//! `sizeof(T)` telling the types apart.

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

const PRE: &str = "template <typename T> int same(T a, T b) { T c = a; T d = b; return 1; }\n";

/// The `int` that `body` leaves in `out[0]`, or why it did not lift. `in` is a `float2` buffer and `sc` a `float` one.
fn run(body: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("{PRE}void k(int* out, const float2* in, const float* sc) {{ {body} }}"),
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[1], &[0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.5, 1.0, 2.0, 4.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.5, 1.0])),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec()[0] as i32)
}

fn lifts(bodies: &[&str]) {
    for b in bodies {
        assert_eq!(run(b).unwrap_or_else(|e| panic!("{b}: {e:?}")), 1, "{b}");
    }
}

fn conflicts(bodies: &[&str]) {
    for b in bodies {
        let e = run(b).expect_err(b);
        assert!(
            format!("{e:?}").contains("conflicting deductions"),
            "{b}: {e:?}"
        );
    }
}

#[test]
fn two_arguments_of_one_vector_type_deduce_it() {
    lifts(&[
        "float2 v = make_float2(1.0f, 2.0f); out[0] = same(v, make_float2(3.0f, 4.0f));",
        "float4 v = make_float4(1.0f, 2.0f, 3.0f, 4.0f); out[0] = same(v, make_float4(3.0f, 4.0f, 5.0f, 6.0f));",
        "int2 v = make_int2(1, 2); out[0] = same(v, make_int2(3, 4));",
        "int4 v = make_int4(1, 2, 3, 4); out[0] = same(v, make_int4(3, 4, 5, 6));",
        "uint2 v = make_uint2(1, 2); out[0] = same(v, make_uint2(3, 4));",
        "half2 v = make_half2(1.0f, 2.0f); out[0] = same(v, make_half2(3.0f, 4.0f));",
        "float2 v = in[0]; out[0] = same(v, in[1]);",
        "float2 v = in[0]; out[0] = same(in[0], in[1]);",
        "float2 a[2]; a[0] = in[0]; a[1] = in[1]; out[0] = same(a[0], a[1]);",
        "float2 v = in[0]; out[0] = same(v, v);",
    ]);
}

#[test]
fn two_arguments_of_different_vector_types_conflict() {
    conflicts(&[
        "float2 v = make_float2(1.0f, 2.0f); out[0] = same(v, make_float4(3.0f, 4.0f, 5.0f, 6.0f));",
        "float2 v = make_float2(1.0f, 2.0f); out[0] = same(v, make_int2(3, 4));",
        "int2 v = make_int2(1, 2); out[0] = same(v, make_uint2(3, 4));",
        "half2 v = make_half2(1.0f, 2.0f); out[0] = same(v, make_float2(3.0f, 4.0f));",
        "float2 v = in[0]; out[0] = same(in[0], make_int2(1, 2));",
        "int4 v = make_int4(1, 2, 3, 4); out[0] = same(v, make_int2(3, 4));",
        "uint2 v = make_uint2(1, 2); out[0] = same(v, make_float2(3.0f, 4.0f));",
    ]);
}

#[test]
fn a_scalar_pointer_element_is_not_a_vector() {
    lifts(&[
        "out[0] = same(sc[0], sc[1]);",
        "float f = 1.5f; out[0] = same(sc[0], f);",
    ]);
}
