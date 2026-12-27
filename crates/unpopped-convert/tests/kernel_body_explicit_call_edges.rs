// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of `kernel_body/explicit_call.rs`** (`unpopped_convert`; U19): a call with explicit template arguments the source
//! rewrite left alone, written with a namespace, with spaces, and with a struct bound to a type parameter whose static members
//! the body names. Oracle runs.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const PRE: &str = "constexpr int SCALE = 3;
template <typename T> constexpr int width() { return sizeof(T); }
namespace ns { template <int B, typename T> void put(T* y, const T* x) { y[0] = x[0] * B * width<T>(); } }
using ns::put;
struct A { static constexpr int n() { return 2; } };
struct B { static constexpr int n() { return 5; } };
template <int K, typename T> void scale(float* y, const float* x) { y[0] = x[0] * K * T::n(); }
";

/// `out[0]` after `body` runs with `in[0] = 2`.
fn run(body: &str) -> Result<f64, KernelLiftError> {
    let k = lift_kernel_launched(
        &C,
        &format!("{PRE}void k(float* out, const float* in) {{ {body} }}"),
        "k",
        LaunchShape::new([1, 1, 1], [1, 1, 1]),
    )?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[2.0])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec()[0])
}

#[test]
fn a_written_name_may_carry_a_namespace_and_spaces() {
    for body in [
        "ns::put<4>(out, in);",
        "put <4>(out, in);",
        "put< 4 >(out, in);",
        "ns::put <4>(out, in);",
    ] {
        assert_eq!(
            run(body).unwrap_or_else(|e| panic!("{body}: {e:?}")),
            32.0,
            "{body}"
        );
    }
}

#[test]
fn a_struct_bound_to_a_type_parameter_supplies_its_static_members() {
    for (body, want) in [
        ("scale<3, A>(out, in);", 12.0),
        ("scale<3, B>(out, in);", 30.0),
        // the second call must not see the first call's binding
        ("scale<3, A>(out, in); scale<3, B>(out, in);", 30.0),
        ("scale<3, B>(out, in); scale<3, A>(out, in);", 12.0),
    ] {
        assert_eq!(
            run(body).unwrap_or_else(|e| panic!("{body}: {e:?}")),
            want,
            "{body}"
        );
    }
}

#[test]
fn a_template_that_is_not_defined_declines() {
    for body in ["nope<4>(out, in);", "ns::nope<4>(out, in);"] {
        assert!(run(body).is_err(), "{body}");
    }
}
