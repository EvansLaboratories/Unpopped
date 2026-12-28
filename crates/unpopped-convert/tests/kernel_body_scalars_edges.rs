// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the walker's scalar, literal and type-name helpers (round 67): the type a literal takes, integer promotion of an
//! `unsigned short`, and the names that are not a type or a lane. Values are by hand from C's rules.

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

fn lift(body: &str) -> Result<unpopped::kernel::KernelFn, KernelLiftError> {
    let src = format!("void k(double* out) {{ {body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// `out[0]` after `body` runs.
fn value(body: &str) -> f64 {
    let k = lift(body).unwrap_or_else(|e| panic!("{body}: {e}"));
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f64(&[1], &[0.0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()[0]
}

#[test]
fn a_literal_takes_the_first_type_that_holds_it() {
    for (expr, want) in [
        ("010", 8.0),
        ("4294967296u >> 1", 2_147_483_648.0),
        ("0x100000000 - 0x200000000", -4_294_967_296.0),
        ("0x100000000u >> 4", 268_435_456.0),
        ("0xFFFFFFFFFFFFFFFFll >> 63", 1.0),
    ] {
        assert_eq!(
            value(&format!("out[0] = (double)({expr});")),
            want,
            "{expr}"
        );
    }
}

#[test]
fn a_float_literal_keeps_its_float_value_in_a_double() {
    assert_eq!(value("double d = 0.1f; out[0] = d;"), f64::from(0.1f32));
}

#[test]
fn an_unsigned_short_is_promoted_to_int() {
    let body = "unsigned short a = 1; unsigned short b = 2; out[0] = (double)(a - b);";
    assert_eq!(value(body), -1.0);
}

#[test]
fn a_global_scope_type_name_is_the_type() {
    assert_eq!(value("::uint32_t x = 7; out[0] = (double)x;"), 7.0);
}

#[test]
fn a_name_that_is_not_a_type_or_a_lane_declines() {
    assert!(
        lift("float2 v; v.x = 1.0f; out[0] = (double)v.x;").is_ok(),
        "the control"
    );
    for body in [
        "float3 v; v.x = 1.0f; out[0] = (double)v.x;",
        "float2 v; v.x = 1.0f; out[0] = (double)v.z;",
        "std::float x = 1.0f; out[0] = (double)x;",
    ] {
        assert!(lift(body).is_err(), "{body}");
    }
}
