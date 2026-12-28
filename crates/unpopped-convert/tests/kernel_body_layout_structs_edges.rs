// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the laid-out struct lift (round 61): an index with a side effect runs once, a member store through one declines,
//! and a scalar member whose layout gives more than one value is not moved with the whole struct.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{FieldLayout, Frontend, LiftContext, StructLayout, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);
const C32: &str = "struct C32 { float x; float y; };\n";

fn ctx(layout: StructLayout) -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_struct_layout("C32", layout)
}

fn c32() -> StructLayout {
    StructLayout::new(
        8,
        vec![
            FieldLayout::new("x", 0, "float", 1),
            FieldLayout::new("y", 4, "float", 1),
        ],
    )
}

/// The `f32` values of `out` after running `body` over `float* out` (four zeros).
fn run(body: &str) -> Vec<f64> {
    let src = format!("{C32}void k(float* out) {{ {body} }}");
    let k = lift_kernel_in(&C, &src, "k", &ctx(c32())).unwrap_or_else(|e| panic!("{body}: {e}"));
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()
}

#[test]
fn an_index_with_a_side_effect_is_evaluated_once() {
    assert_eq!(
        run("int i = 0; out[i++] = 1.0f; out[i++] = 2.0f; out[i] = 5.0f;"),
        [1.0, 2.0, 5.0, 0.0]
    );
    assert_eq!(
        run("int i = 0; *(out + i++) = 1.0f; out[i] = 5.0f;"),
        [1.0, 5.0, 0.0, 0.0]
    );
}

#[test]
fn a_member_store_through_an_index_with_a_side_effect_declines() {
    let lift = |body: &str| {
        let src = format!("{C32}void k(C32* y) {{ int i = 0; {body} }}");
        lift_kernel_in(&C, &src, "k", &ctx(c32())).map(|_| ())
    };
    lift("y[i].x = 1.0f; i++;").expect("control: the effect on its own line");
    let e = lift("y[i++].x = 1.0f;").expect_err("declines").to_string();
    assert!(e.contains("side effect"), "{e}");
}

#[test]
fn a_scalar_member_whose_layout_is_an_array_is_not_moved_with_the_whole_struct() {
    let wide = StructLayout::new(
        12,
        vec![
            FieldLayout::new("x", 0, "float", 2),
            FieldLayout::new("y", 8, "float", 1),
        ],
    );
    let lift = |layout: StructLayout| {
        let src =
            format!("{C32}void k(float* out, const C32* y) {{ C32 v = y[0]; out[0] = v.x; }}");
        lift_kernel_in(&C, &src, "k", &ctx(layout)).map(|_| ())
    };
    lift(c32()).expect("control: one value per member");
    let e = lift(wide).expect_err("declines").to_string();
    assert!(e.contains("moved with the whole struct"), "{e}");
}
