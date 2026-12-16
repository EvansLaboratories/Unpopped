// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A pointer field of a by-value struct kernel parameter** (`unpopped_convert` walker, `ParamKind::Struct` with a pointer
//! `StructField`): the launch binds the field to a named buffer parameter and an element offset (`KernelArg::Ptr`).

use unpopped::exec::LaunchShape;
use unpopped::kernel::{KernelFn, ParamKind};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

const SRC: &str = "struct S { const float* src; int n; };\n\
    void k(float* out, const float* data, S s) { out[0] = s.src[1] + (float)s.n; }";

fn run(k: &KernelFn, field: KernelArg) -> Result<f64, KernelTrap> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[10.0, 20.0, 30.0, 40.0])),
        KernelArg::Struct(vec![field, KernelArg::Int(3)]),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    Ok(o.to_f64_vec()[0])
}

#[test]
fn a_struct_pointer_field_reads_the_buffer_the_launch_names() {
    let k = lift(SRC).expect("lifts");
    assert!(
        matches!(&k.params[2].kind, ParamKind::Struct { fields } if fields[0].pointer.is_some())
    );
    assert_eq!(run(&k, KernelArg::Ptr(1, 0)).expect("runs"), 23.0);
    assert_eq!(
        run(&k, KernelArg::Ptr(1, 2)).expect("runs"),
        43.0,
        "offset 2"
    );
}

#[test]
fn a_pointer_field_must_be_bound_to_a_buffer_of_its_element_type() {
    let k = lift(SRC).expect("lifts");
    assert!(matches!(
        run(&k, KernelArg::Int(0)),
        Err(KernelTrap::ArgMismatch(_))
    ));
    assert!(matches!(
        run(&k, KernelArg::Ptr(2, 0)),
        Err(KernelTrap::ArgMismatch(_))
    ));
}
