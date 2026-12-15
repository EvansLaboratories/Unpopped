// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19 census wall: a CUDA vector passed by value** (`cuFloatComplex alpha`, `float2 v`). It is one struct parameter of its
//! lanes, which the kernel may write and take the address of.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{KernelFn, ParamKind};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn run(body: &str) -> (KernelFn, Vec<f64>) {
    let src = format!("void k(float* out, float2 v, int2 n) {{ {body} }}");
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .expect("lifts (was a decline)");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4])),
        KernelArg::Struct(vec![KernelArg::Float(1.5), KernelArg::Float(-2.0)]),
        KernelArg::Struct(vec![KernelArg::Int(3), KernelArg::Int(4)]),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    (k, o.to_f64_vec())
}

#[test]
fn the_lanes_are_read_written_and_reached_by_address() {
    let (k, got) = run(
        "out[0] = v.x; v.y += 10.0f; out[1] = v.y; int* p = (int*)&n; p[1] += 1; out[2] = (float)p[0]; \
         v = make_float2(v.y, v.x); out[3] = v.x + (float)p[1];",
    );
    assert_eq!(got, [1.5, 8.0, 3.0, 13.0]);
    let ParamKind::Struct { fields } = &k.params[1].kind else {
        panic!("{:?}", k.params[1].kind)
    };
    let names: Vec<_> = fields.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["v.x", "v.y"]);
}
