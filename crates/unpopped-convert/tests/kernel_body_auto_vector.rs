// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19 census wall: `auto c = c_ptr[i];` of a vector** (Baracuda's complex `init_c`/`axy` kernels). `auto` is the vector type,
//! so its lanes are read and written by name. Oracle runs against C's values.

use unpopped::exec::LaunchShape;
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

#[test]
fn auto_takes_the_vector_type_of_its_value() {
    let src = "void k(float2* c_ptr, const float2 beta, float* out) {
        auto c = c_ptr[1];
        auto x = c;
        c.x = c.x * beta.x - c.y * beta.y;
        c.y = c.y * beta.x + x.x * beta.y;
        auto m = make_float2(x.y, x.x);
        c_ptr[0] = c;
        out[0] = m.x; out[1] = m.y; out[2] = x.x;
    }";
    let k = lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .expect("lifts (was a decline)");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0, 0.0, 3.0, 5.0])),
        KernelArg::Struct(vec![KernelArg::Float(2.0), KernelArg::Float(1.0)]),
        KernelArg::Buffer(TypedBuffer::from_f32(&[3], &[0.0; 3])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let (KernelArg::Buffer(c), KernelArg::Buffer(o)) = (&args[0], &args[2]) else {
        panic!()
    };
    // c = (3*2 - 5*1, 5*2 + 3*1) = (1, 13)
    assert_eq!(c.to_f64_vec(), [1.0, 13.0, 3.0, 5.0]);
    assert_eq!(o.to_f64_vec(), [5.0, 3.0, 3.0]);
}
