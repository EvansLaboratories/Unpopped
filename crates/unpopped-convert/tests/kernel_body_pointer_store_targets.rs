// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stores through pointer expressions, checked against what C++ leaves in the buffer and in the index.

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

/// `out` (six zeros) after the body, whose last statement leaves the index in `out[5]`.
fn run(body: &str) -> Vec<f64> {
    let src = format!("void k(float* out, const float* in) {{ int i = 0; {body} out[5] = i; }}");
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1])).unwrap();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[6], &[0.0; 6])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[3.0, 4.0])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn a_store_through_a_dereference() {
    for body in [
        "*(out + i++) = 7.0f;",
        "*(out + i++) += 7.0f;",
        "*&out[i++] = 7.0f;",
        "*((float*)out + i++) = 7.0f;",
    ] {
        assert_eq!(run(body), [7.0, 0.0, 0.0, 0.0, 0.0, 1.0], "{body}");
    }
    assert_eq!(
        run("*(out + (i += 1)) = 7.0f;"),
        [0.0, 7.0, 0.0, 0.0, 0.0, 1.0]
    );
}

#[test]
fn a_store_through_a_subscripted_pointer_expression() {
    assert_eq!(
        run("(out + i++)[0] = 7.0f;"),
        [7.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    );
    assert_eq!(
        run("(out + i++)[1] += 7.0f;"),
        [0.0, 7.0, 0.0, 0.0, 0.0, 1.0]
    );
    assert_eq!(
        run("*(out + i++) = *(in + i++);"),
        [0.0, 3.0, 0.0, 0.0, 0.0, 2.0]
    );
}

#[test]
fn a_store_and_a_load_through_each_named_cast() {
    for cast in ["const_cast", "static_cast", "reinterpret_cast"] {
        let body = format!("*{cast}<float*>(out) = *{cast}<float*>(in);");
        assert_eq!(run(&body), [3.0, 0.0, 0.0, 0.0, 0.0, 0.0], "{cast}");
    }
}
