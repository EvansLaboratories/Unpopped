// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19**: a helper defined for more than one pointer type is called as C++ would, by the pointee of the argument.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch_with_subgroup;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const TWO: &str = "void put(int* a) { *a = 1; }\nvoid put(float* a) { *a = 2.0f; }";

fn lift(helpers: &str, call: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("{helpers}\nvoid k(float* out, int* in) {{ {call}; }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn each_call_reaches_the_overload_of_its_pointee() {
    for (call, want) in [("put(out)", 2.0), ("put(in)", 0.0)] {
        let k = lift(TWO, call).expect("lifts");
        let mut args = vec![
            KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
            KernelArg::Buffer(TypedBuffer::from_i32(&[1], &[0])),
        ];
        run_launch_with_subgroup(&k, &mut args, None).expect("runs");
        let (KernelArg::Buffer(o), KernelArg::Buffer(i)) = (&args[0], &args[1]) else {
            panic!()
        };
        if call == "put(out)" {
            assert_eq!((o.to_f64_vec()[0], i.to_f64_vec()[0]), (want, 0.0));
        } else {
            assert_eq!((o.to_f64_vec()[0], i.to_f64_vec()[0]), (0.0, 1.0));
        }
    }
}

#[test]
fn an_argument_with_effects_is_not_typed_so_two_overloads_decline() {
    let helpers =
        "void put(float* a, int n) { *a = 1.0f; }\nvoid put(float* a, float n) { *a = 2.0f; }";
    match lift(helpers, "put(out, in[0]++)") {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains("more than one overload"), "{construct}");
        }
        other => panic!("expected a decline, got {other:?}"),
    }
    match lift(TWO, "put(out, 1)") {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains("no overload fits"), "{construct}");
        }
        other => panic!("expected a decline, got {other:?}"),
    }
}

#[test]
fn scalar_overloads_are_told_apart_by_the_exact_argument_type() {
    let helpers = "float twice(float x) { return x + x; }
double twice(double x) { return x + x + x; }";
    // `float v` picks the float overload (doubling); `double w` the double one (tripling)
    for (decl, want) in [("float v = out[0];", 4.0), ("double v = out[0];", 6.0)] {
        let src = format!(
            "{helpers}
void k(float* out, int* in) {{ {decl} out[0] = (float)twice(v); }}"
        );
        let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
            .expect("lifts");
        let mut args = vec![
            KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[2.0])),
            KernelArg::Buffer(TypedBuffer::from_i32(&[1], &[0])),
        ];
        run_launch_with_subgroup(&k, &mut args, None).expect("runs");
        let KernelArg::Buffer(o) = &args[0] else {
            panic!()
        };
        assert_eq!(o.to_f64_vec()[0], want, "{decl}");
    }
    // an int argument needs a conversion, which is not ranked: it declines
    let src = format!(
        "{helpers}
void k(float* out, int* in) {{ out[0] = (float)twice(in[0]); }}"
    );
    match lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1])) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains("no overload fits"), "{construct}");
        }
        other => panic!("expected a decline, got {other:?}"),
    }
}
