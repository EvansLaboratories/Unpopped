// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Counts written as octal literals** (U77): `unpopped_convert` reads `010` as 8, as C does. Oracle runs.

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

fn lift(src: &str) -> Result<unpopped::kernel::KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// A struct parameter's array field of size `010` is eight fields, with or without parentheses.
#[test]
fn an_octal_array_field_size_is_the_c_value() {
    for size in ["010", "(010)"] {
        let k = lift(&format!(
            "struct D {{ int v[{size}]; }}; void k(int* out, D d) {{ out[0] = d.v[7]; out[1] = d.v[8]; }}"
        ))
        .expect(size);
        let mut args = vec![
            KernelArg::Buffer(TypedBuffer::from_i32(&[2], &[-1, -1])),
            KernelArg::Struct((10..18).map(KernelArg::Int).collect()),
        ];
        run_launch(&k, &mut args).expect(size);
        let KernelArg::Buffer(o) = &args[0] else {
            panic!()
        };
        assert_eq!(o.to_f64_vec(), vec![17.0, 0.0], "{size}");
    }
}

/// A `memcpy` byte count of `010` states 8 bytes, so it matches an 8-byte target.
#[test]
fn an_octal_memcpy_count_is_the_c_value() {
    let src = |n: &str| {
        format!(
            "void k(long long* out, long long* in) {{ long long x; memcpy(&x, in, {n}); out[0] = x; }}"
        )
    };
    assert!(lift(&src("8")).is_ok(), "the decimal control");
    let octal = lift(&src("010"));
    assert!(octal.is_ok(), "{octal:?}");
    assert!(lift(&src("10")).is_err(), "ten bytes is not the target");
}
