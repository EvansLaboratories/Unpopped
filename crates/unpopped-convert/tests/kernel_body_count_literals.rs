// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Counts written as hexadecimal, binary or digit-separated literals** (U77): `unpopped_convert` reads `0x8`, `0b1000`
//! and `0'10` as 8, as C++ does. Oracle runs.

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

/// A struct parameter's array field of each spelling of eight is eight fields: element 7 is the last, element 8 reads zero.
#[test]
fn a_field_size_in_any_radix_is_the_c_value() {
    for size in [
        "0x8", "0X8", "(0x8)", "0b1000", "0B1000", "0'10", "0x0'8", "0b10'00",
    ] {
        let k = lift(&format!(
            "struct D {{ int v[{size}]; }}; void k(int* out, D d) {{ out[0] = d.v[7]; out[1] = d.v[8]; }}"
        ))
        .unwrap_or_else(|e| panic!("{size}: {e:?}"));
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

/// A spelling C++ rejects stays a decline: a separator that is not between two digits, a digit outside the radix, a bare
/// prefix, or a sign.
#[test]
fn a_malformed_count_declines() {
    for n in [
        "0x", "0b", "0b2", "08", "0x'8", "0b'1000", "8'", "0''10", "+8",
    ] {
        let src = format!(
            "void k(long long* out, long long* in) {{ long long x; memcpy(&x, in, {n}); out[0] = x; }}"
        );
        assert!(lift(&src).is_err(), "{n}");
    }
}

/// A `memcpy` byte count is read the same way: a spelling of 8 matches an 8-byte target, a spelling of 16 does not.
#[test]
fn a_memcpy_count_in_any_radix_is_the_c_value() {
    let src = |n: &str| {
        format!(
            "void k(long long* out, long long* in) {{ long long x; memcpy(&x, in, {n}); out[0] = x; }}"
        )
    };
    for n in ["0x8", "0b1000", "0'10"] {
        let r = lift(&src(n));
        assert!(r.is_ok(), "{n}: {r:?}");
    }
    for n in ["0x10", "0b10000", "1'6"] {
        assert!(lift(&src(n)).is_err(), "{n} is sixteen bytes");
    }
}
