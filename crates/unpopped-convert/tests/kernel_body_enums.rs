// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Census wall: `enum` and `enum class`** (U19; `ba::adamMode_t` declined as an unknown type, and an enumerator was an unknown
//! name). An enum is its underlying integer type (`int` unless `: T` says otherwise); `Name::A`, `ns::Name::A` and, for a plain
//! `enum`, a bare `A` are integer constants. Oracle runs against Rust references.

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

fn run(src: &str, mode: i128, x: f32) -> Result<f64, KernelLiftError> {
    let k = lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[x])),
        KernelArg::Int(mode),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    Ok(o.to_f64_vec()[0])
}

const ENUM_CLASS: &str = "namespace apex { enum class Mode { ADAM = 0, ADAMW = 1, }; }\n\
    namespace ba = apex;\n\
    void k(float* out, const float* in, ba::Mode mode) {\n\
      out[0] = (mode == ba::Mode::ADAMW) ? in[0] * 2.0f : in[0] + 1.0f;\n\
    }";

#[test]
fn an_enum_class_parameter_and_qualified_enumerators() {
    assert_eq!(run(ENUM_CLASS, 1, 3.0).expect("lifts"), 6.0);
    assert_eq!(run(ENUM_CLASS, 0, 3.0).expect("lifts"), 4.0);
}

#[test]
fn implicit_values_count_on_from_the_last_and_an_underlying_type_is_read() {
    let src = "enum Level : unsigned char { LOW = 2, MID, HIGH = MID << 2 };\n\
        void k(float* out, const float* in, Level l) {\n\
          out[0] = in[0] + (float)MID + (float)HIGH + (l == LOW ? 100.0f : 0.0f);\n\
        }";
    // MID = 3, HIGH = 12
    assert_eq!(run(src, 2, 1.0).expect("lifts"), 116.0);
    assert_eq!(run(src, 5, 1.0).expect("lifts"), 16.0);
}

#[test]
fn a_typedef_enum_and_a_negative_enumerator() {
    let src = "typedef enum { NEG = -3, ZERO, TWO = 2 } Kind;\n\
        void k(float* out, const float* in, Kind m) {\n\
          out[0] = in[0] * (float)NEG + (float)ZERO + (float)(m == TWO);\n\
        }";
    // NEG = -3, ZERO = -2
    assert_eq!(run(src, 2, 2.0).expect("lifts"), -6.0 - 2.0 + 1.0);
    assert_eq!(run(src, 0, 2.0).expect("lifts"), -8.0);
}

#[test]
fn an_enumerator_scoped_to_its_class_is_not_visible_bare_and_an_unknown_one_declines() {
    let bare = "enum class Mode { A, B };\n\
        void k(float* out, const float* in, int m) { out[0] = (float)B; }";
    let e = run(bare, 0, 1.0).expect_err("a scoped enumerator is not a bare name");
    assert!(format!("{e:?}").contains('B'), "{e:?}");
    let unknown = "enum class Mode { A, B };\n\
        void k(float* out, const float* in, int m) { out[0] = (float)Mode::C; }";
    assert!(run(unknown, 0, 1.0).is_err());
    // the control: the same kernel with a real enumerator lifts
    let ok = "enum class Mode { A, B };\n\
        void k(float* out, const float* in, int m) { out[0] = (float)Mode::B; }";
    assert_eq!(run(ok, 0, 1.0).expect("lifts"), 1.0);
}
