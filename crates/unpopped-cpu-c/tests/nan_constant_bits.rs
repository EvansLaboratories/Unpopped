// SPDX-License-Identifier: MIT OR Apache-2.0
//! A NaN constant is spelled by its bit pattern, so its sign and payload reach the program
//! on any C compiler. An `f32` NaN whose payload does not fit the `float` declines by name.

use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

fn kernel(kind: ElementKind, v: f64) -> KernelFn {
    KernelFn::new(
        "nan_const",
        kind,
        vec![Param::buffer("out", kind, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(kind)],
        Block(vec![
            Stmt::Let {
                local: 0,
                init: ScalarExpr::Const(v),
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
                },
                value: ScalarExpr::Local(0),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn an_f64_nan_carries_its_sign_and_payload() {
    let v = f64::from_bits(0xfff8_0000_0000_0123);
    let k = CpuC
        .lower_kernel(&kernel(ElementKind::F64, v))
        .expect("lowers");
    assert!(k.source.contains("0xfff8000000000123ULL"), "{}", k.source);
    assert!(!k.source.contains("NAN"), "{}", k.source);
}

#[test]
fn an_f32_quiet_nan_carries_its_sign_and_payload() {
    // 0xffc00123 widened exactly: sign 1, quiet bit, payload 0x123.
    let narrow = 0xffc0_0123_u32;
    let wide = f64::from_bits(
        (u64::from(narrow >> 31) << 63) | (0x7ff_u64 << 52) | (u64::from(narrow & 0x7f_ffff) << 29),
    );
    let k = CpuC
        .lower_kernel(&kernel(ElementKind::F32, wide))
        .expect("lowers");
    assert!(k.source.contains("0xffc00123u"), "{}", k.source);
    assert!(!k.source.contains("NAN"), "{}", k.source);
}

#[test]
fn an_f32_nan_with_payload_below_the_float_declines_by_name() {
    // The lowest and the highest bit below the float's width.
    for low in [0x1_u64, 0x1000_0000] {
        let v = f64::from_bits(0x7ff8_0000_0000_0000 | low);
        let err = CpuC
            .lower_kernel(&kernel(ElementKind::F32, v))
            .expect_err("declines");
        assert!(
            format!("{err:?}").contains("payload bits below the float"),
            "{err:?}"
        );
    }
}

#[test]
fn a_finite_constant_and_infinity_keep_their_spelling() {
    let k = CpuC
        .lower_kernel(&kernel(ElementKind::F32, 1.5))
        .expect("lowers");
    assert!(k.source.contains("((float)1.5)"), "{}", k.source);
    let k = CpuC
        .lower_kernel(&kernel(ElementKind::F32, f64::INFINITY))
        .expect("lowers");
    assert!(k.source.contains("INFINITY"), "{}", k.source);
}
