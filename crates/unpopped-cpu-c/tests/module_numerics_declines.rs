// SPDX-License-Identifier: MIT OR Apache-2.0
//! `unpopped-cpu-c` and `Module::numerics`: the emitter ignores the floating-point mode and refuses a denormal mode of
//! `Ftz` by name (it does not flush); a module that states nothing, or `Preserve` / `Any`, lowers as before.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, DenormMode, FpMode, KernelFn, Module, ModuleNumerics, Param, Place, Stmt,
};
use unpopped_cpu_c::lower_module;
use unpopped_vocab::ElementKind::{F32, U32};

fn module(n: ModuleNumerics) -> Module {
    let k = KernelFn::new(
        "m",
        F32,
        vec![Param::buffer("out", F32, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![ScalarExpr::ConstInt(0, U32)],
            },
            value: ScalarExpr::Const(1.0),
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    Module::new(vec![k]).with_numerics(n)
}

#[test]
fn a_denormal_mode_of_ftz_declines_by_name_at_every_width() {
    for n in [
        ModuleNumerics::default().with_f16(DenormMode::Ftz),
        ModuleNumerics::default().with_f32(DenormMode::Ftz),
        ModuleNumerics::default().with_f64(DenormMode::Ftz),
    ] {
        let err = lower_module(&module(n), 0).expect_err("a flush is not lowered");
        assert!(
            format!("{err:?}").contains("denormal mode of Ftz"),
            "{err:?}"
        );
    }
}

#[test]
fn the_fp_mode_and_a_non_flushing_denormal_mode_are_ignored() {
    for n in [
        ModuleNumerics::default(),
        ModuleNumerics::default().with_fp_mode(FpMode::Fast),
        ModuleNumerics::default()
            .with_fp_mode(FpMode::Precise)
            .with_f32(DenormMode::Preserve),
    ] {
        assert!(lower_module(&module(n), 0).is_ok(), "{n:?}");
    }
}
