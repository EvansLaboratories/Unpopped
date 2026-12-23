// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Module::numerics`**: a build's floating-point defaults carried on the module. These tests pin the composition with an
//! operation's own `ftz`, the named refusal of a contradiction, that `Fast` is a licence and never a meaning, that the
//! interpreter flushes `f32` and refuses `Ftz` at `f16` and `f64` by name, and that a module without a setting is unchanged.

use unpopped::exec::LaunchShape;
use unpopped::ir::{Numerics, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, DenormMode, FpMode, KernelError, KernelFn, Module, ModuleNumerics, Param,
    Place, Stmt, check_module,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch_module;
use unpopped_vocab::ElementKind::{F32, U32};

fn lit(v: f32) -> Box<ScalarExpr> {
    Box::new(ScalarExpr::Const(f64::from(v)))
}

/// A one-thread kernel storing `value` to `out[0]`.
fn kernel(value: ScalarExpr) -> KernelFn {
    KernelFn::new(
        "m",
        F32,
        vec![Param::buffer("out", F32, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![ScalarExpr::ConstInt(0, U32)],
            },
            value,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn module(value: ScalarExpr, n: ModuleNumerics) -> Module {
    Module::new(vec![kernel(value)]).with_numerics(n)
}

fn run(m: &Module) -> Result<f32, KernelTrap> {
    let out = TypedBuffer::new(F32, vec![1], vec![1], vec![0; 4]);
    let mut args = [KernelArg::Buffer(out)];
    run_launch_module(m, 0, &mut args)?;
    let KernelArg::Buffer(out) = &args[0] else {
        unreachable!("one buffer argument")
    };
    Ok(f32::from_le_bytes(
        out.bytes.clone().try_into().expect("four bytes"),
    ))
}

/// `MIN_POSITIVE * 0.5`: a subnormal result a flush turns into zero.
fn subnormal_product() -> ScalarExpr {
    ScalarExpr::Mul(lit(f32::MIN_POSITIVE), lit(0.5))
}

#[test]
fn a_module_f32_ftz_flushes_a_subnormal_that_the_default_keeps() {
    let tiny = f32::MIN_POSITIVE;
    let ftz = ModuleNumerics::default().with_f32(DenormMode::Ftz);
    assert_eq!(run(&module(subnormal_product(), ftz)), Ok(0.0));
    // the control, on the same function: no module setting keeps the subnormal
    assert_eq!(
        run(&module(subnormal_product(), ModuleNumerics::default())),
        Ok(tiny / 2.0)
    );
    // an operand flushes too: two subnormal halves sum to zero when flushed, to MIN_POSITIVE when not
    let sum = ScalarExpr::Add(lit(tiny / 2.0), lit(tiny / 2.0));
    assert_eq!(run(&module(sum.clone(), ftz)), Ok(0.0));
    assert_eq!(run(&module(sum, ModuleNumerics::default())), Ok(tiny));
}

#[test]
fn any_and_an_operations_own_ftz_compose_with_the_module_mode() {
    let own = ScalarExpr::Qualified(
        Box::new(subnormal_product()),
        Numerics {
            ftz: true,
            ..Numerics::default()
        },
    );
    // Any leaves the operation to say it: its own ftz flushes
    assert_eq!(run(&module(own, ModuleNumerics::default())), Ok(0.0));
    // a Ftz at f16 or f64 does not touch an f32 operation
    let other = ModuleNumerics::default()
        .with_f16(DenormMode::Preserve)
        .with_f64(DenormMode::Preserve);
    assert_eq!(
        run(&module(subnormal_product(), other)),
        Ok(f32::MIN_POSITIVE / 2.0)
    );
}

#[test]
fn an_operation_that_flushes_in_a_preserving_module_is_refused_by_name() {
    let preserve = ModuleNumerics::default().with_f32(DenormMode::Preserve);
    let own = ScalarExpr::Qualified(
        Box::new(subnormal_product()),
        Numerics {
            ftz: true,
            ..Numerics::default()
        },
    );
    let conflict =
        |r: Result<(), KernelError>| matches!(r, Err(KernelError::NumericsConflict { .. }));
    assert!(conflict(check_module(&module(own, preserve), 0)));
    assert!(conflict(check_module(
        &Module::new(vec![kernel(subnormal_product()).with_fast_math()]).with_numerics(preserve),
        0
    )));
    // controls: the same operation without the flush, and the flush under Any, are admitted
    assert_eq!(
        check_module(&module(subnormal_product(), preserve), 0),
        Ok(())
    );
    let own = ScalarExpr::Qualified(
        Box::new(subnormal_product()),
        Numerics {
            ftz: true,
            ..Numerics::default()
        },
    );
    assert_eq!(
        check_module(&module(own, ModuleNumerics::default()), 0),
        Ok(())
    );
    // and the refusal reaches the run
    assert!(matches!(
        run(
            &Module::new(vec![kernel(subnormal_product()).with_fast_math()])
                .with_numerics(preserve)
        ),
        Err(KernelTrap::Malformed(_))
    ));
}

#[test]
fn fast_is_a_licence_and_the_interpreter_computes_the_strict_result() {
    let tiny = f32::MIN_POSITIVE;
    let fast = ModuleNumerics::default().with_fp_mode(FpMode::Fast);
    // Fast changes nothing the interpreter computes: the subnormal is kept, and a sum of finite values is exact
    assert_eq!(run(&module(subnormal_product(), fast)), Ok(tiny / 2.0));
    let strict = ModuleNumerics::default().with_fp_mode(FpMode::Precise);
    assert_eq!(run(&module(subnormal_product(), strict)), Ok(tiny / 2.0));
    // mutant: a reading that treated Fast as a flush would give zero here, and this asserts it does not
    assert_ne!(run(&module(subnormal_product(), fast)), Ok(0.0));
}

#[test]
fn the_interpreter_refuses_a_flush_at_f16_and_f64_by_name() {
    for n in [
        ModuleNumerics::default().with_f16(DenormMode::Ftz),
        ModuleNumerics::default().with_f64(DenormMode::Ftz),
    ] {
        let r = run(&module(subnormal_product(), n));
        assert!(
            matches!(r, Err(KernelTrap::Unsupported(m)) if m.contains("denormal mode is Ftz")),
            "{r:?}"
        );
    }
}

#[test]
fn a_module_without_a_setting_has_the_text_it_had() {
    let m = Module::new(vec![kernel(subnormal_product())]);
    let json = serde_json::to_string(&m).expect("serialises");
    assert!(!json.contains("numerics"), "{json}");
    let set = m.with_numerics(ModuleNumerics::default().with_f32(DenormMode::Ftz));
    let json = serde_json::to_string(&set).expect("serialises");
    assert!(json.contains("numerics"), "{json}");
    let back: Module = serde_json::from_str(&json).expect("round-trips");
    assert_eq!(back, set);
}
