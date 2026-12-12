// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Census wall: the CUDA fast-math intrinsics** (`__expf`, `__logf`, `__fdividef`, ...; 13+ Baracuda kernels stopped at
//! `__expf`). Each is written as the hardware sequence it is (`__expf(x)` = `ex2.approx(x * log2 e)`), an `approx` node the
//! oracle evaluates within a few ulp. Oracle runs against Rust references; the form is asserted from the lifted IR.

use unpopped::exec::LaunchShape;
use unpopped::ir::{ApproxSpelling, ScalarExpr};
use unpopped::kernel::{KernelFn, Stmt};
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

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn, input: &[f32]) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[input.len() as i64], input)),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

fn one(call: &str) -> String {
    format!("void k(float* out, const float* in) {{ out[0] = {call}; }}")
}

#[test]
fn each_intrinsic_matches_the_exact_function_within_its_tolerance() {
    type Case = (&'static str, fn(f32) -> f32, [f32; 3]);
    let cases: [Case; 5] = [
        ("__expf(in[0])", f32::exp, [0.5, -2.25, 3.0]),
        ("__exp10f(in[0])", |x| 10f32.powf(x), [0.5, -1.5, 2.0]),
        ("__log2f(in[0])", f32::log2, [0.5, 3.5, 100.0]),
        ("__logf(in[0])", f32::ln, [0.5, 3.5, 100.0]),
        ("__log10f(in[0])", f32::log10, [0.5, 3.5, 100.0]),
    ];
    for (call, f, xs) in cases {
        let k = lift(&one(call)).unwrap();
        for x in xs {
            let got = run(&k, &[x])[0];
            let want = f64::from(f(x));
            assert!(
                (got - want).abs() <= 1e-5 * want.abs().max(1e-3),
                "{call} at {x}: {got} vs {want}"
            );
        }
    }
    let k = lift(&one("__fdividef(in[0], in[1])")).unwrap();
    let got = run(&k, &[7.0, 4.0])[0];
    assert!((got - 1.75).abs() < 1e-5, "{got}");
}

#[test]
fn the_lowering_is_the_approximate_hardware_form() {
    for call in ["__expf(in[0])", "__logf(in[0])", "__fdividef(in[0], in[1])"] {
        let k = lift(&one(call)).unwrap();
        let ir = format!("{:?}", k.body);
        assert!(ir.contains("approx: true"), "{call}: {ir}");
    }
}

#[test]
fn a_wrong_argument_count_or_a_name_not_in_the_set_declines() {
    assert!(lift(&one("__expf(in[0], in[1])")).is_err());
    assert!(lift(&one("__fdividef(in[0])")).is_err());
    assert!(lift(&one("__tanhf(in[0])")).is_err());
}

/// Every spelling carried by a `Qualified` node of `e`, outermost first.
fn spellings(e: &ScalarExpr, out: &mut Vec<Option<ApproxSpelling>>) {
    match e {
        ScalarExpr::Qualified(inner, n) => {
            out.push(n.spelling);
            spellings(inner, out);
        }
        ScalarExpr::Mul(a, b) | ScalarExpr::Div(a, b) => {
            spellings(a, out);
            spellings(b, out);
        }
        ScalarExpr::Unary(_, x) => spellings(x, out),
        _ => {}
    }
}

#[test]
fn each_intrinsic_names_itself_on_its_approx_node() {
    // ROADMAP U37: the walker keeps the source token on the node, so a CUDA re-emit can print it
    let cases = [
        ("__expf(in[0])", ApproxSpelling::Expf),
        ("__exp10f(in[0])", ApproxSpelling::Exp10f),
        ("__log2f(in[0])", ApproxSpelling::Log2f),
        ("__logf(in[0])", ApproxSpelling::Logf),
        ("__log10f(in[0])", ApproxSpelling::Log10f),
        ("__fdividef(in[0], in[1])", ApproxSpelling::Fdividef),
    ];
    for (call, want) in cases {
        let k = lift(&one(call)).unwrap_or_else(|e| panic!("{call}: {e:?}"));
        let mut got = Vec::new();
        for st in &k.body.0 {
            if let Stmt::Store { value, .. } = st {
                spellings(value, &mut got);
            }
        }
        assert_eq!(got, vec![Some(want)], "{call}");
        assert_eq!(want.token(), call.split('(').next().unwrap(), "{call}");
    }
    // the control: an exact function carries no qualified node, so no spelling
    let exact = lift(&one("expf(in[0])")).expect("expf lifts");
    let mut none = Vec::new();
    for st in &exact.body.0 {
        if let Stmt::Store { value, .. } = st {
            spellings(value, &mut none);
        }
    }
    assert!(none.is_empty(), "{none:?}");
}

#[test]
fn a_double_kernel_lifts_the_float_intrinsics_with_f32_constants() {
    // found by the U19 census: `__expf(-x)` in a `T = double` instantiation declined with `Mul(F32, F64)`, because the intrinsic's
    // constant (log2 e) was typed at the kernel's compute type, `double`, against the `float` argument
    let cases: [(&str, fn(f64) -> f64, f64); 4] = [
        ("__expf(-(float)in[0])", |x| (-x).exp(), 0.75),
        ("__exp10f((float)in[0])", |x| 10f64.powf(x), 0.75),
        ("__logf((float)in[0])", f64::ln, 3.5),
        ("__log10f((float)in[0])", f64::log10, 3.5),
    ];
    for (call, exact, x) in cases {
        let src = format!("void k(double* out, const double* in) {{ out[0] = {call}; }}");
        let k = lift(&src).unwrap_or_else(|e| panic!("{call}: {e:?}"));
        let mut args = vec![
            KernelArg::Buffer(TypedBuffer::from_f64(&[1], &[0.0])),
            KernelArg::Buffer(TypedBuffer::from_f64(&[1], &[x])),
        ];
        run_launch(&k, &mut args).expect("runs");
        let KernelArg::Buffer(o) = &args[0] else {
            panic!()
        };
        let got = o.to_f64_vec()[0];
        let want = exact(x);
        assert!(
            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
            "{call}: {got} vs {want}"
        );
    }
}
