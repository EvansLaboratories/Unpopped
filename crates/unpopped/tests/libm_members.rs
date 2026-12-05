// SPDX-License-Identifier: MIT OR Apache-2.0
//! The libm members of ROADMAP U44 (`docs/options-libm-members.md`): `BinaryOp::{Hypot, Rhypot, Ldexp, RemIeee, Fdim, Jn, Yn}` and
//! `UnaryOp::{Erfinv, Erfcinv, Erfcx, Normcdf, Normcdfinv, Tgamma, Sinpi, Cospi, J0, J1, Y0, Y1, CylBesselI0, CylBesselI1, RoundAway}`.
//!
//! ONE table over ALL 22: every member is either computed by the oracle (a kernel using it checks and runs to the reference value) or
//! refused **by name** by `check_kernel` (`TypeError::OpNotComputed`); none is admitted by the checker and then panicked by the oracle
//! (the defect class of #501). Then the reference values, the exponent rule, and `round` against `rint`.

use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped::types::TypeError;
use unpopped_vocab::ElementKind::{F32, F64, I32};

fn at(buffer: u32, i: i64) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i128::from(i), I32)],
    }
}

fn int_to_float(e: ScalarExpr, to: unpopped_vocab::ElementKind) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(e),
        CastSpec {
            to,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

/// `out[0] = body` where local 0 is `in[0]`, local 1 is `in[1]`, and local 2 is the integer scalar parameter `n`.
fn kernel(compute: unpopped_vocab::ElementKind, body: ScalarExpr) -> KernelFn {
    let stmts = vec![
        Stmt::Load {
            local: 0,
            place: at(0, 0),
        },
        Stmt::Load {
            local: 1,
            place: at(0, 1),
        },
        Stmt::Store {
            place: at(1, 0),
            value: body,
        },
    ];
    KernelFn::new(
        "libm",
        compute,
        vec![
            Param::buffer("in", compute, BufferRole::Read, Some(1)),
            Param::buffer("out", compute, BufferRole::Write, Some(1)),
            Param::scalar("n", I32, 2),
        ],
        vec![
            LocalDecl::scalar(compute),
            LocalDecl::scalar(compute),
            LocalDecl::scalar(I32),
        ],
        Block(stmts),
    )
}

fn l(i: u32) -> Box<ScalarExpr> {
    Box::new(ScalarExpr::Local(i))
}

/// Run `k` on `(a, b, n)` at `F32` and return `out[0]`.
fn run_f32(k: &KernelFn, a: f32, b: f32, n: i128) -> f32 {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[a, b])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Int(n),
    ];
    run_kernel(k, &mut args).expect("the oracle runs it");
    let KernelArg::Buffer(o) = &args[1] else {
        unreachable!()
    };
    o.to_f64_vec()[0] as f32
}

const UNARY: [(UnaryOp, &str, bool); 15] = [
    (UnaryOp::Erfinv, "Erfinv", false),
    (UnaryOp::Erfcinv, "Erfcinv", false),
    (UnaryOp::Erfcx, "Erfcx", false),
    (UnaryOp::Normcdf, "Normcdf", true),
    (UnaryOp::Normcdfinv, "Normcdfinv", false),
    (UnaryOp::Tgamma, "Tgamma", false),
    (UnaryOp::Sinpi, "Sinpi", true),
    (UnaryOp::Cospi, "Cospi", true),
    (UnaryOp::J0, "J0", false),
    (UnaryOp::J1, "J1", false),
    (UnaryOp::Y0, "Y0", false),
    (UnaryOp::Y1, "Y1", false),
    (UnaryOp::CylBesselI0, "CylBesselI0", false),
    (UnaryOp::CylBesselI1, "CylBesselI1", false),
    (UnaryOp::RoundAway, "RoundAway", true),
];

/// The unary members: `(computed, refused)`.
fn unary_members() -> (usize, usize) {
    let mut computed = 0;
    let mut refused = 0;
    for (op, name, oracle_computes) in UNARY {
        let k = kernel(F32, ScalarExpr::Unary(op, l(0)));
        if oracle_computes {
            assert_eq!(check_kernel(&k), Ok(()), "{name}");
            // admitted: the oracle must run it (a panic fails this test)
            let v = run_f32(&k, 0.5, 1.0, 0);
            assert!(!v.is_nan() || name == "Erfinv", "{name} gave {v}");
            computed += 1;
        } else {
            assert_eq!(
                check_kernel(&k),
                Err(KernelError::Type(TypeError::OpNotComputed { op: name })),
                "{name}"
            );
            refused += 1;
        }
    }
    (computed, refused)
}

fn bin2(op: BinaryOp, a: Box<ScalarExpr>, b: Box<ScalarExpr>) -> ScalarExpr {
    ScalarExpr::Binary(op, a, b)
}

/// The binary members, `(name, the oracle computes it, a kernel body)`; the integer-carried operand is `Cast(n)` (the accepted form).
fn binary_table() -> Vec<(&'static str, bool, ScalarExpr)> {
    let n = || Box::new(int_to_float(ScalarExpr::Local(2), F32));
    vec![
        ("Hypot", true, bin2(BinaryOp::Hypot, l(0), l(1))),
        ("Rhypot", true, bin2(BinaryOp::Rhypot, l(0), l(1))),
        ("Ldexp", true, bin2(BinaryOp::Ldexp, l(0), n())),
        ("RemIeee", true, bin2(BinaryOp::RemIeee, l(0), l(1))),
        ("Fdim", true, bin2(BinaryOp::Fdim, l(0), l(1))),
        ("Jn", false, bin2(BinaryOp::Jn, n(), l(1))),
        ("Yn", false, bin2(BinaryOp::Yn, n(), l(1))),
    ]
}

/// The binary members: `(computed, refused)`.
fn binary_members() -> (usize, usize) {
    let (mut computed, mut refused) = (0, 0);
    for (name, oracle_computes, body) in binary_table() {
        let k = kernel(F32, body);
        if oracle_computes {
            assert_eq!(check_kernel(&k), Ok(()), "{name}");
            let v = run_f32(&k, 3.0, 4.0, 2);
            assert!(!v.is_nan(), "{name} gave {v}");
            computed += 1;
        } else {
            assert_eq!(
                check_kernel(&k),
                Err(KernelError::Type(TypeError::OpNotComputed { op: name })),
                "{name}"
            );
            refused += 1;
        }
    }
    (computed, refused)
}

#[test]
fn every_member_is_computed_or_refused_by_name_and_none_is_admitted_then_panicked() {
    let (cu, ru) = unary_members();
    let (cb, rb) = binary_members();
    assert_eq!(
        (cu + cb, ru + rb),
        (9, 13),
        "all 22 members are in the table"
    );
}

fn u(op: UnaryOp) -> KernelFn {
    kernel(F32, ScalarExpr::Unary(op, l(0)))
}

fn b(op: BinaryOp) -> KernelFn {
    kernel(F32, ScalarExpr::Binary(op, l(0), l(1)))
}

#[test]
fn reference_rounding_and_hypot() {
    // round half away from zero, against rint (ties to even): the two must never be merged
    for (x, away, even) in [
        (2.5, 3.0, 2.0),
        (-2.5, -3.0, -2.0),
        (0.5, 1.0, 0.0),
        (3.5, 4.0, 4.0),
        (-0.4, -0.0, -0.0),
    ] {
        assert_eq!(
            run_f32(&u(UnaryOp::RoundAway), x, 0.0, 0),
            away,
            "round({x})"
        );
        assert_eq!(run_f32(&u(UnaryOp::Round), x, 0.0, 0), even, "rint({x})");
    }
    // hypot does not overflow where the naive form does; rhypot is its reciprocal
    assert_eq!(run_f32(&b(BinaryOp::Hypot), 3.0, 4.0, 0), 5.0);
    let big = run_f32(&b(BinaryOp::Hypot), 3.0e30, 4.0e30, 0);
    assert!(
        big.is_finite() && (big - 5.0e30).abs() / 5.0e30 < 1e-6,
        "{big}"
    );
    assert!((run_f32(&b(BinaryOp::Rhypot), 3.0, 4.0, 0) - 0.2).abs() < 1e-7);
}

#[test]
fn reference_ldexp_remainder_fdim() {
    // ldexp: an integer exponent carried as a float
    let ld = kernel(
        F32,
        ScalarExpr::Binary(
            BinaryOp::Ldexp,
            l(0),
            Box::new(int_to_float(ScalarExpr::Local(2), F32)),
        ),
    );
    assert_eq!(run_f32(&ld, 1.0, 0.0, 10), 1024.0);
    assert_eq!(run_f32(&ld, 3.0, 0.0, -2), 0.75);
    assert_eq!(
        run_f32(&ld, 1.0, 0.0, -149),
        f32::from_bits(1),
        "the smallest subnormal, exactly"
    );
    // IEEE remainder: nearest quotient, ties to even
    for (x, y, want) in [
        (5.0, 3.0, -1.0),
        (7.0, 2.0, -1.0),
        (5.0, 2.0, 1.0),
        (-5.0, 3.0, 1.0),
        (6.0, 3.0, 0.0),
        (1.0, 4.0, 1.0),
    ] {
        assert_eq!(
            run_f32(&b(BinaryOp::RemIeee), x, y, 0),
            want,
            "remainder({x}, {y})"
        );
    }
    // fdim
    assert_eq!(run_f32(&b(BinaryOp::Fdim), 5.0, 3.0, 0), 2.0);
    assert_eq!(run_f32(&b(BinaryOp::Fdim), 3.0, 5.0, 0), 0.0);
}

#[test]
fn reference_sinpi_cospi_normcdf() {
    // sinpi and cospi reduce exactly: sinpi(n) is a zero, cospi(n + 1/2) is a zero
    for (x, s, c) in [
        (0.0, 0.0, 1.0),
        (0.5, 1.0, 0.0),
        (1.0, 0.0, -1.0),
        (1.5, -1.0, 0.0),
        (2.0, 0.0, 1.0),
        (100.0, 0.0, 1.0),
    ] {
        assert_eq!(run_f32(&u(UnaryOp::Sinpi), x, 0.0, 0), s, "sinpi({x})");
        assert_eq!(run_f32(&u(UnaryOp::Cospi), x, 0.0, 0), c, "cospi({x})");
    }
    assert!((run_f32(&u(UnaryOp::Normcdf), 1.0, 0.0, 0) - 0.841_344_7).abs() < 1e-6);
    assert_eq!(run_f32(&u(UnaryOp::Normcdf), 0.0, 0.0, 0), 0.5);
}

#[test]
fn the_exponent_operand_must_be_syntactically_an_integer_and_is_refused_by_name_otherwise() {
    let ld = |exp: ScalarExpr| {
        kernel(
            F32,
            ScalarExpr::Binary(BinaryOp::Ldexp, l(0), Box::new(exp)),
        )
    };
    let refused = |k: &KernelFn| {
        assert_eq!(
            check_kernel(k),
            Err(KernelError::NonIntegerExponent { op: "Ldexp" })
        );
    };
    // accepted: a Cast from an integer, an integer-valued constant within the bound
    assert_eq!(
        check_kernel(&ld(int_to_float(ScalarExpr::Local(2), F32))),
        Ok(())
    );
    assert_eq!(check_kernel(&ld(ScalarExpr::Const(3.0))), Ok(()));
    assert_eq!(check_kernel(&ld(ScalarExpr::Const(-16_777_216.0))), Ok(()));
    // refused: a non-integer constant, one past the f32 exact-integer bound, a float loaded, a float computed by arithmetic
    refused(&ld(ScalarExpr::Const(2.5)));
    refused(&ld(ScalarExpr::Const(16_777_218.0)));
    refused(&ld(ScalarExpr::Local(1)));
    refused(&ld(ScalarExpr::Add(l(1), Box::new(ScalarExpr::Const(1.0)))));
    // a Cast from a FLOAT is not an integer cast
    refused(&ld(ScalarExpr::Cast(
        l(1),
        CastSpec {
            to: F32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )));
    // the f64 bound is 2^53: 2^40 passes at F64
    let wide = kernel(
        F64,
        ScalarExpr::Binary(
            BinaryOp::Ldexp,
            l(0),
            Box::new(ScalarExpr::Const(1_099_511_627_776.0)),
        ),
    );
    assert_eq!(check_kernel(&wide), Ok(()));
}
