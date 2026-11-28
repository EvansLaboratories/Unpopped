// SPDX-License-Identifier: MIT OR Apache-2.0
//! The libm members of ROADMAP U44 in the serial C (`docs/options-libm-members.md`): the C99 ones (`hypot`, `ldexp`, `remainder`,
//! `fdim`, `round`) compile and agree with the oracle byte for byte on exact cases (`round` against `rint`: the two differ at a tie), and
//! the ones with no portable C99 spelling (`rhypot`, `normcdf`, `sinpi`, `cospi`) are declined by name, never panicked and never
//! spelled as something else. (`Erfinv`, `Jn`, ... are refused earlier, by `check_kernel`, `tests/libm_members.rs` in `unpopped`.)

use unpopped::backend::Backend;
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

#[path = "support/cc.rs"]
mod cc;
#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/kernel_data.rs"]
mod kernel_data;
#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/kernel_run.rs"]
mod kernel_run;
use kernel_run::agree;

const F32: ElementKind = ElementKind::F32;
const I32: ElementKind = ElementKind::I32;

fn at(buffer: u32, i: i64) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i, I32)],
    }
}

fn l(i: u32) -> Box<ScalarExpr> {
    Box::new(ScalarExpr::Local(i))
}

/// `out[0] = body`: local 0 is `in[0]`, local 1 is `in[1]`, local 2 the integer parameter `n`.
fn kernel(body: ScalarExpr) -> KernelFn {
    KernelFn::new(
        "libmc",
        F32,
        vec![
            Param::buffer("in", F32, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
            Param::scalar("n", I32, 2),
        ],
        vec![
            LocalDecl::scalar(F32),
            LocalDecl::scalar(F32),
            LocalDecl::scalar(I32),
        ],
        Block(vec![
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
        ]),
    )
}

fn args(a: f32, b: f32, n: i128) -> Vec<KernelArg> {
    vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[a, b])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Int(n),
    ]
}

fn n_as_float() -> Box<ScalarExpr> {
    Box::new(ScalarExpr::Cast(
        l(2),
        CastSpec {
            to: F32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    ))
}

#[test]
fn the_c99_members_agree_with_the_oracle_on_exact_cases() {
    let cases: Vec<(&str, ScalarExpr, f32, f32, i128)> = vec![
        (
            "hypot",
            ScalarExpr::Binary(BinaryOp::Hypot, l(0), l(1)),
            3.0,
            4.0,
            0,
        ),
        (
            "ldexp",
            ScalarExpr::Binary(BinaryOp::Ldexp, l(0), n_as_float()),
            3.0,
            0.0,
            -2,
        ),
        (
            "ldexp_big",
            ScalarExpr::Binary(BinaryOp::Ldexp, l(0), n_as_float()),
            1.0,
            0.0,
            100,
        ),
        (
            "rem_a",
            ScalarExpr::Binary(BinaryOp::RemIeee, l(0), l(1)),
            7.0,
            2.0,
            0,
        ),
        (
            "rem_b",
            ScalarExpr::Binary(BinaryOp::RemIeee, l(0), l(1)),
            5.0,
            2.0,
            0,
        ),
        (
            "rem_c",
            ScalarExpr::Binary(BinaryOp::RemIeee, l(0), l(1)),
            -5.0,
            3.0,
            0,
        ),
        (
            "fdim_a",
            ScalarExpr::Binary(BinaryOp::Fdim, l(0), l(1)),
            5.0,
            3.0,
            0,
        ),
        (
            "fdim_b",
            ScalarExpr::Binary(BinaryOp::Fdim, l(0), l(1)),
            3.0,
            5.0,
            0,
        ),
        (
            "round_away",
            ScalarExpr::Unary(UnaryOp::RoundAway, l(0)),
            2.5,
            0.0,
            0,
        ),
        (
            "round_away_neg",
            ScalarExpr::Unary(UnaryOp::RoundAway, l(0)),
            -2.5,
            0.0,
            0,
        ),
        ("rint", ScalarExpr::Unary(UnaryOp::Round, l(0)), 2.5, 0.0, 0),
    ];
    for (tag, body, a, b, n) in cases {
        agree(&format!("libm_{tag}"), &kernel(body), args(a, b, n));
    }
}

#[test]
fn the_members_with_no_portable_spelling_decline_by_name() {
    for (name, body) in [
        ("Rhypot", ScalarExpr::Binary(BinaryOp::Rhypot, l(0), l(1))),
        ("Normcdf", ScalarExpr::Unary(UnaryOp::Normcdf, l(0))),
        ("Sinpi", ScalarExpr::Unary(UnaryOp::Sinpi, l(0))),
        ("Cospi", ScalarExpr::Unary(UnaryOp::Cospi, l(0))),
    ] {
        let err = CpuC.lower_kernel(&kernel(body)).expect_err(name);
        let text = format!("{err:?}");
        assert!(
            text.contains(name) && text.contains("no portable C99 spelling"),
            "{name}: {text}"
        );
    }
}
