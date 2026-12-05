// SPDX-License-Identifier: MIT OR Apache-2.0
//! A condition of a non-integer type: the launch interpreter runs every `Select` and `If` the checker accepts, testing
//! the value `!= 0`.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, B1, Bf16, Bool, F4E2M1, F16, F32, F64, I4, U4, U32};

fn at(buffer: u32, i: i64) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i128::from(i), U32)],
    }
}

fn select(cond: u32, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Select(Box::new(ScalarExpr::Local(cond)), Box::new(a), Box::new(b))
}

/// Loads `in[i]`, then writes it as a condition three ways: an integer `Select`, a float `Select` and an `If`.
fn kernel(ty: ElementKind, i: i64) -> KernelFn {
    let u = |v| ScalarExpr::ConstInt(v, U32);
    let store = |place, value| Stmt::Store { place, value };
    KernelFn::new(
        "c",
        F32,
        vec![
            Param::buffer("in", ty, BufferRole::Read, Some(1)),
            Param::buffer("ints", U32, BufferRole::ReadWrite, Some(1)),
            Param::buffer("floats", F32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(ty)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0, i),
            },
            store(at(1, 0), select(0, u(1), u(0))),
            store(
                at(2, 0),
                select(0, ScalarExpr::Const(1.0), ScalarExpr::Const(0.0)),
            ),
            Stmt::If {
                cond: ScalarExpr::Local(0),
                then: Block(vec![store(at(1, 1), u(1))]),
                els: Block(vec![store(at(1, 1), u(0))]),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// The three results for element `i` of `bytes` (a `u64`, little-endian).
fn run(ty: ElementKind, bytes: u64, i: i64) -> Result<[bool; 3], String> {
    let k = kernel(ty, i);
    check_kernel(&k).map_err(|e| format!("checker: {e:?}"))?;
    let out = |t| KernelArg::Buffer(TypedBuffer::new(t, vec![2], vec![1], vec![0; 8]));
    let (count, len) = match ty {
        B1 => (8, 1),
        F4E2M1 => (2, 1),
        F16 | Bf16 => (1, 2),
        F32 => (1, 4),
        F64 => (1, 8),
        _ => (1, 1),
    };
    let input = TypedBuffer::new(
        ty,
        vec![count],
        vec![1],
        bytes.to_le_bytes()[..len].to_vec(),
    );
    let mut args = [KernelArg::Buffer(input), out(U32), out(F32)];
    run_launch(&k, &mut args).map_err(|e| format!("oracle: {e:?}"))?;
    let word = |a: usize, at: usize| match &args[a] {
        KernelArg::Buffer(b) => b.bytes[4 * at..4 * at + 4] != [0; 4],
        _ => unreachable!("a buffer"),
    };
    Ok([word(1, 0), word(2, 0), word(1, 1)])
}

#[test]
fn a_sub_byte_condition_is_tested_against_zero() {
    let mut bad = Vec::new();
    // element 0 is zero, element 1 is one, for each width
    for (ty, bytes) in [(F4E2M1, 0x10u64), (B1, 0x02)] {
        for (i, want) in [(0, false), (1, true)] {
            let got = run(ty, bytes, i);
            if got != Ok([want; 3]) {
                bad.push(format!("{ty:?}[{i}]: {got:?}, want {want}"));
            }
        }
    }
    // F4E2M1 negative zero (0b1000) is zero
    let negative_zero = run(F4E2M1, 0x08, 0);
    if negative_zero != Ok([false; 3]) {
        bad.push(format!("F4E2M1 -0: {negative_zero:?}"));
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn a_four_bit_integer_condition_is_refused_by_the_checker() {
    for ty in [I4, U4] {
        assert!(check_kernel(&kernel(ty, 0)).is_err(), "{ty:?}");
    }
}

#[test]
fn a_float_or_bool_condition_is_taken_when_its_value_is_not_zero() {
    // (type, bits, taken): negative zero is zero; the smallest `F64` is not, even in an `F32` kernel
    let cases = [
        (Bool, 0, false),
        (Bool, 1, true),
        (F16, 0x8000, false),
        (F16, 0x3C00, true),
        (Bf16, 0x8000, false),
        (F32, 0x8000_0000, false),
        (F32, 1, true),
        (F64, 1 << 63, false),
        (F64, 1, true),
    ];
    for (ty, bits, want) in cases {
        // [integer `Select`, float `Select`, `If`]. A float `Select` rounds its condition to the compute type (the
        // emitted C tests `(float)c`), so the smallest `F64` is not taken there
        let float_select = want && !(ty == F64 && bits == 1);
        let got = run(ty, bits, 0);
        assert_eq!(got, Ok([want, float_select, want]), "{ty:?} {bits:#x}");
    }
}

#[test]
fn an_f32_condition_in_a_half_kernel_is_not_rounded_to_the_half_type() {
    // the smallest `F32` is zero in `F16` and `Bf16`, but the condition itself is not zero
    for compute in [F16, Bf16] {
        let u = |v| ScalarExpr::ConstInt(v, U32);
        let out = |value| {
            Block(vec![Stmt::Store {
                place: at(1, 0),
                value,
            }])
        };
        let mut k = kernel(F32, 0);
        k.compute = compute;
        k.params.truncate(2);
        k.body.0.truncate(1);
        k.body.0.push(Stmt::If {
            cond: ScalarExpr::Local(0),
            then: out(u(1)),
            els: out(u(0)),
        });
        assert_eq!(check_kernel(&k), Ok(()), "{compute:?}");
        let buffer = |t, bytes| KernelArg::Buffer(TypedBuffer::new(t, vec![1], vec![1], bytes));
        let smallest = 1u32.to_le_bytes().to_vec();
        let mut args = [buffer(F32, smallest), buffer(U32, vec![0; 4])];
        run_launch(&k, &mut args).expect("runs");
        let KernelArg::Buffer(b) = &args[1] else {
            unreachable!("a buffer")
        };
        assert_eq!(b.bytes, 1u32.to_le_bytes(), "{compute:?}: taken");
    }
}
