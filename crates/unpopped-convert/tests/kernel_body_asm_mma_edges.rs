// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the 1-bit `mma.sync.aligned` lift (round 63): the register constraints, the operand counts, `C` taken from its own
//! registers, and the shape the `m8n8k128` mnemonic names. With `A` and `B` all zero the XOR count is zero, so `D` is `C`.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{KernelFn, Stmt};
use unpopped::mma::{BitOp, MmaAtom};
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

/// What varies in one `m16n8k256` statement: `%0..%3` are the outputs, `%4..%9` the `A` and `B` inputs, `%10..%13` the `C`
/// inputs.
struct Asm {
    d: &'static str,
    c: &'static str,
    out_constraint: &'static str,
    a0: (&'static str, &'static str),
    d0: &'static str,
    tail: &'static str,
}

const GOOD: Asm = Asm {
    d: "%0, %1, %2, %3",
    c: "%10, %11, %12, %13",
    out_constraint: "=r",
    a0: ("r", "z"),
    d0: "d0",
    tail: "",
};

fn source(s: &Asm) -> String {
    let (d, c, o, tail) = (s.d, s.c, s.out_constraint, s.tail);
    let (ac, a0, d0) = (s.a0.0, s.a0.1, s.d0);
    format!(
        "void k(int32_t* out) {{ \
           int lane = threadIdx.x; uint32_t z = 0; float fz = (float)z; int d0, d1, d2, d3; \
           for (int i = 0; i < 1; i++) {{ \
             asm volatile(\"mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc {{{d}}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{{c}}}{tail};\" \
               : \"{o}\"({d0}), \"{o}\"(d1), \"{o}\"(d2), \"{o}\"(d3) \
               : \"{ac}\"({a0}), \"r\"(z), \"r\"(z), \"r\"(z), \"r\"(z), \"r\"(z), \
                 \"r\"(lane), \"r\"(lane + 10), \"r\"(lane + 20), \"r\"(lane + 30)); \
           }} \
           out[lane*4] = d0; out[lane*4+1] = d1; out[lane*4+2] = d2; out[lane*4+3] = d3; }}"
    )
}

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(
        &C,
        src,
        "k",
        LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32),
    )
}

fn declines(s: &Asm, needle: &str) {
    let e = lift(&source(s))
        .map(|_| ())
        .expect_err(&source(s))
        .to_string();
    assert!(e.contains(needle), "{e}");
}

#[test]
fn the_accumulator_comes_from_its_own_registers() {
    let k = lift(&source(&GOOD)).unwrap_or_else(|e| panic!("{e}"));
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_i32(&[128], &[-1; 128]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    let want: Vec<f64> = (0..32)
        .flat_map(|lane| [lane, lane + 10, lane + 20, lane + 30].map(f64::from))
        .collect();
    assert_eq!(o.to_f64_vec(), want);
}

#[test]
fn a_register_without_the_constraint_its_role_needs_declines() {
    let bad = [
        // `A` is an `r` input
        Asm {
            a0: ("n", "z"),
            ..GOOD
        },
        // a result is an integer register
        Asm {
            out_constraint: "=f",
            ..GOOD
        },
        // `C` may not read a write-only output
        Asm {
            c: "%0, %1, %2, %3",
            ..GOOD
        },
    ];
    for s in &bad {
        declines(s, "with these operands");
    }
}

#[test]
fn an_extra_operand_or_a_repeated_result_declines() {
    declines(
        &Asm {
            tail: ", %4",
            ..GOOD
        },
        "with these operands",
    );
    declines(
        &Asm {
            d: "%0, %0, %2, %3",
            ..GOOD
        },
        "with these operands",
    );
}

#[test]
fn a_loop_counter_result_and_a_float_register_decline() {
    declines(&Asm { d0: "i", ..GOOD }, "not an `int` local");
    declines(
        &Asm {
            a0: ("r", "fz"),
            ..GOOD
        },
        "not a 32-bit integer",
    );
}

#[test]
fn the_m8n8k128_mnemonic_names_its_own_atom() {
    let atom = MmaAtom::nvidia_m8n8k128_b1_s32(BitOp::Xor);
    let (d, a, b) = (
        atom.values(2) as usize,
        atom.values(0) as usize / 32,
        atom.values(1) as usize / 32,
    );
    let list = |from: usize, n: usize| {
        (from..from + n)
            .map(|i| format!("%{i}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let regs = |name: &str, c: &str, n: usize| {
        (0..n)
            .map(|i| format!("\"{c}\"({name}{i})"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let template = format!(
        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {{{}}}, {{{}}}, {{{}}}, {{{}}};",
        list(0, d),
        list(d, a),
        list(d + a, b),
        list(0, d)
    );
    let decls: String = (0..d)
        .map(|i| format!("int d{i} = 0; "))
        .chain((0..a).map(|i| format!("uint32_t a{i} = 0; ")))
        .chain((0..b).map(|i| format!("uint32_t b{i} = 0; ")))
        .collect();
    let src = format!(
        "void k(int32_t* out) {{ {decls}asm volatile(\"{template}\" : {} : {}, {}); out[0] = d0; }}",
        regs("d", "+r", d),
        regs("a", "r", a),
        regs("b", "r", b)
    );
    let k = lift(&src).unwrap_or_else(|e| panic!("{src}: {e}"));
    assert!(
        k.body
            .0
            .iter()
            .any(|s| matches!(s, Stmt::Mma { atom: x, .. } if *x == atom)),
        "{:?}",
        k.body
    );
}
