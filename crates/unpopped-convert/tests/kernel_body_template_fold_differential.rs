// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The `int` constant-expression folder of a template argument against an independent evaluator** (#866): `g<expr>()` beside
//! explicit specialisations `g<-20>` .. `g<20>` (each returns its own number) must reach the specialisation C++ reads `expr` as.
//! The expressions are generated from a tree (so the evaluator never parses text) and rendered with the least parentheses their
//! precedence allows, so left associativity, `* / %` over `+ -`, unary signs and the truncating `/` and `%` of negative operands
//! all decide the answer. The edges (`int` overflow, division by zero, a name) are separate tests.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

#[derive(Clone)]
enum E {
    Lit(i64),
    Neg(Box<E>),
    Pos(Box<E>),
    Bin(char, Box<E>, Box<E>),
}

/// The value as C evaluates it over `int`: `None` where an operand or result leaves `int`, or `/`, `%` divide by zero.
fn eval(e: &E) -> Option<i64> {
    let fit = |v: i64| i32::try_from(v).ok().map(i64::from);
    match e {
        E::Lit(v) => Some(*v),
        E::Neg(a) => fit(-eval(a)?),
        E::Pos(a) => eval(a),
        E::Bin(op, a, b) => {
            let (x, y) = (eval(a)?, eval(b)?);
            fit(match op {
                '+' => x + y,
                '-' => x - y,
                '*' => x * y,
                '/' if y == 0 => return None,
                '/' => x / y,
                _ if y == 0 => return None,
                _ => x % y,
            })
        }
    }
}

fn prec(e: &E) -> u8 {
    match e {
        E::Lit(_) => 4,
        E::Neg(_) | E::Pos(_) => 3,
        E::Bin('+' | '-', ..) => 1,
        E::Bin(..) => 2,
    }
}

/// `e` with the parentheses its precedence needs (a right operand of an equal level keeps them: `a - (b - c)`).
fn render(e: &E) -> String {
    let wrap = |c: &E, paren: bool| {
        if paren {
            format!("({})", render(c))
        } else {
            render(c)
        }
    };
    match e {
        E::Lit(v) => v.to_string(),
        E::Neg(a) => format!("-{}", wrap(a, prec(a) <= 3)),
        E::Pos(a) => format!("+{}", wrap(a, prec(a) <= 3)),
        E::Bin(op, a, b) => {
            let p = prec(e);
            format!("{} {op} {}", wrap(a, prec(a) < p), wrap(b, prec(b) <= p))
        }
    }
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }

    fn expr(&mut self, depth: u32) -> E {
        if depth == 0 || self.next(4) == 0 {
            return E::Lit(self.next(10) as i64);
        }
        match self.next(8) {
            0 => E::Neg(Box::new(self.expr(depth - 1))),
            1 => E::Pos(Box::new(self.expr(depth - 1))),
            k => {
                let op = ['+', '-', '*', '/', '%', '+', '-'][(k - 2) as usize];
                E::Bin(
                    op,
                    Box::new(self.expr(depth - 1)),
                    Box::new(self.expr(depth - 1)),
                )
            }
        }
    }
}

/// `g` with a specialisation for every value of -20..=20 that returns that value.
fn prelude() -> String {
    let mut s = String::from("template <int N> float g() { return 99.0f; } ");
    for v in -20..=20 {
        s.push_str(&format!("template <> float g<{v}>() {{ return {v}.0f; }} "));
    }
    s
}

fn run(k: &KernelFn, n: usize) -> Vec<f32> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[n as i64], &vec![0.0; n])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("four bytes")))
        .collect()
}

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!(
        "{}void k(float* out, const float* in) {{ {body} }}",
        prelude()
    );
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    lift_kernel_in(&C, &src, "k", &ctx)
}

#[test]
fn generated_expressions_pick_the_specialisation_c_picks() {
    let mut rng = Lcg(0x5EED_0866);
    let mut cases: Vec<(String, i64)> = Vec::new();
    while cases.len() < 160 {
        let e = rng.expr(3);
        if let Some(v) = eval(&e).filter(|v| (-20..=20).contains(v)) {
            // an expression that is only a literal exercises nothing
            if !matches!(e, E::Lit(_)) {
                cases.push((render(&e), v));
            }
        }
    }
    for chunk in cases.chunks(40) {
        let body: String = chunk
            .iter()
            .enumerate()
            .map(|(i, (text, _))| format!("out[{i}] = g<{text}>(); "))
            .collect();
        let k = lift(&body).unwrap_or_else(|e| panic!("declined: {e} for\n{body}"));
        let got = run(&k, chunk.len());
        for (i, (text, want)) in chunk.iter().enumerate() {
            assert_eq!(got[i], *want as f32, "g<{text}>");
        }
    }
    let ops: std::collections::BTreeSet<char> = cases
        .iter()
        .flat_map(|(t, _)| t.chars().filter(|c| "+-*/%()".contains(*c)))
        .collect();
    assert_eq!(
        ops.len(),
        7,
        "every operator and the parentheses occur: {ops:?}"
    );
}

#[test]
fn the_truncating_division_and_the_sign_of_a_remainder_follow_c() {
    let k = lift(
        "out[0] = g<(-7) / 2>(); out[1] = g<(-7) % 3>(); out[2] = g<7 % (-3)>(); out[3] = g<-7 / -2>(); \
         out[4] = g<100 / 10 / 5>(); out[5] = g<20 - 5 - 3>(); out[6] = g<2 * 3 % 4>(); out[7] = g<- -3>();",
    );
    // `- -3` is two unary signs
    let k = k.expect("lifts");
    assert_eq!(run(&k, 8), vec![-3.0, -1.0, 1.0, 3.0, 2.0, 12.0, 2.0, 3.0]);
}

#[test]
fn what_is_not_an_int_constant_declines_and_never_takes_the_primary() {
    for text in [
        "2147483647 + 1",     // the sum leaves int
        "-2147483647 - 2",    // so does this one
        "65536 * 65536",      // and the product
        "-(-2147483647 - 1)", // negating INT_MIN
        "2147483648 - 1",     // an operand that is not an int, though the result is
        "4294967296 - 4294967295",
        "3 / 0",   // no value
        "3 % 0",   // no value
        "(3 + 4",  // unbalanced
        "3 +",     // dangling
        "1.5 + 2", // not an integer literal
    ] {
        assert!(
            lift(&format!("out[0] = g<{text}>();")).is_err(),
            "`{text}` was folded or took the primary"
        );
    }
}

#[test]
fn a_literal_of_another_base_folds() {
    let k = lift("out[0] = g<0x10 - 12>(); out[1] = g<010 - 0b11>();");
    assert_eq!(run(&k.expect("lifts"), 2), vec![4.0, 5.0]);
}

#[test]
fn the_edge_of_int_still_folds() {
    // 2147483647 is INT_MAX and 2147483647 - 2147483647 is 0: each operand and result fits, so the fold has a value
    let k =
        lift("out[0] = g<2147483647 - 2147483647>(); out[1] = g<-2147483647 + 2147483647 + 3>();");
    assert_eq!(run(&k.expect("lifts"), 2), vec![0.0, 3.0]);
}
