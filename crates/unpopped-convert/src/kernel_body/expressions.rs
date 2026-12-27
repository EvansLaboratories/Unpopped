// SPDX-License-Identifier: MIT OR Apache-2.0
//! Expressions: operands, operators, C's usual arithmetic conversions, casts and literals (ROADMAP U19).

use super::*;

impl<'s, 't> Walker<'s, 't> {
    pub(super) fn constant(&self, v: i64) -> (ScalarExpr, E) {
        if matches!(self.compute, E::I32 | E::I64 | E::U32 | E::U64) {
            (
                ScalarExpr::ConstInt(i128::from(v), self.compute),
                self.compute,
            )
        } else if int_range(self.compute).is_some() {
            // a narrow integer compute type (`uint8_t` buffers): an integer leaf is I32 at the narrowest, which is also C's `int`
            (ScalarExpr::ConstInt(i128::from(v), E::I32), E::I32)
        } else {
            (ScalarExpr::Const(v as f64), self.compute)
        }
    }

    pub(super) fn ty_of(&self, e: &ScalarExpr, at: Node<'_>) -> R<E> {
        let tys: Vec<Ty> = self.locals.iter().map(|l| l.ty()).collect();
        match infer_ty_in(e, self.compute, &tys) {
            Ok(Ty::Scalar(t)) => Ok(t),
            Ok(_) => self.not_yet(at, "a packed value"),
            Err(why) => self.outside(at, format!("`{}`: {why:?}", text(at, self.src))),
        }
    }

    /// `x++`, `++x`, `x--`, `--x` as a value (`a[bi++]`): the update goes before the statement and the value is a copy of the local
    /// taken at the right moment (before the update for the postfix form, after it for the prefix form). In the right operand of `&&`
    /// or `||` (which runs only sometimes) the hoisted update goes under an `If` on the left operand (`short_circuit`).
    fn update_value(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let (Some(arg), Some(op)) = (
            n.child_by_field_name("argument"),
            n.child_by_field_name("operator"),
        ) else {
            return self.not_yet(n, "an increment of an unexpected shape");
        };
        let mut stepped = Vec::new();
        if let Some((value, ty)) = self.step_element(n, &mut stepped)? {
            self.hoisted.append(&mut stepped);
            return Ok((ScalarExpr::Local(value), ty));
        }
        let Some(Sym::Scalar(local, ty, _)) = self.lookup(text(arg, self.src)) else {
            return self.not_yet(
                arg,
                "an increment of something that is not an integer local",
            );
        };
        let postfix = arg.start_byte() < op.start_byte();
        let copy = self.new_local(ty);
        let mut stmts = Vec::new();
        if postfix {
            stmts.push(Stmt::Let {
                local: copy,
                init: ScalarExpr::Local(local),
            });
        }
        self.update(n, &mut stmts)?;
        if !postfix {
            stmts.push(Stmt::Let {
                local: copy,
                init: ScalarExpr::Local(local),
            });
        }
        self.hoisted.append(&mut stmts);
        Ok((ScalarExpr::Local(copy), ty))
    }

    pub(super) fn expr(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let (e, _) = self.expr_raw(n)?;
        let t = self.ty_of(&e, n)?;
        Ok((e, t))
    }

    pub(super) fn expr_raw(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        match n.kind() {
            "parenthesized_expression" => match n.named_child(0) {
                Some(i) => self.expr_raw(i),
                None => self.not_yet(n, "an empty parenthesis"),
            },
            "identifier" => self.identifier(n),
            "number_literal" => self.number(n),
            // `true`/`false` promote to `int` 1/0, as in C
            "true" => Ok((ScalarExpr::ConstInt(1, E::I32), E::I32)),
            "false" => Ok((ScalarExpr::ConstInt(0, E::I32), E::I32)),
            "binary_expression" => self.binary_node(n),
            "unary_expression" => self.unary_node(n),
            "conditional_expression" => self.conditional(n),
            "cast_expression" => self.cast_node(n),
            "compound_literal_expression" => self.braced_scalar(n),
            "update_expression" => self.update_value(n),
            "assignment_expression" => self.assignment_value(n),
            "comma_expression" => self.comma_value(n),
            "subscript_expression" | "pointer_expression" => {
                if let Some(r) = self.layout_member(n)? {
                    return Ok(r);
                }
                self.read_element(n)
            }
            "field_expression" => {
                if let Some(r) = self.layout_member(n)? {
                    return Ok(r);
                }
                self.builtin(n)
            }
            "call_expression" => self.call_expr(n),
            "sizeof_expression" => self.sizeof_expr(n),
            "qualified_identifier" => match self.global_const(text(n, self.src), n)? {
                Some(v) => Ok(v),
                None => self.qualified_value(n),
            },
            other => self.not_yet(n, format!("a `{other}` expression")),
        }
    }

    pub(super) fn identifier(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let name = text(n, self.src);
        match self.lookup(name) {
            Some(Sym::Scalar(l, t, _)) => Ok((ScalarExpr::Local(l), t)),
            Some(Sym::Element(place, t)) => {
                let local = self.new_local(t);
                let place = (*place).clone();
                self.hoisted.push(Stmt::Load { local, place });
                Ok((ScalarExpr::Local(local), t))
            }
            Some(Sym::Struct(i)) => self.struct_as_value(&i, n),
            Some(Sym::Address(_)) => self.not_yet(
                n,
                format!("the address `{name}` used other than as `{name} & ~uintptr_t(3)` or `{name} & 2`"),
            ),
            Some(Sym::Buffer(..) | Sym::Alloc(..) | Sym::Pointer(..) | Sym::ParamArray(..) | Sym::PtrArray(..)
            | Sym::StructArray(..) | Sym::Row(..)) => {
                self.not_yet(n, format!("the array or pointer `{name}` used as a value"))
            }
            // a scalar kept in memory because its address is taken: a load
            Some(Sym::VecAlloc(alloc, elem, 1)) => {
                let lanes = self.vecalloc_lanes(alloc, (elem, 1));
                Ok((lanes[0].clone(), elem))
            }
            Some(Sym::Vector(..) | Sym::VecAlloc(..) | Sym::VecElement(..)) => self.not_yet(
                n,
                format!("the vector `{name}` used as a scalar (read a member, or assign it whole)"),
            ),
            None => self.unbound_name(name, n),
        }
    }

    /// A name with no symbol in scope: a file-scope constant, a macro, a limit constant, an unscoped enumerator, or nothing.
    fn unbound_name(&mut self, name: &str, n: Node<'_>) -> R<(ScalarExpr, E)> {
        match self.global_const(name, n)? {
            Some(v) => Ok(v),
            None if self.macros.contains_key(name) => {
                let v = self.macros[name];
                let t = if i32::try_from(v).is_ok() {
                    E::I32
                } else {
                    E::I64
                };
                Ok((ScalarExpr::ConstInt(i128::from(v), t), t))
            }
            None if self.limit_constant(name).is_some() => {
                Ok(self.limit_constant(name).expect("checked above"))
            }
            None if self.unscoped_enumerator(name).is_some() => {
                Ok(self.unscoped_enumerator(name).expect("checked above"))
            }
            None => self.not_yet(
                n,
                self.unexpanded_or(
                    name,
                    format!(
                        "the name `{name}`, which is not a parameter, local or file-scope constant"
                    ),
                ),
            ),
        }
    }

    pub(super) fn number(&self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        match parse_literal(text(n, self.src)) {
            Some(Lit::Int(v, t)) => Ok((ScalarExpr::ConstInt(v, t), t)),
            Some(Lit::Float(v, t)) if t == self.compute => Ok((ScalarExpr::Const(v), t)),
            // `0.5f` in a `double` kernel is a `float`: its value rounded to `f32`, widened where C widens it (`x * 0.5f` with a
            // `double` x), and `float` arithmetic on two of them stays `float`
            Some(Lit::Float(v, E::F32)) if self.compute == E::F64 => {
                let e = self.convert(ScalarExpr::Const(v), E::F64, E::F32, n)?;
                Ok((e, E::F32))
            }
            // `0.5` in a `float` kernel is a `double` in C: where its value is exact as an `f32`, that `f32` widened is the same
            // value, so the arithmetic around it stays `double`. An inexact one (`0.1`) has no `f64` constant to lower to
            Some(Lit::Float(v, E::F64)) if self.compute == E::F32 && f64::from(v as f32) == v => {
                let e = self.convert(ScalarExpr::Const(v), E::F32, E::F64, n)?;
                Ok((e, E::F64))
            }
            Some(Lit::Float(_, t)) => self.not_yet(
                n,
                format!(
                    "a {t:?} literal in a kernel whose compute type is {:?}",
                    self.compute
                ),
            ),
            None => self.not_yet(n, format!("the literal `{}`", text(n, self.src))),
        }
    }

    /// `p == nullptr` / `p != nullptr` (also `NULL`, either side): the null check of `truth_expr`. The pointer is present unless
    /// the caller declared it null; the result is a C `int`, whatever the compute type. `None` for any other comparison.
    fn null_comparison(&self, l: Node<'_>, r: Node<'_>, op: &str) -> Option<(ScalarExpr, E)> {
        if !matches!(op, "==" | "!=") {
            return None;
        }
        let is_null = |x: Node<'_>| matches!(text(x, self.src), "nullptr" | "NULL");
        let ptr = if is_null(r) {
            Some(l)
        } else if is_null(l) {
            Some(r)
        } else {
            None
        };
        let p = ptr.filter(|p| self.is_pointer_name(*p))?;
        let present = !self.pointer_is_null(text(p, self.src));
        let v = i64::from(present == (op == "!="));
        Some((ScalarExpr::ConstInt(i128::from(v), E::I32), E::I32))
    }

    pub(super) fn binary_node(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let (Some(l), Some(r), Some(op)) = (
            n.child_by_field_name("left"),
            n.child_by_field_name("right"),
            n.child_by_field_name("operator"),
        ) else {
            return self.not_yet(n, "a binary expression of an unexpected shape");
        };
        let op = text(op, self.src);
        if let Some(r) = self.parenthesised_type_sign(n, l, op, r) {
            return r;
        }
        if let Some(r) = self.word_half_bit(l, op, r) {
            return r;
        }
        if let Some(r) = self.struct_operator(n, (l, op, r)) {
            return r;
        }
        if let Some(r) = self.null_comparison(l, r, op) {
            return Ok(r);
        }
        let logical = matches!(op, "&&" | "||");
        let lv = if logical {
            self.truth_expr(l)?
        } else {
            self.expr(l)?
        };
        // A constant left operand decides the right one before it runs: `1 && r` and `0 || r` always evaluate `r` (so a read in
        // it is unconditional and may be hoisted); `0 && r` and `1 || r` never do (so it is not evaluated at all).
        let known = if logical { const_truth(&lv.0) } else { None };
        if let Some(t) = known {
            let short = (op == "&&") != t;
            if short {
                return Ok((ScalarExpr::ConstInt(i128::from(t), E::I32), E::I32));
            }
            let rv = self.truth_expr(r)?;
            let v = self.logical(op, lv.0, rv.0);
            return self.c_int(v, n);
        }
        if logical {
            return self.short_circuit(op, lv.0, r, n);
        }
        // C++17 evaluates a shift's left operand before its right: a value taken now when the right one writes something
        let lv = if matches!(op, "<<" | ">>") && self.may_write(r) {
            let local = self.new_local(lv.1);
            self.hoisted.push(Stmt::Let { local, init: lv.0 });
            (ScalarExpr::Local(local), lv.1)
        } else {
            lv
        };
        let rv = self.expr(r)?;
        self.binary(op, lv, rv, n)
    }

    /// `lv && r` / `lv || r`. A right operand that hoists nothing is pure and stays a `Select`. One that hoists a statement (a
    /// memory read, `i++`) may only run when the left operand lets it, as an arm of `?:`: the statements and the value go in an
    /// `If` on the left operand, and a local holds the C `int` result (the short-circuit value until then).
    fn short_circuit(
        &mut self,
        op: &str,
        lv: ScalarExpr,
        r: Node<'_>,
        n: Node<'_>,
    ) -> R<(ScalarExpr, E)> {
        // taken apart for the reason `conditional` gives: an inlined call in the operand flushes `hoisted`
        let outer = std::mem::take(&mut self.hoisted);
        let rv = self.truth_expr(r)?;
        let mut right = std::mem::replace(&mut self.hoisted, outer);
        if right.is_empty() {
            let v = self.logical(op, lv, rv.0);
            return self.c_int(v, n);
        }
        let and = op == "&&";
        // the value when the right operand runs is its truth: `1 && r`
        let one = self.constant(1).0;
        let v = self.logical("&&", one, rv.0);
        let value = self.c_int(v, n)?.0;
        let result = self.new_local(E::I32);
        right.push(Stmt::Assign {
            local: result,
            value,
        });
        self.hoisted.push(Stmt::Let {
            local: result,
            init: ScalarExpr::ConstInt(i128::from(!and), E::I32),
        });
        let (then, els) = if and {
            (right, Vec::new())
        } else {
            (Vec::new(), right)
        };
        self.hoisted.push(Stmt::If {
            cond: lv,
            then: Block(then),
            els: Block(els),
        });
        Ok((ScalarExpr::Local(result), E::I32))
    }

    /// The value of a comparison, `&&`, `||` or `!` is C's `int` 0 or 1, where the IR types it as the compute type.
    /// `truth_expr` takes the cast off again where the value is only tested.
    fn c_int(&self, v: (ScalarExpr, E), at: Node<'_>) -> R<(ScalarExpr, E)> {
        Ok((self.convert(v.0, v.1, E::I32, at)?, E::I32))
    }

    pub(super) fn logical(&self, op: &str, l: ScalarExpr, r: ScalarExpr) -> (ScalarExpr, E) {
        let (one, ty) = self.constant(1);
        let (zero, _) = self.constant(0);
        let truth = ScalarExpr::Select(Box::new(r), Box::new(one.clone()), Box::new(zero.clone()));
        let e = if op == "&&" {
            ScalarExpr::Select(Box::new(l), Box::new(truth), Box::new(zero))
        } else {
            ScalarExpr::Select(Box::new(l), Box::new(one), Box::new(truth))
        };
        (e, ty)
    }

    pub(super) fn binary(
        &self,
        op: &str,
        l: (ScalarExpr, E),
        r: (ScalarExpr, E),
        at: Node<'_>,
    ) -> R<(ScalarExpr, E)> {
        if matches!(op, "<<" | ">>") {
            return self.shift(op, l, r, at);
        }
        let common = self.common_type(l.1, r.1, at)?;
        let a = Box::new(self.convert(l.0, l.1, common, at)?);
        let b = Box::new(self.convert(r.0, r.1, common, at)?);
        let e = match op {
            "+" => ScalarExpr::Add(a, b),
            "-" => ScalarExpr::Sub(a, b),
            "*" => ScalarExpr::Mul(a, b),
            "/" => ScalarExpr::Div(a, b),
            "%" => return self.remainder(a, b, common, at),
            "&" => ScalarExpr::Binary(BinaryOp::BitAnd, a, b),
            "|" => ScalarExpr::Binary(BinaryOp::BitOr, a, b),
            "^" => ScalarExpr::Binary(BinaryOp::BitXor, a, b),
            "<" => ScalarExpr::Binary(BinaryOp::CmpLt, a, b),
            "<=" => ScalarExpr::Binary(BinaryOp::CmpLe, a, b),
            ">" => ScalarExpr::Binary(BinaryOp::CmpGt, a, b),
            ">=" => ScalarExpr::Binary(BinaryOp::CmpGe, a, b),
            "==" => ScalarExpr::Binary(BinaryOp::CmpEq, a, b),
            "!=" => ScalarExpr::Binary(BinaryOp::CmpNe, a, b),
            other => return self.not_yet(at, format!("the operator `{other}`")),
        };
        let t = self.ty_of(&e, at)?;
        if matches!(op, "<" | "<=" | ">" | ">=" | "==" | "!=") {
            return self.c_int((e, t), at);
        }
        Ok((e, t))
    }

    /// C `a % b` on integers: truncating, sign of the dividend, and `0` for a zero divisor (and for `MIN % -1`), as the
    /// total `Div` composes it (`docs/int-div-shift-semantics.md`, the PM ruling 2026-10-31): `Select(b == 0, 0, a - (a / b) * b)`.
    /// A zero divisor is undefined in C, so any total result is a refinement. Both operands are pure (a memory read is
    /// already a local), so naming each twice repeats no effect.
    pub(super) fn remainder(
        &self,
        a: Box<ScalarExpr>,
        b: Box<ScalarExpr>,
        ty: E,
        at: Node<'_>,
    ) -> R<(ScalarExpr, E)> {
        if int_range(ty).is_none() {
            return self.outside(at, "`%` on a floating-point operand (not valid C)");
        }
        let quotient = ScalarExpr::Div(a.clone(), b.clone());
        let product = ScalarExpr::Mul(Box::new(quotient), b.clone());
        let rem = ScalarExpr::Sub(a, Box::new(product));
        let is_zero = ScalarExpr::Binary(BinaryOp::CmpEq, b, Box::new(ScalarExpr::ConstInt(0, ty)));
        let e = ScalarExpr::Select(
            Box::new(is_zero),
            Box::new(ScalarExpr::ConstInt(0, ty)),
            Box::new(rem),
        );
        let t = self.ty_of(&e, at)?;
        Ok((e, t))
    }

    /// A shift's result has the type of its **left** operand alone (the right is not converted to it).
    pub(super) fn shift(
        &self,
        op: &str,
        l: (ScalarExpr, E),
        r: (ScalarExpr, E),
        at: Node<'_>,
    ) -> R<(ScalarExpr, E)> {
        let lt = promote(l.1);
        let a = self.convert(l.0, l.1, lt, at)?;
        let b = self.convert(r.0, r.1, lt, at)?;
        let bop = if op == "<<" {
            BinaryOp::Shl
        } else {
            BinaryOp::Shr
        };
        let e = ScalarExpr::Binary(bop, Box::new(a), Box::new(b));
        let t = self.ty_of(&e, at)?;
        Ok((e, t))
    }

    pub(super) fn common_type(&self, a: E, b: E, at: Node<'_>) -> R<E> {
        let (fa, fb) = (int_range(a).is_none(), int_range(b).is_none());
        if fa || fb {
            return match (fa, fb) {
                (true, true) if a == b => Ok(a),
                (true, true) if matches!((a, b), (E::F64, _) | (_, E::F64)) => Ok(E::F64),
                (true, false) => Ok(a),
                (false, true) => Ok(b),
                _ => self.not_yet(at, format!("an operation on {a:?} and {b:?}")),
            };
        }
        let (a, b) = (promote(a), promote(b));
        if a == b {
            return Ok(a);
        }
        let (ra, rb) = (int_rank(a), int_rank(b));
        Ok(if ra == rb {
            // equal width, different signedness: the unsigned one
            if is_unsigned(a) { a } else { b }
        } else if ra > rb {
            a
        } else {
            b
        })
    }

    /// `e` of type `from` as type `to`, by a `Cast` when they differ (C's implicit conversion made explicit).
    pub(super) fn convert(&self, e: ScalarExpr, from: E, to: E, at: Node<'_>) -> R<ScalarExpr> {
        if from == to {
            return Ok(e);
        }
        let float_to_int = int_range(from).is_none() && int_range(to).is_some();
        let spec = CastSpec {
            to,
            round: if float_to_int {
                RoundMode::TowardZero
            } else {
                RoundMode::NearestEven
            },
            sat: if float_to_int {
                Saturation::Clamp
            } else {
                Saturation::Wrap
            },
        };
        let out = ScalarExpr::Cast(Box::new(e), spec);
        self.ty_of(&out, at)?;
        Ok(out)
    }

    pub(super) fn unary_node(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let (Some(arg), Some(op)) = (
            n.child_by_field_name("argument"),
            n.child_by_field_name("operator"),
        ) else {
            return self.not_yet(n, "a unary expression of an unexpected shape");
        };
        let negation = text(op, self.src) == "!";
        let (v, t) = if negation {
            self.truth_expr(arg)?
        } else {
            self.expr(arg)?
        };
        match text(op, self.src) {
            "+" if int_range(t).is_some() => {
                let wide = promote(t);
                Ok((self.convert(v, t, wide, arg)?, wide))
            }
            "+" => Ok((v, t)),
            "-" => self.negated(v, t, arg),
            "!" => {
                let (one, _) = self.constant(1);
                let (zero, _) = self.constant(0);
                let e = ScalarExpr::Select(Box::new(v), Box::new(zero), Box::new(one));
                self.c_int((e, self.compute), n)
            }
            "~" if int_range(t).is_some() => {
                let wide = promote(t);
                let v = self.convert(v, t, wide, arg)?;
                let ones = match wide {
                    E::U32 => ScalarExpr::ConstInt(i128::from(u32::MAX), wide),
                    E::U64 => self.convert(ScalarExpr::ConstInt(-1, E::I64), E::I64, wide, n)?,
                    _ => ScalarExpr::ConstInt(-1, wide),
                };
                Ok((
                    ScalarExpr::Binary(BinaryOp::BitXor, Box::new(v), Box::new(ones)),
                    wide,
                ))
            }
            other => self.not_yet(n, format!("the unary operator `{other}`")),
        }
    }

    /// C's unary `-`: an integer is promoted and subtracted from zero, a float is negated.
    fn negated(&self, v: ScalarExpr, t: E, at: Node<'_>) -> R<(ScalarExpr, E)> {
        if int_range(t).is_none() {
            return Ok((ScalarExpr::Unary(UnaryOp::Neg, Box::new(v)), t));
        }
        let wide = promote(t);
        let v = self.convert(v, t, wide, at)?;
        Ok((
            ScalarExpr::Sub(Box::new(ScalarExpr::ConstInt(0, wide)), Box::new(v)),
            wide,
        ))
    }

    /// `(Acc)-x` / `(Acc)+x`, which the grammar reads as `(Acc) - x` because it does not know `Acc` is a type: when the name is a
    /// type and no variable has it, it is the C cast of the signed operand. Only an operand that binds tighter than the sign is
    /// taken, so a whole `(Acc) - (x * y)` shape is never cast as one value. `None` for any other binary expression.
    fn parenthesised_type_sign(
        &mut self,
        n: Node<'_>,
        l: Node<'_>,
        op: &str,
        r: Node<'_>,
    ) -> Option<R<(ScalarExpr, E)>> {
        let tight = matches!(
            r.kind(),
            "number_literal"
                | "identifier"
                | "call_expression"
                | "subscript_expression"
                | "field_expression"
                | "parenthesized_expression"
        );
        if !tight || !matches!(op, "-" | "+") || l.kind() != "parenthesized_expression" {
            return None;
        }
        let inner = l.named_child(0).filter(|i| i.kind() == "identifier")?;
        let name = text(inner, self.src);
        if self.lookup(name).is_some() {
            return None;
        }
        let to = self.ctype(name).ok()?;
        Some((|| {
            let (mut v, mut t) = self.expr(r)?;
            if op == "-" {
                (v, t) = self.negated(v, t, r)?;
            }
            Ok((self.convert_c(v, (t, to), self.is_bool_name(name), n)?, to))
        })())
    }

    pub(super) fn conditional(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let (Some(c), Some(a), Some(b)) = (
            n.child_by_field_name("condition"),
            n.child_by_field_name("consequence"),
            n.child_by_field_name("alternative"),
        ) else {
            return self.not_yet(n, "a conditional of an unexpected shape");
        };
        let cond = self.truth_expr(c)?.0;
        // each arm's statements are taken apart as they arrive: an inlined call in an arm flushes `hoisted`, so positions in it
        // are not stable across an arm
        let outer = std::mem::take(&mut self.hoisted);
        let (av, at) = self.expr(a)?;
        let mut a_loads = std::mem::take(&mut self.hoisted);
        let (bv, bt) = self.expr(b)?;
        let mut b_loads = std::mem::replace(&mut self.hoisted, outer);
        let common = self.common_type(at, bt, n)?;
        let av = self.convert(av, at, common, n)?;
        let bv = self.convert(bv, bt, common, n)?;
        if a_loads.is_empty() && b_loads.is_empty() {
            return Ok((
                ScalarExpr::Select(Box::new(cond), Box::new(av), Box::new(bv)),
                common,
            ));
        }
        // An arm reads memory, and only the arm taken may: `If (c) { loads_a; r = a } else { loads_b; r = b }`, the value in `r`.
        let r = self.new_local(common);
        a_loads.push(Stmt::Assign {
            local: r,
            value: av,
        });
        b_loads.push(Stmt::Assign {
            local: r,
            value: bv,
        });
        let zero = self.zero_of(common, n)?;
        self.hoisted.push(Stmt::Let {
            local: r,
            init: zero,
        });
        self.hoisted.push(Stmt::If {
            cond,
            then: Block(a_loads),
            els: Block(b_loads),
        });
        Ok((ScalarExpr::Local(r), common))
    }

    pub(super) fn cast_node(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let (Some(ty), Some(v)) = (
            n.child_by_field_name("type"),
            n.child_by_field_name("value"),
        ) else {
            return self.not_yet(n, "a cast of an unexpected shape");
        };
        let to = self.type_of(ty.child_by_field_name("type"), ty)?;
        let boolean = self.declared_bool(ty);
        if let Some(r) = self.pointer_to_integer(v, to, n)? {
            return Ok(r);
        }
        let (e, from) = self.expr(v)?;
        Ok((self.convert_c(e, (from, to), boolean, n)?, to))
    }

    /// `uint8_t{1}`, `float{x}`, `T{}`: a scalar of the written type, zero when the braces are empty. Braces forbid a narrowing
    /// conversion, so a source that compiles converts as `T(x)` does. A struct or vector type, or more than one element,
    /// declines.
    fn braced_scalar(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let decline = "a `compound_literal_expression` expression";
        let (Some(ty), Some(list)) = (
            n.child_by_field_name("type"),
            n.child_by_field_name("value"),
        ) else {
            return self.not_yet(n, decline);
        };
        let written = text(ty, self.src).trim();
        let Ok(to) = self.ctype(written) else {
            return self.not_yet(n, decline);
        };
        let mut c = list.walk();
        let items: Vec<_> = list
            .named_children(&mut c)
            .filter(|i| i.kind() != "comment")
            .collect();
        let (e, from) = match items[..] {
            [] => (ScalarExpr::ConstInt(0, E::I32), E::I32),
            [one] if !matches!(one.kind(), "initializer_list" | "initializer_pair") => {
                self.expr(one)?
            }
            _ => return self.not_yet(n, decline),
        };
        let boolean = self.is_bool_name(written);
        Ok((self.convert_c(e, (from, to), boolean, n)?, to))
    }
}

/// The truth of a constant expression, if it is one.
fn const_truth(e: &ScalarExpr) -> Option<bool> {
    match e {
        ScalarExpr::ConstInt(v, _) => Some(*v != 0),
        ScalarExpr::Const(v) => Some(*v != 0.0),
        _ => None,
    }
}
