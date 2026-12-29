// SPDX-License-Identifier: MIT OR Apache-2.0
//! File-scope constants, `sizeof` and dynamic shared memory (ROADMAP U19 slice 5, `docs/options-u19-slice5-decode-census.md`).
//! A `constexpr` or `const` global with an initialiser is read where its name is used, by evaluating its initialiser in an empty
//! scope (so it can name other globals and nothing local); a bare literal takes the declared type directly. `sizeof(T)` is a
//! `size_t` (`U64`) constant (a pointer is 8 bytes). `extern __shared__ T a[];` is one `Shared` allocation of the caller's
//! dynamic byte count divided by `sizeof(T)` (`LiftContext::with_dynamic_shared_bytes`).

use super::int_range;
use super::pointer::byte_size;
use super::{Fixed, Lit, R, Sym, Walker, parse_literal, text};
use std::collections::HashMap;
use tree_sitter::Node;
use unpopped::exec::{AllocDecl, Extent, MemorySpace};
use unpopped::ir::{CastSpec, Saturation, ScalarExpr};
use unpopped_vocab::ElementKind as E;

impl<'s, 't> Walker<'s, 't> {
    /// The value of the file-scope constant `name`, if there is one.
    pub(super) fn global_const(&mut self, name: &str, at: Node<'_>) -> R<Option<(ScalarExpr, E)>> {
        let Ok(key) = super::namespaces::resolve(&self.consts, name, at, self.src) else {
            return self.not_yet(
                at,
                format!("`{name}`, which is declared in more than one namespace"),
            );
        };
        let Some((tyname, init)) = key.and_then(|k| self.consts.get(k)).cloned() else {
            return Ok(None);
        };
        let to = match self.ctype(&tyname) {
            Ok(e) => e,
            Err(why) => return self.not_yet(at, format!("the constant `{name}`: {why}")),
        };
        let (e, t) = if init.kind() == "number_literal" {
            self.bare_literal(init, at)?
        } else {
            let saved = std::mem::replace(&mut self.scopes, vec![HashMap::new()]);
            let saved_loads = std::mem::take(&mut self.hoisted);
            let r = self.expr(init);
            self.scopes = saved;
            self.hoisted = saved_loads;
            r?
        };
        // An integer constant expression is a literal: `1 << 4` stays a literal 16, not a shift the oracle would have to type
        // inside a cast
        let e = match (fold(&e), t) {
            (Some(v), E::I32 | E::I64 | E::U32 | E::U64) => ScalarExpr::ConstInt(v, t),
            _ => e,
        };
        let boolean = self.is_bool_name(&tyname);
        Ok(Some((self.convert_c(e, (t, to), boolean, at)?, to)))
    }

    /// A literal as its own C type, with no requirement that it be the kernel's compute type (the declared type converts it).
    fn bare_literal(&self, n: Node<'_>, at: Node<'_>) -> R<(ScalarExpr, E)> {
        match parse_literal(text(n, self.src)) {
            Some(Lit::Int(v, t)) => Ok((ScalarExpr::ConstInt(v, t), t)),
            Some(Lit::Float(v, _)) => Ok((ScalarExpr::Const(v), self.compute)),
            None => self.not_yet(at, format!("the literal `{}`", text(n, self.src))),
        }
    }

    /// An operand tested for truth (`&&`, `||`, `!`, a condition): a **buffer pointer** is a null check, and is `1` (the buffer
    /// is bound) unless the caller declared it null (`LiftContext::with_null_buffer`); anything else is an ordinary expression.
    /// Whether the buffer or pointer `name` is null: declared so by the caller (`LiftContext::with_null_buffer`), or a pointer
    /// local whose base is a buffer parameter so declared (`const bool* m = m_ptr;` is null when `m_ptr` is).
    pub(super) fn pointer_is_null(&self, name: &str) -> bool {
        if self.null_buffers.contains(name) {
            return true;
        }
        match self.lookup(name) {
            Some(super::Sym::Pointer(p)) => match p.base {
                super::pointer::PBase::Buffer(i) => self
                    .params
                    .get(i as usize)
                    .is_some_and(|q| self.null_buffers.contains(&q.name)),
                super::pointer::PBase::Alloc(_) | super::pointer::PBase::Loaded(_) => false,
            },
            _ => false,
        }
    }

    /// `otherwise`, unless `name` is a macro the preprocessor could not expand: then the reason it could not (`the function-like
    /// macro `F``), so a decline names the macro, not an anonymous call or name.
    pub(super) fn unexpanded_or(&self, name: &str, otherwise: String) -> String {
        self.unexpanded
            .iter()
            .find(|(n, _)| n == name)
            .map_or(otherwise, |(_, why)| {
                format!("{why} (expansion is a later slice)")
            })
    }

    /// Whether `n` is the name of a buffer or pointer.
    pub(super) fn is_pointer_name(&self, n: Node<'_>) -> bool {
        n.kind() == "identifier"
            && matches!(
                self.lookup(text(n, self.src)),
                Some(super::Sym::Buffer(..) | super::Sym::Pointer(_))
            )
    }

    pub(super) fn truth_expr(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let operand = if n.kind() == "parenthesized_expression" {
            n.named_child(0).unwrap_or(n)
        } else {
            n
        };
        if operand.kind() == "identifier" {
            let name = text(operand, self.src);
            if matches!(
                self.lookup(name),
                Some(super::Sym::Buffer(..) | super::Sym::Pointer(_))
            ) {
                return Ok(self.constant(i64::from(!self.pointer_is_null(name))));
            }
        }
        let (v, t) = self.expr(n)?;
        Ok(match v {
            // a comparison or logical value only being tested: the IR's own 0/1, without the cast to `int`
            ScalarExpr::Cast(inner, spec) if spec.to == E::I32 && is_truth(&inner) => {
                (*inner, self.compute)
            }
            v => (v, t),
        })
    }

    /// `sizeof(T)` and `sizeof(T*)`: a `U64` constant. A grammar that does not know `T` as a type (`half`) parses `sizeof(T)` as
    /// `sizeof` of a parenthesised name, so the operand's text is read as a type name either way.
    pub(super) fn sizeof_expr(&self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let operand = n
            .child_by_field_name("type")
            .or_else(|| n.child_by_field_name("value"))
            .map(|o| {
                text(o, self.src)
                    .trim()
                    .trim_start_matches('(')
                    .trim_end_matches(')')
                    .trim()
                    .to_string()
            });
        let Some(name) = operand else {
            return self.not_yet(n, "a `sizeof` of an unexpected shape");
        };
        // a variable hides a type of the same name, so the symbols are asked first
        let size = if let Some(s) = self.sizeof_value(&name) {
            s
        } else if let Some(base) = name.strip_suffix('*') {
            let _ = base;
            8
        } else {
            let known = self.ctype(&name).ok().and_then(byte_size);
            match known {
                Some(s) => s,
                None => {
                    return self.not_yet(
                        n,
                        format!(
                            "`sizeof({name})` (only the scalar types and pointers to anything lift)"
                        ),
                    );
                }
            }
        };
        Ok((ScalarExpr::ConstInt(i128::from(size), E::U64), E::U64))
    }

    /// `sizeof` of an operand that names a value (C does not evaluate it), only where the C size is certain: a scalar or vector
    /// local, a whole array, a fully indexed array element, or the element behind a pointer (`*p`, `p[i]`). `None` for
    /// anything else: a pointer's own name may stand for an array of vectors, and an expression's C type is not the walker's
    /// (`a < b` is `bool` in C++ and `int` here).
    fn sizeof_value(&self, operand: &str) -> Option<i64> {
        let (deref, rest) = match operand.strip_prefix('*') {
            Some(r) => (true, r.trim_start()),
            None => (false, operand),
        };
        let (name, subscripts) = split_subscripts(rest)?;
        let subscripts = subscripts + usize::from(deref);
        match self.lookup(name)? {
            Sym::Scalar(local, t, fixed) if subscripts == 0 && fixed != Fixed::Counter => {
                let boolean = self.bools.locals.contains(&local);
                if boolean { Some(1) } else { byte_size(t) }
            }
            Sym::Vector(_, t, lanes) if subscripts == 0 => Some(byte_size(t)? * i64::from(lanes)),
            Sym::Alloc(alloc, t) => {
                let rank = self.alloc_dims.get(&alloc).map_or(1, Vec::len);
                let Extent::Static(count) = self.allocs.get(alloc as usize)?.extent else {
                    return None;
                };
                if subscripts == 0 {
                    Some(byte_size(t)? * i64::from(count))
                } else {
                    (subscripts == rank).then(|| byte_size(t)).flatten()
                }
            }
            Sym::Buffer(_, t) if subscripts == 1 => byte_size(t),
            Sym::Pointer(p) if subscripts == 1 && p.strukt.is_none() => {
                Some(byte_size(p.pointee)? * i64::from(p.lanes))
            }
            _ => None,
        }
    }

    /// The element count of a local or shared array: a constant integer expression (a literal, a file-scope constant, `sizeof`,
    /// arithmetic over them), positive.
    pub(super) fn fold_size(&mut self, n: Node<'_>) -> R<Option<u32>> {
        let saved = std::mem::take(&mut self.hoisted);
        let r = self.expr(n);
        let pre = std::mem::replace(&mut self.hoisted, saved);
        let (e, _) = r?;
        // a `const`/`constexpr` local with a known value is a constant expression here too (`__shared__ T s[kBr];`)
        // and so is what a `constexpr` call of such values returns (`s[ceildiv(9, 4)]`)
        Ok(fold_with(&e, &|x| match x {
            ScalarExpr::Local(l) => self.known_local(*l),
            _ => None,
        })
        .or_else(|| self.fold_after(&pre, &e))
        .and_then(|v| u32::try_from(v).ok())
        .filter(|v| *v > 0))
    }

    /// A known `const` local's value and declared type.
    pub(super) fn known_local(&self, l: u32) -> Option<(i128, Option<E>)> {
        let ty = self.locals.get(l as usize).map(|d| d.elem);
        self.known.get(&l).map(|v| (*v, ty))
    }

    /// `extern __shared__ T name[];`: the caller's dynamic shared memory as one array.
    pub(super) fn dynamic_shared_declaration(&mut self, n: Node<'_>, ty: E) -> R<()> {
        if self.launch.is_none() {
            return self.not_yet(
                n,
                "`extern __shared__` without a launch (use `lift_kernel_in`)",
            );
        }
        let Some(size) = byte_size(ty).filter(|s| *s > 0) else {
            return self.not_yet(
                n,
                format!("`extern __shared__` of {ty:?}, which has no whole-byte size"),
            );
        };
        let count = u32::try_from(i64::from(self.dyn_shared) / size).unwrap_or(0);
        if count == 0 {
            return self.not_yet(n, "`extern __shared__` with no dynamic shared memory given (`LiftContext::with_dynamic_shared_bytes`)");
        }
        let mut c = n.walk();
        let decls: Vec<_> = n.children_by_field_name("declarator", &mut c).collect();
        for d in decls {
            let id = d
                .child_by_field_name("declarator")
                .filter(|i| i.kind() == "identifier");
            let (true, Some(id)) = (d.kind() == "array_declarator", id) else {
                return self.not_yet(
                    d,
                    "an `extern __shared__` declarator that is not `T name[]`",
                );
            };
            let name = text(id, self.src).to_string();
            self.allocs.push(AllocDecl::new(
                name.clone(),
                MemorySpace::Shared,
                ty,
                Extent::Static(count),
            ));
            let index = u32::try_from(self.allocs.len() - 1).unwrap_or(u32::MAX);
            if self.declared_bool(n) {
                self.bools.allocs.insert(index);
            }
            self.scopes
                .last_mut()
                .expect("a scope is open")
                .insert(name, super::Sym::Alloc(index, ty));
        }
        Ok(())
    }
}

/// The value of a constant integer expression (literals, casts, arithmetic, shifts, bit operations, comparisons and a selected
/// arm), or `None` if it depends on anything else.
pub(super) fn fold(e: &ScalarExpr) -> Option<i128> {
    fold_with(e, &|_| None)
}

/// A binary operator folded over two known integers; `None` for an operator with no integer fold or a shift out of range.
fn fold_binary(op: unpopped::ir::BinaryOp, x: i128, y: i128) -> Option<i128> {
    use unpopped::ir::BinaryOp as B;
    Some(match op {
        B::Shl if (0..64).contains(&y) => x << y,
        B::Shr if (0..64).contains(&y) => x >> y,
        B::BitAnd => x & y,
        B::BitOr => x | y,
        B::BitXor => x ^ y,
        B::Min => x.min(y),
        B::Max => x.max(y),
        B::CmpEq => i128::from(x == y),
        B::CmpNe => i128::from(x != y),
        B::CmpLt => i128::from(x < y),
        B::CmpLe => i128::from(x <= y),
        B::CmpGt => i128::from(x > y),
        B::CmpGe => i128::from(x >= y),
        _ => return None,
    })
}

/// What a caller of [`fold_with`] knows about a leaf: its value, and its type where the expression alone does not say.
type Leaf<'a> = dyn Fn(&ScalarExpr) -> Option<(i128, Option<E>)> + 'a;

/// [`fold`] where `leaf` may give a value to an expression the plain fold cannot (a launch extent, a known constant local).
pub(super) fn fold_with(e: &ScalarExpr, leaf: &Leaf<'_>) -> Option<i128> {
    let fold = |x: &ScalarExpr| fold_with(x, leaf);
    let two = |a: &ScalarExpr, b: &ScalarExpr| Some((fold(a)?, fold(b)?));
    let v = match e {
        ScalarExpr::ConstInt(v, _) => *v,
        ScalarExpr::Cast(x, spec) => folded_cast(fold(x)?, spec),
        ScalarExpr::Add(a, b) => {
            let (x, y) = two(a, b)?;
            at_width(e, leaf, x.wrapping_add(y))
        }
        ScalarExpr::Sub(a, b) => {
            let (x, y) = two(a, b)?;
            at_width(e, leaf, x.wrapping_sub(y))
        }
        ScalarExpr::Mul(a, b) => {
            let (x, y) = two(a, b)?;
            at_width(e, leaf, x.wrapping_mul(y))
        }
        ScalarExpr::Div(a, b) => {
            let (x, y) = two(a, b)?;
            if y == 0 {
                return None;
            } else {
                at_width(e, leaf, x.checked_div(y)?)
            }
        }
        ScalarExpr::Binary(op, a, b) => {
            let (x, y) = two(a, b)?;
            let v = fold_binary(*op, x, y)?;
            if *op == unpopped::ir::BinaryOp::Shl {
                at_width(a, leaf, v)
            } else {
                v
            }
        }
        ScalarExpr::Select(c, a, b) => {
            if fold(c)? != 0 {
                fold(a)?
            } else {
                fold(b)?
            }
        }
        _ => return leaf(e).map(|(v, _)| v),
    };
    Some(v)
}

/// The integer type an expression's value has, read off its constants and casts (the walker casts both operands of an
/// arithmetic operator to their common type); `None` when only a leaf could say.
fn int_kind(e: &ScalarExpr, leaf: &Leaf<'_>) -> Option<E> {
    match e {
        ScalarExpr::ConstInt(_, t) => Some(*t),
        ScalarExpr::Cast(_, spec) => Some(spec.to),
        ScalarExpr::Add(a, b)
        | ScalarExpr::Sub(a, b)
        | ScalarExpr::Mul(a, b)
        | ScalarExpr::Div(a, b)
        | ScalarExpr::Select(_, a, b) => int_kind(a, leaf).or_else(|| int_kind(b, leaf)),
        ScalarExpr::Binary(_, a, _) => int_kind(a, leaf),
        _ => leaf(e).and_then(|(_, t)| t),
    }
}

/// `v` wrapped to the width of `e`'s type: C's constant arithmetic is modulo the type's width for an unsigned type (and
/// undefined on signed overflow, so wrapping refines it).
fn at_width(e: &ScalarExpr, leaf: &Leaf<'_>, v: i128) -> i128 {
    match int_kind(e, leaf).and_then(int_range) {
        Some((lo, hi)) => v.wrapping_sub(lo).rem_euclid(hi - lo + 1) + lo,
        None => v,
    }
}

/// A constant integer after a cast: wrapped (or clamped) to an integer target, as the kernel does at run time.
fn folded_cast(v: i128, spec: &CastSpec) -> i128 {
    match int_range(spec.to) {
        Some((lo, hi)) if spec.sat == Saturation::Clamp => v.clamp(lo, hi),
        Some((lo, hi)) => (v - lo).rem_euclid(hi - lo + 1) + lo,
        None => v,
    }
}

/// A comparison, or the `Select` of 0 and 1 that `&&`, `||` and `!` lift to.
fn is_truth(e: &ScalarExpr) -> bool {
    let bit = |a: &ScalarExpr| match a {
        ScalarExpr::ConstInt(v, _) => matches!(v, 0 | 1),
        ScalarExpr::Const(v) => *v == 0.0 || *v == 1.0,
        ScalarExpr::Select(..) => is_truth(a),
        _ => false,
    };
    match e {
        ScalarExpr::Binary(op, ..) => op.is_cmp(),
        ScalarExpr::Select(_, a, b) => bit(a) && bit(b),
        _ => false,
    }
}

/// `name` or `name[..][..]` as the name and the number of subscripts; `None` for any other text.
fn split_subscripts(text: &str) -> Option<(&str, usize)> {
    let end = text
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(text.len());
    let (name, mut rest) = text.split_at(end);
    let mut count = 0;
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            return (!name.is_empty()).then_some((name, count));
        }
        let mut depth = 0usize;
        let close = rest.strip_prefix('[')?.char_indices().find_map(|(i, c)| {
            match c {
                '[' => depth += 1,
                ']' if depth == 0 => return Some(i + 2),
                ']' => depth -= 1,
                _ => {}
            }
            None
        })?;
        rest = &rest[close..];
        count += 1;
    }
}
