// SPDX-License-Identifier: MIT OR Apache-2.0
//! `memcpy(&x, p, sizeof(x))` of a scalar local from memory (census wall: the gguf `memcpy(&qh, x[ib].qh, sizeof(qh))` that gathers
//! four bytes into a `uint32_t`). It is the load of `x`'s type from the pointer `p`, at `p`'s byte offset (an unaligned or
//! struct-field address included, as `memcpy` allows). Only that form lifts: the destination is the address of a plain scalar
//! local, the size is `sizeof` that local (or its byte count), the source a pointer into a buffer or array. A vector, struct or
//! array destination, a size that is not the local's, or a source that is not a pointer declines by name.

use super::pointer::{PtrVal, byte_size};
use super::{Fixed, R, Sym, Walker, int_range, text};
use tree_sitter::Node;
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Place, Stmt};
use unpopped_vocab::ElementKind as E;

/// Where a `memcpy` between scalar locals writes.
enum Target {
    Local(u32),
    Alloc(u32),
}

impl<'s, 't> Walker<'s, 't> {
    /// `memcpy(&x, src, n);` as a statement. `None` if the callee is not `memcpy`.
    pub(super) fn memcpy_statement(
        &mut self,
        call: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> Option<R<()>> {
        let callee = call
            .child_by_field_name("function")
            .map(|f| text(f, self.src))?;
        if !matches!(callee, "memcpy" | "std::memcpy" | "__builtin_memcpy") {
            return None;
        }
        Some(self.memcpy_scalar(call, out))
    }

    fn memcpy_scalar(&mut self, call: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let args = self.call_args(call);
        let [dst, src, size] = args.as_slice() else {
            return self.not_yet(call, "a `memcpy` with other than three arguments");
        };
        if self.memcpy_between_scalars(dst, src, *size, out)? {
            return Ok(());
        }
        let (name, local, ty, bytes) = self.memcpy_target(call, dst, *size)?;
        let Some(mut p) = self.ptr_expr(*src)? else {
            return self.not_yet(*src, "a `memcpy` from something that is not a pointer");
        };
        // the value is assembled from byte loads, little-endian: `memcpy` is allowed an unaligned source (a field at an even offset of
        // a packed block), which a wide aligned load would trap on
        // two bytes are assembled in 32 bits, the IR having no narrow integer leaf, and cut down afterwards
        let wide = match bytes {
            2 | 4 => E::U32,
            8 => E::U64,
            _ => {
                return self.not_yet(
                    call,
                    format!("a `memcpy` into `{name}` of {bytes} bytes (2, 4 and 8 lift)"),
                );
            }
        };
        (p.pointee, p.lanes) = (E::U8, 1);
        self.flush(out);
        let bits = self.memcpy_bytes(&p, bytes, wide, *src, out)?;
        // a 2-byte integer is the low half, wrapped; a 2-byte float takes those bits
        let (bits, held) = match (bytes, int_range(ty)) {
            (2, Some(_)) => (self.convert(bits, wide, ty, *src)?, ty),
            (2, None) => (self.convert(bits, wide, E::U16, *src)?, E::U16),
            _ => (bits, wide),
        };
        let value = if ty == held {
            bits
        } else {
            ScalarExpr::Bitcast(Box::new(bits), ty)
        };
        out.push(Stmt::Assign { local, value });
        Ok(())
    }

    /// `memcpy(&x, &y, n)` of one scalar local into another of the same size, `n` its size: the bits of `y`, read as `x`'s
    /// type. `false` for any other shape, which the pointer path serves.
    fn memcpy_between_scalars(
        &mut self,
        dst: &Node<'_>,
        src: &Node<'_>,
        size: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<bool> {
        let (Some(to), Some(from)) = (self.memcpy_dest_name(dst), self.memcpy_dest_name(src))
        else {
            return Ok(false);
        };
        // a local whose address is taken lives in a one-element allocation, at either end
        let (target, ty) = match self.lookup(to) {
            Some(Sym::Scalar(local, ty, Fixed::No)) if !self.bools.locals.contains(&local) => {
                (Target::Local(local), ty)
            }
            Some(Sym::VecAlloc(alloc, ty, 1)) if !self.bools.allocs.contains(&alloc) => {
                (Target::Alloc(alloc), ty)
            }
            _ => return Ok(false),
        };
        let (read, of) = match self.lookup(from) {
            Some(Sym::Scalar(source, of, _)) => (ScalarExpr::Local(source), of),
            Some(Sym::VecAlloc(alloc, of, 1)) if !self.bools.allocs.contains(&alloc) => {
                (self.vecalloc_lanes(alloc, (of, 1))[0].clone(), of)
            }
            _ => return Ok(false),
        };
        let bytes = byte_size(ty).filter(|b| byte_size(of) == Some(*b));
        let Some(bytes) = bytes else {
            return Ok(false);
        };
        let stated = self.stated_size(size);
        if !self.memcpy_size_ok(&stated, to, dst, bytes)
            && !self.memcpy_size_ok(&stated, from, src, bytes)
        {
            return self.not_yet(
                size,
                format!("a `memcpy` of `{stated}` bytes into `{to}`, which is {bytes}"),
            );
        }
        // two integers of one width convert bit for bit; anything else is a reinterpretation
        let value = if ty == of {
            read
        } else if int_range(ty).is_some() && int_range(of).is_some() {
            self.convert(read, of, ty, *src)?
        } else {
            ScalarExpr::Bitcast(Box::new(read), ty)
        };
        self.flush(out);
        out.push(match target {
            Target::Local(local) => Stmt::Assign { local, value },
            Target::Alloc(alloc) => Stmt::Store {
                place: Place::AllocRaw {
                    alloc,
                    byte_offset: ScalarExpr::ConstInt(0, E::I64),
                    elem: ty,
                },
                value,
            },
        });
        Ok(true)
    }

    /// The scalar named by a `memcpy` destination `&x`; `None` for any other shape.
    fn memcpy_dest_name(&self, dst: &Node<'_>) -> Option<&'s str> {
        (dst.kind() == "pointer_expression"
            && dst
                .child_by_field_name("operator")
                .is_some_and(|o| text(o, self.src) == "&"))
        .then(|| dst.child_by_field_name("argument"))
        .flatten()
        .filter(|a| a.kind() == "identifier")
        .map(|a| text(a, self.src))
    }

    /// The size argument as written, without spaces; `sizeof x` is written `sizeof(x)`.
    fn stated_size(&self, size: Node<'_>) -> String {
        let bare = |n: Node<'_>| text(n, self.src).split_whitespace().collect::<String>();
        match size.child_by_field_name("value") {
            Some(v) if size.kind() == "sizeof_expression" && v.kind() == "identifier" => {
                format!("sizeof({})", bare(v))
            }
            _ => bare(size),
        }
    }

    /// Whether the stated byte count is `sizeof` of the target (by name or by the written operand) or its literal size.
    fn memcpy_size_ok(&self, stated: &str, name: &str, dst: &Node<'_>, bytes: i64) -> bool {
        stated == format!("sizeof({name})")
            || stated
                == format!(
                    "sizeof({})",
                    text(
                        dst.child_by_field_name("argument").unwrap_or(*dst),
                        self.src
                    )
                )
            || super::scalars::plain_count(stated).map(i64::from) == Some(bytes)
    }

    /// Validates `memcpy(&x, src, n)`: returns the scalar local `x` (name, local, type) and its byte size.
    fn memcpy_target(
        &mut self,
        call: Node<'_>,
        dst: &Node<'_>,
        size: Node<'_>,
    ) -> R<(String, u32, E, i64)> {
        let target = self.memcpy_dest_name(dst);
        let Some(name) = target else {
            return self.not_yet(
                call,
                "a `memcpy` whose destination is not `&x` of a scalar local",
            );
        };
        let Some(Sym::Scalar(local, ty, fixed)) = self.lookup(name) else {
            return self.not_yet(
                call,
                format!("a `memcpy` into `{name}`, which is not a scalar local"),
            );
        };
        if !matches!(fixed, Fixed::No) {
            return self.not_yet(
                call,
                format!("a `memcpy` into the parameter or counter `{name}`"),
            );
        }
        let Some(bytes) = byte_size(ty) else {
            return self.not_yet(
                call,
                format!("a `memcpy` into `{name}`, whose size is unknown"),
            );
        };
        let stated = self.stated_size(size);
        let ok = self.memcpy_size_ok(&stated, name, dst, bytes);
        if !ok {
            return self.not_yet(
                size,
                format!("a `memcpy` of `{stated}` bytes into `{name}`, which is {bytes}"),
            );
        }
        Ok((name.to_string(), local, ty, bytes))
    }

    /// The little-endian value assembled from `bytes` byte loads at `p`, widened to `wide`.
    fn memcpy_bytes(
        &mut self,
        p: &PtrVal,
        bytes: i64,
        wide: E,
        src: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<ScalarExpr> {
        let mut acc: Option<ScalarExpr> = None;
        for k in 0..bytes {
            let mut q = p.clone();
            q.off = ScalarExpr::Add(
                Box::new(p.off.clone()),
                Box::new(ScalarExpr::ConstInt(i128::from(k), E::I64)),
            );
            let (place, _) = self.pointer_place(&q, None, src)?;
            let byte = self.new_local(E::U8);
            out.push(Stmt::Load { local: byte, place });
            let widened = self.convert(ScalarExpr::Local(byte), E::U8, wide, src)?;
            let placed = if k == 0 {
                widened
            } else {
                ScalarExpr::Binary(
                    BinaryOp::Shl,
                    Box::new(widened),
                    Box::new(ScalarExpr::ConstInt(i128::from(8 * k), wide)),
                )
            };
            acc = Some(match acc {
                None => placed,
                Some(prev) => ScalarExpr::Binary(BinaryOp::BitOr, Box::new(prev), Box::new(placed)),
            });
        }
        match acc {
            Some(bits) => Ok(bits),
            None => self.not_yet(src, "a `memcpy` of no bytes"),
        }
    }
}
