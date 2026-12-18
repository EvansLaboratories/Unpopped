// SPDX-License-Identifier: MIT OR Apache-2.0
//! Template deduction from a vector argument (ROADMAP U19): `add(a, b)` with `template <typename T> T add(T a, T b)` and `a`,
//! `b` of type `float2` deduces `T` as `float2`. The argument is a vector local, an element of a vector pointer, or a
//! `make_<type>(...)` call; any other argument deduces nothing.

use super::scalars::vector_type;
use super::{Sym, Walker, text};
use tree_sitter::Node;
use unpopped_vocab::ElementKind as E;

/// The C++ name of the vector of `lanes` lanes of `elem` (`float2`), when the walker has one.
fn vector_name(elem: E, lanes: u8) -> Option<String> {
    let base = match elem {
        E::F32 => "float",
        E::F64 => "double",
        E::I32 => "int",
        E::U32 => "uint",
        E::F16 => "half",
        E::Bf16 => "__nv_bfloat16",
        _ => return None,
    };
    Some(format!("{base}{lanes}"))
}

impl Walker<'_, '_> {
    /// The C++ vector type of the argument `a`, when it is certain; `None` for any other argument.
    pub(super) fn vector_spelling(&self, a: Node<'_>) -> Option<String> {
        let (elem, lanes) = match a.kind() {
            "identifier" => match self.lookup(text(a, self.src))? {
                Sym::Vector(_, e, n) | Sym::VecAlloc(_, e, n) | Sym::VecElement(_, e, n)
                    if n > 1 =>
                {
                    (e, n)
                }
                _ => return None,
            },
            "subscript_expression" => {
                let base = a
                    .child_by_field_name("argument")
                    .filter(|b| b.kind() == "identifier")?;
                match self.lookup(text(base, self.src))? {
                    Sym::Pointer(p) if p.lanes > 1 && p.strukt.is_none() => (p.pointee, p.lanes),
                    _ => return None,
                }
            }
            "call_expression" => {
                let callee = text(a.child_by_field_name("function")?, self.src);
                vector_type(callee.strip_prefix("make_")?)?
            }
            _ => return None,
        };
        vector_name(elem, lanes)
    }
}
