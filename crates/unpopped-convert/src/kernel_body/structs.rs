// SPDX-License-Identifier: MIT OR Apache-2.0
//! Structs (ROADMAP U19 slice 4d, `docs/options-u19-slice5-decode-census.md`): a C `struct` of scalar fields, fixed-size arrays and
//! nested structs is **scalarized**: an instance is one scalar local per scalar field, one `Private` allocation per array
//! field, and the nested instances likewise. A kernel parameter of struct type becomes one `ParamKind::Struct` (scalar fields
//! only; nested fields are flattened with dotted names). Member functions, pointer fields, bit-fields and brace initialisers
//! decline by name. An uninitialised field starts at zero (C leaves it indeterminate until written).

use super::{Fixed, R, Sym, Walker, text};
use std::collections::HashMap;
use std::rc::Rc;
use tree_sitter::Node;
use unpopped::exec::{AllocDecl, Extent, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, Place, Stmt, Unroll};
use unpopped_vocab::ElementKind as E;

/// The most elements of a struct parameter's array field that are flattened to scalar fields (`Select` ladders grow with it).
pub(super) const MAX_PARAM_ARRAY: u32 = 320;

/// The size of an array field, as written.
#[derive(Clone, Debug)]
pub(super) enum ArrSize {
    /// `T name[8]`.
    Lit(u32),
    /// `T name[VEC_SIZE]`: a file-scope `constexpr`.
    Named(String),
    /// `T name[(ROWS) + 1]`: integer arithmetic over literals and file-scope `constexpr` names.
    Expr(String),
}

/// One field of a struct definition, as written.
#[derive(Clone, Debug)]
pub(super) struct FieldDef {
    pub(super) name: String,
    /// The type text (`float`, `uint32_t`, another struct's name).
    pub(super) ty: String,
    /// The element count of an array field: a literal or the name of a file-scope constant.
    pub(super) array: Option<ArrSize>,
    /// The extents after the first of a multi-dimensional array field.
    pub(super) more: Vec<ArrSize>,
    /// A pointer field (`T* name`): held in an instance as a symbolic pointer, so only a brace list or a copy can build it.
    pub(super) pointer: bool,
    /// A `const T*` pointer field: what a launch binds it to need only be readable.
    pub(super) read_only: bool,
    /// Why this field cannot be scalarized, if it cannot (a bit-field, ...).
    pub(super) unsupported: Option<String>,
}

/// An instance of a struct: its fields, each a scalar local, a private array or a nested instance.
pub(super) struct StructInst {
    /// The struct's type name (its methods are looked up by it).
    pub(super) sname: String,
    pub(super) fields: Vec<(String, Sym)>,
}

/// The struct definitions of the source, by name, in field order.
pub(super) fn collect_structs(root: Node<'_>, src: &str) -> HashMap<String, Vec<FieldDef>> {
    let mut out = HashMap::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if n.kind() == "struct_specifier"
            && let (Some(name), Some(body)) =
                (n.child_by_field_name("name"), n.child_by_field_name("body"))
        {
            out.insert(text(name, src).to_string(), struct_fields(body, src));
        }
        let mut c = n.walk();
        stack.extend(n.children(&mut c));
    }
    out
}

fn struct_fields(body: Node<'_>, src: &str) -> Vec<FieldDef> {
    let mut out = Vec::new();
    let mut c = body.walk();
    for f in body
        .named_children(&mut c)
        .filter(|f| f.kind() == "field_declaration")
    {
        let ty = f
            .child_by_field_name("type")
            .map(|t| {
                text(t, src)
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default();
        let mut dc = f.walk();
        for d in f.children_by_field_name("declarator", &mut dc) {
            // `static T init();` is a method declaration (its definition may follow out of the class), not data
            if d.kind() == "function_declarator" {
                continue;
            }
            // `const T* p`: the qualifier is a sibling of the type, and says what the pointer may be used for
            let read_only = d.kind() == "pointer_declarator" && {
                let mut qc = f.walk();
                f.children(&mut qc)
                    .any(|q| q.kind() == "type_qualifier" && text(q, src) == "const")
            };
            let mut field = field_of(d, &ty, src);
            field.read_only = read_only;
            out.push(field);
        }
    }
    out
}

/// The extent of a field array: a positive literal, a named constant, or arithmetic on literals (`(128) / 4`, from `vec_size / 4`).
pub(super) fn array_extent(s: Node<'_>, src: &str) -> Option<ArrSize> {
    // an extent substituted from a template argument arrives parenthesised (`data[(4)]`)
    let mut t = text(s, src).trim();
    while let Some(inner) = t.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        t = inner.trim();
    }
    let ident = !t.is_empty()
        && !t.starts_with(|c: char| c.is_ascii_digit())
        && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    match super::scalars::plain_count(t) {
        Some(n) if n > 0 => Some(ArrSize::Lit(n)),
        _ if ident => Some(ArrSize::Named(t.to_string())),
        // an extent that is arithmetic on literals (`(128) / 4`, from `vec_size / 4`)
        _ => super::context::literal_expression(text(s, src))
            .and_then(|v| u32::try_from(v).ok())
            .filter(|v| *v > 0)
            .map(ArrSize::Lit)
            .or_else(|| {
                let t = text(s, src).trim();
                let arithmetic = t
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || " _()+-*/%".contains(c));
                (arithmetic && t.chars().any(|c| c.is_ascii_alphabetic() || c == '_'))
                    .then(|| ArrSize::Expr(t.to_string()))
            }),
    }
}

/// The element of a struct parameter's array that index `ie` names, over the element locals: a balanced tree of
/// `Select(i < mid, lower half, upper half)` down to `Select(i == k, vk, zero)` leaves, so its depth is the log of the length
/// (a linear ladder of 320 elements overflows the stack of a consumer that recurses over it). **An index outside `0..n`
/// reaches a leaf it does not equal and reads `zero`**, a negative one of an unsigned type being a huge one.
pub(super) fn index_ladder(ie: &ScalarExpr, it: E, locals: &[u32], zero: ScalarExpr) -> ScalarExpr {
    ladder_range(ie, it, locals, 0, &zero)
}

fn ladder_range(
    ie: &ScalarExpr,
    it: E,
    locals: &[u32],
    first: usize,
    zero: &ScalarExpr,
) -> ScalarExpr {
    let int = |k: usize| ScalarExpr::ConstInt(i128::from(i64::try_from(k).unwrap_or(i64::MAX)), it);
    let cmp = |op, rhs: ScalarExpr| ScalarExpr::Binary(op, Box::new(ie.clone()), Box::new(rhs));
    match locals {
        [] => zero.clone(),
        [l] => ScalarExpr::Select(
            Box::new(cmp(unpopped::ir::BinaryOp::CmpEq, int(first))),
            Box::new(ScalarExpr::Local(*l)),
            Box::new(zero.clone()),
        ),
        _ => {
            let mid = locals.len() / 2;
            ScalarExpr::Select(
                Box::new(cmp(unpopped::ir::BinaryOp::CmpLt, int(first + mid))),
                Box::new(ladder_range(ie, it, &locals[..mid], first, zero)),
                Box::new(ladder_range(ie, it, &locals[mid..], first + mid, zero)),
            )
        }
    }
}

/// A field the walker cannot model, kept with the reason it declines.
fn bad_field(ty: &str, name: &str, why: &str) -> FieldDef {
    FieldDef {
        name: name.to_string(),
        ty: ty.to_string(),
        array: None,
        more: Vec::new(),
        pointer: false,
        read_only: false,
        unsupported: Some(why.to_string()),
    }
}

/// A `T name[N]` field (`T name[N][M]` too): its extents, or the reason it declines.
fn array_field_of(d: Node<'_>, ty: &str, src: &str) -> FieldDef {
    // the outermost declarator is the last dimension written
    let mut sizes = Vec::new();
    let mut cur = d;
    while cur.kind() == "array_declarator" {
        sizes.push(
            cur.child_by_field_name("size")
                .and_then(|s| array_extent(s, src)),
        );
        let Some(inner) = cur.child_by_field_name("declarator") else {
            break;
        };
        cur = inner;
    }
    let id = Some(cur).filter(|i| i.kind() == "field_identifier");
    let mut extents = sizes.into_iter().rev().collect::<Option<Vec<_>>>();
    let first = extents
        .as_mut()
        .filter(|e| !e.is_empty())
        .map(|e| e.remove(0));
    match (id, first) {
        (Some(id), Some(n)) => FieldDef {
            name: text(id, src).to_string(),
            ty: ty.to_string(),
            array: Some(n),
            more: extents.unwrap_or_default(),
            pointer: false,
            read_only: false,
            unsupported: None,
        },
        _ => bad_field(
            ty,
            text(d, src),
            "an array field that is not `T name[N]` with a positive literal or constant `N`",
        ),
    }
}

/// A `T* name` field.
fn pointer_field_of(d: Node<'_>, ty: &str, src: &str) -> FieldDef {
    let id = d
        .child_by_field_name("declarator")
        .filter(|i| i.kind() == "field_identifier");
    match id {
        Some(i) => FieldDef {
            name: text(i, src).to_string(),
            ty: ty.to_string(),
            array: None,
            more: Vec::new(),
            pointer: true,
            read_only: false,
            unsupported: None,
        },
        None => bad_field(ty, text(d, src), "a pointer field that is not `T* name`"),
    }
}

fn field_of(d: Node<'_>, ty: &str, src: &str) -> FieldDef {
    match d.kind() {
        "field_identifier" => FieldDef {
            name: text(d, src).to_string(),
            ty: ty.to_string(),
            array: None,
            more: Vec::new(),
            pointer: false,
            read_only: false,
            unsupported: None,
        },
        "array_declarator" => array_field_of(d, ty, src),
        "pointer_declarator" => pointer_field_of(d, ty, src),
        other => bad_field(ty, text(d, src), &format!("a `{other}` field")),
    }
}

impl<'s, 't> Walker<'s, 't> {
    /// Whether `name` is a struct defined in this source.
    pub(super) fn is_struct(&self, name: &str) -> bool {
        self.structs.contains_key(name)
    }

    /// The struct a type node names, plain (`S`) or namespace-qualified (`ns::inner::S`, resolved by its last segment, since
    /// structs are collected by short name across namespaces), if it is one of this source's structs.
    pub(super) fn struct_named(&self, t: Node<'_>) -> Option<&'s str> {
        let id = match t.kind() {
            "type_identifier" => t,
            "qualified_identifier" => {
                let mut cur = t;
                while let Some(inner) = cur
                    .child_by_field_name("name")
                    .filter(|n| n.kind() == "qualified_identifier")
                {
                    cur = inner;
                }
                cur.child_by_field_name("name")
                    .filter(|n| n.kind() == "type_identifier")?
            }
            _ => return None,
        };
        let name = text(id, self.src);
        self.is_struct(name).then_some(name)
    }

    /// The struct a type alias in scope names (`using Tile = ns::SmemTile2D<float, 16, 16, 1>;` is the instance `SmemTile2D__t0`),
    /// resolved by its last segment like [`Self::struct_named`].
    pub(super) fn struct_through_alias(&self, t: Node<'_>) -> Option<String> {
        if !matches!(t.kind(), "type_identifier" | "qualified_identifier") {
            return None;
        }
        let resolved = self.resolve_alias_text(text(t, self.src));
        let last = resolved.rsplit("::").next()?.trim();
        self.is_struct(last).then(|| last.to_string())
    }

    /// A fresh instance of `sname`: every field zero, every array a private allocation; its statements go to `out`.
    pub(super) fn new_struct(
        &mut self,
        sname: &str,
        label: &str,
        at: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<Rc<StructInst>> {
        let Some(defs) = self.structs.get(sname).cloned() else {
            return self.not_yet(at, format!("the struct `{sname}`"));
        };
        let mut fields = Vec::new();
        for f in defs {
            if let Some(why) = &f.unsupported {
                return self.not_yet(at, format!("the field `{}` of `{sname}`: {why}", f.name));
            }
            let path = format!("{label}.{}", f.name);
            if f.pointer {
                return self.not_yet(at, format!("the pointer field `{path}` of `{sname}`: build the struct from a brace list or a copy of another instance"));
            }
            fields.push((f.name.clone(), self.new_field(&f, &path, at, out)?));
        }
        Ok(Rc::new(StructInst {
            sname: sname.to_string(),
            fields,
        }))
    }

    pub(super) fn new_field(
        &mut self,
        f: &FieldDef,
        path: &str,
        at: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<Sym> {
        if self.is_struct(&f.ty) {
            if f.array.is_some() {
                return self.not_yet(at, format!("an array of structs (`{path}`)"));
            }
            return Ok(Sym::Struct(self.new_struct(&f.ty, path, at, out)?));
        }
        if let Some(shape) = super::vector_type(&f.ty) {
            if !f.more.is_empty() {
                return self.not_yet(at, format!("a multi-dimensional vector array (`{path}`)"));
            }
            return self.new_vector_field(f, path, shape, at, out);
        }
        let e = match self.ctype(&f.ty) {
            Ok(e) => e,
            Err(why) => return self.not_yet(at, format!("the field `{path}`: {why}")),
        };
        let boolean = self.is_bool_name(&f.ty);
        match f.array.clone() {
            None => {
                let local = self.new_local(e);
                if boolean {
                    self.bools.locals.insert(local);
                }
                out.push(Stmt::Let {
                    local,
                    init: self.zero_of(e, at)?,
                });
                Ok(Sym::Scalar(local, e, Fixed::No))
            }
            Some(sz) => self.new_array_field(f, (&sz, e), path, at, out),
        }
    }

    /// An array field: one `Private` allocation of the whole extent, zero-filled, with the dimensions kept for a multi-index read.
    fn new_array_field(
        &mut self,
        f: &FieldDef,
        (sz, e): (&ArrSize, E),
        path: &str,
        at: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<Sym> {
        let boolean = self.is_bool_name(&f.ty);
        let dims = self.field_dims(sz, &f.more, at)?;
        let n = self.array_count(&dims, path, at)?;
        if self.launch.is_none() {
            return self.not_yet(
                at,
                format!("the array field `{path}` without a launch (use `lift_kernel_launched`)"),
            );
        }
        self.allocs.push(AllocDecl::new(
            path,
            MemorySpace::Private,
            e,
            Extent::Static(n),
        ));
        let alloc = u32::try_from(self.allocs.len() - 1).unwrap_or(u32::MAX);
        if boolean {
            self.bools.allocs.insert(alloc);
        }
        if dims.len() > 1 {
            self.alloc_dims.insert(alloc, dims);
        }
        self.zero_fill(alloc, e, n, at, out)?;
        Ok(Sym::Alloc(alloc, e))
    }

    /// The extent of every dimension of an array field.
    fn field_dims(&mut self, first: &ArrSize, more: &[ArrSize], at: Node<'_>) -> R<Vec<u32>> {
        std::iter::once(first)
            .chain(more)
            .map(|sz| self.arr_count(sz, at))
            .collect()
    }

    /// The elements of an array of these extents.
    fn array_count(&self, dims: &[u32], path: &str, at: Node<'_>) -> R<u32> {
        match dims.iter().try_fold(1u32, |n, d| n.checked_mul(*d)) {
            Some(n) => Ok(n),
            None => self.not_yet(at, format!("the array field `{path}`, which is too large")),
        }
    }

    /// The element count an array field's size names.
    pub(super) fn arr_count(&mut self, sz: &ArrSize, at: Node<'_>) -> R<u32> {
        match sz {
            ArrSize::Lit(n) => Ok(*n),
            ArrSize::Expr(written) => self.arr_expression(written, at),
            ArrSize::Named(name) => {
                let Some((e, _)) = self.global_const(name, at)? else {
                    return self.not_yet(
                        at,
                        format!("the array size `{name}`, which is not a file-scope constant"),
                    );
                };
                match super::globals::fold(&e)
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|v| *v > 0)
                {
                    Some(n) => Ok(n),
                    None => self.not_yet(
                        at,
                        format!(
                            "the array size `{name}`, which is not a positive integer constant"
                        ),
                    ),
                }
            }
        }
    }

    /// An array extent that is arithmetic over literals and file-scope constants: each name read as its constant value, then the
    /// whole as a literal expression.
    fn arr_expression(&mut self, written: &str, at: Node<'_>) -> R<u32> {
        match self
            .constant_text(written, at)?
            .and_then(|v| u32::try_from(v).ok())
            .filter(|v| *v > 0)
        {
            Some(n) => Ok(n),
            None => self.not_yet(
                at,
                format!("the array size `{written}`, which is not a positive integer constant"),
            ),
        }
    }

    /// The value of integer arithmetic over literals and file-scope constants written as `written`; `None` when it is not
    /// such an expression (an unbalanced parenthesis, a float), a decline when a name is no file-scope integer constant.
    pub(super) fn constant_text(&mut self, written: &str, at: Node<'_>) -> R<Option<i64>> {
        let mut folded = String::new();
        let mut word = String::new();
        for c in written.chars().chain(std::iter::once(' ')) {
            if c.is_ascii_alphanumeric() || c == '_' {
                word.push(c);
                continue;
            }
            if !word.is_empty() {
                if word.starts_with(|d: char| d.is_ascii_digit()) {
                    folded.push_str(&word);
                } else {
                    let value = self
                        .global_const(&word, at)?
                        .and_then(|(e, _)| super::globals::fold(&e));
                    let Some(v) = value else {
                        return self.not_yet(
                            at,
                            format!("the array size `{written}`: `{word}` is not a file-scope integer constant"),
                        );
                    };
                    folded.push_str(&format!("({v})"));
                }
                word.clear();
            }
            folded.push(c);
        }
        Ok(super::context::literal_expression(&folded))
    }

    /// A loop storing zero into every element of a private array (the oracle traps a read of an unwritten one; C leaves it
    /// indeterminate).
    /// A field of CUDA vector type: `float4 v;` is one scalar local per lane; `float4 data[N];` is an allocation of `N * lanes`
    /// scalars held as a pointer whose pointee is the vector (so `data[i]`, `data[i].x` and `((float*)data)[k]` work as for a
    /// local vector array), zero at construction.
    fn new_vector_field(
        &mut self,
        f: &FieldDef,
        path: &str,
        (elem, lanes): (E, u8),
        at: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<Sym> {
        let Some(sz) = f.array.clone() else {
            let mut ls = [0u32; 4];
            for l in ls.iter_mut().take(usize::from(lanes)) {
                *l = self.new_local(elem);
                out.push(Stmt::Let {
                    local: *l,
                    init: self.zero_of(elem, at)?,
                });
            }
            return Ok(Sym::Vector(ls, elem, lanes));
        };
        let n = self.arr_count(&sz, at)?;
        if self.launch.is_none() {
            return self.not_yet(
                at,
                format!("the array field `{path}` without a launch (use `lift_kernel_launched`)"),
            );
        }
        let count = n * u32::from(lanes);
        self.allocs.push(AllocDecl::new(
            path,
            MemorySpace::Private,
            elem,
            Extent::Static(count),
        ));
        let alloc = u32::try_from(self.allocs.len() - 1).unwrap_or(u32::MAX);
        self.zero_fill(alloc, elem, count, at, out)?;
        Ok(Sym::Pointer(super::pointer::PtrVal {
            base: super::pointer::PBase::Alloc(alloc),
            pointee: elem,
            boolean: false,
            lanes,
            off: ScalarExpr::ConstInt(0, E::I64),
            strukt: None,
        }))
    }

    pub(super) fn zero_fill(
        &mut self,
        alloc: u32,
        e: E,
        n: u32,
        at: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let counter = self.new_local(E::I32);
        let store = Stmt::Store {
            place: Place::Alloc {
                alloc,
                index: ScalarExpr::Local(counter),
            },
            value: self.zero_of(e, at)?,
        };
        out.push(Stmt::For {
            local: counter,
            start: ScalarExpr::ConstInt(0, E::I32),
            end: ScalarExpr::ConstInt(i128::from(n), E::I32),
            step: ScalarExpr::ConstInt(1, E::I32),
            unroll: Unroll::None,
            body: Block(vec![store]),
        });
        Ok(())
    }

    /// `S x = { e0, e1, ... };`: one element per field, in order. A scalar field is a fresh local, a nested struct a copy of the
    /// struct value, a pointer field the pointer expression (fixed now), an array field a brace list of its own. Fields and
    /// array elements the list leaves out are zero, as in C.
    pub(super) fn struct_init(
        &mut self,
        sname: &str,
        label: &str,
        list: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<Rc<StructInst>> {
        let Some(defs) = self.structs.get(sname).cloned() else {
            return self.not_yet(list, format!("the struct `{sname}`"));
        };
        let mut c = list.walk();
        let elems: Vec<_> = list.named_children(&mut c).collect();
        // `S x{};` value-initialises: every field zero (a struct with no field takes no statement at all)
        if elems.is_empty() {
            return self.new_struct(sname, label, list, out);
        }
        if elems.len() > defs.len() {
            return self.not_yet(
                list,
                format!(
                    "a brace list of {} element(s) for `{sname}`, which has {} field(s) (brace elision)",
                    elems.len(),
                    defs.len()
                ),
            );
        }
        let mut elems = elems.into_iter();
        let mut fields = Vec::new();
        for f in &defs {
            let path = format!("{label}.{}", f.name);
            let value = match elems.next() {
                Some(e) => self.init_field(f, &path, e, out)?,
                None if f.pointer || f.unsupported.is_some() => {
                    return self.not_yet(
                        list,
                        format!("the field `{path}`, which the brace list leaves out"),
                    );
                }
                None => self.new_field(f, &path, list, out)?,
            };
            fields.push((f.name.clone(), value));
        }
        Ok(Rc::new(StructInst {
            sname: sname.to_string(),
            fields,
        }))
    }
}
