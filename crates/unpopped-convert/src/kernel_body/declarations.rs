// SPDX-License-Identifier: MIT OR Apache-2.0
//! Declarations: scalar, vector, array and `__shared__` locals (ROADMAP U19).

use super::pointer::{PBase, PtrVal};
use super::*;

impl<'s, 't> Walker<'s, 't> {
    /// A declaration of a scalar-typed name by storage class: pointer, shared or private array, or a scalar.
    fn typed_declaration(&mut self, n: Node<'_>, ty: E, out: &mut Vec<Stmt>) -> R<()> {
        let head = text(n, self.src).trim_start();
        if declares_pointer(n) {
            return self.pointer_declaration(n, ty, 1, out);
        }
        let has_array = declares_array(n);
        if is_shared(n, self.src) {
            return match (head.starts_with("extern"), has_array) {
                (false, true) => self.array_declaration(n, ty, MemorySpace::Shared, 1, out),
                (false, false) => self.shared_scalar_declaration(n, ty),
                (true, true) => self.dynamic_shared_declaration(n, ty),
                (true, false) => self.not_yet(n, "an `extern __shared__` that is not an array"),
            };
        }
        if has_array && !head.starts_with("extern") {
            return self.array_declaration(n, ty, MemorySpace::Private, 1, out);
        }
        if head.starts_with("extern")
            || head.starts_with("__constant__")
            || head.starts_with("__device__")
        {
            return self.not_yet(
                n,
                "a declaration with a storage class other than `__shared__`",
            );
        }
        self.scalar_declaration(n, ty, out)
    }

    pub(super) fn declaration(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        if let Some(r) = self.group_declaration(n) {
            return r;
        }
        if let Some(r) = self.tile_declaration(n) {
            return r;
        }
        // a pointer local is per-thread here, so a declaration that marks one `__shared__` is refused (the initialised after-`*`
        // form, which `nvcc` ignores, is blanked before parsing)
        let head = text(n, self.src).split('=').next().unwrap_or_default();
        if declares_pointer(n) && head.contains("__shared__") {
            return self.not_yet(n, "a `__shared__` pointer declaration");
        }
        let struct_type = n
            .child_by_field_name("type")
            .and_then(|t| self.struct_named(t));
        if let Some(sname) = struct_type {
            // struct fields are scalarized into locals, which cannot model block-shared storage
            if is_shared(n, self.src) && !declares_pointer(n) {
                return self.not_yet(n, "a `__shared__` struct");
            }
            return self.struct_declaration(n, sname, out);
        }
        let tname = n.child_by_field_name("type").map(|t| {
            text(t, self.src)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        });
        // a typedef of a vector type (`cuFloatComplex` is `float2`) declares that vector
        let vector = tname
            .as_deref()
            .map(|t| self.resolve_alias_text(t))
            .and_then(|t| vector_type(&t));
        if let Some((elem, lanes)) = vector {
            return self.vector_typed_declaration(n, (elem, lanes), out);
        }
        if let Some(r) = self.lambda_declaration(n) {
            return r;
        }
        // `auto x = e;`: the type of `e` (a scalar; a pointer, array or aggregate initialiser still declines)
        if tname.as_deref() == Some("auto") && !declares_pointer(n) && !declares_array(n) {
            if is_shared(n, self.src) {
                return self.not_yet(n, "a `__shared__ auto`");
            }
            return self.scalar_declaration_in(n, None, out);
        }
        if declares_pointer(n)
            && let Some(sname) = tname.as_deref().and_then(|t| self.layout_name(t))
        {
            return self.struct_pointer_declaration(n, &sname, out);
        }
        let ty = self.type_of(n.child_by_field_name("type"), n)?;
        self.typed_declaration(n, ty, out)
    }

    /// `__shared__ T x;`: one value per block, so a `Shared` allocation of one element that the name loads and stores. CUDA
    /// allows no initialiser, and the value is uninitialised until a thread writes it.
    fn shared_scalar_declaration(&mut self, n: Node<'_>, ty: E) -> R<()> {
        if self.launch.is_none() {
            return self.not_yet(
                n,
                "`__shared__` without a launch (use `lift_kernel_launched`)",
            );
        }
        if super::pointer::byte_size(ty).is_none() {
            return self.not_yet(
                n,
                format!("a `__shared__` scalar of {ty:?}, which has no whole-byte size"),
            );
        }
        let mut c = n.walk();
        let decls: Vec<_> = n.children_by_field_name("declarator", &mut c).collect();
        for d in decls {
            if d.kind() != "identifier" {
                return self.not_yet(
                    d,
                    "a `__shared__` scalar declarator that is not a plain name",
                );
            }
            let name = text(d, self.src).to_string();
            self.allocs.push(AllocDecl::new(
                name.clone(),
                MemorySpace::Shared,
                ty,
                Extent::Static(1),
            ));
            let index = u32::try_from(self.allocs.len() - 1).unwrap_or(u32::MAX);
            self.scopes
                .last_mut()
                .expect("a scope is open")
                .insert(name, Sym::VecAlloc(index, ty, 1));
        }
        Ok(())
    }

    /// `T x = e;` and `T x;` (a scalar local, zero when not initialised).
    pub(super) fn scalar_declaration(&mut self, n: Node<'_>, ty: E, out: &mut Vec<Stmt>) -> R<()> {
        self.scalar_declaration_in(n, Some(ty), out)
    }

    /// [`Walker::scalar_declaration`] where `declared` of `None` is `auto`: each declarator takes the type of its initialiser.
    fn scalar_declaration_in(
        &mut self,
        n: Node<'_>,
        declared: Option<E>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let mut c = n.walk();
        let decls: Vec<_> = n.children_by_field_name("declarator", &mut c).collect();
        for d in decls {
            self.scalar_declarator(n, declared, d, out)?;
        }
        Ok(())
    }

    /// One declarator of a scalar declaration.
    fn scalar_declarator(
        &mut self,
        n: Node<'_>,
        declared: Option<E>,
        d: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let (id, value) = match d.kind() {
            "init_declarator" => (
                d.child_by_field_name("declarator"),
                d.child_by_field_name("value"),
            ),
            _ => (Some(d), None),
        };
        let Some(id) = id else {
            return self.not_yet(d, "a declarator of an unexpected shape");
        };
        if id.kind() != "identifier" {
            return self.not_yet(id, format!("a `{}` declarator", id.kind()));
        }
        // `T x;` is indeterminate in C until it is written; the IR needs a value, so it starts at zero (a refinement: a
        // read before the write is undefined in C)
        if let Some(v) = value
            && let Some(mut p) = self.shared_address(v)?
        {
            // the integer a `cp.async` takes: a symbolic shared pointer, fixed now
            self.flush(out);
            p.off = self.pin_offset(p.off, out);
            self.scopes
                .last_mut()
                .expect("a scope is open")
                .insert(text(id, self.src).to_string(), Sym::Pointer(p));
            return Ok(());
        }
        let (ty, e) = self.scalar_initialiser(n, d, declared, value)?;
        self.bind_scalar(n, id, value, ty, e, out)
    }

    /// The type and initial value of a scalar declarator: converted initialiser, normalised bool, or zero.
    fn scalar_initialiser(
        &mut self,
        n: Node<'_>,
        d: Node<'_>,
        declared: Option<E>,
        value: Option<Node<'_>>,
    ) -> R<(E, ScalarExpr)> {
        let is_bool = n
            .child_by_field_name("type")
            .is_some_and(|t| text(t, self.src) == "bool");
        let mut ty = declared.unwrap_or(E::I32);
        let e = match value {
            // `bool b = e;` is `e != 0`: normalised, so a value other than 0 or 1 still gives 1
            Some(v) if is_bool => self.bool_normalised(v)?,
            Some(v) => {
                let (e, et) = self.expr(v)?;
                if declared.is_none() {
                    ty = et;
                }
                self.convert(e, et, ty, v)?
            }
            None if declared.is_none() => {
                return self.not_yet(d, "an `auto` declaration with no initialiser");
            }
            None => self.zero_of(ty, d)?,
        };
        Ok((ty, e))
    }

    /// `bool b = v;` is `v != 0`, normalised so a value other than 0 or 1 still gives 1.
    fn bool_normalised(&mut self, v: Node<'_>) -> R<ScalarExpr> {
        // `e != 0` is the compute type's 1 or 0 (a comparison), cast to a byte. Not a `Select` of two byte
        // constants: an integer `Select` with a float-typed condition passes `check_kernel` but the oracle
        // refuses it ("comparison of a non-integer operand").
        let (e, et) = self.expr(v)?;
        let zero = self.zero_of(et, v)?;
        let nonzero = ScalarExpr::Binary(BinaryOp::CmpNe, Box::new(e), Box::new(zero));
        // the comparison is 0 or 1 at the compute type: from a float it narrows to a byte exactly, from an integer it
        // wraps (the oracle's integer evaluator reads only a wrapping cast)
        let int_compute = int_range(self.compute).is_some();
        Ok(ScalarExpr::Cast(
            Box::new(nonzero),
            CastSpec {
                to: E::U8,
                round: if int_compute {
                    RoundMode::NearestEven
                } else {
                    RoundMode::TowardZero
                },
                sat: if int_compute {
                    Saturation::Wrap
                } else {
                    Saturation::Clamp
                },
            },
        ))
    }

    /// Binds a scalar declarator's name: in memory when its address escapes, else a `Let` local.
    fn bind_scalar(
        &mut self,
        n: Node<'_>,
        id: Node<'_>,
        value: Option<Node<'_>>,
        ty: E,
        e: ScalarExpr,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        // a scalar whose address is taken (`unsigned char* p = (unsigned char*)&zero;`) lives in memory: a `Private` allocation of
        // one element, so a byte pointer into it reads and writes the same bytes as the name does
        if (int_range(ty).is_some() || matches!(ty, E::F16 | E::Bf16 | E::F32 | E::F64))
            && self.address_escapes(text(id, self.src))
            && super::pointer::byte_size(ty).is_some()
        {
            self.flush(out);
            self.vector_alloc_declaration(text(id, self.src), (ty, 1), vec![e], out)?;
            return Ok(());
        }
        self.flush(out);
        let local = self.new_local(ty);
        self.scopes.last_mut().expect("a scope is open").insert(
            text(id, self.src).to_string(),
            Sym::Scalar(local, ty, Fixed::No),
        );
        // a `const` integer local with a known initialiser is a constant a loop can unroll over
        if value.is_some()
            && int_range(ty).is_some()
            && (0..n.child_count()).filter_map(|i| n.child(i)).any(|k| {
                k.kind() == "type_qualifier" && matches!(text(k, self.src), "const" | "constexpr")
            })
            && let Some(v) = self.launch_fold(&e)
        {
            self.known.insert(local, v);
        }
        out.push(Stmt::Let { local, init: e });
        Ok(())
    }

    /// The zero of `ty`, as an expression.
    pub(super) fn zero_of(&self, ty: E, at: Node<'_>) -> R<ScalarExpr> {
        if int_range(ty).is_some() {
            // an integer leaf is I32, I64, U32 or U64 only: a narrower zero is an `I32` zero converted
            if matches!(ty, E::I32 | E::I64 | E::U32 | E::U64) {
                return Ok(ScalarExpr::ConstInt(0, ty));
            }
            return self.convert(ScalarExpr::ConstInt(0, E::I32), E::I32, ty, at);
        }
        self.convert(ScalarExpr::Const(0.0), self.compute, ty, at)
    }

    /// `T name[N] = { e0, e1, ... };`: the elements stored in order, the rest zero (C zero-fills a short brace list). A `__shared__`
    /// array has no initialiser, a nested brace or a designator declines (an element is an ordinary expression).
    fn array_initialiser(
        &mut self,
        (alloc, ty, count): (u32, E, u32),
        list: Node<'_>,
        space: MemorySpace,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        if space == MemorySpace::Shared {
            return self.not_yet(list, "a `__shared__` array with an initialiser");
        }
        if list.kind() != "initializer_list" {
            return self.not_yet(list, "an array initialiser that is not a brace list");
        }
        let mut c = list.walk();
        let els: Vec<_> = list
            .named_children(&mut c)
            .filter(|e| e.kind() != "comment")
            .collect();
        if els.len() > count as usize {
            return self.not_yet(
                list,
                format!(
                    "{} initialisers for an array of {count} elements",
                    els.len()
                ),
            );
        }
        if els.len() < count as usize {
            self.zero_fill(alloc, ty, count, list, out)?;
        }
        for (i, el) in els.into_iter().enumerate() {
            let (v, vt) = self.expr(el)?;
            let value = self.convert(v, vt, ty, el)?;
            self.flush(out);
            out.push(Stmt::Store {
                place: Place::Alloc {
                    alloc,
                    index: ScalarExpr::ConstInt(
                        i128::from(i64::try_from(i).unwrap_or(i64::MAX)),
                        E::I32,
                    ),
                },
                value,
            });
        }
        Ok(())
    }

    /// `__shared__ T name[N];` with a literal `N`: one `Shared` allocation, named by the array.
    pub(super) fn array_declaration(
        &mut self,
        n: Node<'_>,
        ty: E,
        space: MemorySpace,
        lanes: u8,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let what = if space == MemorySpace::Shared {
            "`__shared__`"
        } else {
            "a local array"
        };
        if self.launch.is_none() {
            return self.not_yet(
                n,
                format!("{what} without a launch (use `lift_kernel_launched`)"),
            );
        }
        let mut c = n.walk();
        let decls: Vec<_> = n.children_by_field_name("declarator", &mut c).collect();
        for d in decls {
            self.array_declarator(d, (ty, space, lanes), what, out)?;
        }
        Ok(())
    }

    /// The element count of an array declarator, refusing a vector array with more than one dimension or an initialiser, an
    /// initialiser on a multi-dimensional array, and a name that is not an identifier.
    fn array_extent(
        &mut self,
        d: Node<'_>,
        id: Node<'_>,
        dims: &[u32],
        (lanes, has_init): (u8, bool),
        what: &str,
    ) -> R<u32> {
        let Some(count) = dims
            .iter()
            .try_fold(u32::from(lanes), |a, &d| a.checked_mul(d))
        else {
            return self.not_yet(d, format!("{what} with more than u32::MAX elements"));
        };
        if lanes > 1 && (dims.len() > 1 || has_init) {
            return self.not_yet(
                d,
                format!("{what} of vectors with more than one dimension or an initialiser"),
            );
        }
        if dims.len() > 1 && has_init {
            return self.not_yet(
                d,
                format!("{what} with more than one dimension and an initialiser"),
            );
        }
        if id.kind() != "identifier" {
            return self.not_yet(id, format!("{what} declarator that is not a plain name"));
        }
        Ok(count)
    }

    /// One declarator of an array declaration; `kind` is its element type, memory space and vector lanes.
    fn array_declarator(
        &mut self,
        d: Node<'_>,
        kind: (E, MemorySpace, u8),
        what: &str,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let (ty, space, lanes) = kind;
        // `T name[N] = { ... }`: a private array with an initialiser list
        let (d, init) = if d.kind() == "init_declarator" {
            let inner = d.child_by_field_name("declarator").unwrap_or(d);
            (inner, d.child_by_field_name("value"))
        } else {
            (d, None)
        };
        let (id, dims) = self.array_shape(d, what)?;
        let count = self.array_extent(d, id, &dims, (lanes, init.is_some()), what)?;
        let name = text(id, self.src).to_string();
        self.allocs.push(AllocDecl::new(
            name.clone(),
            space,
            ty,
            Extent::Static(count),
        ));
        let index = u32::try_from(self.allocs.len() - 1).unwrap_or(u32::MAX);
        if dims.len() > 1 {
            self.alloc_dims.insert(index, dims);
        }
        let sym = array_symbol(index, ty, lanes);
        self.scopes
            .last_mut()
            .expect("a scope is open")
            .insert(name, sym);
        if let Some(list) = init {
            self.array_initialiser((index, ty, count), list, space, out)?;
        }
        Ok(())
    }

    /// The name node and row-major extents of an array declarator `T name[M][K]`.
    fn array_shape<'n>(&mut self, d: Node<'n>, what: &str) -> R<(Node<'n>, Vec<u32>)> {
        let (Some(id), Some(size)) = (
            d.child_by_field_name("declarator"),
            d.child_by_field_name("size"),
        ) else {
            return self.not_yet(
                d,
                format!("{what} declarator that is not a sized array `T name[N]`"),
            );
        };
        // `T name[M][K]`: nested array declarators, the innermost written first; the allocation is the row-major product
        let (mut id, mut sizes) = (id, vec![size]);
        while id.kind() == "array_declarator" {
            let (Some(inner), Some(s)) = (
                id.child_by_field_name("declarator"),
                id.child_by_field_name("size"),
            ) else {
                return self.not_yet(id, format!("{what} declarator of an unexpected shape"));
            };
            sizes.push(s);
            id = inner;
        }
        sizes.reverse();
        let mut dims = Vec::new();
        for s in &sizes {
            let Some(extent) = self.fold_size(*s)? else {
                return self.not_yet(
                    *s,
                    format!("{what} whose size is not a positive integer literal"),
                );
            };
            dims.push(extent);
        }
        Ok((id, dims))
    }
}

/// Whether a declaration's specifiers (the text before its first declarator) say `__shared__`: it need not come first
/// (`alignas(16) __shared__ float t[4];`).
pub(super) fn is_shared(n: Node<'_>, src: &str) -> bool {
    let end = n
        .child_by_field_name("declarator")
        .map_or(n.end_byte(), |d| d.start_byte());
    src[n.start_byte()..end].contains("__shared__")
}

/// The symbol for an array allocation: an array of vectors is a pointer whose pointee is the vector (`d[i]` is then a vector read
/// or write); otherwise the allocation itself.
fn array_symbol(index: u32, ty: E, lanes: u8) -> Sym {
    if lanes > 1 {
        Sym::Pointer(PtrVal {
            base: PBase::Alloc(index),
            pointee: ty,
            lanes,
            off: ScalarExpr::ConstInt(0, E::I64),
            strukt: None,
        })
    } else {
        Sym::Alloc(index, ty)
    }
}
