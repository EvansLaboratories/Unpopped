// SPDX-License-Identifier: MIT OR Apache-2.0
//! The walker's function and parameter binding: the plain and struct parameter readers and `bind_param` (split out of `kernel_body.rs`, ROADMAP U39 slice C2).

use super::*;
use unpopped::kernel::StructField;

impl<'s, 't> Walker<'s, 't> {
    /// The kernel function's own parameters, each read as a buffer or scalar (comments between them are not parameters).
    pub(super) fn plain_parameters(&self, plist: Node<'_>) -> R<Vec<(String, PShape)>> {
        let mut raw = Vec::new();
        let mut c = plist.walk();
        for p in plist.named_children(&mut c) {
            // a comment between parameters is not one (the census over Baracuda's kernels: 94 kernels stopped on it)
            if p.kind() == "comment" {
                continue;
            }
            if !matches!(
                p.kind(),
                "parameter_declaration" | "optional_parameter_declaration"
            ) {
                return self.not_yet(p, format!("a `{}` parameter", p.kind()));
            }
            raw.push(self.parameter(p)?);
        }
        Ok(raw)
    }

    pub(super) fn function(&mut self, f: Node<'t>, name: &str) -> R<KernelFn> {
        let decl = f.child_by_field_name("declarator");
        let plist = decl.and_then(|d| d.child_by_field_name("parameters"));
        let (Some(plist), Some(body)) = (plist, f.child_by_field_name("body")) else {
            return self.not_yet(f, "a function without a parameter list or body");
        };
        collect_assigned(f.parent().unwrap_or(f), self.src, &mut self.assigned);
        let entry = self.entry.take();
        let raw = if let Some(m) = &entry {
            // the resources are the parameters; the entry's own parameters are execution ids (bound below)
            self.entry_resources(m, f)?
        } else {
            self.mark_bool_parameters(plist);
            self.plain_parameters(plist)?
        };
        self.compute = pick_compute(&raw);
        let mut prologue = Vec::new();
        for (i, (pname, shape)) in raw.into_iter().enumerate() {
            match shape {
                PShape::Vector(elem, lanes) => {
                    self.bind_vector_param(&pname, (elem, lanes), &mut prologue)?;
                }
                shape => self.bind_param(i, pname, shape, f, &mut prologue)?,
            }
        }
        if let Some(name) = self.param_values.keys().min() {
            return self.not_yet(
                f,
                format!("a value bound to `{name}`, which is not a scalar parameter of the kernel"),
            );
        }
        if let Some(m) = &entry {
            let shape = self.launch.map_or([1, 1, 1], |l| l.block);
            prologue.append(&mut self.bind_entry_semantics(m, plist, shape)?);
        }
        self.bind_global_arrays(f, &mut prologue);
        let mut block = self.block_of(body)?;
        if !prologue.is_empty() {
            prologue.append(&mut block.0);
            block.0 = prologue;
        }
        Ok(self.finish_kernel(name, block))
    }

    /// The kernel the walk built: its parameters, locals and allocations taken from the walker, the roles refined from use.
    fn finish_kernel(&mut self, name: &str, block: Block) -> KernelFn {
        let (params, locals, compute) = (
            std::mem::take(&mut self.params),
            std::mem::take(&mut self.locals),
            self.compute,
        );
        let mut k = KernelFn::new(name, compute, params, locals, block);
        roles::refine_roles(&mut k);
        if let Some(l) = self.launch.take() {
            k = k.with_launch(l);
        }
        k.with_allocs(std::mem::take(&mut self.allocs))
    }

    /// The element of a parameter's type: whether it is `void` (an untyped byte buffer), its vector type through the aliases in
    /// scope (`float2*`, `cuFloatComplex*`), and the element type a buffer or scalar of it has.
    pub(super) fn parameter_element(&self, p: Node<'_>) -> R<(bool, Option<(E, u8)>, E)> {
        // `void*` is an untyped byte buffer (census slice 3): its element is a byte, and the kernel reads it through a cast
        let is_void = p
            .child_by_field_name("type")
            .is_some_and(|t| text(t, self.src).trim() == "void");
        // `const float2* z` / `cuFloatComplex* z`: a vector element type (through the aliases in scope)
        let vector = p.child_by_field_name("type").and_then(|t| {
            let written = text(t, self.src)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            vector_type(&self.resolve_alias_text(&written))
        });
        let ty = if is_void {
            E::U8
        } else if let Some((lane, _)) = vector {
            lane
        } else {
            self.type_of(p.child_by_field_name("type"), p)?
        };
        Ok((is_void, vector, ty))
    }

    pub(super) fn parameter(&self, p: Node<'_>) -> R<(String, PShape)> {
        if let Some(r) = self.struct_parameter(p) {
            return r;
        }
        if let Some(r) = self.texture_parameter(p) {
            return r;
        }
        if let Some(r) = self.surface_parameter(p) {
            return r;
        }
        let (is_void, vector, ty) = self.parameter_element(p)?;
        let mut d = p.child_by_field_name("declarator");
        let mut ptr = false;
        while let Some(x) = d {
            match x.kind() {
                "pointer_declarator" => {
                    if ptr {
                        return self.not_yet(x, "a pointer to a pointer");
                    }
                    ptr = true;
                    d = x.child_by_field_name("declarator");
                }
                "identifier" => {
                    let shape = self.parameter_shape(p, x, ptr, (is_void, vector, ty))?;
                    return Ok((text(x, self.src).to_string(), shape));
                }
                // `double* /*unused*/`: a pointer with no name
                "abstract_pointer_declarator"
                    if !ptr && x.child_by_field_name("declarator").is_none() =>
                {
                    ptr = true;
                    d = None;
                }
                other => return self.not_yet(x, format!("a `{other}` parameter declarator")),
            }
        }
        // a parameter with no name still takes its place in the argument list; no statement can read it, and the name given to
        // it here is its position in the source, so it is one of a kind
        let shape = self.parameter_shape(p, p, ptr, (is_void, vector, ty))?;
        Ok((format!("unnamed_param_{}", p.start_byte()), shape))
    }

    /// The shape of the non-struct parameter `p` (`ptr`: it is a pointer); a refusal is reported at `at`.
    fn parameter_shape(
        &self,
        p: Node<'_>,
        at: Node<'_>,
        ptr: bool,
        element: (bool, Option<(E, u8)>, E),
    ) -> R<PShape> {
        let (is_void, vector, ty) = element;
        let is_const = has_const(p, self.src);
        if is_void && !ptr {
            return self.not_yet(at, "a parameter of type `void`");
        }
        Ok(match (ptr, vector) {
            (true, Some((lane, lanes))) => PShape::VecBuffer(lane, lanes, is_const),
            (false, Some((lane, lanes))) => PShape::Vector(lane, lanes),
            (true, None) => PShape::Buffer(ty, is_const),
            (false, None) => PShape::Scalar(ty),
        })
    }

    pub(super) fn bind_param(
        &mut self,
        index: usize,
        name: String,
        shape: PShape,
        at: Node<'_>,
        prologue: &mut Vec<Stmt>,
    ) -> R<()> {
        let sym = match shape {
            PShape::Buffer(elem, is_const) => self.bind_buffer_param(index, &name, elem, is_const),
            PShape::VecBuffer(elem, lanes, is_const) => {
                self.bind_vec_buffer_param(index, &name, (elem, lanes), is_const)
            }
            PShape::Scalar(ty) => self.bind_scalar_param(index, &name, ty, at, prologue)?,
            PShape::Texture(spec) => self.bind_texture_param(index, &name, spec),
            PShape::Surface(spec) => self.bind_surface_param(index, &name, spec),
            PShape::Struct(sname) => self.bind_struct_param(&name, &sname, at)?,
            PShape::Laid(sname, is_const, _) => self.bind_laid_param(index, &name, sname, is_const),
            PShape::Vector(..) => {
                return self.not_yet(at, "a parameter of a vector type passed by value");
            }
        };
        // a pointer parameter the body moves (`p += n`, `p++`) gets an offset local, as a moved pointer local does
        let sym = if self.assigned.contains(&name) {
            self.movable_param(sym, prologue)
        } else {
            sym
        };
        self.scopes[0].insert(name, sym);
        Ok(())
    }

    /// `sym` with its offset in a local that starts at 0, when it is a buffer or vector pointer; anything else is returned as is.
    fn movable_param(&mut self, sym: Sym, prologue: &mut Vec<Stmt>) -> Sym {
        let mut p = match sym {
            Sym::Buffer(i, e)
                if !self.texture_buffers.contains_key(&i)
                    && !self.surface_buffers.contains_key(&i) =>
            {
                pointer::PtrVal {
                    base: pointer::PBase::Buffer(i),
                    pointee: e,
                    boolean: self.bools.buffers.contains(&i),
                    lanes: 1,
                    off: ScalarExpr::ConstInt(0, E::I64),
                    strukt: None,
                }
            }
            Sym::Pointer(p) => p,
            other => return other,
        };
        let local = self.new_local(E::I64);
        // a pointer moves in whole elements, so no more than one element's alignment survives a move
        let size = pointer::byte_size(p.pointee).map_or(1, |s| s * i64::from(p.lanes));
        let d = self.divisor(&p.off).min(size);
        self.aligned.insert(local, d);
        prologue.push(Stmt::Let {
            local,
            init: p.off,
        });
        p.off = ScalarExpr::Local(local);
        Sym::Pointer(p)
    }

    /// A pointer parameter: a buffer of `elem`, read-only when `const`.
    fn bind_buffer_param(&mut self, index: usize, name: &str, elem: E, is_const: bool) -> Sym {
        let role = if is_const {
            BufferRole::Read
        } else {
            BufferRole::ReadWrite
        };
        self.params
            .push(Param::buffer(name.to_string(), elem, role, Some(1)));
        Sym::Buffer(u32::try_from(index).unwrap_or(u32::MAX), elem)
    }

    /// A pointer to a vector type: the buffer holds the lanes; the parameter is a pointer that reads `lanes` of them at a time.
    fn bind_vec_buffer_param(
        &mut self,
        index: usize,
        name: &str,
        (elem, lanes): (E, u8),
        is_const: bool,
    ) -> Sym {
        let role = if is_const {
            BufferRole::Read
        } else {
            BufferRole::ReadWrite
        };
        self.params
            .push(Param::buffer(name.to_string(), elem, role, Some(1)));
        Sym::Pointer(pointer::PtrVal {
            base: pointer::PBase::Buffer(u32::try_from(index).unwrap_or(u32::MAX)),
            pointee: elem,
            boolean: false,
            lanes,
            off: ScalarExpr::ConstInt(0, E::I64),
            strukt: None,
        })
    }

    /// A scalar parameter, or the constant the caller bound it to.
    fn bind_scalar_param(
        &mut self,
        index: usize,
        name: &str,
        ty: E,
        at: Node<'_>,
        prologue: &mut Vec<Stmt>,
    ) -> R<Sym> {
        let local = self.new_local(ty);
        let position = u32::try_from(index).unwrap_or(u32::MAX);
        if self.bools.buffers.contains(&position) {
            self.bools.locals.insert(local);
        }
        self.params.push(Param::scalar(name.to_string(), ty, local));
        Ok(match self.param_values.remove(name) {
            Some(value) => self.bound_scalar(name, ty, value, at, prologue)?,
            // a kernel that assigns its parameter changes its own copy, as in C++
            None if self.assigned.contains(name) => {
                let copy = self.new_local(ty);
                if self.bools.locals.contains(&local) {
                    self.bools.locals.insert(copy);
                }
                prologue.push(Stmt::Let {
                    local: copy,
                    init: ScalarExpr::Local(local),
                });
                Sym::Scalar(copy, ty, Fixed::No)
            }
            None => Sym::Scalar(local, ty, Fixed::Param),
        })
    }

    /// A texture parameter: a read-only buffer of its texels.
    fn bind_texture_param(&mut self, index: usize, name: &str, spec: TextureSpec) -> Sym {
        let buffer = u32::try_from(index).unwrap_or(u32::MAX);
        self.params.push(Param::buffer(
            name.to_string(),
            spec.texel,
            BufferRole::Read,
            Some(spec.rank + u8::from(spec.layered)),
        ));
        self.texture_buffers.insert(buffer, spec);
        Sym::Buffer(buffer, spec.texel)
    }

    /// A surface parameter: a write-only buffer of its texels.
    fn bind_surface_param(&mut self, index: usize, name: &str, spec: SurfaceSpec) -> Sym {
        let buffer = u32::try_from(index).unwrap_or(u32::MAX);
        self.params.push(Param::buffer(
            name.to_string(),
            spec.texel,
            BufferRole::Write,
            Some(spec.rank),
        ));
        self.surface_buffers.insert(buffer, spec);
        Sym::Buffer(buffer, spec.texel)
    }

    /// A scalar parameter the caller bound to `value`: the parameter stays (so positions hold), and the body reads a fresh local set
    /// to the constant at the top of the kernel. An integer must fit the parameter's type and a float must be exact in it.
    fn bound_scalar(
        &mut self,
        name: &str,
        ty: E,
        value: ParamValue,
        at: Node<'_>,
        prologue: &mut Vec<Stmt>,
    ) -> R<Sym> {
        let init = match value {
            ParamValue::Int(v) => bound_int(v, ty),
            ParamValue::Float(v) => bound_float(v, ty, self.compute),
        };
        let Some(init) = init else {
            return self.not_yet(
                at,
                format!("the value {value:?} bound to `{name}`, which it does not fit exactly"),
            );
        };
        let local = self.new_local(ty);
        prologue.push(Stmt::Let { local, init });
        let fixed = if self.assigned.contains(name) {
            Fixed::No
        } else {
            Fixed::Param
        };
        Ok(Sym::Scalar(local, ty, fixed))
    }

    /// A CUDA vector passed by value: one `ParamKind::Struct` of the lanes `x`, `y`, `z`, `w` (laid out as the struct of
    /// that name), copied into the kernel's own lanes, which the body may write and take the address of.
    fn bind_vector_param(
        &mut self,
        name: &str,
        (elem, lanes): (E, u8),
        prologue: &mut Vec<Stmt>,
    ) -> R<()> {
        let mut fields = Vec::new();
        let mut init = Vec::new();
        for lane in ["x", "y", "z", "w"].iter().take(usize::from(lanes)) {
            let local = self.new_local(elem);
            fields.push(StructField::new(format!("{name}.{lane}"), elem, local));
            init.push(ScalarExpr::Local(local));
        }
        self.params.push(Param::structure(name.to_string(), fields));
        if self.address_taken(name) {
            return self.vector_alloc_declaration(name, (elem, lanes), init, prologue);
        }
        let mut ls = [0u32; 4];
        for (k, v) in init.into_iter().enumerate() {
            ls[k] = self.new_local(elem);
            prologue.push(Stmt::Let {
                local: ls[k],
                init: v,
            });
        }
        self.scopes[0].insert(name.to_string(), Sym::Vector(ls, elem, lanes));
        Ok(())
    }

    /// A parameter of struct type passed by value (`const S p`), or `None` if the parameter is not one.
    pub(super) fn struct_parameter(&self, p: Node<'_>) -> Option<R<(String, PShape)>> {
        let sname = self.struct_named(p.child_by_field_name("type")?)?;
        let d = p.child_by_field_name("declarator")?;
        if d.kind() == "pointer_declarator" {
            return Some(self.laid_out_parameter(p, d, sname));
        }
        if d.kind() != "identifier" {
            return Some(self.not_yet(
                d,
                format!("a `{}` parameter of struct type (only by value)", d.kind()),
            ));
        }
        Some(Ok((
            text(d, self.src).to_string(),
            PShape::Struct(sname.to_string()),
        )))
    }

    /// A pointer to a struct (`const S* p`, `S* p`): a byte buffer the caller's layout of `S` reads and writes. No layout, no lift.
    fn laid_out_parameter(&self, p: Node<'_>, d: Node<'_>, sname: &str) -> R<(String, PShape)> {
        let id = d.child_by_field_name("declarator");
        let Some(id) = id.filter(|i| i.kind() == "identifier") else {
            return self.not_yet(d, "a pointer to a struct that is not a plain `S* name`");
        };
        if !self.struct_layouts.contains_key(sname) {
            return self.not_yet(
                d,
                format!("a pointer to the struct `{sname}`, for which the caller stated no layout (`LiftContext::with_struct_layout`)"),
            );
        }
        let float = self.struct_layouts[sname].fields.iter().find_map(|f| {
            self.ctype(&f.elem)
                .ok()
                .filter(|e| matches!(e, E::F32 | E::F64 | E::F16 | E::Bf16))
        });
        let shape = PShape::Laid(sname.to_string(), has_const(p, self.src), float);
        Ok((text(id, self.src).to_string(), shape))
    }

    /// The buffer behind a [`PShape::Laid`] parameter and the pointer that reads it through the layout.
    fn bind_laid_param(&mut self, index: usize, name: &str, sname: String, is_const: bool) -> Sym {
        let role = if is_const {
            BufferRole::Read
        } else {
            BufferRole::ReadWrite
        };
        self.params
            .push(Param::buffer(name.to_string(), E::U8, role, Some(1)));
        Sym::Pointer(pointer::PtrVal {
            base: pointer::PBase::Buffer(u32::try_from(index).unwrap_or(u32::MAX)),
            pointee: E::U8,
            boolean: false,
            lanes: 1,
            off: ScalarExpr::ConstInt(0, E::I64),
            strukt: Some(sname),
        })
    }
}

/// An exact cast of a constant to `ty`.
fn exact_cast(c: ScalarExpr, ty: E) -> ScalarExpr {
    let spec = CastSpec {
        to: ty,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    ScalarExpr::Cast(Box::new(c), spec)
}

/// The constant `v` as an integer parameter of type `ty`, or `None` if it does not fit. A narrow leaf (`I8`, `I16`, `U8`, `U16`) exists, but a
/// narrower parameter still takes the value through an exact cast, the route this lift has always used.
fn bound_int(v: i64, ty: E) -> Option<ScalarExpr> {
    let (lo, hi) = int_range(ty)?;
    if !(lo..=hi).contains(&i128::from(v)) {
        return None;
    }
    let leaf = if matches!(ty, E::I32 | E::I64 | E::U32 | E::U64) {
        ty
    } else {
        E::I64
    };
    let c = ScalarExpr::ConstInt(i128::from(v), leaf);
    Some(if leaf == ty { c } else { exact_cast(c, ty) })
}

/// The constant `v` as a float parameter of type `ty`, or `None` if it is not exact there. A float constant is typed at the compute
/// type, so a parameter of the other float type takes it through a cast, and only a value exact at the narrower of the two survives.
fn bound_float(v: f64, ty: E, compute: E) -> Option<ScalarExpr> {
    let f32_exact = v.is_nan() || f64::from(v as f32) == v;
    let exact = match ty {
        E::F64 => compute == E::F64 || f32_exact,
        E::F32 => f32_exact,
        _ => false,
    };
    let c = ScalarExpr::Const(v);
    exact.then(|| if ty == compute { c } else { exact_cast(c, ty) })
}
